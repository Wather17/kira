import hashlib
import json
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from kira.drive_confirmation import DRIVE_READONLY_SCOPE, DriveConfirmationError, GoogleDriveVerifier


class Request:
    def __init__(self, callback):
        self.callback = callback

    def execute(self):
        return self.callback()


class FakeDrive:
    def __init__(self, tree, media, transient_list_failures=0):
        self.tree = tree
        self.media = media
        self.transient_list_failures = transient_list_failures

    def files(self):
        return self

    def get(self, fileId, fields=None):
        return Request(lambda: {"id": "root"} if fileId == "root" else self.tree[fileId])

    def list(self, q, fields=None, pageSize=None):
        def run():
            if self.transient_list_failures:
                self.transient_list_failures -= 1
                error = RuntimeError("temporary API outage")
                error.resp = type("Response", (), {"status": 503})()
                raise error
            name = q.split("name = '", 1)[1].split("'", 1)[0]
            parent = q.split("' in parents", 1)[0].rsplit("'", 1)[1]
            mime = None
            if "mimeType = '" in q:
                mime = q.split("mimeType = '", 1)[1].split("'", 1)[0]
            files = [
                {k: v for k, v in obj.items() if k in {"id", "name", "mimeType", "parents", "size", "sha256Checksum"}}
                for obj in self.tree.values()
                if obj["name"] == name and parent in obj.get("parents", [])
                and (mime is None or obj.get("mimeType") == mime)
            ]
            return {"files": files}
        return Request(run)

    def get_media(self, fileId):
        return Request(lambda: self.media[fileId])


def make_verifier(tmp_path, *, transient_list_failures=0, retry_count=2, artifact_sha_metadata=True):
    output = Path("/content/drive/MyDrive/Book")
    artifact_bytes = b"synthetic epub payload"
    artifact_hash = hashlib.sha256(artifact_bytes).hexdigest()
    item_id = "volume-1"
    record = {
        "status": "completed",
        "input": "input-fingerprint",
        "config": "config-fingerprint",
        "artifacts": [{"path": str(output / "Book.epub"), "size": len(artifact_bytes), "sha256": artifact_hash}],
    }
    manifest_bytes = json.dumps({"version": 1, "items": {item_id: record}}).encode()
    tree = {
        "folder-book": {"id": "folder-book", "name": "Book", "mimeType": "application/vnd.google-apps.folder", "parents": ["root"]},
        "folder-kira": {"id": "folder-kira", "name": ".kira", "mimeType": "application/vnd.google-apps.folder", "parents": ["folder-book"]},
        "artifact": {"id": "artifact", "name": "Book.epub", "mimeType": "application/epub+zip", "parents": ["folder-book"], "size": str(len(artifact_bytes)), "sha256Checksum": artifact_hash},
        "manifest": {"id": "manifest", "name": "resume-manifest.json", "mimeType": "application/json", "parents": ["folder-kira"], "size": str(len(manifest_bytes)), "sha256Checksum": hashlib.sha256(manifest_bytes).hexdigest()},
    }
    if not artifact_sha_metadata:
        tree["artifact"].pop("sha256Checksum")
    service = FakeDrive(tree, {"manifest": manifest_bytes, "artifact": artifact_bytes}, transient_list_failures)
    return GoogleDriveVerifier(service=service, retries=retry_count, retry_delay=0), output, item_id, record


def test_verifies_artifact_hash_and_matching_remote_manifest(tmp_path):
    verifier, output, item_id, record = make_verifier(tmp_path)

    evidence = verifier.confirm_unit(output, item_id, record)

    assert [entry["path"] for entry in evidence] == ["Book.epub", ".kira/resume-manifest.json"]
    assert evidence[0]["sha256"] == record["artifacts"][0]["sha256"]


def test_retries_transient_drive_api_failure(tmp_path):
    verifier, output, item_id, record = make_verifier(tmp_path, transient_list_failures=1)

    assert verifier.confirm_unit(output, item_id, record)


def test_fails_closed_after_drive_confirmation_timeout(tmp_path):
    verifier, output, item_id, record = make_verifier(tmp_path, transient_list_failures=4, retry_count=1)

    with pytest.raises(DriveConfirmationError, match="confirmation failed"):
        verifier.confirm_unit(output, item_id, record)


def test_rejects_wrong_artifact_hash(tmp_path):
    verifier, output, item_id, record = make_verifier(tmp_path)
    record["artifacts"][0]["sha256"] = "0" * 64

    with pytest.raises(DriveConfirmationError, match="SHA-256 mismatch"):
        verifier.confirm_unit(output, item_id, record)


def test_downloads_and_hashes_when_drive_metadata_has_no_sha256(tmp_path):
    verifier, output, item_id, record = make_verifier(tmp_path, artifact_sha_metadata=False)

    evidence = verifier.confirm_unit(output, item_id, record)

    assert evidence[0]["sha256"] == record["artifacts"][0]["sha256"]


def test_rejects_remote_manifest_confirmation_that_does_not_match_local_checkpoint(tmp_path):
    verifier, output, item_id, record = make_verifier(tmp_path)
    record["remote_confirmation"] = [{"id": "different-drive-object"}]

    with pytest.raises(DriveConfirmationError, match="matching confirmation checkpoint"):
        verifier.confirm_unit(output, item_id, record)


def _install_fake_google_auth(monkeypatch, events, *, credentials, service):
    google = types.ModuleType("google")
    google.__path__ = []
    auth = types.ModuleType("google.auth")
    auth.default = lambda scopes: (events.append(("default", scopes)) or credentials, "fake-project")
    auth.load_credentials_from_file = lambda path, scopes: (
        events.append(("load", path, scopes)) or credentials, "fake-project"
    )
    google.auth = auth

    oauth2 = types.ModuleType("google.oauth2")
    oauth2.__path__ = []
    oauth2_credentials = types.ModuleType("google.oauth2.credentials")
    oauth2_credentials.Credentials = FakeUserCredentials
    google.oauth2 = oauth2
    service_account = types.ModuleType("google.oauth2.service_account")
    service_account.Credentials = FakeServiceAccountCredentials

    colab = types.ModuleType("google.colab")
    colab.__path__ = []
    colab_auth = types.ModuleType("google.colab.auth")
    colab_auth.authenticate_user = lambda clear_output=False: events.append(("authenticate", clear_output))
    colab.auth = colab_auth

    api_client = types.ModuleType("googleapiclient")
    api_client.__path__ = []
    discovery = types.ModuleType("googleapiclient.discovery")
    discovery.build = lambda api, version, credentials, cache_discovery: (
        events.append(("build", api, version, credentials, cache_discovery)) or service
    )
    api_client.discovery = discovery

    for name, module in {
        "google": google,
        "google.auth": auth,
        "google.oauth2": oauth2,
        "google.oauth2.credentials": oauth2_credentials,
        "google.oauth2.service_account": service_account,
        "google.colab": colab,
        "google.colab.auth": colab_auth,
        "googleapiclient": api_client,
        "googleapiclient.discovery": discovery,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


class RootFiles:
    def __init__(self, events):
        self.events = events

    def get(self, fileId, fields):
        return Request(lambda: self.events.append(("root", fileId, fields)) or {"id": "root"})


class RootService:
    def __init__(self, events):
        self._files = RootFiles(events)

    def files(self):
        return self._files


class FakeUserCredentials:
    pass


class FakeServiceAccountCredentials:
    pass


def test_colab_requires_explicit_credentials_without_triggering_auth_flow(monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    with pytest.raises(DriveConfirmationError, match="Colab's ephemeral authentication"):
        GoogleDriveVerifier().prepare()


def test_colab_uses_explicit_credentials_file_with_readonly_scope(monkeypatch, tmp_path):
    events = []
    credentials = FakeUserCredentials()
    service = RootService(events)
    _install_fake_google_auth(monkeypatch, events, credentials=credentials, service=service)
    credentials_file = tmp_path / "synthetic-adc.json"
    credentials_file.write_text("synthetic credentials file")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials_file))

    GoogleDriveVerifier().prepare()

    assert events == [
        ("load", str(credentials_file), [DRIVE_READONLY_SCOPE]),
        ("build", "drive", "v3", credentials, False),
        ("root", "root", "id"),
    ]


def test_non_colab_does_not_fall_back_to_vm_metadata_credentials(monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    with pytest.raises(DriveConfirmationError, match="No explicit Google Drive API credentials"):
        GoogleDriveVerifier().prepare()


def test_explicit_credentials_path_uses_readonly_scope(monkeypatch, tmp_path):
    events = []
    credentials = FakeUserCredentials()
    service = RootService(events)
    _install_fake_google_auth(monkeypatch, events, credentials=credentials, service=service)
    credentials_file = tmp_path / "adc.json"
    credentials_file.write_text("synthetic credentials file")

    GoogleDriveVerifier(credentials_path=credentials_file).prepare()

    assert events[0] == ("load", str(credentials_file), [DRIVE_READONLY_SCOPE])
    assert events[1] == ("build", "drive", "v3", credentials, False)


def test_explicit_credentials_path_rejects_metadata_identity(monkeypatch, tmp_path):
    events = []
    metadata_credentials = type(
        "Credentials", (), {"__module__": "google.auth.compute_engine.credentials"}
    )()
    _install_fake_google_auth(
        monkeypatch, events, credentials=metadata_credentials, service=RootService(events)
    )
    credentials_file = tmp_path / "synthetic-adc.json"
    credentials_file.write_text("synthetic credentials file")

    with pytest.raises(DriveConfirmationError, match="must contain authorized-user OAuth credentials"):
        GoogleDriveVerifier(credentials_path=credentials_file).prepare()


def test_service_account_requires_explicit_folder_anchor(monkeypatch, tmp_path):
    events = []
    credentials = FakeServiceAccountCredentials()
    service = RootService(events)
    _install_fake_google_auth(monkeypatch, events, credentials=credentials, service=service)
    credentials_file = tmp_path / "synthetic-service-account.json"
    credentials_file.write_text("synthetic service account credentials")

    with pytest.raises(DriveConfirmationError, match="service-account credentials require"):
        GoogleDriveVerifier(credentials_path=credentials_file)._get_service()

    verifier = GoogleDriveVerifier(
        credentials_path=credentials_file, drive_folder_id="synthetic-folder-id"
    )
    assert verifier._get_service() is service


def test_service_factory_builds_a_separate_client_per_concurrent_worker():
    barrier = threading.Barrier(2)
    services = []
    lock = threading.Lock()

    def make_service():
        barrier.wait(timeout=5)
        service = RootService([])
        with lock:
            services.append(service)
        return service

    verifier = GoogleDriveVerifier(service_factory=make_service, retries=0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: verifier.prepare(), range(2)))

    assert len(services) == 2
    assert services[0] is not services[1]


def test_folder_id_anchors_mounted_path_without_resolving_from_api_root(tmp_path):
    tree = {
        "test-folder": {"id": "test-folder", "name": "test", "mimeType": "application/vnd.google-apps.folder", "parents": ["root"]},
        "output-folder": {"id": "output-folder", "name": "Output", "mimeType": "application/vnd.google-apps.folder", "parents": ["test-folder"]},
        "kira-folder": {"id": "kira-folder", "name": ".kira", "mimeType": "application/vnd.google-apps.folder", "parents": ["output-folder"]},
    }
    drive = FakeDrive(tree, {})
    verifier = GoogleDriveVerifier(service=drive, drive_folder_id="test-folder")
    output = Path("/content/drive/MyDrive/test/Output")

    assert verifier._resolve_parent(output, Path(".kira/resume-manifest.json")) == "kira-folder"


def test_final_checkpoint_status_retries_until_remote_manifest_catches_up(tmp_path):
    verifier, output, item_id, record = make_verifier(tmp_path)
    record["remote_confirmation"] = [{"id": "prior-verified-manifest"}]
    remote_record = {**record, "status": "remote_pending"}
    pending = json.dumps({"version": 1, "items": {item_id: remote_record}}).encode()
    completed = json.dumps({"version": 1, "items": {item_id: record}}).encode()
    base_service = verifier._provided_service

    class DelayedManifestDrive(FakeDrive):
        def __init__(self):
            super().__init__(base_service.tree, base_service.media)
            self.pending_payload = pending
            self.completed_payload = completed
            self.manifest_reads = 0

        def get(self, fileId, fields=None):
            if fileId == "manifest":
                payload = self.pending_payload if self.manifest_reads == 0 else self.completed_payload
                return Request(lambda: {
                    "id": "manifest", "size": str(len(payload)),
                    "sha256Checksum": hashlib.sha256(payload).hexdigest(),
                })
            return super().get(fileId, fields)

        def get_media(self, fileId):
            if fileId == "manifest":
                payload = self.pending_payload if self.manifest_reads == 0 else self.completed_payload
                def read_payload():
                    self.manifest_reads += 1
                    return payload
                return Request(read_payload)
            return super().get_media(fileId)

    service = DelayedManifestDrive()
    verifier = GoogleDriveVerifier(service=service, retries=2, retry_delay=0)

    evidence = verifier.confirm_unit(output, item_id, record, require_completed=True)

    assert service.manifest_reads == 2
    assert evidence[-1]["checkpoint_status"] == "completed"
