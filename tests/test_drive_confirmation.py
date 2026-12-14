import hashlib
import json
import sys
import types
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


def test_colab_flow_authenticates_user_before_adc_and_drive_api_preflight(monkeypatch):
    events = []
    credentials = object()
    service = RootService(events)
    _install_fake_google_auth(monkeypatch, events, credentials=credentials, service=service)
    monkeypatch.setattr("kira.drive_confirmation.is_colab", lambda: True)

    GoogleDriveVerifier().prepare()

    assert events == [
        ("authenticate", False),
        ("default", [DRIVE_READONLY_SCOPE]),
        ("build", "drive", "v3", credentials, False),
        ("root", "root", "id"),
    ]


def test_colab_refuses_metadata_server_credentials_even_after_auth_helper(monkeypatch):
    events = []
    metadata_credentials = type(
        "Credentials", (), {"__module__": "google.auth.compute_engine.credentials"}
    )()
    _install_fake_google_auth(
        monkeypatch, events, credentials=metadata_credentials, service=RootService(events)
    )
    monkeypatch.setattr("kira.drive_confirmation.is_colab", lambda: True)

    with pytest.raises(DriveConfirmationError, match="refusing that identity"):
        GoogleDriveVerifier().prepare()


def test_non_colab_does_not_fall_back_to_vm_metadata_credentials(monkeypatch):
    monkeypatch.setattr("kira.drive_confirmation.is_colab", lambda: False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    with pytest.raises(DriveConfirmationError, match="VM metadata identity is not used"):
        GoogleDriveVerifier().prepare()


def test_explicit_credentials_path_uses_readonly_scope(monkeypatch, tmp_path):
    events = []
    credentials = object()
    service = RootService(events)
    _install_fake_google_auth(monkeypatch, events, credentials=credentials, service=service)
    monkeypatch.setattr("kira.drive_confirmation.is_colab", lambda: False)
    credentials_file = tmp_path / "adc.json"
    credentials_file.write_text("synthetic credentials file")

    GoogleDriveVerifier(credentials_path=credentials_file).prepare()

    assert events[0] == ("load", str(credentials_file), [DRIVE_READONLY_SCOPE])
    assert events[1] == ("build", "drive", "v3", credentials, False)
