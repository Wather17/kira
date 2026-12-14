"""Independent Google Drive verification for resumable publications."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

from kira.resume import ResumeError
from kira.utils import is_colab


DRIVE_READONLY_SCOPE = "https://www.googleapis.com/auth/drive.readonly"


class DriveConfirmationError(ResumeError):
    """Raised when Drive cannot independently confirm a publication."""


class GoogleDriveVerifier:
    """Verify mounted output files through Drive API metadata and media reads.

    The client builder is injectable so the complete protocol can be tested
    without credentials, Colab, or network access.
    """

    def __init__(
        self,
        service: Any = None,
        *,
        service_factory: Optional[Callable[[], Any]] = None,
        credentials: Any = None,
        credentials_provider: Optional[Callable[[Sequence[str]], Any]] = None,
        credentials_path: Optional[Path] = None,
        retries: int = 2,
        retry_delay: float = 0.05,
    ):
        if retries < 0:
            raise ValueError("retries must be non-negative")
        self._service = service
        self._service_factory = service_factory
        self._credentials = credentials
        self._credentials_provider = credentials_provider
        self._credentials_path = Path(credentials_path).expanduser() if credentials_path else None
        self.retries = retries
        self.retry_delay = retry_delay

    def _get_service(self) -> Any:
        if self._service is None:
            if self._service_factory is not None:
                self._service = self._service_factory()
            else:
                credentials_path = self._credentials_path or os.environ.get(
                    "GOOGLE_APPLICATION_CREDENTIALS"
                )
                in_colab = is_colab()
                if (
                    self._credentials is None
                    and self._credentials_provider is None
                    and not credentials_path
                    and not in_colab
                ):
                    raise DriveConfirmationError(
                        "No explicit Google API credentials are configured. A mounted Drive or VM metadata identity is not used. "
                        "Pass --drive-credentials PATH or set GOOGLE_APPLICATION_CREDENTIALS to an authorized-user credentials file "
                        f"with {DRIVE_READONLY_SCOPE}."
                    )
                try:
                    import google.auth
                    from googleapiclient.discovery import build
                except ImportError as exc:
                    raise DriveConfirmationError(
                        "Drive confirmation requires google-auth and google-api-python-client"
                    ) from exc
                credentials = self._credentials
                if credentials is None and self._credentials_provider is not None:
                    credentials = self._credentials_provider([DRIVE_READONLY_SCOPE])
                if credentials is None:
                    if credentials_path:
                        try:
                            credentials, _ = google.auth.load_credentials_from_file(
                                str(credentials_path), scopes=[DRIVE_READONLY_SCOPE]
                            )
                        except Exception as exc:
                            raise DriveConfirmationError(
                                f"Could not load the explicitly configured Google credentials file {credentials_path!r}: {exc}"
                            ) from exc
                    elif in_colab:
                        try:
                            from google.colab import auth

                            # Drive mount authorization and API credentials are separate.
                            # This supported helper requests explicit user authorization
                            # only when --confirm-drive is enabled.
                            auth.authenticate_user(clear_output=False)
                            credentials, _ = google.auth.default(scopes=[DRIVE_READONLY_SCOPE])
                            if credentials.__class__.__module__.startswith("google.auth.compute_engine"):
                                raise DriveConfirmationError(
                                    "Colab authentication resolved to VM metadata credentials instead of user OAuth; refusing that identity."
                                )
                        except Exception as exc:
                            raise DriveConfirmationError(
                                "Colab Drive API authorization failed or was not completed. "
                                "The Drive mount alone is insufficient; authorize Drive API access in the Colab consent flow, then retry. "
                                f"Details: {exc}"
                            ) from exc
                if credentials is None:
                    raise DriveConfirmationError(
                        "The configured Google credentials provider returned no credentials."
                    )
                self._service = build(
                    "drive", "v3", credentials=credentials, cache_discovery=False
                )
        return self._service

    def prepare(self) -> None:
        """Acquire explicit credentials and verify Drive API access before processing."""
        service = self._get_service()
        try:
            self._request(service.files().get(fileId="root", fields="id"))
        except DriveConfirmationError as exc:
            raise DriveConfirmationError(
                "Drive API preflight failed. Check that the Google consent was completed and that the account grants Drive read access. "
                f"Details: {exc}"
            ) from exc

    def _request(self, request: Any) -> Any:
        for attempt in range(self.retries + 1):
            try:
                return request.execute()
            except Exception as exc:
                status = getattr(getattr(exc, "resp", None), "status", None)
                transient = status in {408, 429, 500, 502, 503, 504} or status is None
                if not transient or attempt >= self.retries:
                    raise DriveConfirmationError(
                        f"Google Drive confirmation failed: {exc}"
                    ) from exc
                time.sleep(self.retry_delay * (2 ** attempt))

    def _find_child(self, parent_id: str, name: str, mime_type: Optional[str] = None) -> dict:
        service = self._get_service()
        clauses = [
            f"name = '{name.replace(chr(39), chr(92) + chr(39))}'",
            f"'{parent_id}' in parents",
            "trashed = false",
        ]
        if mime_type:
            clauses.append(f"mimeType = '{mime_type}'")
        response = self._request(
            service.files().list(
                q=" and ".join(clauses),
                fields="files(id,name,mimeType,parents,size,sha256Checksum)",
                pageSize=100,
            )
        )
        files = response.get("files", [])
        if len(files) != 1:
            raise DriveConfirmationError(
                f"Expected one Drive object named {name!r} under its recorded parent, found {len(files)}"
            )
        return files[0]

    def _resolve_parent(self, output_dir: Path, relative: Path) -> str:
        drive_root = Path("/content/drive/MyDrive")
        try:
            root_relative = output_dir.resolve().relative_to(drive_root)
        except ValueError as exc:
            raise DriveConfirmationError(
                f"Output is outside mounted MyDrive: {output_dir}"
            ) from exc
        service = self._get_service()
        root = self._request(
            service.files().get(fileId="root", fields="id")
        )
        parent_id = root["id"]
        for component in (root_relative / relative.parent).parts:
            if component in {"", "."}:
                continue
            parent_id = self._find_child(
                parent_id, component, "application/vnd.google-apps.folder"
            )["id"]
        return parent_id

    def _verify_file(self, output_dir: Path, artifact: dict) -> dict:
        path = Path(artifact["path"])
        try:
            relative = path.resolve().relative_to(output_dir.resolve())
        except ValueError as exc:
            raise DriveConfirmationError(
                f"Artifact is outside output directory: {path}"
            ) from exc
        parent_id = self._resolve_parent(output_dir, relative)
        remote = self._find_child(parent_id, relative.name)
        if int(remote.get("size", -1)) != int(artifact["size"]):
            raise DriveConfirmationError(f"Drive size mismatch for {relative}")
        remote_sha = remote.get("sha256Checksum")
        if remote_sha is None:
            service = self._get_service()
            media = self._request(
                service.files().get_media(fileId=remote["id"])
            )
            downloader = media if hasattr(media, "next_chunk") else None
            if downloader is None:
                content = media.execute() if hasattr(media, "execute") else media
                if hasattr(content, "read"):
                    content = content.read()
                remote_sha = hashlib.sha256(content).hexdigest()
            else:
                chunks = []
                done = False
                while not done:
                    status, chunk = downloader.next_chunk()
                    chunks.append(chunk)
                    done = status is None or status.progress() >= 1
                remote_sha = hashlib.sha256(b"".join(chunks)).hexdigest()
        if remote_sha != artifact["sha256"]:
            raise DriveConfirmationError(f"Drive SHA-256 mismatch for {relative}")
        return {"id": remote["id"], "path": str(relative), "size": int(artifact["size"]), "sha256": remote_sha}

    def confirm_unit(self, output_dir: Path, item_id: str, record: dict) -> List[dict]:
        """Verify each artifact and the matching checkpoint through Drive API."""
        evidence = [self._verify_file(Path(output_dir), artifact) for artifact in record.get("artifacts", [])]
        if not evidence:
            raise DriveConfirmationError("No artifacts were recorded for remote confirmation")
        parent_id = self._resolve_parent(Path(output_dir), Path(".kira/resume-manifest.json"))
        remote_manifest = self._find_child(parent_id, "resume-manifest.json")
        service = self._get_service()
        media = self._request(service.files().get_media(fileId=remote_manifest["id"]))
        content = media.execute() if hasattr(media, "execute") else media
        if hasattr(content, "read"):
            content = content.read()
        if isinstance(content, str):
            content = content.encode("utf-8")
        manifest_size = len(content)
        manifest_sha = hashlib.sha256(content).hexdigest()
        if remote_manifest.get("size") is not None and int(remote_manifest["size"]) != manifest_size:
            raise DriveConfirmationError("Drive manifest size does not match its downloaded content")
        if remote_manifest.get("sha256Checksum") and remote_manifest["sha256Checksum"] != manifest_sha:
            raise DriveConfirmationError("Drive manifest checksum does not match its downloaded content")
        try:
            snapshot = json.loads(content.decode("utf-8"))
            remote_record = snapshot["items"][item_id]
        except (AttributeError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise DriveConfirmationError("Drive manifest does not contain a readable unit checkpoint") from exc
        expected_status = record.get("status")
        if remote_record.get("status") != expected_status and not (
            expected_status in {"completed", "completed_fallback"}
            and remote_record.get("status") == "remote_pending"
            and record.get("remote_confirmation")
        ):
            raise DriveConfirmationError("Drive manifest checkpoint status does not match the local record")
        if remote_record.get("input") != record.get("input") or remote_record.get("config") != record.get("config"):
            raise DriveConfirmationError("Drive manifest checkpoint identity does not match")
        if record.get("remote_confirmation") and remote_record.get("remote_confirmation") != record.get("remote_confirmation"):
            raise DriveConfirmationError("Drive manifest does not contain the matching confirmation checkpoint")
        remote_artifacts = remote_record.get("artifacts", [])
        if [
            (item.get("path"), item.get("size"), item.get("sha256"))
            for item in remote_artifacts
        ] != [
            (item.get("path"), item.get("size"), item.get("sha256"))
            for item in record.get("artifacts", [])
        ]:
            raise DriveConfirmationError("Drive manifest artifact set does not match")
        evidence.append({
            "id": remote_manifest["id"],
            "path": ".kira/resume-manifest.json",
            "size": manifest_size,
            "sha256": manifest_sha,
            "checkpoint_status": remote_record.get("status"),
        })
        return evidence
