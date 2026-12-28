"""Durable, conservative batch checkpoints for resumed processing."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import posixpath
import socket
import tempfile
import threading
import time
import zipfile
from typing import Callable, Dict, Iterator, Optional
from urllib.parse import unquote
import xml.etree.ElementTree as ET

from kira.report import REPORT_FILENAME


MANIFEST_VERSION = 1
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_OUTPUT_SUFFIXES = {".epub", ".cbz", ".kfx"}
_LOCK_STALE_SECONDS = 15 * 60
_HELD_LOCKS = threading.local()
_PROCESS_LOCKS: Dict[str, threading.RLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()


def _get_process_lock(lock_key: str) -> threading.RLock:
    """Return a re-entrant in-process lock for a manifest lock path."""
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(lock_key)
        if lock is None:
            lock = threading.RLock()
            _PROCESS_LOCKS[lock_key] = lock
        return lock


class ResumeError(RuntimeError):
    """Raised when resume state is unsafe or an output conflicts."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_fingerprint(path: Path, extra: Optional[Path] = None) -> dict:
    """Hash a file or a directory tree using stable relative paths and content."""
    path = Path(path).resolve()
    if not path.exists():
        raise ResumeError(f"Resume input does not exist: {path}")
    if path.is_file():
        entries = [(path.name, path)]
    else:
        entries = [
            (p.relative_to(path).as_posix(), p)
            for p in sorted(path.rglob("*"), key=lambda item: item.as_posix())
            if p.is_file() and p.name != REPORT_FILENAME
            and not any(part.startswith(".") for part in p.relative_to(path).parts)
        ]
    if extra is not None:
        extra = Path(extra).resolve()
        if extra.is_file():
            entries.append((f"__prepared__/{extra.name}", extra))
    digest = hashlib.sha256()
    result = []
    for relative, file_path in entries:
        file_hash = _sha256_file(file_path)
        size = file_path.stat().st_size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\0")
        result.append({"path": relative, "size": size, "sha256": file_hash})
    return {"sha256": digest.hexdigest(), "files": result}


def validate_artifact(path: Path, expected_pages: Optional[int] = None) -> dict:
    """Validate the output container and return its stable publication metadata."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ResumeError(f"Output is missing or empty: {path}")
    suffix = path.suffix.lower()
    if suffix in {".cbz", ".epub"}:
        try:
            with zipfile.ZipFile(path) as archive:
                bad_member = archive.testzip()
                if bad_member:
                    raise ResumeError(f"Corrupt archive member {bad_member!r}: {path}")
                entries = archive.infolist()
                names = [name for name in archive.namelist() if not name.endswith("/")]
                if suffix == ".cbz":
                    pages = [name for name in names if Path(name).suffix.lower() in _IMAGE_SUFFIXES]
                    if not pages:
                        raise ResumeError(f"CBZ contains no page images: {path}")
                    if expected_pages is not None and len(pages) != expected_pages:
                        raise ResumeError(
                            f"CBZ page count mismatch for {path}: expected {expected_pages}, found {len(pages)}"
                        )
                else:
                    if "mimetype" not in names or "META-INF/container.xml" not in names:
                        raise ResumeError(f"EPUB is missing required container entries: {path}")
                    if entries[0].filename != "mimetype" or entries[0].compress_type != zipfile.ZIP_STORED:
                        raise ResumeError(f"EPUB mimetype must be the first uncompressed member: {path}")
                    if archive.read("mimetype").strip() != b"application/epub+zip":
                        raise ResumeError(f"EPUB mimetype is invalid: {path}")
                    container = ET.fromstring(archive.read("META-INF/container.xml"))
                    rootfile = next(
                        (node.attrib.get("full-path") for node in container.iter() if node.tag.rsplit("}", 1)[-1] == "rootfile"),
                        None,
                    )
                    if not rootfile or rootfile not in names:
                        raise ResumeError(f"EPUB package document is missing: {path}")
                    package = ET.fromstring(archive.read(rootfile))
                    manifest = {
                        node.attrib.get("id"): node.attrib.get("href")
                        for node in package.iter()
                        if node.tag.rsplit("}", 1)[-1] == "item"
                    }
                    spine_ids = [
                        node.attrib.get("idref")
                        for node in package.iter()
                        if node.tag.rsplit("}", 1)[-1] == "itemref"
                    ]
                    if not spine_ids or any(item_id not in manifest for item_id in spine_ids):
                        raise ResumeError(f"EPUB spine references are invalid: {path}")
                    package_dir = posixpath.dirname(rootfile)
                    for href in manifest.values():
                        if href:
                            local_href = unquote(href.split("#", 1)[0].split("?", 1)[0])
                            resolved = posixpath.normpath(posixpath.join(package_dir, local_href))
                            if resolved not in names:
                                raise ResumeError(f"EPUB manifest resource is missing: {resolved}")
                    for item_id in spine_ids:
                        href = manifest[item_id]
                        if href:
                            local_href = unquote(href.split("#", 1)[0].split("?", 1)[0])
                            resolved = posixpath.normpath(posixpath.join(package_dir, local_href))
                            if resolved not in names:
                                raise ResumeError(f"EPUB spine resource is missing: {resolved}")
        except (zipfile.BadZipFile, ET.ParseError, OSError, KeyError) as exc:
            raise ResumeError(f"Invalid {suffix[1:].upper()} output {path}: {exc}") from exc
    elif suffix not in _OUTPUT_SUFFIXES:
        raise ResumeError(f"Unsupported resumable output format: {suffix or '(none)'}")
    return {"path": str(path), "size": path.stat().st_size, "sha256": _sha256_file(path), "format": suffix[1:].upper()}


class ResumeManifest:
    """Versioned JSON manifest stored beside outputs; unknown state fails closed."""

    def __init__(self, output_dir: Path, *, create: bool = True):
        self.output_dir = Path(output_dir).resolve()
        self.state_dir = self.output_dir / ".kira"
        self.path = self.state_dir / "resume-manifest.json"
        self.lock_path = self.state_dir / "resume.lock"
        if create:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict:
        if not self.path.exists():
            return {"version": MANIFEST_VERSION, "batch": None, "items": {}}
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ResumeError(f"Resume manifest is unreadable; preserving outputs: {exc}") from exc
        if not isinstance(value, dict) or value.get("version") != MANIFEST_VERSION:
            version = value.get("version") if isinstance(value, dict) else None
            raise ResumeError(f"Unsupported resume manifest version {version!r}; preserving outputs")
        if not isinstance(value.get("items"), dict):
            raise ResumeError("Resume manifest has an invalid items table; preserving outputs")
        return value

    def _write(self) -> None:
        payload = json.dumps(self.data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        fd, temp_name = tempfile.mkstemp(prefix="resume-", suffix=".json.tmp", dir=self.state_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as target:
                target.write(payload)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temp_name, self.path)
            try:
                dir_fd = os.open(self.state_dir, os.O_DIRECTORY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except (AttributeError, OSError):
                pass
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    @contextmanager
    def locked(self) -> Iterator[None]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        lock_key = str(self.lock_path.resolve())
        process_lock = _get_process_lock(lock_key)
        process_lock.acquire()
        try:
            held = getattr(_HELD_LOCKS, "paths", set())
            if lock_key in held:
                self.data = self._load()
                yield
                return
            now = time.time()
            if self.lock_path.exists():
                try:
                    stale = now - self.lock_path.stat().st_mtime > _LOCK_STALE_SECONDS
                except OSError:
                    stale = False
                if stale:
                    # Stale recovery is conservative: rename the observed lock before retrying.
                    stale_path = self.lock_path.with_name(f"resume.stale-{int(now)}.lock")
                    try:
                        os.replace(self.lock_path, stale_path)
                    except OSError:
                        pass
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError as exc:
                raise ResumeError(f"Another Kira process owns {self.lock_path}; no output was changed") from exc
            with os.fdopen(fd, "w", encoding="utf-8") as lock:
                json.dump({"host": socket.gethostname(), "pid": os.getpid(), "started": datetime.now(timezone.utc).isoformat()}, lock)
                lock.flush()
                os.fsync(lock.fileno())
            held = set(held)
            held.add(lock_key)
            _HELD_LOCKS.paths = held
            heartbeat_stop = threading.Event()

            def refresh_heartbeat() -> None:
                while not heartbeat_stop.wait(30):
                    try:
                        os.utime(self.lock_path, None)
                    except OSError:
                        # The mounted Drive is best-effort; a failed refresh never changes output state.
                        pass

            heartbeat = threading.Thread(target=refresh_heartbeat, daemon=True)
            heartbeat.start()
            try:
                # Reload after acquiring the lock so this instance cannot overwrite a newer snapshot.
                self.data = self._load()
                yield
            finally:
                heartbeat_stop.set()
                heartbeat.join(timeout=1)
                held = set(getattr(_HELD_LOCKS, "paths", set()))
                held.discard(lock_key)
                _HELD_LOCKS.paths = held
                try:
                    self.lock_path.unlink()
                except FileNotFoundError:
                    pass
        finally:
            process_lock.release()

    @staticmethod
    def compute_batch_id(batch: dict) -> str:
        identity = {key: value for key, value in batch.items() if key not in {"id", "archive", "updated"}}
        return hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def set_batch(self, batch: dict) -> str:
        with self.locked():
            batch_id = self.compute_batch_id(batch)
            previous = self.data.get("batch") or {}
            if previous.get("id") == batch_id and previous.get("archive"):
                batch["archive"] = previous["archive"]
            batch["id"] = batch_id
            self.data["batch"] = batch
            self._write()
            return batch_id

    def get_item(self, item_id: str) -> Optional[dict]:
        return self.data["items"].get(item_id)

    def can_skip(self, label: str, source_fingerprint: dict, config_fingerprint: str) -> bool:
        """Preview a completed unit without mutating or locking the manifest."""
        record = self.get_item(self.unit_id(label))
        if not record or record.get("status") not in {"completed", "completed_fallback"}:
            return False
        if record.get("input") != source_fingerprint or record.get("config") != config_fingerprint:
            return False
        artifacts = record.get("artifacts") or []
        if not artifacts:
            return False
        try:
            for artifact in artifacts:
                actual = validate_artifact(Path(artifact["path"]), artifact.get("pages"))
                if actual["sha256"] != artifact["sha256"] or actual["size"] != artifact["size"]:
                    return False
        except (KeyError, OSError, ResumeError, zipfile.BadZipFile):
            return False
        return True

    def save_item(self, item_id: str, record: dict) -> None:
        self.data["items"][item_id] = record
        self._write()

    def save_batch_archive(self, record: dict) -> None:
        if not isinstance(self.data.get("batch"), dict):
            raise ResumeError("Resume manifest has no active batch to archive")
        self.data["batch"]["archive"] = record
        self._write()

    @staticmethod
    def unit_id(label: str) -> str:
        return hashlib.sha256(label.encode("utf-8")).hexdigest()

    def _reuse_checkpoint(
        self, item_id: str, label: str, source_fingerprint: dict, config_fingerprint: str,
        *, allow_remote_pending: bool = False,
    ) -> Optional[dict]:
        """Resolve existing publication state while the manifest lock is held."""
        old = self.get_item(item_id)
        reusable_statuses = {"completed", "completed_fallback"}
        if allow_remote_pending:
            reusable_statuses.add("remote_pending")
        if old and old.get("status") in reusable_statuses:
            if old.get("input") == source_fingerprint and old.get("config") == config_fingerprint:
                existing_artifacts = [
                    Path(artifact["path"])
                    for artifact in old.get("artifacts", [])
                    if Path(artifact.get("path", "")).exists()
                ]
                if existing_artifacts:
                    try:
                        for artifact in old.get("artifacts", []):
                            path = Path(artifact["path"])
                            actual = validate_artifact(path, artifact.get("pages"))
                            if actual["sha256"] != artifact["sha256"] or actual["size"] != artifact["size"]:
                                raise ResumeError(f"Recorded output changed: {path}")
                    except (KeyError, OSError, ResumeError, zipfile.BadZipFile):
                        # A corrupt or changed completed artifact is a conflict, never an overwrite.
                        raise ResumeError(f"Completed output for {label} is invalid or changed; preserving it")
                    for artifact in old.get("artifacts", []):
                        path = Path(artifact["path"])
                        if not path.exists():
                            raise ResumeError(f"Completed output set is incomplete; preserving remaining files: {label}")
                    result = old["result"].copy()
                    result["resume_state"] = "skipped"
                    result["status"] = "fallback" if old.get("fallback") else "ok"
                    return result
                # All outputs were removed: it is safe to recompute this unit.
            else:
                raise ResumeError(f"Input or configuration changed for existing output {label}; preserving it")

        if old and old.get("status") == "publishing":
            if old.get("input") != source_fingerprint or old.get("config") != config_fingerprint:
                raise ResumeError(f"Input or configuration changed during publication for {label}; preserving outputs")
            intended = old.get("artifacts", [])
            existing_targets = [Path(item["path"]) for item in intended if Path(item["path"]).exists()]
            # A previous publish can be completed after a crash only when every published file matches.
            if intended and all(Path(item["path"]).is_file() for item in intended):
                try:
                    for item in intended:
                        current = validate_artifact(Path(item["path"]), item.get("pages"))
                        if current["sha256"] != item["sha256"]:
                            raise ResumeError("published artifact differs")
                    old["status"] = (
                        "remote_pending" if allow_remote_pending
                        else ("completed_fallback" if old.get("fallback") else "completed")
                    )
                    old["updated"] = datetime.now(timezone.utc).isoformat()
                    self.save_item(item_id, old)
                    result = old["result"].copy()
                    result["resume_state"] = "resumed"
                    result["status"] = "fallback" if old.get("fallback") else "ok"
                    return result
                except (KeyError, OSError, ResumeError, zipfile.BadZipFile):
                    pass
            if existing_targets:
                raise ResumeError(f"Interrupted publication for {label} left ambiguous output(s); preserving them")

        # Existing target names from any prior/unknown record are never overwritten.
        if old:
            for artifact in old.get("artifacts", []):
                if Path(artifact.get("path", "")).exists():
                    raise ResumeError(f"Existing output for {label} is not reusable; preserving it")
        return None

    def process_unit(
        self,
        *,
        item_id: str,
        label: str,
        source_fingerprint: dict,
        config_fingerprint: str,
        stage_dir: Path,
        process: Callable[[Path], dict],
        config_snapshot: Optional[dict] = None,
        interrupt_hook: Optional[Callable[[str], None]] = None,
        require_remote_confirmation: bool = False,
    ) -> dict:
        """Run one item through staging, validation and no-clobber publication."""
        with self.locked():
            reused = self._reuse_checkpoint(item_id, label, source_fingerprint, config_fingerprint,
                                            allow_remote_pending=require_remote_confirmation)
            if reused is not None:
                return reused

            record = {
                "label": label,
                "input": source_fingerprint,
                "config": config_fingerprint,
                "config_snapshot": config_snapshot or {},
                "status": "running",
                "updated": datetime.now(timezone.utc).isoformat(),
                "artifacts": [],
            }
            self.save_item(item_id, record)
            if interrupt_hook:
                interrupt_hook("after_running")

        # Execute extraction/upscale/conversion outside the manifest lock so sibling
        # volumes can process in parallel while checkpointing safely.
        stage_dir.mkdir(parents=True, exist_ok=True)
        result = process(stage_dir)
        if interrupt_hook:
            interrupt_hook("after_processing")

        candidates = [
            path for path in stage_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in _OUTPUT_SUFFIXES
        ]
        if not candidates:
            raise ResumeError(f"Processing {label} produced no final artifacts")
        primary_path = Path(str(result["output"])).resolve()
        staged_paths = {path.resolve() for path in candidates}
        if primary_path not in staged_paths:
            raise ResumeError(f"Pipeline primary output was not found in staging: {primary_path}")

        parts = result.get("output_parts") or []
        part_pages = {Path(part["output"]).resolve(): int(part["pages"]) for part in parts}
        primary_pages = part_pages or {primary_path: int(result.get("pages", 0))}
        if primary_path not in primary_pages or not primary_pages.keys() <= staged_paths:
            raise ResumeError(f"An EPUB part was not found in staging for {label}")
        primary_order = {path: index for index, path in enumerate(primary_pages)}
        sorted_candidates = sorted(
            candidates,
            key=lambda path: (primary_order.get(path.resolve(), len(primary_order)), path.relative_to(stage_dir).as_posix()),
        )
        artifacts = []
        published_paths = {}
        for candidate in sorted_candidates:
            resolved = candidate.resolve()
            pages = primary_pages.get(resolved)
            metadata = validate_artifact(candidate, pages)
            relative = candidate.relative_to(stage_dir)
            target = self.output_dir / relative
            published_paths[resolved] = str(target)
            artifacts.append({
                "path": str(target),
                "size": metadata["size"],
                "sha256": metadata["sha256"],
                "format": metadata["format"],
                "kind": "primary" if resolved in primary_pages else "auxiliary",
                "pages": pages,
            })
        final_primary = published_paths[primary_path]
        published_result = {**result, "output": final_primary}
        if parts:
            published_result["output_parts"] = [
                {**part, "output": published_paths[Path(part["output"]).resolve()]} for part in parts
            ]
        effective_format = Path(final_primary).suffix.lower().lstrip(".").upper()
        requested_format = str(result.get("requested_format", effective_format)).upper()
        is_fallback = effective_format != requested_format
        if requested_format in {"AZW3", "MOBI"}:
            requested_format = "EPUB"
            is_fallback = effective_format != "EPUB"
        if requested_format in {"EPUB", "KFX"} and effective_format == "CBZ":
            is_fallback = True

        with self.locked():
            # Another execution may have published this unit while conversion ran.
            reused = self._reuse_checkpoint(item_id, label, source_fingerprint, config_fingerprint,
                                            allow_remote_pending=require_remote_confirmation)
            if reused is not None:
                return reused

            record.update({
                "status": "publishing",
                "artifacts": artifacts,
                "requested_format": requested_format,
                "effective_format": effective_format,
                "fallback": is_fallback,
                "updated": datetime.now(timezone.utc).isoformat(),
                "result": published_result,
            })
            self.save_item(item_id, record)
            if interrupt_hook:
                interrupt_hook("after_manifest_publishing")

            for candidate, artifact in zip(sorted_candidates, artifacts):
                target = Path(artifact["path"])
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    current = validate_artifact(target, artifact.get("pages"))
                    if current["sha256"] != artifact["sha256"]:
                        raise ResumeError(f"Output already exists and differs; preserving it: {target}")
                else:
                    # Exclusive creation prevents clobbering; a crash leaves an untrusted partial file.
                    try:
                        with candidate.open("rb") as source, target.open("xb") as destination:
                            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                                destination.write(chunk)
                            destination.flush()
                            os.fsync(destination.fileno())
                    except FileExistsError as exc:
                        raise ResumeError(f"Output appeared concurrently; preserving it: {target}") from exc
                current = validate_artifact(target, artifact.get("pages"))
                if current["sha256"] != artifact["sha256"]:
                    raise ResumeError(f"Published output failed verification; preserving it: {target}")
            if interrupt_hook:
                interrupt_hook("after_publication")

            record["status"] = (
                "remote_pending" if require_remote_confirmation
                else ("completed_fallback" if is_fallback else "completed")
            )
            record["updated"] = datetime.now(timezone.utc).isoformat()
            self.save_item(item_id, record)
            final = record["result"].copy()
            final["status"] = "fallback" if is_fallback else "ok"
            final["resume_state"] = "processed"
            if interrupt_hook and not require_remote_confirmation:
                interrupt_hook("after_completed")
            return final
