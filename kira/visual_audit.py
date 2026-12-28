"""Offline structural and visual checks for Kira EPUB output.

The optional browser preview is deliberately reported as approximate: it does
not model Kindle firmware or Amazon's Send to Kindle conversion.
"""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
import shutil
import subprocess
import tempfile
import zipfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Optional
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from PIL import Image, ImageChops, ImageStat

PREVIEW_CSP = (
    "default-src 'none'; "
    "img-src 'self' data:; "
    "style-src 'self' 'unsafe-inline'; "
    "font-src 'self'; "
    "script-src 'none'; "
    "connect-src 'none'; "
    "frame-src 'none'; "
    "object-src 'none'; "
    "media-src 'none'; "
    "form-action 'none'; "
    "base-uri 'none';"
)
_BLOCKED_TAGS = {"script", "iframe", "object", "embed", "base", "applet"}
_URL_ATTRS = ("src", "href", "{http://www.w3.org/1999/xlink}href", "poster")
_CSS_URL_RE = re.compile(r"url\(\s*(['\"]?)([^'\")]+)\1\s*\)", re.IGNORECASE)
_CSS_IMPORT_RE = re.compile(r"@import\s+(?:url\(\s*(['\"]?)([^'\")]+)\1\s*\)|(['\"])([^'\"]+)\3)[^;]*;", re.IGNORECASE)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
NS = {"c": "urn:oasis:names:tc:opendocument:xmlns:container",
      "o": "http://www.idpf.org/2007/opf",
      "x": "http://www.w3.org/1999/xhtml"}


class AuditError(ValueError):
    """Invalid or unsupported audit input."""


@dataclass
class PageResult:
    index: int
    source: Optional[str]
    epub_image: str
    source_count: int
    epub_size: tuple[int, int]
    source_size: Optional[tuple[int, int]]
    status: str
    findings: list[str]
    metrics: dict


def _safe_member(path: str) -> str:
    normalized = path.replace("\\", "/")
    pure = PurePosixPath(posixpath.normpath(normalized))
    if not pure.parts or pure.is_absolute() or pure.parts[0] == "..":
        raise AuditError(f"EPUB contains an unsafe path: {path}")
    return str(pure)


def _read_ordered_images(epub: zipfile.ZipFile) -> tuple[list[str], list[str], dict[str, str]]:
    try:
        container = ET.fromstring(epub.read("META-INF/container.xml"))
        rootfile = container.find(".//c:rootfile", NS)
        if rootfile is None or not rootfile.get("full-path"):
            raise AuditError("EPUB container has no package document")
        opf_path = _safe_member(rootfile.get("full-path", ""))
        package = ET.fromstring(epub.read(opf_path))
    except (KeyError, ET.ParseError) as exc:
        raise AuditError(f"Invalid EPUB package structure: {exc}") from exc

    base = PurePosixPath(opf_path).parent
    manifest: dict[str, str] = {}
    xhtml: dict[str, str] = {}
    for item in package.findall(".//o:manifest/o:item", NS):
        ident, href = item.get("id"), item.get("href")
        if not ident or not href:
            continue
        href_path = _safe_member(unquote(urlsplit(href).path))
        full = _safe_member(str(base / href_path))
        manifest[ident] = full
        if item.get("media-type") == "application/xhtml+xml":
            xhtml[ident] = full

    spine_docs = []
    image_map: dict[str, str] = {}
    for itemref in package.findall(".//o:spine/o:itemref", NS):
        href = xhtml.get(itemref.get("idref", ""))
        if not href:
            continue
        spine_docs.append(href)
        try:
            document = ET.fromstring(epub.read(href))
        except (KeyError, ET.ParseError) as exc:
            raise AuditError(f"Invalid spine XHTML {href}: {exc}") from exc
        for node in document.iter():
            src = node.get("src") or node.get("{http://www.w3.org/1999/xlink}href")
            if node.tag.rsplit("}", 1)[-1].lower() != "img" or not src:
                continue
            image_path = _safe_member(str(PurePosixPath(href).parent / unquote(urlsplit(src).path)))
            if image_path in epub.namelist() and Path(image_path).suffix.lower() in IMAGE_SUFFIXES:
                image_map.setdefault(image_path, href)
    if not spine_docs:
        raise AuditError("EPUB spine contains no readable XHTML pages")
    return spine_docs, list(image_map), image_map


def _images(path: Optional[Path]) -> list[Path]:
    if path is None:
        return []
    path = Path(path)
    if path.is_dir():
        return sorted(
            (p.relative_to(path) for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: p.as_posix().casefold(),
        )
    if path.suffix.lower() in {".cbz", ".zip"}:
        with zipfile.ZipFile(path) as archive:
            members = (Path(info.filename) for info in archive.infolist() if not info.is_dir())
            return list(dict.fromkeys(p for p in members if p.suffix.lower() in IMAGE_SUFFIXES))
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path]
    raise AuditError(f"Unsupported or missing image source: {path}")


def _source_bytes(path: Path, member: Path, archive: Optional[zipfile.ZipFile] = None) -> bytes:
    if archive is not None:
        return archive.read(member.as_posix())
    if path.is_dir():
        return (path / member).read_bytes()
    return path.read_bytes()


def _read_source_images(path: Path, members: list[Path]):
    archive = zipfile.ZipFile(path) if not path.is_dir() and path.suffix.lower() in {".cbz", ".zip"} else nullcontext()
    with archive as opened:
        for member in members:
            try:
                image = _open_image(_source_bytes(path, member, opened))
            except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile, Image.DecompressionBombError):
                continue
            with image:
                yield member.as_posix(), image


def _open_image(data: bytes) -> Image.Image:
    with Image.open(__import__("io").BytesIO(data)) as image:
        return image.convert("RGB")


def _compare(source: Image.Image, target: Image.Image) -> tuple[dict, list[str]]:
    # Aspect-fit into a neutral canvas, so resizing and modest letterboxing are not called cropping.
    canvas = Image.new("RGB", target.size, "white")
    fitted = source.copy()
    fitted.thumbnail(target.size, Image.Resampling.LANCZOS)
    canvas.paste(fitted, ((target.width - fitted.width) // 2, (target.height - fitted.height) // 2))
    # Normalize luminance/contrast lightly, then compare pixels and edge occupancy.
    gray_a = canvas.convert("L")
    gray_b = target.convert("L")
    diff = ImageChops.difference(gray_a, gray_b)
    mae = ImageStat.Stat(diff).mean[0] / 255
    findings = []
    if source.width / source.height > target.width / target.height * 1.2 or source.height / source.width > target.height / target.width * 1.2:
        findings.append("aspect_ratio_changed")
    # Compare content bounding boxes after ignoring near-white paper/background.
    def bbox(image):
        return ImageChops.invert(image.point(lambda p: 255 if p > 245 else 0)).getbbox()
    box_a, box_b = bbox(gray_a), bbox(gray_b)
    lost_edges = []
    if box_a and box_b:
        expected_area = max(1, box_a[2] - box_a[0]) * max(1, box_a[3] - box_a[1])
        actual_area = max(1, box_b[2] - box_b[0]) * max(1, box_b[3] - box_b[1])
        if actual_area < expected_area * 0.65:
            findings.append("content_area_reduced")
        # A source edge margin that disappears in the output is a crop candidate.
        # Flag for review; edge-to-edge artwork can be intentional.
        for side, source_margin, target_margin, extent in (
            ("left", box_a[0] / gray_a.width, box_b[0] / gray_b.width, gray_b.width),
            ("top", box_a[1] / gray_a.height, box_b[1] / gray_b.height, gray_b.height),
            ("right", (gray_a.width - box_a[2]) / gray_a.width, (gray_b.width - box_b[2]) / gray_b.width, gray_b.width),
            ("bottom", (gray_a.height - box_a[3]) / gray_a.height, (gray_b.height - box_b[3]) / gray_b.height, gray_b.height),
        ):
            if source_margin > 0.01 and target_margin < 0.003 and (source_margin - target_margin) > 0.008:
                lost_edges.append(side)
        if lost_edges:
            findings.append("edge_content_may_be_clipped")
    return {"normalized_mae": round(mae, 6), "source_content_bbox": box_a, "epub_content_bbox": box_b, "suspected_clipped_edges": lost_edges}, findings


def _is_allowed_local_ref(ref: str, base_file: Path, root: Path) -> bool:
    stripped = ref.strip()
    if not stripped or stripped.startswith("#"):
        return True
    parsed = urlsplit(stripped)
    scheme = parsed.scheme.lower()
    if scheme == "data":
        return parsed.path.lower().startswith("image/")
    if scheme or parsed.netloc or stripped.startswith("//"):
        return False
    local_rel = unquote(parsed.path)
    if not local_rel:
        return True
    try:
        resolved = (base_file.parent / local_rel).resolve()
        resolved.relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _sanitize_css_text(css_text: str, base_file: Path, root: Path) -> tuple[str, list[str]]:
    blocked: list[str] = []

    def _replace_import(match: re.Match) -> str:
        target = match.group(2) or match.group(4) or ""
        if _is_allowed_local_ref(target, base_file, root):
            return match.group(0)
        blocked.append(target)
        return ""

    def _replace_url(match: re.Match) -> str:
        target = match.group(2)
        if _is_allowed_local_ref(target, base_file, root):
            return match.group(0)
        blocked.append(target)
        return "none"

    sanitized = _CSS_IMPORT_RE.sub(_replace_import, css_text)
    sanitized = _CSS_URL_RE.sub(_replace_url, sanitized)
    return sanitized, blocked


def _prepare_isolated_xhtml(raw_bytes: bytes, page_path: Path, root: Path) -> tuple[bytes, list[str]]:
    """Sanitize a temporary XHTML copy for offline preview and inject strict CSP."""
    blocked: list[str] = []
    ET.register_namespace("", "http://www.w3.org/1999/xhtml")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    ET.register_namespace("svg", "http://www.w3.org/2000/svg")
    document = ET.fromstring(raw_bytes)
    xhtml_ns = "{http://www.w3.org/1999/xhtml}" if document.tag.startswith("{http://www.w3.org/1999/xhtml}") else ""

    def _local_tag(node: ET.Element) -> str:
        return node.tag.rsplit("}", 1)[-1].lower()

    # Remove active/embedding elements and refresh redirects.
    for parent in list(document.iter()):
        for child in list(parent):
            tag = _local_tag(child)
            if tag in _BLOCKED_TAGS:
                blocked.append(f"<{tag}>")
                parent.remove(child)
            elif tag == "meta" and (child.get("http-equiv") or "").strip().lower() in {
                "refresh", "content-security-policy",
            }:
                blocked.append(f"<meta http-equiv={child.get('http-equiv')}>")
                parent.remove(child)

    for node in document.iter():
        for attr in list(node.attrib):
            if attr.lower().startswith("on"):
                blocked.append(f"@{attr}")
                del node.attrib[attr]
        for attr in _URL_ATTRS:
            value = node.get(attr)
            if value is not None and not _is_allowed_local_ref(value, page_path, root):
                blocked.append(value)
                del node.attrib[attr]
        if "style" in node.attrib:
            css_clean, css_blocked = _sanitize_css_text(node.attrib["style"], page_path, root)
            node.attrib["style"] = css_clean
            blocked.extend(css_blocked)
        if _local_tag(node) == "style" and node.text:
            css_clean, css_blocked = _sanitize_css_text(node.text, page_path, root)
            node.text = css_clean
            blocked.extend(css_blocked)

    head = next((child for child in document if _local_tag(child) == "head"), None)
    if head is None:
        head = ET.Element(f"{xhtml_ns}head")
        document.insert(0, head)
    csp_meta = ET.Element(
        f"{xhtml_ns}meta",
        {"http-equiv": "Content-Security-Policy", "content": PREVIEW_CSP},
    )
    head.insert(0, csp_meta)
    return ET.tostring(document, encoding="utf-8", xml_declaration=True), blocked


def _configure_browser_isolation(
    browser: str,
    profile_dir: Path,
    width: int,
    height: int,
    target: Path,
    page_uri: str,
) -> tuple[list[str], str]:
    """Build headless browser args that enforce verifiable offline isolation."""
    name = Path(browser).name.lower()
    profile_dir.mkdir(parents=True, exist_ok=True)
    if "firefox" in name:
        user_js = profile_dir / "user.js"
        user_js.write_text(
            "\n".join([
                'user_pref("browser.offline", true);',
                'user_pref("javascript.enabled", false);',
                'user_pref("network.proxy.type", 1);',
                'user_pref("network.proxy.http", "127.0.0.1");',
                'user_pref("network.proxy.http_port", 0);',
                'user_pref("network.proxy.ssl", "127.0.0.1");',
                'user_pref("network.proxy.ssl_port", 0);',
                'user_pref("network.proxy.socks", "127.0.0.1");',
                'user_pref("network.proxy.socks_port", 0);',
                'user_pref("network.proxy.no_proxies_on", "");',
                'user_pref("network.dns.disablePrefetch", true);',
                'user_pref("network.prefetch-next", false);',
            ]) + "\n",
            encoding="utf-8",
        )
        args = [
            browser,
            "--headless",
            "-profile", str(profile_dir),
            "--window-size", f"{width},{height}",
            "--screenshot", str(target),
            page_uri,
        ]
        return args, "firefox-offline-profile"

    if any(token in name for token in ("chromium", "chrome")):
        args = [
            browser,
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            "--no-proxy-server",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-default-apps",
            "--disable-sync",
            "--disable-extensions",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            "--blink-settings=scriptEnabled=false",
            f"--user-data-dir={profile_dir}",
            f"--window-size={width},{height}",
            f"--screenshot={target}",
            page_uri,
        ]
        return args, "chromium-offline-flags"

    raise AuditError(f"Browser does not support verifiable offline isolation: {name}")


def _render_preview(epub_path: Path, spine: list[str], image_map: dict[str, str], output: Path, width: int, height: int) -> dict:
    browser = shutil.which("firefox") or shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    policy = {"csp": PREVIEW_CSP, "browser_mode": None, "blocked_references": []}
    if not browser:
        return {"status": "inconclusive", "reason": "No supported headless browser found", "captures": [], "isolation_policy": policy}
    captures = []
    # Render the actual spine XHTML from an isolated, temporary extraction.
    # This remains an approximation, never a device compatibility verdict.
    try:
        with tempfile.TemporaryDirectory(prefix="kira-audit-") as temp, tempfile.TemporaryDirectory(prefix="kira-audit-profile-") as profile_tmp:
            root = Path(temp)
            profile_dir = Path(profile_tmp)
            with zipfile.ZipFile(epub_path) as archive:
                for info in archive.infolist():
                    name = _safe_member(info.filename)
                    if not info.is_dir():
                        target_path = root / name
                        target_path.parent.mkdir(parents=True, exist_ok=True)
                        raw = archive.read(info)
                        if target_path.suffix.lower() == ".css":
                            cleaned, css_blocked = _sanitize_css_text(
                                raw.decode("utf-8", errors="replace"), target_path, root
                            )
                            policy["blocked_references"].extend(css_blocked)
                            target_path.write_text(cleaned, encoding="utf-8")
                        else:
                            target_path.write_bytes(raw)
            for idx, doc in enumerate(spine, 1):
                target = output / "previews" / f"page-{idx:04d}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                page = root / doc
                sanitized_xhtml, page_blocked = _prepare_isolated_xhtml(page.read_bytes(), page, root)
                policy["blocked_references"].extend(page_blocked)
                page.write_bytes(sanitized_xhtml)
                args, mode = _configure_browser_isolation(
                    browser, profile_dir, width, height, target, page.as_uri()
                )
                policy["browser_mode"] = mode
                subprocess.run(args, check=True, timeout=30, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if not target.is_file():
                    raise RuntimeError("browser exited without producing a screenshot")
                captures.append(str(target.relative_to(output)))
    except AuditError as exc:
        return {"status": "inconclusive", "reason": str(exc), "captures": captures, "isolation_policy": policy}
    except Exception as exc:
        return {"status": "inconclusive", "reason": f"Browser rendering failed: {exc}", "captures": captures, "isolation_policy": policy}
    try:
        thumbs = []
        for capture in captures:
            with Image.open(output / capture) as image:
                image = image.convert("RGB")
                image.thumbnail((180, 240), Image.Resampling.LANCZOS)
                thumbs.append(image.copy())
        if thumbs:
            columns = min(5, len(thumbs))
            rows = math.ceil(len(thumbs) / columns)
            sheet = Image.new("RGB", (columns * 190, rows * 250), "#dddddd")
            for idx, thumb in enumerate(thumbs):
                x, y = (idx % columns) * 190, (idx // columns) * 250
                sheet.paste(thumb, (x + (180 - thumb.width) // 2, y))
            sheet.save(output / "contact_sheet.png")
    except Exception as exc:
        return {"status": "inconclusive", "reason": f"Contact sheet generation failed: {exc}", "captures": captures, "isolation_policy": policy}
    return {
        "status": "approximate",
        "warning": "Browser rendering is not Kindle firmware or Send to Kindle emulation",
        "viewport": [width, height],
        "captures": captures,
        "contact_sheet": "contact_sheet.png",
        "isolation_policy": policy,
    }


def _match_spreads(source: Image.Image, targets: dict[int, Image.Image]):
    """Find adjacent pages that together resemble a wide source image."""
    for idx, left in targets.items():
        right = targets.get(idx + 1)
        if right is None:
            continue
        height = max(left.height, right.height)
        left = left.resize((max(1, round(left.width * height / left.height)), height), Image.Resampling.LANCZOS)
        right = right.resize((max(1, round(right.width * height / right.height)), height), Image.Resampling.LANCZOS)
        combined = Image.new("RGB", (left.width + right.width, height), "white")
        combined.paste(left, (0, 0))
        combined.paste(right, (left.width, 0))
        reverse = Image.new("RGB", combined.size, "white")
        reverse.paste(right, (0, 0))
        reverse.paste(left, (right.width, 0))
        score = min(_compare(source, order)[0]["normalized_mae"] for order in (combined, reverse))
        aspect = source.width / source.height
        if abs(combined.width / combined.height - aspect) < aspect * 0.18 and score < 0.16:
            yield idx, score


def audit_epub(epub_path: Path, output_dir: Path, source_path: Optional[Path] = None, upscaled_path: Optional[Path] = None, profile: str = "K11", render: bool = True, baseline_path: Optional[Path] = None) -> dict:
    epub_path, output_dir = Path(epub_path), Path(output_dir)
    if profile.upper() != "K11":
        raise AuditError("Only K11 preview dimensions are currently configured")
    if not epub_path.is_file():
        raise AuditError(f"EPUB not found: {epub_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = Path(upscaled_path or source_path) if (upscaled_path or source_path) else None
    sources = _images(comparison_path)
    if upscaled_path and source_path:
        # Stage linkage is currently sequential; report both stages as explicit inputs.
        original_count = len(_images(source_path))
    else:
        original_count = None
    pages: list[PageResult] = []
    with zipfile.ZipFile(epub_path) as archive:
        bad = archive.testzip()
        if bad:
            raise AuditError(f"EPUB ZIP integrity failed at {bad}")
        spine, image_names, image_map = _read_ordered_images(archive)
        if not image_names:
            raise AuditError("EPUB spine contains no linked page images; refusing to report a CBZ fallback as an audited EPUB")
        targets: dict[int, Image.Image] = {}
        for index, name in enumerate(image_names, 1):
            try:
                data = archive.read(name)
                target = _open_image(data)
            except Exception as exc:
                pages.append(PageResult(index, None, name, 0, (0, 0), None, "fail", [f"invalid_image: {exc}"], {}))
                continue
            metrics = {"sha256": hashlib.sha256(data).hexdigest()}
            pages.append(PageResult(index, None, name, 0, target.size, None, "not_compared", [], metrics))
            if sources:
                targets[index] = target
            else:
                target.close()

        # Keep EPUB targets for comparison, then decode and release each source once.
        # Retain only the best full-resolution score per page.
        spread_matches = {}
        if comparison_path is not None and targets:
            for source_name, source in _read_source_images(comparison_path, sources):
                if source.width / source.height >= 1.35:
                    for first, score in _match_spreads(source, targets):
                        match = source_name, source.size, score, [first, first + 1]
                        spread_matches[first] = spread_matches[first + 1] = match
                for index, target in targets.items():
                    page = pages[index - 1]
                    score, flags = _compare(source, target)
                    if page.source_count and score["normalized_mae"] >= page.metrics["normalized_mae"]:
                        continue
                    page.source = source_name
                    page.source_size = source.size
                    page.source_count = 1
                    page.metrics.update(score)
                    page.findings = flags
                    if score["normalized_mae"] > 0.45:
                        page.findings.append("high_visual_difference")

        for target in targets.values():
            target.close()

        for page in pages:
            if page.status == "fail":
                continue
            if page.index in spread_matches:
                page.source, page.source_size, score, pair = spread_matches[page.index]
                page.source_count = 2
                page.metrics = {"sha256": page.metrics["sha256"], "normalized_mae": score, "spread_pair": pair}
                page.findings = ["matched_as_lossless_spread_split"]
            if page.source_count:
                page.status = "suspect" if page.findings else "pass"
                page.findings = sorted(set(page.findings))
            elif comparison_path is not None:
                page.findings = ["source_comparison_unavailable"]
    renderer = _render_preview(epub_path, spine, image_map, output_dir, 1072, 1448) if render else {"status": "not_requested", "captures": []}
    report = {"schema_version": 1, "profile": profile.upper(), "epub": str(epub_path.resolve()), "epub_sha256": hashlib.sha256(epub_path.read_bytes()).hexdigest(), "source_count": len(sources), "original_source_count": original_count, "spine_documents": spine, "page_count": len(pages), "pages": [asdict(page) for page in pages], "preview": renderer, "limitations": ["Browser preview is approximate and does not emulate Kindle firmware or Send to Kindle.", "Automatic image correspondence is heuristic; spread splits and uncertain matches must be reviewed."]}
    if baseline_path:
        try:
            baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
            old_pages = baseline.get("pages", [])
            regressions = []
            for idx, page in enumerate(report["pages"]):
                if idx >= len(old_pages):
                    regressions.append({"page": idx + 1, "kind": "page_added"})
                    continue
                before = old_pages[idx]
                old_metric = before.get("metrics", {}).get("normalized_mae")
                new_metric = page.get("metrics", {}).get("normalized_mae")
                if old_metric is not None and new_metric is not None and new_metric - old_metric > 0.08:
                    regressions.append({"page": idx + 1, "kind": "visual_difference_increased", "previous": old_metric, "current": new_metric})
            if len(old_pages) > len(report["pages"]):
                regressions.extend({"page": idx + 1, "kind": "page_removed"} for idx in range(len(report["pages"]), len(old_pages)))
            report["baseline"] = str(Path(baseline_path).resolve())
            report["regressions"] = regressions
        except (OSError, json.JSONDecodeError) as exc:
            raise AuditError(f"Could not read baseline report: {exc}") from exc
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
