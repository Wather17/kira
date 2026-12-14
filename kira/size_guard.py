"""Keep Send to Kindle EPUBs within a configured upload budget."""

from copy import copy, deepcopy
from dataclasses import dataclass
from decimal import Decimal
from io import BytesIO
import math
import os
from pathlib import Path
import posixpath
import re
import shutil
import tempfile
from typing import List, Optional, Tuple
from urllib.parse import quote, unquote, urlsplit
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

from kira.canvas import EPUB_NS, XHTML_NS, _cover_image_paths, _local_name, _manifest_data
from kira.resume import validate_artifact

BYTES_PER_MB = 1_000_000
SIZE_GUARD_MODES = ("auto", "compress", "warn", "off")
DEFAULT_MAX_EPUB_MB = 195.0
_CONTAINER = "META-INF/container.xml"
_NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_CSS_URL = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.IGNORECASE)


@dataclass(frozen=True)
class SizeGuardConfig:
    max_epub_mb: float = DEFAULT_MAX_EPUB_MB
    mode: str = "auto"
    quality_steps: Tuple[int, ...] = (90, 82, 75)

    def __post_init__(self):
        if self.mode not in SIZE_GUARD_MODES:
            raise ValueError(f"Invalid size_guard_mode {self.mode!r}. Choose from {SIZE_GUARD_MODES}.")
        if not math.isfinite(self.max_epub_mb):
            raise ValueError("max_epub_mb must be a finite number.")
        if not self.quality_steps or any(not isinstance(step, int) or not 1 <= step <= 100 for step in self.quality_steps):
            raise ValueError("quality_steps must contain JPEG qualities between 1 and 100.")

    @property
    def limit_bytes(self) -> int:
        return max(0, int(Decimal(str(self.max_epub_mb)) * BYTES_PER_MB))


@dataclass(frozen=True)
class SizeGuardResult:
    paths: Tuple[Path, ...]
    action: str = "none"
    warning: bool = False
    part_pages: Tuple[int, ...] = ()


def _package(archive: zipfile.ZipFile) -> Tuple[str, ET.Element]:
    container = ET.fromstring(archive.read(_CONTAINER))
    path = next((node.get("full-path") for node in container.iter() if _local_name(node.tag) == "rootfile"), None)
    if not path:
        raise ValueError("EPUB container has no package document.")
    return path, ET.fromstring(archive.read(path))


def _write_mimetype(archive: zipfile.ZipFile) -> None:
    archive.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)


def _copy_entry(source: zipfile.ZipFile, destination: zipfile.ZipFile, info: zipfile.ZipInfo) -> None:
    with source.open(info) as content, destination.open(copy(info), "w") as output:
        shutil.copyfileobj(content, output)


def _write_recompressed(
    source: zipfile.ZipFile, output: Path, jpeg_paths: set, cover_paths: set, quality: int,
) -> None:
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        _write_mimetype(archive)
        for info in source.infolist():
            name = info.filename
            if name == "mimetype" or info.is_dir():
                continue
            if (name in jpeg_paths or name.lower().endswith((".jpg", ".jpeg"))) and name not in cover_paths:
                with BytesIO() as buffer, source.open(info) as member, Image.open(member) as image:
                    options = {key: image.info[key] for key in ("icc_profile", "exif") if image.info.get(key)}
                    if image.format == "JPEG":
                        image.save(buffer, format="JPEG", quality=quality, optimize=True, **options)
                    if 0 < buffer.tell() < info.file_size:
                        archive.writestr(copy(info), buffer.getvalue())
                        continue
            _copy_entry(source, archive, info)


def recompress_epub_images(
    path: Path,
    limit_bytes: int,
    quality_steps: Tuple[int, ...] = (90, 82, 75),
) -> bool:
    """Try decreasing JPEG qualities against the original and publish the best smaller EPUB."""
    path = Path(path)
    best_size = path.stat().st_size
    if best_size <= limit_bytes:
        return False
    with tempfile.TemporaryDirectory(prefix=".kira-compress-", dir=path.parent) as scratch:
        best = None
        with zipfile.ZipFile(path) as source:
            opf_path, root = _package(source)
            manifest = _manifest_data(root)
            covers = _cover_image_paths(root, manifest, opf_path)
            jpeg_paths = {
                _target(opf_path, item.get("href", ""))
                for item in manifest.values() if item.get("media-type") == "image/jpeg"
            }
            for step, quality in enumerate(quality_steps):
                candidate = Path(scratch) / f"quality_{step}.epub"
                _write_recompressed(source, candidate, jpeg_paths, covers, quality)
                size = candidate.stat().st_size
                if size < best_size:
                    if best is not None:
                        best.unlink()
                    best, best_size = candidate, size
                else:
                    candidate.unlink()
                if best_size <= limit_bytes:
                    break
        if best is not None:
            validate_artifact(best)
            os.replace(best, path)
            return True
    return False


def _target(document: str, href: str) -> Optional[str]:
    url = urlsplit(href)
    if url.scheme or url.netloc or not url.path:
        return None
    return posixpath.normpath(posixpath.join(posixpath.dirname(document), unquote(url.path)))


def _link(document: str, destination: str) -> str:
    return quote(posixpath.relpath(destination, posixpath.dirname(document) or "."))


def _assets(archive: zipfile.ZipFile, path: str) -> set:
    """Find packaged media, styles, or fonts referenced by a resource."""
    suffix = Path(path).suffix.lower()
    if suffix not in {".html", ".xhtml", ".htm", ".svg", ".css"}:
        return set()
    with archive.open(path) as entry:
        if suffix == ".css":
            hrefs = [match[1] for match in _CSS_URL.findall(entry.read().decode("utf-8", errors="replace"))]
        else:
            root = ET.parse(entry).getroot()
            hrefs = []
            for node in root.iter():
                tag = _local_name(node.tag)
                for key, value in node.attrib.items():
                    local = _local_name(key)
                    if local in {"src", "poster", "data"} or (local == "href" and tag != "a"):
                        hrefs.append(value)
                    if local == "style":
                        hrefs.extend(match[1] for match in _CSS_URL.findall(value))
                if tag == "style" and node.text:
                    hrefs.extend(match[1] for match in _CSS_URL.findall(node.text))
    return {target for href in hrefs if (target := _target(path, href)) is not None}


class _SplitPackage:
    def __init__(self, archive: zipfile.ZipFile):
        self.archive = archive
        self.opf_path, self.root = _package(archive)
        self.infos = {entry.filename: entry for entry in archive.infolist() if not entry.is_dir()}
        self.manifest = _manifest_data(self.root)
        self.paths = {key: _target(self.opf_path, item.get("href", "")) for key, item in self.manifest.items()}
        _, self.spine = self._sections(self.root)
        self.pages = [self.paths[ref.get("idref")] for ref in self.spine if _local_name(ref.tag) == "itemref"]
        if not self.pages:
            raise ValueError("EPUB spine has no pages to split.")
        self.nav_paths = {
            self.paths[key] for key, item in self.manifest.items() if "nav" in item.get("properties", "").split()
        }
        self.ncx_paths = {
            self.paths[key] for key, item in self.manifest.items()
            if item.get("media-type") == "application/x-dtbncx+xml"
        }
        cover = _cover_image_paths(self.root, self.manifest, self.opf_path)
        cover.update(
            _target(self.opf_path, ref.get("href", "")) for ref in self.root.iter()
            if _local_name(ref.tag) == "reference" and ref.get("type") == "cover"
        )
        for key, path in self.paths.items():
            if key.lower() == "cover":
                cover.add(path)

        self.page_assets = [_assets(archive, path) & self.infos.keys() for path in self.pages]
        page_paths = set(self.pages)
        images = {
            self.paths[key] for key, item in self.manifest.items()
            if item.get("media-type", "").startswith("image/")
        }
        private_images = set().union(*self.page_assets) & images
        shared = self.infos.keys() - page_paths - private_images
        shared |= (cover | self.nav_paths | self.ncx_paths) & self.infos.keys()
        # Keep images needed by shared CSS, covers, or other retained resources.
        shared_dependencies = set()
        for path in shared - self.nav_paths - self.ncx_paths:
            shared_dependencies.update(_assets(archive, path))
        self.shared = shared | (shared_dependencies & self.infos.keys() & images)

    @staticmethod
    def _sections(root: ET.Element) -> Tuple[ET.Element, ET.Element]:
        return (
            next(node for node in root if _local_name(node.tag) == "manifest"),
            next(node for node in root if _local_name(node.tag) == "spine"),
        )

    def _entry_weight(self, path: str) -> int:
        return self.infos[path].compress_size + 76 + 2 * len(path.encode("utf-8"))

    def ranges(self, limit_bytes: int) -> List[Tuple[int, int]]:
        """Estimate contiguous ranges. The finished ZIP sizes are checked separately."""
        shared_weight = sum(self._entry_weight(path) for path in self.shared) + 1024
        result = []
        start = 0
        included = set(self.shared)
        weight = shared_weight
        for index, (page, assets) in enumerate(zip(self.pages, self.page_assets)):
            needed = assets | {page}
            additional = sum(self._entry_weight(path) for path in needed - included)
            if index > start and weight + additional > limit_bytes:
                result.append((start, index))
                start, included, weight = index, set(self.shared), shared_weight
                additional = sum(self._entry_weight(path) for path in needed - included)
            included.update(needed)
            weight += additional
        return result + [(start, len(self.pages))]

    def write_part(self, output_path: Path, start: int, end: int, index: int, total: int) -> None:
        selected = self.pages[start:end]
        retained = self.shared | set(selected) | set().union(*self.page_assets[start:end])
        removed = self.infos.keys() - retained
        root = deepcopy(self.root)
        manifest, spine = self._sections(root)
        for item in list(manifest):
            if _local_name(item.tag) == "item" and self.paths.get(item.get("id")) not in retained:
                manifest.remove(item)
        refs = [node for node in spine if _local_name(node.tag) == "itemref"]
        for ref in refs[:start] + refs[end:]:
            spine.remove(ref)
        for guide in root.iter():
            if _local_name(guide.tag) == "guide":
                for ref in list(guide):
                    if _target(self.opf_path, ref.get("href", "")) not in retained:
                        guide.remove(ref)
        title_node = root.find(f".//{{{_DC_NS}}}title")
        if title_node is None:
            raise ValueError("EPUB package has no title.")
        title = f"{title_node.text or 'Manga'} (Part {index}/{total})"
        title_node.text = title
        identifier_id = root.get("unique-identifier")
        uid = next(
            (node.text or "" for node in root.iter(f"{{{_DC_NS}}}identifier") if node.get("id") == identifier_id),
            "",
        )
        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as destination:
            _write_mimetype(destination)
            for name, info in self.infos.items():
                if name not in retained or name == "mimetype":
                    continue
                if name == self.opf_path:
                    destination.writestr(name, _xml(root))
                elif name in self.nav_paths:
                    destination.writestr(name, _navigation(name, selected, start, title))
                elif name in self.ncx_paths:
                    destination.writestr(name, _ncx(name, selected, start, title, uid))
                elif Path(name).suffix.lower() in {".xhtml", ".html", ".htm"}:
                    document = ET.fromstring(self.archive.read(info))
                    changed = False
                    for tag in document.iter():
                        href = tag.get("href")
                        if _local_name(tag.tag) == "a" and href and _target(name, href) in removed:
                            tag.attrib.pop("href")
                            changed = True
                    if changed:
                        destination.writestr(name, _xml(document))
                    else:
                        _copy_entry(self.archive, destination, info)
                else:
                    _copy_entry(self.archive, destination, info)


def _xml(root: ET.Element) -> bytes:
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _navigation(path: str, pages: List[str], start: int, title: str) -> bytes:
    html = ET.Element(f"{{{XHTML_NS}}}html")
    ET.SubElement(ET.SubElement(html, f"{{{XHTML_NS}}}head"), f"{{{XHTML_NS}}}title").text = title
    body = ET.SubElement(html, f"{{{XHTML_NS}}}body")
    nav = ET.SubElement(body, f"{{{XHTML_NS}}}nav", {f"{{{EPUB_NS}}}type": "toc"})
    ET.SubElement(nav, f"{{{XHTML_NS}}}h1").text = "Contents"
    listing = ET.SubElement(nav, f"{{{XHTML_NS}}}ol")
    for index, page in enumerate(pages, start + 1):
        item = ET.SubElement(listing, f"{{{XHTML_NS}}}li")
        ET.SubElement(item, f"{{{XHTML_NS}}}a", href=_link(path, page)).text = f"Page {index}"
    return _xml(html)


def _ncx(path: str, pages: List[str], start: int, title: str, uid: str) -> bytes:
    def tag(name):
        return f"{{{_NCX_NS}}}{name}"

    root = ET.Element(tag("ncx"), version="2005-1")
    head = ET.SubElement(root, tag("head"))
    for name, content in (("uid", uid), ("depth", "1"), ("totalPageCount", "0"), ("maxPageNumber", "0")):
        ET.SubElement(head, tag("meta"), name=f"dtb:{name}", content=content)
    ET.SubElement(ET.SubElement(root, tag("docTitle")), tag("text")).text = title
    nav = ET.SubElement(root, tag("navMap"))
    for index, page in enumerate(pages, start + 1):
        point = ET.SubElement(nav, tag("navPoint"), id=f"p{index}", playOrder=str(index - start))
        ET.SubElement(ET.SubElement(point, tag("navLabel")), tag("text")).text = f"Page {index}"
        ET.SubElement(point, tag("content"), src=_link(path, page))
    return _xml(root)


def split_epub_by_size(path: Path, limit_bytes: int) -> List[Path]:
    """Publish standalone EPUB parts after size and structure checks. Retain the source on failure."""
    path = Path(path)
    with tempfile.TemporaryDirectory(prefix=".kira-split-", dir=path.parent) as scratch:
        with zipfile.ZipFile(path) as source:
            book = _SplitPackage(source)
            ranges = book.ranges(limit_bytes)
            while True:
                staged = []
                adjusted_ranges = []
                for index, (start, end) in enumerate(ranges, 1):
                    candidate = Path(scratch) / f"{path.stem}_Part_{index:02d}.epub"
                    book.write_part(candidate, start, end, index, len(ranges))
                    if candidate.stat().st_size <= limit_bytes:
                        staged.append(candidate)
                        adjusted_ranges.append((start, end))
                    elif end - start == 1:
                        return []
                    else:
                        midpoint = (start + end) // 2
                        adjusted_ranges.extend(((start, midpoint), (midpoint, end)))
                if ranges == adjusted_ranges:
                    break
                ranges = adjusted_ranges

        published = []
        try:
            for candidate in staged:
                validate_artifact(candidate)
            for candidate in staged:
                target = path.with_name(candidate.name)
                # Exclusive creation protects any existing book with this part name.
                with candidate.open("rb") as content, target.open("xb") as output:
                    published.append(target)
                    shutil.copyfileobj(content, output)
                    output.flush()
                    os.fsync(output.fileno())
            path.unlink()
        except BaseException:
            for target in published:
                target.unlink(missing_ok=True)
            raise
    return published


def _spine_count(path: Path) -> int:
    with zipfile.ZipFile(path) as archive:
        _, root = _package(archive)
        return sum(_local_name(node.tag) == "itemref" for node in root.iter())


def enforce_epub_size_limit(path: Path, config: SizeGuardConfig) -> SizeGuardResult:
    """Apply the selected policy to an EPUB and report its published artifacts."""
    path = Path(path)
    limit = config.limit_bytes
    if path.suffix.lower() != ".epub" or config.mode == "off" or config.max_epub_mb <= 0 or path.stat().st_size <= limit:
        return SizeGuardResult((path,))

    action = "warned"
    if config.mode in {"auto", "compress"}:
        if recompress_epub_images(path, limit, config.quality_steps):
            action = "compressed"
            print(f"[Kira Size Guard] Recompressed {path.name}.")
        if path.stat().st_size <= limit:
            return SizeGuardResult((path,), action)
        if config.mode == "auto":
            parts = split_epub_by_size(path, limit)
            if parts:
                print(f"[Kira Size Guard] Split {path.name} into {len(parts)} EPUBs.")
                return SizeGuardResult(tuple(parts), "split", part_pages=tuple(_spine_count(part) for part in parts))

    print(
        f"[Kira Size Guard] Warning: {path.name} is {path.stat().st_size / BYTES_PER_MB:.2f} MB "
        f"and exceeds the configured {config.max_epub_mb:g} MB limit."
    )
    return SizeGuardResult((path,), action, warning=True)
