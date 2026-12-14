from io import BytesIO
from pathlib import Path
import posixpath
import shutil
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image
import pytest

from kira.pipeline import MangaPipeline
from kira.resume import ResumeManifest, validate_artifact
from kira.size_guard import (
    BYTES_PER_MB,
    SizeGuardConfig,
    enforce_epub_size_limit,
    recompress_epub_images,
    split_epub_by_size,
)


NS = {
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
    "h": "http://www.w3.org/1999/xhtml",
    "ncx": "http://www.daisy.org/z3986/2005/ncx/",
}


def _jpeg(image):
    with BytesIO() as content:
        image.save(content, "JPEG", quality=97)
        return content.getvalue()


def _make_epub(path, pages=4):
    manifest = [
        '<item id="cover" href="images/cover.jpg" media-type="image/jpeg" properties="cover-image"/>',
        '<item id="styles" href="styles/base.css" media-type="text/css"/>',
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
    ]
    spine = []
    items = {}
    rng = np.random.default_rng(749)
    for index in range(1, pages + 1):
        cross_link = '<a href="page-4.xhtml">End</a>' if index == 1 and pages >= 4 else ""
        items[f"OEBPS/text/page-{index}.xhtml"] = f"""<html xmlns="{NS['h']}">
            <head><title>Page {index}</title><link rel="stylesheet" href="../styles/base.css"/></head>
            <body><img src="../images/page%20{index}.jpg" alt=""/>{cross_link}</body>
            </html>"""
        items[f"OEBPS/images/page {index}.jpg"] = _jpeg(
            Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8))
        )
        manifest.extend((
            f'<item id="page{index}" href="text/page-{index}.xhtml" media-type="application/xhtml+xml"/>',
            f'<item id="image{index}" href="images/page%20{index}.jpg" media-type="image/jpeg"/>',
        ))
        spine.append(f'<itemref idref="page{index}"/>')

    items.update({
        "OEBPS/images/cover.jpg": _jpeg(Image.new("RGB", (64, 64), "blue")),
        "OEBPS/styles/base.css": "img { max-width: 100% }",
        "OEBPS/nav.xhtml": f'<html xmlns="{NS["h"]}"><body /></html>',
        "OEBPS/toc.ncx": f'<ncx xmlns="{NS["ncx"]}"><navMap /></ncx>',
        "META-INF/container.xml": '<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
        "OEBPS/content.opf": f"""<package xmlns="{NS['opf']}" xmlns:dc="{NS['dc']}" version="3.0" unique-identifier="uid">
            <metadata><dc:identifier id="uid">urn:example:book</dc:identifier><dc:title>Manga</dc:title>
            <dc:language>en</dc:language></metadata>
            <manifest>{''.join(manifest)}</manifest><spine toc="ncx">{''.join(spine)}</spine></package>""",
    })
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, payload in items.items():
            archive.writestr(name, payload)
    return path


def _assert_mimetype(archive):
    first = archive.infolist()[0]
    assert first.filename == "mimetype" and first.compress_type == zipfile.ZIP_STORED
    assert archive.read(first) == b"application/epub+zip"


@pytest.mark.parametrize("mode,limit", [("auto", 1), ("off", 0.001), ("auto", -1)])
def test_guard_preserves_original_bytes_below_limit_or_disabled(tmp_path, mode, limit):
    path = _make_epub(tmp_path / "Book.epub")
    before = path.read_bytes()
    result = enforce_epub_size_limit(path, SizeGuardConfig(mode=mode, max_epub_mb=limit))
    assert result.paths == (path,) and result.action == "none" and not result.warning
    assert path.read_bytes() == before


def test_warn_leaves_epub_identical(tmp_path, capsys):
    path = _make_epub(tmp_path / "Book.epub")
    before = path.read_bytes()
    result = enforce_epub_size_limit(path, SizeGuardConfig(mode="warn", max_epub_mb=0.01))
    assert result.action == "warned" and result.warning
    assert path.read_bytes() == before
    assert "exceeds" in capsys.readouterr().out


def test_compression_stops_at_first_step_that_fits(tmp_path):
    path = _make_epub(tmp_path / "Book.epub")
    at_90 = tmp_path / "90.epub"
    shutil.copyfile(path, at_90)
    assert recompress_epub_images(at_90, 1, (90,))

    with zipfile.ZipFile(path) as original, zipfile.ZipFile(at_90) as reference:
        resources = ("OEBPS/content.opf", "OEBPS/text/page-1.xhtml", "OEBPS/images/cover.jpg")
        saved = {file: original.read(file) for file in resources}
        jpeg = reference.read("OEBPS/images/page 1.jpg")

    limit = at_90.stat().st_size
    result = enforce_epub_size_limit(path, SizeGuardConfig(max_epub_mb=limit / BYTES_PER_MB))
    assert result.paths == (path,) and result.action == "compressed" and not result.warning
    assert path.stat().st_size <= limit
    with zipfile.ZipFile(path) as archive:
        _assert_mimetype(archive)
        assert archive.testzip() is None
        assert archive.read("OEBPS/images/page 1.jpg") == jpeg
        assert all(archive.read(file) == content for file, content in saved.items())


def test_split_preserves_spine_order_cover_css_and_navigation(tmp_path):
    original = _make_epub(tmp_path / "Book.epub")
    with zipfile.ZipFile(original) as archive:
        cover = archive.read("OEBPS/images/cover.jpg")
    result = enforce_epub_size_limit(original, SizeGuardConfig(max_epub_mb=0.018))
    assert result.action == "split" and not result.warning
    assert len(result.paths) > 1
    assert sum(result.part_pages) == 4
    assert not original.exists()
    ordered_pages = []
    for index, path in enumerate(result.paths, 1):
        assert path.name == f"Book_Part_{index:02d}.epub"
        assert path.stat().st_size <= 18_000
        validate_artifact(path)
        with zipfile.ZipFile(path) as archive:
            _assert_mimetype(archive)
            assert archive.read("OEBPS/images/cover.jpg") == cover
            assert archive.read("OEBPS/styles/base.css") == b"img { max-width: 100% }"
            opf = ET.fromstring(archive.read("OEBPS/content.opf"))
            assert opf.find(".//dc:title", NS).text == f"Manga (Part {index}/{len(result.paths)})"
            manifest = {item.get("id"): item.get("href") for item in opf.findall(".//opf:item", NS)}
            spine = [manifest[ref.get("idref")] for ref in opf.findall(".//opf:itemref", NS)]
            ordered_pages.extend(spine)
            html = ET.fromstring(archive.read("OEBPS/nav.xhtml"))
            ncx = ET.fromstring(archive.read("OEBPS/toc.ncx"))
            assert [node.get("href") for node in html.findall(".//h:a", NS)] == spine
            assert [node.get("src") for node in ncx.findall(".//ncx:content", NS)] == spine
            for page in spine:
                document = ET.fromstring(archive.read(f"OEBPS/{page}"))
                for node in document.iter():
                    href = node.get("href") or node.get("src")
                    if href:
                        target = posixpath.normpath(posixpath.join("OEBPS", posixpath.dirname(page), unquote(urlsplit(href).path)))
                        assert target in archive.namelist()
    assert ordered_pages == [f"text/page-{index}.xhtml" for index in range(1, 5)]


@pytest.mark.parametrize("mode", ["auto", "compress"])
def test_guard_warns_when_a_single_page_cannot_fit(tmp_path, mode, capsys):
    path = _make_epub(tmp_path / "Book.epub", pages=1)
    result = enforce_epub_size_limit(path, SizeGuardConfig(mode=mode, max_epub_mb=0.002))
    assert result.paths == (path,) and result.warning
    assert not list(tmp_path.glob("*_Part_*.epub"))
    assert "exceeds" in capsys.readouterr().out
    validate_artifact(path)


def test_split_does_not_clobber_a_preexisting_part(tmp_path):
    path = _make_epub(tmp_path / "Book.epub")
    part = tmp_path / "Book_Part_02.epub"
    part.write_bytes(b"preexisting contents")
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        split_epub_by_size(path, 30_000)
    assert path.read_bytes() == before
    assert list(tmp_path.glob("*_Part_*.epub")) == [part]
    assert part.read_bytes() == b"preexisting contents"


def test_pipeline_resumes_and_zips_all_split_epub_parts(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    pages = inputs / "Volume_01"
    pages.mkdir(parents=True)
    for index in range(1, 5):
        Image.new("RGB", (10, 10), "white").save(pages / f"{index}.png")
    outputs = tmp_path / "outputs"
    pipeline = MangaPipeline(device="cpu", scale=1, output_format="EPUB", max_epub_mb=0.018, smart_upscale_min_dim=1)
    conversions = []

    def convert(input_path, output_dir, title):
        conversions.append(title)
        return _make_epub(Path(output_dir) / f"{title}.epub")

    monkeypatch.setattr(pipeline.converter, "convert", convert)
    first = pipeline.process_directory(inputs, outputs, resume=True, zip_batch=True)
    result, batch = first
    assert result["size_guard_action"] == "split"
    parts = [Path(item["output"]) for item in result["output_parts"]]
    assert len(parts) > 1 and all(path.parent == outputs and path.is_file() for path in parts)
    assert sum(item["pages"] for item in result["output_parts"]) == 4
    store = ResumeManifest(outputs)
    recorded = next(iter(store.data["items"].values()))
    assert [entry["path"] for entry in recorded["artifacts"] if entry["kind"] == "primary"] == [str(path) for path in parts]
    with zipfile.ZipFile(batch["output"]) as archive:
        assert archive.namelist() == [path.name for path in parts]
    second = pipeline.process_directory(inputs, outputs, resume=True, zip_batch=True)
    assert conversions == ["Volume_01"]
    assert second[0]["resume_state"] == "skipped"
    assert second[0]["output_parts"] == result["output_parts"]
    assert second[1]["resume_state"] == "skipped"
