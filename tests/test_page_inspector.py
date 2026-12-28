import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image, ImageDraw

from kira.cli import cli
from kira.page_inspector import dhash, hamming_distance, inspect_pages, write_review_report
from kira.utils import create_cbz_archive


def _make_textured_page(seed: int, width: int = 200, height: int = 300) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    for _ in range(18):
        x0 = int(rng.integers(0, width - 20))
        y0 = int(rng.integers(0, height - 20))
        x1 = int(rng.integers(x0 + 10, width))
        y1 = int(rng.integers(y0 + 10, height))
        shade = int(rng.integers(0, 200))
        draw.rectangle((x0, y0, x1, y1), fill=(shade, shade, shade))
    return img


def _make_credit_page(label_offset: int = 0, width: int = 200, height: int = 300) -> Image.Image:
    img = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle((16, 16, width - 16, height - 16), outline=(20, 20, 20), width=6)
    draw.rectangle((36, 70, width - 36, 120), fill=(30, 30, 30))
    draw.rectangle((45, 150, width - 45, 175), fill=(90, 90, 90))
    # Tiny edit-specific variation simulates changing editor names on credit cards.
    draw.rectangle((50 + label_offset, 200, 62 + label_offset, 208), fill=(120, 120, 120))
    return img


def _make_footer_banner(width: int = 200, height: int = 60) -> Image.Image:
    banner = Image.new("RGB", (width, height), (25, 25, 25))
    draw = ImageDraw.Draw(banner)
    draw.rectangle((10, 10, width - 10, height - 10), outline=(240, 240, 240), width=4)
    draw.rectangle((30, 24, width - 30, 36), fill=(230, 230, 230))
    return banner


def _snapshot_tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_dhash_and_hamming_distance_basic():
    a = np.asarray(_make_credit_page(0).convert("L"))
    b = np.asarray(_make_credit_page(4).convert("L"))
    c = np.asarray(_make_textured_page(99).convert("L"))
    assert hamming_distance(dhash(a), dhash(b)) <= 6
    assert hamming_distance(dhash(a), dhash(c)) > 6


def test_inspect_pages_detects_full_repeats_spread_half_footer_blank_and_tags(tmp_path):
    pages_dir = tmp_path / "manga"
    pages_dir.mkdir()

    # Protected cover (even if blank/solid, stays protected).
    Image.new("RGB", (200, 300), "white").save(pages_dir / "0000_cover.jpg", quality=95)

    # 2 repeated credit pages (slightly modified + JPEG re-encoded).
    _make_credit_page(0).save(pages_dir / "0001_scanlator_credits.jpg", quality=95)
    _make_credit_page(3).save(pages_dir / "0010_page.jpg", quality=80)

    # 3 distinct art pages sharing the same bottom-20% disclaimer banner.
    banner = _make_footer_banner(200, 60)
    for idx, seed in enumerate((11, 22, 33), start=2):
        art = _make_textured_page(seed)
        art.paste(banner, (0, 240))
        art.save(pages_dir / f"{idx:04d}_page.jpg", quality=92)

    # 1 raw wide spread containing the same credit page on the right half.
    spread = Image.new("RGB", (400, 300), "white")
    spread.paste(_make_textured_page(77), (0, 0))
    spread.paste(_make_credit_page(1), (200, 0))
    spread.save(pages_dir / "0020_spread.jpg", quality=90)

    # 1 distinct normal wide spread (must NOT trigger repeat_half or repeat_full).
    normal_spread = Image.new("RGB", (400, 300), "white")
    normal_spread.paste(_make_textured_page(101), (0, 0))
    normal_spread.paste(_make_textured_page(202), (200, 0))
    normal_spread.save(pages_dir / "0021_normal_spread.jpg", quality=90)

    # 1 blank/solid dark page (must NOT join repeat clusters).
    Image.new("RGB", (200, 300), (5, 5, 5)).save(pages_dir / "0030_black.png")

    # 1 unique page with informative filename tag only.
    _make_textured_page(555).save(pages_dir / "0040_promo_note.jpg", quality=92)

    before = _snapshot_tree(pages_dir)
    report, thumbs = inspect_pages(pages_dir)
    after = _snapshot_tree(pages_dir)

    assert after == before
    assert report["input_type"] == "directory"
    assert report["page_count"] == 10
    assert all(p["approved_for_removal"] is False for p in report["pages"])
    assert all(
        m["approved_for_removal"] is False
        for c in report["clusters"]
        for m in c["members"]
    )

    by_name = {p["name"]: p for p in report["pages"]}
    assert by_name["0000_cover.jpg"]["protected"] is True
    assert by_name["0000_cover.jpg"]["is_blank_or_solid"] is True
    assert report["summary"]["protected_matches"] >= 1

    assert "repeat_full" in by_name["0001_scanlator_credits.jpg"]["reasons"]
    assert "repeat_full" in by_name["0010_page.jpg"]["reasons"]
    assert "scanlator" in by_name["0001_scanlator_credits.jpg"]["tags"]
    assert "credits" in by_name["0001_scanlator_credits.jpg"]["tags"]

    assert "repeat_half" in by_name["0020_spread.jpg"]["reasons"]
    assert "right" in by_name["0020_spread.jpg"]["part_signals"]
    assert by_name["0021_normal_spread.jpg"]["reasons"] == []

    for footer_name in ("0002_page.jpg", "0003_page.jpg", "0004_page.jpg"):
        assert "repeat_footer" in by_name[footer_name]["reasons"]

    assert by_name["0030_black.png"]["is_blank_or_solid"] is True
    assert "repeat_full" not in by_name["0030_black.png"]["reasons"]

    assert "promo" in by_name["0040_promo_note.jpg"]["tags"]
    assert by_name["0040_promo_note.jpg"]["reasons"] == []

    # Verify offline self-contained HTML and JSON output.
    out_dir = tmp_path / "review"
    report_path, html_path = write_review_report(report, thumbs, out_dir)
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["summary"] == report["summary"]
    html_text = html_path.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in html_text
    assert "Content-Security-Policy" in html_text
    assert "PROTEGIDA" in html_text
    assert "http://" not in html_text and "https://" not in html_text


def test_inspect_pages_detects_qr_code(tmp_path, monkeypatch):
    from kira import page_inspector

    pages_dir = tmp_path / "qr_pages"
    pages_dir.mkdir()
    _make_textured_page(1).save(pages_dir / "001.png")

    class FakeQRDetector:
        def detectAndDecode(self, img):
            return "https://example.invalid/discord", np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]]), None

        def detect(self, img):
            return True, None

    monkeypatch.setattr(page_inspector.cv2, "QRCodeDetector", FakeQRDetector)
    report, _ = inspect_pages(pages_dir)
    assert report["pages"][0]["has_qr"] is True
    assert "qr_code" in report["pages"][0]["reasons"]


def test_inspect_pages_supports_cbz_and_epub_read_only_via_cli(tmp_path):
    pages_dir = tmp_path / "src_pages"
    pages_dir.mkdir()
    _make_credit_page(0).save(pages_dir / "p01.jpg", quality=92)
    _make_credit_page(0).save(pages_dir / "p02.jpg", quality=92)
    _make_textured_page(9).save(pages_dir / "p03.jpg", quality=92)

    cbz = tmp_path / "vol.cbz"
    create_cbz_archive(pages_dir, cbz)
    cbz_hash = hashlib.sha256(cbz.read_bytes()).hexdigest()

    runner = CliRunner()
    help_res = runner.invoke(cli, ["inspect-pages", "--help"])
    assert help_res.exit_code == 0
    for opt in ("-i", "-o", "--min-repeats", "--min-footer-repeats", "--hamming-threshold"):
        assert opt in help_res.output

    out_cbz = tmp_path / "out_cbz"
    res = runner.invoke(cli, ["inspect-pages", "-i", str(cbz), "-o", str(out_cbz)])
    assert res.exit_code == 0, res.output
    assert hashlib.sha256(cbz.read_bytes()).hexdigest() == cbz_hash
    cbz_report = json.loads((out_cbz / "report.json").read_text(encoding="utf-8"))
    assert cbz_report["input_type"] == "archive"
    assert cbz_report["page_count"] == 3
    assert cbz_report["summary"]["clusters"] == 1
    assert (out_cbz / "review.html").is_file()

    # Build a minimal valid EPUB containing the same pages.
    epub = tmp_path / "vol.epub"
    with zipfile.ZipFile(epub, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            '</container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package version="3.0" xmlns="http://www.idpf.org/2007/opf">'
            '<manifest>'
            '<item id="x1" href="Text/p1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="x2" href="Text/p2.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="i1" href="Images/p01.jpg" media-type="image/jpeg"/>'
            '<item id="i2" href="Images/p02.jpg" media-type="image/jpeg"/>'
            '</manifest>'
            '<spine><itemref idref="x1"/><itemref idref="x2"/></spine>'
            '</package>',
        )
        for num in (1, 2):
            zf.writestr(
                f"OEBPS/Text/p{num}.xhtml",
                f'<html xmlns="http://www.w3.org/1999/xhtml"><body><img src="../Images/p0{num}.jpg"/></body></html>',
            )
            zf.writestr(f"OEBPS/Images/p0{num}.jpg", (pages_dir / f"p0{num}.jpg").read_bytes())

    epub_hash = hashlib.sha256(epub.read_bytes()).hexdigest()
    epub_report, _ = inspect_pages(epub)
    assert hashlib.sha256(epub.read_bytes()).hexdigest() == epub_hash
    assert epub_report["input_type"] == "epub"
    assert epub_report["page_count"] == 2
    assert epub_report["summary"]["clusters"] == 1


def test_apply_page_filter_removes_only_approved_and_preserves_comicinfo(tmp_path):
    from kira.page_inspector import apply_page_filter

    pages_dir = tmp_path / "src_pages"
    pages_dir.mkdir()
    _make_textured_page(1).save(pages_dir / "0000_cover.jpg", quality=92)
    _make_credit_page(0).save(pages_dir / "0001_credit.jpg", quality=92)
    _make_textured_page(2).save(pages_dir / "0002_story.jpg", quality=92)
    _make_credit_page(0).save(pages_dir / "0003_credit.jpg", quality=92)
    comicinfo_xml = b"<ComicInfo><Title>Sample</Title></ComicInfo>"
    (pages_dir / "ComicInfo.xml").write_bytes(comicinfo_xml)

    cbz = tmp_path / "vol.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        for f in sorted(pages_dir.iterdir()):
            zf.write(f, arcname=f.name)
    cbz_hash_before = hashlib.sha256(cbz.read_bytes()).hexdigest()

    report, thumbs = inspect_pages(cbz)
    # Mark ONLY index 2 (0001_credit.jpg) approved_for_removal = True; leave 0003_credit.jpg intact.
    report["pages"][1]["approved_for_removal"] = True
    # Non-boolean truthy value must NOT trigger removal.
    report["pages"][3]["approved_for_removal"] = "yes"
    report_path, _ = write_review_report(report, thumbs, tmp_path / "review")

    clean_cbz = tmp_path / "clean" / "vol_clean.cbz"
    runner = CliRunner()
    help_res = runner.invoke(cli, ["apply-page-filter", "--help"])
    assert help_res.exit_code == 0

    res = runner.invoke(cli, ["apply-page-filter", "-i", str(cbz), "--report", str(report_path), "-o", str(clean_cbz)])
    assert res.exit_code == 0, res.output
    assert hashlib.sha256(cbz.read_bytes()).hexdigest() == cbz_hash_before
    assert "0001_credit.jpg" in res.output

    with zipfile.ZipFile(clean_cbz) as archive:
        assert archive.namelist() == ["ComicInfo.xml", "0000_cover.jpg", "0002_story.jpg", "0003_credit.jpg"]
        assert archive.read("ComicInfo.xml") == comicinfo_xml

    # Directory output writes <stem>_clean.cbz.
    out_dir = tmp_path / "clean_dir"
    dir_summary = apply_page_filter(cbz, report_path, out_dir)
    assert dir_summary["removed_pages"] == 1
    assert Path(dir_summary["output"]) == out_dir.resolve() / "vol_clean.cbz"


def test_apply_page_filter_rejects_overwrite_hash_mismatch_and_partial_spread(tmp_path):
    from kira.page_inspector import apply_page_filter

    pages_dir = tmp_path / "book"
    pages_dir.mkdir()
    _make_textured_page(10).save(pages_dir / "001.jpg", quality=92)
    _make_credit_page(0).save(pages_dir / "002.jpg", quality=92)
    cbz = tmp_path / "book.cbz"
    create_cbz_archive(pages_dir, cbz)

    report, thumbs = inspect_pages(cbz)
    report_path, _ = write_review_report(report, thumbs, tmp_path / "rep")

    # Anti-overwrite on archive and inside input directory.
    with pytest.raises(ValueError, match="overwrite"):
        apply_page_filter(cbz, report_path, cbz)
    dir_report, dir_thumbs = inspect_pages(pages_dir)
    dir_report_path, _ = write_review_report(dir_report, dir_thumbs, tmp_path / "dir_rep")
    with pytest.raises(ValueError, match="outside the input directory"):
        apply_page_filter(pages_dir, dir_report_path, pages_dir / "clean.cbz")

    # Partial spread half removal fails closed.
    spread_report = json.loads(report_path.read_text(encoding="utf-8"))
    spread_report["clusters"] = [{
        "id": "repeat_half_01",
        "kind": "repeat_half",
        "count": 1,
        "max_hamming": 0,
        "members": [{"index": 1, "name": "001.jpg", "part": "right", "approved_for_removal": True}],
    }]
    spread_report_path = tmp_path / "spread_report.json"
    spread_report_path.write_text(json.dumps(spread_report), encoding="utf-8")
    with pytest.raises(ValueError, match="Partial spread removal"):
        apply_page_filter(cbz, spread_report_path, tmp_path / "out_spread.cbz")

    # Rejects when input content diverged from report SHA-256.
    _make_textured_page(99).save(pages_dir / "001.jpg", quality=92)
    create_cbz_archive(pages_dir, cbz)
    with pytest.raises(ValueError, match="Page mismatch"):
        apply_page_filter(cbz, report_path, tmp_path / "out_mismatch.cbz")
    assert not (tmp_path / "out_mismatch.cbz").exists()

    # Rejects removing every page.
    fresh_report, fresh_thumbs = inspect_pages(cbz)
    for page in fresh_report["pages"]:
        page["approved_for_removal"] = True
    all_rm_path, _ = write_review_report(fresh_report, fresh_thumbs, tmp_path / "all_rm")
    with pytest.raises(ValueError, match="empty CBZ"):
        apply_page_filter(cbz, all_rm_path, tmp_path / "out_empty.cbz")
