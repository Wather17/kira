import json
import zipfile
from pathlib import Path

import pytest

from PIL import Image

from kira.visual_audit import AuditError, _compare, audit_epub
from test_canvas import _write_fixture_epub


def test_audit_reads_spine_and_writes_page_evidence(tmp_path):
    epub = tmp_path / "book.epub"
    _write_fixture_epub(epub)
    source = tmp_path / "pages"
    source.mkdir()
    Image.new("RGB", (100, 150), "white").save(source / "page-01.jpg")

    report = audit_epub(epub, tmp_path / "audit", source_path=source, render=False)

    assert report["page_count"] == 2
    assert report["pages"][1]["epub_image"] == "OEBPS/Images/page.jpg"
    assert report["pages"][1]["status"] in {"pass", "suspect"}
    assert report["preview"]["status"] == "not_requested"
    saved = json.loads((tmp_path / "audit/report.json").read_text())
    assert saved["epub_sha256"] == report["epub_sha256"]


def test_audit_rejects_epub_without_spine_images(tmp_path):
    epub = tmp_path / "empty.epub"
    with zipfile.ZipFile(epub, "w") as archive:
        archive.writestr("META-INF/container.xml", "<container/>")
    try:
        audit_epub(epub, tmp_path / "audit", render=False)
    except AuditError as exc:
        assert "container has no package" in str(exc)
    else:
        raise AssertionError("invalid EPUB must not be reported as audited")


def test_comparison_flags_edge_crop_but_allows_resize():
    source = Image.new("RGB", (300, 450), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(source)
    draw.rectangle((5, 5, 294, 444), outline="black", width=5)
    draw.rectangle((80, 100, 220, 350), fill="black")

    cropped = source.crop((30, 0, 300, 450)).resize((300, 450))
    _, crop_findings = _compare(source, cropped)
    assert "edge_content_may_be_clipped" in crop_findings

    resized = source.resize((150, 225)).resize((300, 450))
    _, resize_findings = _compare(source, resized)
    assert "edge_content_may_be_clipped" not in resize_findings


def test_relative_audit_source_is_compared_once_per_image(tmp_path, monkeypatch):
    from kira import visual_audit

    monkeypatch.chdir(tmp_path)
    epub = tmp_path / "book.epub"
    _write_fixture_epub(epub)
    source = tmp_path / "pages"
    source.mkdir()
    for index, color in enumerate(("black", "white"), 1):
        Image.new("RGB", (100, 150), color).save(source / f"page-{index:02d}.jpg")

    read = visual_audit._source_bytes
    reads = []

    def count_reads(path, member, archive=None):
        reads.append(member)
        return read(path, member, archive)

    monkeypatch.setattr(visual_audit, "_source_bytes", count_reads)
    audit_epub(epub, tmp_path / "audit", source_path=source.relative_to(tmp_path), render=False)
    saved = json.loads((tmp_path / "audit/report.json").read_text())
    assert reads == [Path("page-01.jpg"), Path("page-02.jpg")]
    assert all(page["source_count"] >= 1 for page in saved["pages"])
    assert all(page["source"] in {"page-01.jpg", "page-02.jpg"} for page in saved["pages"])


def test_audit_reports_unreadable_source_as_not_compared(tmp_path):
    epub = tmp_path / "book.epub"
    _write_fixture_epub(epub)
    source = tmp_path / "source.cbz"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("page.jpg", b"not an image")

    report = audit_epub(epub, tmp_path / "audit", upscaled_path=source, render=False)

    assert report["page_count"] == 2
    for page in report["pages"]:
        assert page["source_count"] == 0
        assert page["status"] == "not_compared"
        assert page["findings"] == ["source_comparison_unavailable"]


@pytest.mark.parametrize("name", ["", "."])
def test_safe_member_rejects_empty_path(name):
    from kira.visual_audit import _safe_member

    with pytest.raises(AuditError):
        _safe_member(name)


def test_prepare_isolated_xhtml_injects_csp_and_strips_external_or_active_content(tmp_path):
    from kira.visual_audit import PREVIEW_CSP, _prepare_isolated_xhtml, _sanitize_css_text

    root = tmp_path / "epub"
    page = root / "OEBPS" / "Text" / "p1.xhtml"
    page.parent.mkdir(parents=True)
    raw = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:xlink="http://www.w3.org/1999/xlink">'
        '<head>'
        '<meta http-equiv="refresh" content="0;url=https://example.invalid"/>'
        '<link rel="stylesheet" href="../Styles/local.css"/>'
        '<link rel="stylesheet" href="https://cdn.example.invalid/remote.css"/>'
        '<style>@import url("https://cdn.example.invalid/a.css"); body { background: url("../Images/bg.png"); } p { background: url("https://evil.invalid/x.png"); }</style>'
        '<script src="https://evil.invalid/a.js">alert(1)</script>'
        '<base href="https://evil.invalid/"/>'
        '</head>'
        '<body onload="evil()">'
        '<img src="../Images/page.jpg" alt="local"/>'
        '<img src="https://tracker.example.invalid/pixel.png" alt="remote"/>'
        '<img src="../../../outside.png" alt="escape"/>'
        '<img src="data:image/png;base64,AAAA" alt="data"/>'
        '<svg xmlns="http://www.w3.org/2000/svg"><image xlink:href="../Images/page.jpg"/><image xlink:href="https://evil.invalid/s.png"/></svg>'
        '<iframe src="https://evil.invalid/frame"></iframe>'
        '</body></html>'
    ).encode("utf-8")

    cleaned_bytes, blocked = _prepare_isolated_xhtml(raw, page, root)
    cleaned = cleaned_bytes.decode("utf-8")

    assert PREVIEW_CSP in cleaned
    assert "../Images/page.jpg" in cleaned
    assert "../Styles/local.css" in cleaned
    assert "data:image/png;base64,AAAA" in cleaned
    assert "https://cdn.example.invalid" not in cleaned
    assert "https://tracker.example.invalid" not in cleaned
    assert "https://evil.invalid" not in cleaned
    assert "../../../outside.png" not in cleaned
    assert "<script" not in cleaned
    assert "<iframe" not in cleaned
    assert "<base" not in cleaned
    assert "onload" not in cleaned
    assert any("tracker.example.invalid" in item for item in blocked)
    assert any("outside.png" in item for item in blocked)
    assert "<script>" in blocked

    css_clean, css_blocked = _sanitize_css_text(
        '@import "https://evil.invalid/r.css"; .a { background: url("../Images/ok.png"); } .b { background: url("//evil.invalid/p.png"); }',
        root / "OEBPS" / "Styles" / "local.css",
        root,
    )
    assert "../Images/ok.png" in css_clean
    assert "evil.invalid" not in css_clean
    assert len(css_blocked) == 2


def test_configure_browser_isolation_for_firefox_and_chromium(tmp_path):
    from kira.visual_audit import _configure_browser_isolation

    ff_profile = tmp_path / "ff"
    ff_args, ff_mode = _configure_browser_isolation(
        "/usr/bin/firefox", ff_profile, 1072, 1448, tmp_path / "p.png", "file:///a.xhtml"
    )
    assert ff_mode == "firefox-offline-profile"
    assert "-profile" in ff_args
    user_js = (ff_profile / "user.js").read_text(encoding="utf-8")
    assert 'user_pref("browser.offline", true);' in user_js
    assert 'user_pref("javascript.enabled", false);' in user_js
    assert 'user_pref("network.proxy.type", 1);' in user_js

    ch_profile = tmp_path / "ch"
    ch_args, ch_mode = _configure_browser_isolation(
        "/usr/bin/chromium", ch_profile, 1072, 1448, tmp_path / "p.png", "file:///a.xhtml"
    )
    assert ch_mode == "chromium-offline-flags"
    assert "--host-resolver-rules=MAP * ~NOTFOUND" in ch_args
    assert "--no-proxy-server" in ch_args
    assert "--disable-background-networking" in ch_args
    assert "--blink-settings=scriptEnabled=false" in ch_args

    with pytest.raises(AuditError, match="verifiable offline isolation"):
        _configure_browser_isolation(
            "/usr/bin/unknown-browser", tmp_path / "u", 1072, 1448, tmp_path / "p.png", "file:///a.xhtml"
        )


def test_render_preview_records_isolation_policy_and_runs_sanitized_page(tmp_path, monkeypatch):
    from kira import visual_audit

    epub = tmp_path / "book.epub"
    _write_fixture_epub(epub)
    observed = {"args": None, "xhtml": None}

    monkeypatch.setattr(visual_audit.shutil, "which", lambda name: "/usr/bin/chromium" if name == "chromium" else None)

    def fake_run(args, check, timeout, stdout, stderr):
        observed["args"] = args
        uri = args[-1]
        from urllib.request import url2pathname
        from urllib.parse import urlsplit
        page_path = Path(url2pathname(urlsplit(uri).path))
        observed["xhtml"] = page_path.read_text(encoding="utf-8")
        target_arg = next(item for item in args if item.startswith("--screenshot="))
        out_png = Path(target_arg.split("=", 1)[1])
        Image.new("RGB", (1072, 1448), "white").save(out_png)

    monkeypatch.setattr(visual_audit.subprocess, "run", fake_run)
    report = audit_epub(epub, tmp_path / "audit", render=True)

    assert report["preview"]["status"] == "approximate"
    assert report["preview"]["isolation_policy"]["browser_mode"] == "chromium-offline-flags"
    assert visual_audit.PREVIEW_CSP in observed["xhtml"]
    assert "--host-resolver-rules=MAP * ~NOTFOUND" in observed["args"]
    assert (tmp_path / "audit" / "contact_sheet.png").is_file()


def test_render_preview_missing_browser_stays_inconclusive_with_structural_audit(tmp_path, monkeypatch):
    from kira import visual_audit

    epub = tmp_path / "book.epub"
    _write_fixture_epub(epub)
    monkeypatch.setattr(visual_audit.shutil, "which", lambda name: None)

    report = audit_epub(epub, tmp_path / "audit", render=True)

    assert report["page_count"] == 2
    assert report["preview"]["status"] == "inconclusive"
    assert "isolation_policy" in report["preview"]
