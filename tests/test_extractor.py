import io
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
import pytest
from kira.extractor import MangaExtractor
from kira.utils import create_cbz_archive


def _make_cbz(path: Path, entries: dict) -> None:
    with zipfile.ZipFile(path, 'w') as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


def test_extractor_directory():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        img_dir = tmp_path / "chapter_1"
        img_dir.mkdir()

        img = Image.new('RGB', (100, 100), color='white')
        img.save(img_dir / "page1.jpg")
        img.save(img_dir / "page2.jpg")

        extractor = MangaExtractor()
        out_dir, pages = extractor.extract(img_dir)
        assert out_dir == img_dir
        assert len(pages) == 2


def test_extractor_cbz_archive():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        img_dir = tmp_path / "raw_pages"
        img_dir.mkdir()

        img = Image.new('RGB', (100, 100), color='white')
        img.save(img_dir / "01.jpg")
        img.save(img_dir / "02.jpg")

        cbz_file = tmp_path / "test.cbz"
        create_cbz_archive(img_dir, cbz_file)

        extractor = MangaExtractor()
        extracted_dir, pages = extractor.extract(cbz_file)
        assert extracted_dir.exists()
        assert len(pages) == 2


def test_extractor_rejects_path_traversal():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_file = tmp_path / "evil.cbz"
        _make_cbz(cbz_file, {"../evil.txt": b"payload"})

        extractor = MangaExtractor(temp_dir=tmp_path / "out")
        with pytest.raises(ValueError, match="path traversal"):
            extractor.extract(cbz_file)
        assert not (tmp_path / "evil.txt").exists()


def test_extractor_rejects_absolute_path_entry():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_file = tmp_path / "evil.cbz"
        _make_cbz(cbz_file, {"/etc/evil.txt": b"payload"})

        extractor = MangaExtractor(temp_dir=tmp_path / "out")
        with pytest.raises(ValueError, match="absolute path"):
            extractor.extract(cbz_file)


def test_extractor_rejects_backslash_traversal():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_file = tmp_path / "evil.cbz"
        _make_cbz(cbz_file, {"..\\evil.txt": b"payload"})

        extractor = MangaExtractor(temp_dir=tmp_path / "out")
        with pytest.raises(ValueError, match="path traversal"):
            extractor.extract(cbz_file)


def test_extractor_rejects_symlink_entry():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_file = tmp_path / "evil.cbz"
        info = zipfile.ZipInfo("page.jpg")
        info.external_attr = 0o120777 << 16
        with zipfile.ZipFile(cbz_file, 'w') as zf:
            zf.writestr(info, b"data")

        extractor = MangaExtractor(temp_dir=tmp_path / "out")
        with pytest.raises(ValueError, match="symlink"):
            extractor.extract(cbz_file)


def test_extractor_rejects_zip_bomb_size():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_file = tmp_path / "bomb.cbz"
        _make_cbz(cbz_file, {"01.jpg": b"x" * 100})

        extractor = MangaExtractor(temp_dir=tmp_path / "out", max_total_uncompressed=10)
        with pytest.raises(ValueError, match="uncompressed size"):
            extractor.extract(cbz_file)


@pytest.mark.parametrize(
    ("members", "limit", "message"),
    [
        ([SimpleNamespace(filename="01.jpg", file_size=1, is_symlink=lambda: False)] * 2, 1, "entries"),
        ([SimpleNamespace(filename="01.jpg", file_size=11, is_symlink=lambda: False)], 10, "uncompressed size"),
    ],
)
def test_extractor_rejects_rar_limits_before_extraction(monkeypatch, members, limit, message):
    class FakeArchive:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def infolist(self):
            return members

        def extractall(self, output_dir):
            raise AssertionError("RAR extraction must not start after preflight rejection")

    fake_rarfile = SimpleNamespace(RarFile=lambda path, mode: FakeArchive())
    monkeypatch.setattr("kira.extractor.rarfile", fake_rarfile)

    extractor = MangaExtractor(max_zip_entries=limit, max_total_uncompressed=10)
    with pytest.raises(ValueError, match=message):
        extractor._extract_rar(Path("unsafe.rar"), Path("output"))


def test_extractor_rar_7z_preflight_rejects_before_extract(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "l":
            return SimpleNamespace(
                returncode=0,
                stdout="----------\nPath = page.jpg\nSize = 11\nAttributes = .....\n",
                stderr="",
            )
        raise AssertionError("7z extraction must not start after preflight rejection")

    monkeypatch.setattr("kira.extractor.rarfile", None)
    monkeypatch.setattr("kira.extractor.shutil.which", lambda name: "/usr/bin/7z")
    monkeypatch.setattr("kira.extractor.subprocess.run", fake_run)

    extractor = MangaExtractor(max_total_uncompressed=10)
    with pytest.raises(ValueError, match="uncompressed size"):
        extractor._extract_rar(Path("unsafe.rar"), Path("output"))

    assert calls == [["/usr/bin/7z", "l", "-slt", "unsafe.rar"]]


def test_extractor_accepts_legit_cbz():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        img_dir = tmp_path / "pages"
        img_dir.mkdir()
        img = Image.new('RGB', (100, 100), color='white')
        img.save(img_dir / "0001.jpg")
        img.save(img_dir / "0002.jpg")

        cbz_file = tmp_path / "chapter.cbz"
        create_cbz_archive(img_dir, cbz_file)

        extractor = MangaExtractor(temp_dir=tmp_path / "out")
        extracted_dir, pages = extractor.extract(cbz_file)
        assert len(pages) == 2


@pytest.fixture
def unrar_only(monkeypatch):
    monkeypatch.setattr("kira.extractor.rarfile", None)
    monkeypatch.setattr("kira.extractor.shutil.which", lambda name: "/usr/bin/unrar" if name == "unrar" else None)


def test_unrar_validates_listing_and_extracts_to_positional_directory(tmp_path, monkeypatch, unrar_only):
    import os
    import subprocess

    archive = tmp_path / "book title.rar"
    output = tmp_path / "out dir"
    listing = (
        "\nUNRAR 7.00 freeware\n\nArchive: book title.rar\nDetails: RAR 5\n\n"
        "        Name: Chapter\n        Type: Directory\n\n"
        "        Name: Chapter/page 1.jpg\n        Type: File\n        Size: 5\n"
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, listing if cmd[1] == "vt" else "", "")

    monkeypatch.setattr("kira.extractor.subprocess.run", fake_run)
    MangaExtractor(temp_dir=tmp_path / "temp")._extract_rar(archive, output)

    assert calls == [
        ["/usr/bin/unrar", "vt", "-p-", "-cfg-", "-c-", str(archive)],
        ["/usr/bin/unrar", "x", "-y", "-p-", "-cfg-", "-c-", str(archive), str(output) + os.sep],
    ]


@pytest.mark.parametrize("listing,max_entries,max_size,error,message", [
    ("Name: page.jpg\nType: File\nSize: 21", 5, 20, ValueError, "uncompressed size"),
    ("Name: one.jpg\nType: File\nSize: 1\n\nName: two.jpg\nType: File\nSize: 1", 1, 20, ValueError, "entries"),
    ("Name: ../page.jpg\nType: File\nSize: 1", 5, 20, ValueError, "path traversal"),
    ("Name: link.jpg\nType: Unix symlink\nSize: 0", 5, 20, ValueError, "symlink"),
    ("Name: link.jpg\nType: Hard link", 5, 20, ValueError, "symlink"),
    ("Name: page.jpg\nType: File", 5, 20, RuntimeError, "Unrecognized"),
    ("", 5, 20, RuntimeError, "Unrecognized"),
])
def test_unrar_preflight_prevents_extraction(tmp_path, monkeypatch, unrar_only, listing, max_entries, max_size, error, message):
    import subprocess

    def fake_run(cmd, **kwargs):
        assert cmd[1] == "vt"
        return subprocess.CompletedProcess(cmd, 0, listing, "")

    monkeypatch.setattr("kira.extractor.subprocess.run", fake_run)
    extractor = MangaExtractor(tmp_path, max_zip_entries=max_entries, max_total_uncompressed=max_size)
    with pytest.raises(error, match=message):
        extractor._extract_rar(tmp_path / "book.rar", tmp_path / "out")


def test_unrar_preflight_reports_listing_failure(tmp_path, monkeypatch, unrar_only):
    import subprocess

    def fake_run(cmd, **kwargs):
        assert cmd[1] == "vt"
        return subprocess.CompletedProcess(cmd, 2, "", "archive broken")

    monkeypatch.setattr("kira.extractor.subprocess.run", fake_run)
    with pytest.raises(RuntimeError, match="archive broken"):
        MangaExtractor(tmp_path)._extract_rar(tmp_path / "book.rar", tmp_path / "out")


def test_7z_listing_accepts_empty_directory_size(tmp_path, monkeypatch):
    import subprocess

    listing = "----------\nPath = Chapter\nSize = \nAttributes = D\n\nPath = Chapter/01.jpg\nSize = 5\n"
    monkeypatch.setattr("kira.extractor.subprocess.run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, listing, ""))
    MangaExtractor(tmp_path, max_total_uncompressed=5)._validate_7z_listing("/usr/bin/7z", tmp_path / "book.rar")


def test_extract_pdf_pages_in_document_order(tmp_path):
    source = tmp_path / "volume.PDF"
    with Image.new("RGB", (60, 72), "red") as first, Image.new("RGB", (60, 72), "blue") as second:
        first.save(source, "PDF", save_all=True, append_images=[second])

    target, pages = MangaExtractor(temp_dir=tmp_path / "work", pdf_dpi=144).extract(source)
    assert [page.name for page in pages] == ["page_0001.jpg", "page_0002.jpg"]
    for index, page in enumerate(pages):
        assert page.parent == target
        with Image.open(page) as image:
            assert image.mode == "RGB"
            assert image.size == (120, 144)
            pixel = image.getpixel((30, 30))
            assert pixel[2 * index] > 245
            assert pixel[2 * (1 - index)] < 10

    with pytest.raises(ValueError, match="2 pages, exceeding the limit of 1"):
        MangaExtractor(temp_dir=tmp_path / "work", max_zip_entries=1).extract(source)
    assert not target.exists()


def test_invalid_pdf_and_missing_pdfium(tmp_path, monkeypatch):
    source = tmp_path / "broken.pdf"
    source.write_bytes(b"not a PDF")
    extractor = MangaExtractor(temp_dir=tmp_path / "work")
    with pytest.raises(ValueError, match="Could not render PDF broken.pdf"):
        extractor.extract(source)
    monkeypatch.setattr("kira.extractor.pypdfium2", None)
    with pytest.raises(RuntimeError, match="Install pypdfium2 to process PDF manga inputs"):
        extractor.extract(source)


def test_extract_pdf_with_no_pages(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    source = tmp_path / "empty.pdf"
    source.touch()
    document = MagicMock()
    document.__len__.return_value = 0
    monkeypatch.setattr("kira.extractor.pypdfium2.PdfDocument", lambda path: document)
    with pytest.raises(ValueError, match="contains no pages"):
        MangaExtractor(temp_dir=tmp_path / "work").extract(source)
    document.close.assert_called_once_with()


@pytest.mark.parametrize("dpi", [71, 601, 72.5])
def test_extract_pdf_invalid_dpi(tmp_path, dpi):
    with pytest.raises(ValueError, match="pdf_dpi"):
        MangaExtractor(temp_dir=tmp_path / "work", pdf_dpi=dpi)
