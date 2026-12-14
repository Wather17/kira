import tempfile
from pathlib import Path
import pytest
from PIL import Image
from kira.merger import VolumeMerger
from kira.utils import create_cbz_archive


def test_volume_merger():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        chapters_dir = tmp_path / "chapters"
        chapters_dir.mkdir()

        # Create dummy chapter CBZs (Ch 1 and Ch 2)
        for ch in [1, 2]:
            ch_folder = chapters_dir / f"chapter_{ch}"
            ch_folder.mkdir()
            img = Image.new('RGB', (100, 100), color='white')
            img.save(ch_folder / "01.png")
            img.save(ch_folder / "02.png")
            create_cbz_archive(ch_folder, chapters_dir / f"Chapter_{ch:02d}.cbz")

        out_dir = tmp_path / "volumes_out"

        # Custom mapping: Vol 1 contains Ch 1 & 2
        custom_map = {1: [1, 2]}
        merger = VolumeMerger(manga_title="TestManga")
        res_files = merger.merge_all_volumes(chapters_dir, out_dir, mapping=custom_map)

        assert len(res_files) == 1
        assert res_files[0].exists()
        assert res_files[0].name == "TestManga_Vol_01.cbz"


def test_auto_detect_manga_title():
    from kira.merger import auto_detect_manga_title
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_folder = tmp_path / "Chainsaw_Man"
        manga_folder.mkdir()
        
        # Test 1: Folder name detection
        assert auto_detect_manga_title(manga_folder) == "Chainsaw Man"
        
        # Test 2: Chapter filename detection inside generic folder
        gen_folder = tmp_path / "chapters"
        gen_folder.mkdir()
        (gen_folder / "Vinland_Saga_Ch_001.cbz").touch()
        assert auto_detect_manga_title(gen_folder) == "Vinland Saga"


def test_merge_all_volumes_resolves_apis_once_per_run(monkeypatch):
    from kira.providers import OnlineMangaProvider

    search_calls = []
    covers_calls = []

    def fake_search(title):
        search_calls.append(title)
        return {"author": "Test Author"}

    def fake_covers(title):
        covers_calls.append(title)
        return {1: "http://cover.example/vol1.jpg", 2: "http://cover.example/vol2.jpg"}

    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: fake_search(t)))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t: fake_covers(t)))
    monkeypatch.setattr(OnlineMangaProvider, "download_image", classmethod(lambda cls, u, p: False))

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        chapters_dir = tmp_path / "chapters"
        chapters_dir.mkdir()
        for ch in [1, 2, 3, 4]:
            ch_folder = chapters_dir / f"chapter_{ch}"
            ch_folder.mkdir()
            img = Image.new('RGB', (10, 10), color='white')
            img.save(ch_folder / "01.png")
            create_cbz_archive(ch_folder, chapters_dir / f"Chapter_{ch:02d}.cbz")

        out_dir = tmp_path / "volumes_out"
        # JSON manifests serialize mapping keys as strings; retries must normalize them.
        custom_map = {"1": [1, 2], "2": [3, 4]}
        merger = VolumeMerger(manga_title="TestManga")
        res_files = merger.merge_all_volumes(chapters_dir, out_dir, mapping=custom_map)

        assert len(res_files) == 2
        assert len(search_calls) == 1
        assert len(covers_calls) == 1


def test_merge_all_volumes_does_not_use_aot_mapping_when_api_fails(monkeypatch):
    from kira.providers import OnlineMangaProvider

    monkeypatch.setattr(
        OnlineMangaProvider,
        "fetch_volume_chapter_mapping",
        classmethod(lambda cls, title: None),
    )
    monkeypatch.setattr(
        OnlineMangaProvider,
        "search_manga_metadata",
        classmethod(lambda cls, title: None),
    )
    monkeypatch.setattr(
        OnlineMangaProvider,
        "fetch_volume_covers",
        classmethod(lambda cls, title: {}),
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        chapters_dir = tmp_path / "chapters"
        chapters_dir.mkdir()
        (chapters_dir / "Unknown_Series_Ch_01.cbz").touch()

        merger = VolumeMerger(manga_title="Completely Unknown Manga Title 999")
        result = merger.merge_all_volumes(chapters_dir, tmp_path / "output")

    assert result == []


def test_find_chapter_files_ignores_volume_files():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        chapters_dir = tmp_path / "chapters"
        chapters_dir.mkdir()
        (chapters_dir / "Chapter_01.cbz").touch()
        (chapters_dir / "Vol_01.cbz").touch()
        (chapters_dir / "Volume 1.cbz").touch()

        merger = VolumeMerger(manga_title="TestManga")
        files = merger.find_chapter_files(chapters_dir, 1)
        assert [f.name for f in files] == ["Chapter_01.cbz"]


def test_find_chapter_files_requires_explicit_marker():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        chapters_dir = tmp_path / "chapters"
        chapters_dir.mkdir()
        (chapters_dir / "0001.jpg").touch()
        (chapters_dir / "01.jpg").touch()

        merger = VolumeMerger(manga_title="TestManga")
        assert merger.find_chapter_files(chapters_dir, 1) == []


def test_find_chapter_files_strict_number_formats():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        chapters_dir = tmp_path / "chapters"
        chapters_dir.mkdir()
        (chapters_dir / "#001.cbz").touch()
        (chapters_dir / "(001).cbz").touch()
        (chapters_dir / "[001].cbz").touch()
        (chapters_dir / "#013.cbz").touch()

        merger = VolumeMerger(manga_title="TestManga")
        files = {f.name for f in merger.find_chapter_files(chapters_dir, 1)}
        assert files == {"#001.cbz", "(001).cbz", "[001].cbz"}
        assert {f.name for f in merger.find_chapter_files(chapters_dir, 13)} == {"#013.cbz"}


def test_find_chapter_files_legit_names_still_match():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        chapters_dir = tmp_path / "chapters"
        chapters_dir.mkdir()
        (chapters_dir / "Chapter_01.cbz").touch()
        (chapters_dir / "Ch 13.5.zip").touch()
        (chapters_dir / "chapter_1").mkdir()

        merger = VolumeMerger(manga_title="TestManga")
        assert {f.name for f in merger.find_chapter_files(chapters_dir, 1)} == {"Chapter_01.cbz", "chapter_1"}
        assert {f.name for f in merger.find_chapter_files(chapters_dir, 13)} == {"Ch 13.5.zip"}


def test_builtin_catalog_files_integrity():
    import importlib.resources
    import json

    from kira.merger import _normalize_catalog_title

    mappings_dir = importlib.resources.files("kira").joinpath("data", "mappings")
    files = {p.name: p for p in mappings_dir.iterdir() if p.name.endswith(".json")}
    expected = {
        "attack_on_titan.json",
        "monster.json",
        "20th_century_boys.json",
        "berserk.json",
        "vagabond.json",
        "vinland_saga.json",
    }
    assert expected.issubset(files.keys())
    assert len(files) >= 200

    alias_owner: dict[str, str] = {}
    for name, entry in sorted(files.items()):
        data = json.loads(entry.read_text(encoding="utf-8"))
        assert isinstance(data.get("title"), str) and data["title"].strip(), name
        assert isinstance(data.get("source"), str) and data["source"].strip(), name
        assert isinstance(data.get("aliases"), list) and data["aliases"], name
        volumes = data.get("volumes")
        assert isinstance(volumes, dict) and volumes, name

        vol_keys = [int(k) for k in volumes.keys()]
        assert vol_keys == sorted(vol_keys), name
        assert all(v > 0 for v in vol_keys), name
        assert len(vol_keys) == len(set(vol_keys)), name

        seen_chapters = set()
        for vol_k, chs in volumes.items():
            assert isinstance(chs, list) and chs, f"{name} vol {vol_k}"
            for ch in chs:
                assert isinstance(ch, int) and not isinstance(ch, bool) and ch > 0, f"{name} vol {vol_k}"
                assert ch not in seen_chapters, f"duplicate chapter {ch} in {name}"
                seen_chapters.add(ch)

        candidates = [data["title"], *data["aliases"]]
        seen_norms: set[str] = set()
        for candidate in candidates:
            assert isinstance(candidate, str) and candidate.strip(), f"{name} has invalid alias"
            norm = _normalize_catalog_title(candidate)
            assert norm, f"{name} has empty normalized alias for {candidate!r}"
            if norm in seen_norms:
                continue
            seen_norms.add(norm)
            prev = alias_owner.get(norm)
            assert prev is None or prev == name, f"normalized alias collision: {norm!r} in {prev} and {name}"
            alias_owner[norm] = name


def test_load_builtin_mapping_normalization_and_aot_compat():
    from kira.merger import AOT_VOLUME_MAPPING, load_builtin_mapping

    assert load_builtin_mapping("Attack on Titan") == AOT_VOLUME_MAPPING
    assert load_builtin_mapping("Shingeki_no_Kyojin") == AOT_VOLUME_MAPPING
    monster_map = load_builtin_mapping("Monster")
    assert monster_map is not None
    assert len(monster_map) == 18
    assert sum(len(v) for v in monster_map.values()) == 162
    assert load_builtin_mapping("monster") == monster_map
    assert load_builtin_mapping("20th-Century-Boys") is not None
    assert load_builtin_mapping("berserk") is not None
    assert load_builtin_mapping("Vagabond") is not None
    assert load_builtin_mapping("Vinland_Saga") is not None
    assert load_builtin_mapping("Completely Unknown Manga Title 999") is None


def test_load_builtin_mapping_returns_defensive_copy():
    from kira.merger import _load_builtin_catalog_index, load_builtin_mapping

    _load_builtin_catalog_index.cache_clear()
    first = load_builtin_mapping("Monster")
    assert first is not None
    first[1].append(9999)
    first[999] = [1]

    second = load_builtin_mapping("Monster")
    assert second is not None
    assert 999 not in second
    assert 9999 not in second[1]
    assert sum(len(v) for v in second.values()) == 162
    _load_builtin_catalog_index.cache_clear()


def test_merge_all_volumes_uses_builtin_catalog_without_online_mapping_call(monkeypatch, tmp_path):
    from kira.providers import OnlineMangaProvider

    def fail_online_mapping(cls, *args, **kwargs):
        raise AssertionError("Online mapping should not be called when builtin catalog matches")

    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_chapter_mapping", classmethod(fail_online_mapping))
    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: {"author": "Naoki Urasawa"}))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t, meta=None: {}))

    chapters_dir = tmp_path / "Monster"
    chapters_dir.mkdir()
    for ch in [1, 2]:
        ch_folder = chapters_dir / f"Ch_{ch:03d}"
        ch_folder.mkdir()
        Image.new("RGB", (10, 10), color="white").save(ch_folder / "01.png")

    out_dir = tmp_path / "out"
    merger = VolumeMerger(manga_title="Monster")
    files = merger.merge_all_volumes(chapters_dir, out_dir)
    assert len(files) == 1
    assert files[0].name == "Monster_Vol_01.cbz"


def test_merge_all_volumes_chunks_mode_and_validation(monkeypatch, tmp_path):
    import pytest
    from kira.providers import OnlineMangaProvider

    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: None))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t, meta=None: {}))

    chapters_dir = tmp_path / "CustomSeries"
    chapters_dir.mkdir()
    for name in ["ep_1", "ep_2", "ep_10"]:
        folder = chapters_dir / name
        folder.mkdir()
        Image.new("RGB", (10, 10), color="white").save(folder / "01.png")
        create_cbz_archive(folder, chapters_dir / f"{name}.cbz")
        import shutil
        shutil.rmtree(folder)

    merger = VolumeMerger(manga_title="CustomSeries")
    with pytest.raises(ValueError, match="chapters_per_volume"):
        merger.merge_all_volumes(chapters_dir, tmp_path / "out_err", mode="chunks", chapters_per_volume=0)

    files = merger.merge_all_volumes(chapters_dir, tmp_path / "out_ok", mode="chunks", chapters_per_volume=2)
    assert [f.name for f in files] == ["CustomSeries_Vol_01.cbz", "CustomSeries_Vol_02.cbz"]
    assert [p["chapters"] for p in merger.last_plan] == [
        ["ep_1.cbz", "ep_2.cbz"],
        ["ep_10.cbz"],
    ]


def test_merge_all_volumes_estimated_fallback(monkeypatch, tmp_path, capsys):
    from kira.merger import estimate_chapters_per_volume
    from kira.providers import OnlineMangaProvider

    assert estimate_chapters_per_volume({"volumes": 18, "chapters": 162}, 10) == 9
    assert estimate_chapters_per_volume({"volumes": 4}, 10) == 3
    assert estimate_chapters_per_volume({"volumes": 0}, 10) is None

    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_chapter_mapping", classmethod(lambda cls, t, meta=None: None))
    monkeypatch.setattr(
        OnlineMangaProvider,
        "search_manga_metadata",
        classmethod(lambda cls, t: {"volumes": 18, "chapters": 162, "author": "Author"}),
    )
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t, meta=None: {}))

    chapters_dir = tmp_path / "UnknownSeries"
    chapters_dir.mkdir()
    for idx in range(1, 11):
        folder = chapters_dir / f"Ch_{idx:03d}"
        folder.mkdir()
        Image.new("RGB", (10, 10), color="white").save(folder / "01.png")

    out_dir = tmp_path / "out"
    merger = VolumeMerger(manga_title="UnknownSeries")
    files = merger.merge_all_volumes(chapters_dir, out_dir, allow_estimated_fallback=True)
    captured = capsys.readouterr().out
    assert "estimated grouping" in captured.lower()
    assert [f.name for f in files] == ["UnknownSeries_Vol_01.cbz", "UnknownSeries_Vol_02.cbz"]


def test_cli_merge_volumes_modes_and_validation(monkeypatch, tmp_path):
    from click.testing import CliRunner
    from kira.cli import cli
    from kira.providers import OnlineMangaProvider

    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: None))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t, meta=None: {}))

    chapters_dir = tmp_path / "MyManga"
    chapters_dir.mkdir()
    for idx in range(1, 4):
        folder = chapters_dir / f"ch_{idx}"
        folder.mkdir()
        Image.new("RGB", (10, 10), color="white").save(folder / "01.png")

    runner = CliRunner()

    bad = runner.invoke(cli, ["merge-volumes", "-i", str(chapters_dir), "-o", str(tmp_path / "o1"), "--mode", "chunks", "--chapters-per-volume", "0"])
    assert bad.exit_code != 0
    assert "chapters-per-volume" in bad.output

    bad_neg = runner.invoke(cli, ["merge-volumes", "-i", str(chapters_dir), "-o", str(tmp_path / "o2"), "--chapters-per-volume", "-1"])
    assert bad_neg.exit_code != 0

    mapping_file = tmp_path / "m.json"
    mapping_file.write_text('{"1": [1, 2]}', encoding="utf-8")
    bad_combo = runner.invoke(cli, ["merge-volumes", "-i", str(chapters_dir), "-o", str(tmp_path / "o3"), "--mode", "chunks", "--chapters-per-volume", "2", "-m", str(mapping_file)])
    assert bad_combo.exit_code != 0

    ok = runner.invoke(cli, ["merge-volumes", "-i", str(chapters_dir), "-o", str(tmp_path / "o4"), "--mode", "chunks", "--chapters-per-volume", "2"])
    assert ok.exit_code == 0, ok.output
    assert (tmp_path / "o4" / "MyManga_Vol_01.cbz").is_file()
    assert (tmp_path / "o4" / "MyManga_Vol_02.cbz").is_file()


@pytest.mark.parametrize("broken_chapter", [False, True])
def test_merge_volume_cleans_chapter_extractions(tmp_path, monkeypatch, broken_chapter):
    import zipfile

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("kira.utils.is_colab", lambda: False)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    chapters = tmp_path / "chapters"
    chapters.mkdir()
    pages = tmp_path / "source"
    pages.mkdir()
    Image.new("RGB", (8, 12), "white").save(pages / "page.png")
    create_cbz_archive(pages, chapters / "Chapter_01.cbz")
    second = chapters / "Chapter_02.cbz"
    if broken_chapter:
        second.write_bytes(b"invalid chapter")
    else:
        create_cbz_archive(pages, second)

    merger = VolumeMerger(manga_title="Book")
    temp_root = scratch / "kira_temp"
    assert not temp_root.exists()
    args = (1, [1, 2], chapters, tmp_path / "output")
    if broken_chapter:
        with pytest.raises(zipfile.BadZipFile):
            merger.merge_volume(*args, meta={}, vol_covers={})
    else:
        result = merger.merge_volume(*args, meta={}, vol_covers={})
        with zipfile.ZipFile(result) as archive:
            assert archive.namelist() == ["0001.png", "0002.png", "ComicInfo.xml"]

    assert list(temp_root.iterdir()) == []


def test_merge_pdf_chapters(tmp_path):
    import zipfile
    from PIL import Image
    from kira.merger import discover_chapter_items

    chapters = tmp_path / "chapters"
    nested = chapters / "scans"
    nested.mkdir(parents=True)
    with Image.new("RGB", (36, 48), "white") as page:
        first = nested / "Chapter_01.PDF"
        second = nested / "Chapter_02.pdf"
        for source in (first, second):
            page.save(source, "PDF")

    merger = VolumeMerger("Example")
    assert discover_chapter_items(chapters) == [first, second]
    matches = merger.find_chapter_files(chapters, 1) + merger.find_chapter_files(chapters, 2)
    assert matches == [first, second]
    volume = merger.merge_chapter_group(1, matches, tmp_path / "volumes", meta={}, vol_covers={})
    with zipfile.ZipFile(volume) as archive:
        assert sum(name.endswith(".jpg") for name in archive.namelist()) == 2


def test_audit_missing_and_orphan_chapters_before_merge(tmp_path, monkeypatch, capsys):
    from kira.providers import OnlineMangaProvider

    source = tmp_path / "Manga"
    source.mkdir()
    for chapter in (1, 2, 4, 999):
        folder = source / f"Chapter_{chapter:03d}"
        folder.mkdir()
        Image.new("L", (10, 10), "white").save(folder / "001.png")
    mapping = {1: [1, 2, 3, 4], 2: [5, 6]}
    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", lambda title: {})
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", lambda title: {})

    merger = VolumeMerger("Manga")
    audit = merger.audit_mapping(source, mapping)
    assert audit["missing_by_volume"] == {1: [3]}
    assert audit["orphan_files"] == [source / "Chapter_999"]
    assert len(audit["matched_by_volume"][1]) == 3
    with pytest.raises(ValueError, match="Missing chapters.*3"):
        merger.merge_all_volumes(source, tmp_path / "strict", mapping=mapping, strict_chapters=True)
    assert not (tmp_path / "strict").exists()

    merged = merger.merge_all_volumes(source, tmp_path / "volumes", mapping=mapping)
    assert len(merged) == 1
    assert merger.last_audit == audit
    log = capsys.readouterr().out
    assert "Missing chapters in volume 01: 3" in log
    assert "Orphan chapter files: Chapter_999" in log


@pytest.mark.parametrize("wiki,expected", [(True, "wikipedia"), (False, "mangadex")])
def test_volume_plan_records_actual_online_mapping_source(tmp_path, monkeypatch, wiki, expected):
    from kira.providers import OnlineMangaProvider

    mapping = {1: [1]}
    (tmp_path / "Chapter_001.cbz").touch()
    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", lambda title: {})
    monkeypatch.setattr(
        OnlineMangaProvider, "fetch_wikipedia_volume_mapping", lambda title, meta: mapping if wiki else None,
    )
    monkeypatch.setattr(OnlineMangaProvider, "_resolve_mangadex_candidates", lambda *args, **kwargs: [{"id": "test"}])
    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", lambda *args: type(
        "Response", (), {"status_code": 200, "json": lambda self: {"volumes": {}}},
    )())
    monkeypatch.setattr(OnlineMangaProvider, "_parse_mangadex_aggregate", lambda values: mapping)
    merger = VolumeMerger("Unknown Test Series")
    assert len(merger.plan_volumes(tmp_path)) == 1
    assert merger.last_mapping_source == expected


def test_find_chapter_files_requires_prefix_at_a_word_boundary(tmp_path):
    from kira.merger import has_chapter_prefix

    explicit = ["Story_Chapter_01.cbz", "C01.cbz", "Chapter-01.cbr", "Capítulo 01.pdf"]
    ordinary = ["Classic 01.cbz", "Tech 01.cbz"]
    for name in explicit + ordinary:
        (tmp_path / name).touch()

    assert {path.name for path in VolumeMerger().find_chapter_files(tmp_path, 1)} == set(explicit)
    assert all(has_chapter_prefix(name) for name in explicit)
    assert not any(has_chapter_prefix(name) for name in ordinary)
