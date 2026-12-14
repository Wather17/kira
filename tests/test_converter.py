import tempfile
from pathlib import Path
from PIL import Image
import pytest
from kira.canvas import CanvasConfig
from kira.converter import KINDLE_PROFILES, KindleConverter


def _seed_input_directory(path: Path) -> None:
    Image.new('RGB', (10, 10), color='white').save(path / "0001.jpg")


def test_kindle_converter_requested_cbz_is_not_fallback():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "upscaled_manga"
        manga_dir.mkdir()

        img = Image.new('RGB', (100, 100), color='white')
        img.save(manga_dir / "0001.jpg")

        converter = KindleConverter(profile='KPW5', output_format='CBZ')
        out_dir = tmp_path / "kindle_out"
        res_file = converter.convert(manga_dir, out_dir, title="TestManga")

        assert res_file.exists()
        assert res_file.suffix.lower() == ".cbz"
        assert converter.last_fallback is False


def test_kindle_converter_defaults_and_legacy_mapping():
    # Default format is EPUB
    conv_default = KindleConverter()
    assert conv_default.output_format == "EPUB"
    assert conv_default.cropping == 0

    # AZW3 maps to EPUB
    conv_azw3 = KindleConverter(output_format="AZW3")
    assert conv_azw3.output_format == "EPUB"

    # MOBI maps to EPUB
    conv_mobi = KindleConverter(output_format="MOBI")
    assert conv_mobi.output_format == "EPUB"


def test_converter_sends_cropping_0_by_default(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured['cmd'] = cmd
        import subprocess as sp
        class FakeComp:
            def __init__(self):
                self.returncode = 0
                self.stdout = ""
                self.stderr = ""
        return FakeComp()

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        _seed_input_directory(manga_dir)
        converter = KindleConverter(profile='K11', output_format='EPUB')
        converter.kcc_bin = "/usr/bin/fake-kcc"
        converter.convert(manga_dir, tmp_path / "out", title="TestManga")
        assert '-c' in captured['cmd']
        assert '0' in captured['cmd']
        idx = captured['cmd'].index('-c')
        assert captured['cmd'][idx + 1] == '0'


def test_converter_sends_cropping_2_when_requested(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured['cmd'] = cmd
        class FakeComp:
            def __init__(self):
                self.returncode = 0
                self.stdout = ""
                self.stderr = ""
        return FakeComp()

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        _seed_input_directory(manga_dir)
        converter = KindleConverter(profile='K11', output_format='EPUB', cropping=2)
        converter.kcc_bin = "/usr/bin/fake-kcc"
        converter.convert(manga_dir, tmp_path / "out", title="TestManga")
        idx = captured['cmd'].index('-c')
        assert captured['cmd'][idx + 1] == '2'


def test_converter_sends_preserve_margin_when_requested(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured['cmd'] = cmd
        class FakeComp:
            returncode = 0
            stdout = ""
            stderr = ""
        return FakeComp()

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        _seed_input_directory(manga_dir)
        converter = KindleConverter(preserve_margin=50)
        converter.kcc_bin = "/usr/bin/fake-kcc"
        converter.convert(manga_dir, tmp_path / "out", title="TestManga")

    assert captured['cmd'][captured['cmd'].index('--preservemargin') + 1] == '50'


def test_converter_applies_canvas_only_after_epub_output(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        output_dir = Path(cmd[cmd.index('-o') + 1])
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / "TestManga.epub"
        output.write_bytes(b"epub")
        return type("FakeComp", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    def fake_canvas(path, config, profile, hq, allow_upscale):
        captured.update({
            "path": path,
            "config": config,
            "profile": profile,
            "hq": hq,
            "allow_upscale": allow_upscale,
        })
        return path

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)
    monkeypatch.setattr("kira.converter.normalize_epub", fake_canvas)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        _seed_input_directory(manga_dir)
        config = CanvasConfig(enabled=True)
        converter = KindleConverter(canvas=config, hq=True, upscale=False)
        converter.kcc_bin = "/usr/bin/fake-kcc"
        output = converter.convert(manga_dir, tmp_path / "out", title="TestManga")

    assert output.name == "TestManga.epub"
    assert captured["config"] is config
    assert captured["profile"] == "K11"
    assert captured["hq"] is True
    assert captured["allow_upscale"] is False


def test_converter_rejects_canvas_for_non_epub(tmp_path: Path):
    manga_dir = tmp_path / "manga"
    manga_dir.mkdir()
    _seed_input_directory(manga_dir)
    converter = KindleConverter(output_format="CBZ", canvas=CanvasConfig(enabled=True))

    with pytest.raises(ValueError, match="only for EPUB"):
        converter.convert(manga_dir, tmp_path / "out", title="TestManga")


def test_converter_requires_kcc_when_canvas_is_active(tmp_path):
    converter = KindleConverter(canvas=CanvasConfig(enabled=None))
    converter.kcc_bin = None

    with pytest.raises(RuntimeError, match="requires the KCC"):
        converter.convert(tmp_path, tmp_path / "out")

    assert list((tmp_path / "out").iterdir()) == []


def test_converter_cropping_independent_of_profile():
    for profile in ('K11', 'KPW5'):
        converter = KindleConverter(profile=profile, cropping=0)
        assert converter.cropping == 0


def test_converter_color_uses_forcecolor(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured['cmd'] = cmd
        class FakeComp:
            def __init__(self):
                self.returncode = 0
                self.stdout = ""
                self.stderr = ""
        return FakeComp()

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        _seed_input_directory(manga_dir)
        converter = KindleConverter(color=True)
        converter.kcc_bin = "/usr/bin/fake-kcc"
        converter.convert(manga_dir, tmp_path / "out", title="TestManga")

        assert '--forcecolor' in captured['cmd']
        # No bare '-c' (without integer value) may appear: every '-c' must carry a value
        idx = 0
        while idx < len(captured['cmd']):
            if captured['cmd'][idx] == '-c':
                assert idx + 1 < len(captured['cmd'])
                assert captured['cmd'][idx + 1] in ('0', '1', '2')
                idx += 2
            else:
                idx += 1


def test_converter_color_false_adds_no_forcecolor(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured['cmd'] = cmd
        class FakeComp:
            def __init__(self):
                self.returncode = 0
                self.stdout = ""
                self.stderr = ""
        return FakeComp()

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        _seed_input_directory(manga_dir)
        converter = KindleConverter(color=False)
        converter.kcc_bin = "/usr/bin/fake-kcc"
        converter.convert(manga_dir, tmp_path / "out", title="TestManga")

        assert '--forcecolor' not in captured['cmd']


def test_converter_profiles_match_kcc(monkeypatch):
    profile_data = pytest.importorskip("kindlecomicconverter.image")
    ProfileData = profile_data.ProfileData
    kcc_profiles = set(ProfileData.Profiles.keys())
    assert set(KINDLE_PROFILES.keys()) - kcc_profiles == set()


def test_converter_profile_aliases_resolve():
    conv = KindleConverter(profile='KPW3')
    assert conv.profile == 'KPW34'
    conv2 = KindleConverter(profile='K345')
    assert conv2.profile == 'K34'


def test_converter_unknown_profile_falls_back_to_k11(monkeypatch):
    converter = KindleConverter(profile='BOGUS')
    assert converter.profile == 'K11'


def test_converter_invalid_profile_raises_clear_error(monkeypatch):
    converter = KindleConverter(profile='K11')

    def fake_validate():
        raise ValueError("Profile 'K11' is not supported by the installed KCC. Available profiles: K1, K2, K11, ...")
    monkeypatch.setattr(converter, "_validate_profile_against_kcc", fake_validate)
    converter.kcc_bin = "/usr/bin/fake-kcc"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        try:
            converter.convert(manga_dir, tmp_path / "out", title="TestManga")
            assert False, "expected ValueError"
        except ValueError as e:
            assert "not supported by the installed KCC" in str(e)


def test_converter_fallback_sets_last_fallback_flag():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "upscaled_manga"
        manga_dir.mkdir()
        img = Image.new('RGB', (100, 100), color='white')
        img.save(manga_dir / "0001.jpg")

        converter = KindleConverter(profile='KPW5', output_format='EPUB')
        converter.kcc_bin = None
        out_dir = tmp_path / "kindle_out"
        res_file = converter.convert(manga_dir, out_dir, title="TestManga")

        assert res_file.exists()
        assert res_file.suffix == ".cbz"
        assert converter.last_fallback is True


def test_converter_kcc_success_does_not_flag_fallback(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured['cmd'] = cmd
        output_dir = Path(cmd[cmd.index('-o') + 1])
        title = cmd[cmd.index('-t') + 1]
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{title}.kfx").write_bytes(b"generated")
        class FakeComp:
            def __init__(self):
                self.returncode = 0
                self.stdout = ""
                self.stderr = ""
        return FakeComp()

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        _seed_input_directory(manga_dir)
        converter = KindleConverter(profile='K11', output_format='KFX')
        converter.kcc_bin = "/usr/bin/fake-kcc"
        converter.convert(manga_dir, tmp_path / "out", title="TestManga")
        assert converter.last_fallback is False


@pytest.mark.parametrize("canvas_enabled", [False, True])
def test_converter_does_not_return_stale_output_when_kcc_creates_nothing(monkeypatch, canvas_enabled):
    def fake_run(cmd, **kwargs):
        class FakeComp:
            returncode = 0
            stdout = ""
            stderr = ""
        return FakeComp()

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manga_dir = tmp_path / "manga"
        manga_dir.mkdir()
        _seed_input_directory(manga_dir)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        stale = out_dir / "TestManga.epub"
        stale.write_bytes(b"old")

        converter = KindleConverter(canvas=CanvasConfig(enabled=canvas_enabled))
        converter.kcc_bin = "/usr/bin/fake-kcc"
        if canvas_enabled:
            with pytest.raises(RuntimeError, match="no new EPUB"):
                converter.convert(manga_dir, out_dir, title="TestManga")
            assert not (out_dir / "TestManga.cbz").exists()
            assert stale.read_bytes() == b"old"
            return
        result = converter.convert(manga_dir, out_dir, title="TestManga")

        assert result == out_dir / "TestManga.cbz"
        assert result.exists()
        assert converter.last_fallback is True
        assert stale.read_bytes() == b"old"


@pytest.mark.parametrize("suffix", ["_kcc.epub", "_kcc.KEPUB.EPUB"])
def test_converter_finds_literal_title_and_preserves_binary_path(tmp_path, monkeypatch, suffix):
    import os
    import subprocess

    manga_dir = tmp_path / "input"
    manga_dir.mkdir()
    _seed_input_directory(manga_dir)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    title = "[Scan] Berserk [01]" if os.name == "nt" else "[Scan] Berserk [01]*?"
    expected = out_dir / f"{title}{suffix}"
    stale = out_dir / f"{title}.epub"
    stale.write_bytes(b"old")
    kcc_bin = str(tmp_path / "install location" / "kcc-c2e")
    converter = KindleConverter()
    converter.kcc_bin = kcc_bin

    def fake_run(cmd, **kwargs):
        assert cmd[0] == kcc_bin
        assert cmd[cmd.index("-t") + 1] == title
        expected.write_bytes(b"new")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("kira.converter.subprocess.run", fake_run)
    assert converter.convert(manga_dir, out_dir, title) == expected
    assert stale.read_bytes() == b"old"
    assert converter.last_fallback is False


def test_converter_when_no_binary_is_installed_does_not_try_module(monkeypatch):
    monkeypatch.setattr("kira.converter.shutil.which", lambda name: None)
    monkeypatch.setattr("kira.converter.os.access", lambda *args: False)

    def unexpected_run(*args, **kwargs):
        pytest.fail("no subprocess should run while looking for the KCC executable")

    monkeypatch.setattr("kira.converter.subprocess.run", unexpected_run)
    assert KindleConverter().kcc_bin is None
