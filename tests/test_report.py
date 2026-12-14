from pathlib import Path
from unittest.mock import patch

import pytest

from kira.report import REPORT_FILENAME, render_batch_report, write_batch_report
from kira.resume import input_fingerprint


def test_report_summarizes_optional_fields_and_escapes_markdown(tmp_path):
    results = [
        {
            "title": "Manga | Série", "pages": 50, "size_mb": 181, "time_seconds": 4.3,
            "status": "ok", "output": "Manga_Part_01.epub", "skipped_ai_pages": 11,
            "size_guard_action": "split", "output_parts": [
                {"output": "Manga_Part_01.epub", "pages": 25, "size_mb": 90},
                {"output": "Manga_Part_02.epub", "pages": 25, "size_mb": 91},
            ],
        },
        {
            "title": "Outro manga", "pages": 10, "size_mb": 205, "time_seconds": 0,
            "status": "fallback", "output": "Outro | fallback.cbz", "resume_state": "skipped",
        },
        {
            "title": "Volume menor", "pages": 8, "size_mb": 180, "time_seconds": 2,
            "status": "ok", "output": "Volume.epub", "size_warning": True,
        },
        {"title": "Lote", "output": "Batch.zip", "size_mb": 500},
    ]
    failures = [{"item": "Capítulo | 4", "error": "Inválido | corrompido\nVerifique o arquivo"}]
    config = {"model": "RealESRGAN", "profile": "K11", "device": "cuda", "gpu": "L4", "elapsed_seconds": 5.9}
    path = write_batch_report(tmp_path, results, failures, config, ["Missing chapters in volume 02: 9"])
    assert path == tmp_path / REPORT_FILENAME
    content = path.read_text()
    for expected in (
        "UTC", "RealESRGAN", "K11", "L4", "Livros na saída · 4", "Páginas · 68",
        "Tamanho total · 566.00 MB", "Tempo total · 5.9 s", "Falhas · 1",
        "Manga \\| Série", "11 puladas no volume", "Outro \\| fallback.cbz", "SKIPPED",
        "⚠ **205.00**", "⚠ **180.00**", "dividido em 2 EPUBs", "CBZ de fallback",
        "## Avisos", "Missing chapters in volume 02: 9", "## Falhas", "Capítulo \\| 4",
        "Inválido \\| corrompido Verifique o arquivo",
    ):
        assert expected in content
    assert "Batch.zip" not in content


def test_report_accepts_legacy_results_without_optional_fields():
    content = render_batch_report(
        [{"title": "Example", "pages": 3, "size_mb": 0.1, "output": "Example.epub"}], [],
        {},
    )
    assert "| Example | 3 | 0.10 | 0.0 | OK | Example.epub |" in content
    assert "## Falhas" not in content and "## Avisos" not in content


def test_report_atomically_preserves_previous_file_on_failure(tmp_path):
    path = tmp_path / REPORT_FILENAME
    path.write_text("relatório anterior")

    def fail_replace(staged, destination):
        assert Path(staged).parent == tmp_path
        assert "# Relatório do lote Kira" in Path(staged).read_text()
        assert destination.read_text() == "relatório anterior"
        raise OSError("disco indisponível")

    with patch("kira.report.os.replace", side_effect=fail_replace), pytest.raises(OSError):
        write_batch_report(tmp_path, [], [], {})
    assert path.read_text() == "relatório anterior"
    assert list(tmp_path.iterdir()) == [path]


def test_report_does_not_change_input_directory_fingerprint(tmp_path):
    (tmp_path / "Chapter.cbz").write_bytes(b"archive")
    before = input_fingerprint(tmp_path)
    write_batch_report(tmp_path, [], [], {})
    assert input_fingerprint(tmp_path) == before
