import base64
import os
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sync-issues.sh"


def _record(number, title, labels="", body="", comments=""):
    return "\t".join(
        base64.b64encode(str(field).encode()).decode()
        for field in (number, title, labels, body, comments)
    )


@pytest.fixture
def synchronize(tmp_path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    gh = binaries / "gh"
    gh.write_text("#!/bin/sh\nprintf '%s' \"$KIRA_TEST_ISSUE_RESPONSE\"\n")
    gh.chmod(0o755)

    def run(*records):
        return subprocess.run(
            [str(SCRIPT)],
            cwd=tmp_path,
            env={
                **os.environ,
                "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
                "ISSUES_DIR": "cache",
                "KIRA_TEST_ISSUE_RESPONSE": "\n".join(records) + "\n",
            },
            capture_output=True,
            text=True,
        )

    return run


def test_unlabeled_issue_keeps_its_multiline_body(synchronize, tmp_path):
    body = "Linha 1\n\nLinha 2\tcom separador"
    result = synchronize(_record(1, "Sem labels", body=body))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "cache/1-sem-labels.md").read_text() == (
        "# Issue #1: Sem labels\n\n## Descrição\n" + body + "\n\n"
    )


def test_issue_without_a_body_keeps_labels_and_comments(synchronize, tmp_path):
    comments = "### Comentário por @tester:\nTexto do comentário."
    result = synchronize(_record(2, "Sem corpo", labels="bug", comments=comments))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "cache/2-sem-corpo.md").read_text() == (
        "# Issue #2: Sem corpo\n**Labels**: bug\n\n## Descrição\n\n\n"
        "## Discussão\n" + comments + "\n"
    )


def test_bad_response_preserves_previous_cache(synchronize, tmp_path):
    original = _record(1, "Original", body="Conteúdo antigo")
    assert synchronize(original).returncode == 0
    cache = tmp_path / "cache"
    before = {file.name: file.read_bytes() for file in cache.iterdir()}

    result = synchronize(_record(2, "Provisório", body="Novo conteúdo"), "invalid record")
    assert result.returncode != 0
    assert "resposta inválida" in result.stderr
    assert {file.name: file.read_bytes() for file in cache.iterdir()} == before
