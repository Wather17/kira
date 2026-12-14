import subprocess
import sys

import pytest
from click.testing import CliRunner

from kira.cli import cli


KCC_BIN = "/usr/local/bin/kcc-c2e"


@pytest.fixture
def setup_calls(monkeypatch):
    calls = []
    monkeypatch.setattr("shutil.which", lambda name: KCC_BIN)

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        version = "comic2ebook v11.0.1\n" if cmd[0] == KCC_BIN else ""
        return subprocess.CompletedProcess(cmd, 0, version, "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_colab_setup_installs_validated_dependencies_and_checks_kcc(setup_calls):
    result = CliRunner().invoke(cli, ["colab-setup"])

    assert result.exit_code == 0
    (pip, pip_options), (update, update_options), (apt, apt_options), (kcc, kcc_options) = setup_calls
    assert pip[:5] == [sys.executable, "-m", "pip", "install", "-q"]
    assert "basicsr @ git+https://github.com/Disty0/BasicSR.git@23c1fb6f5c559ef5ce7ad657f2fa56e41b121754" in pip
    assert "requests>=2.28.0" in pip
    assert "pypdfium2>=4.0" in pip
    assert "jedi>=0.16" in pip
    assert "git+https://github.com/ciromattia/kcc.git" in pip
    assert update == ["apt-get", "update", "-qq"]
    assert apt == ["apt-get", "install", "-y", "-qq", "p7zip-full", "unrar"]
    assert pip_options == update_options == apt_options == {"check": True}
    assert kcc == [KCC_BIN, "--help"]
    assert kcc_options == {"capture_output": True, "text": True, "timeout": 60, "check": True}


@pytest.mark.parametrize("failure_index,step", [(0, "pip install"), (1, "apt-get update"), (2, "apt-get install")])
def test_colab_setup_aborts_on_install_failure(monkeypatch, failure_index, step):
    calls = []

    def fake_run(cmd, *, check):
        assert check
        calls.append(cmd)
        if len(calls) == failure_index + 1:
            raise subprocess.CalledProcessError(5, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = CliRunner().invoke(cli, ["colab-setup"])

    assert result.exit_code == 1
    assert f"{step} failed" in result.output
    assert len(calls) == failure_index + 1


def test_colab_setup_aborts_when_kcc_missing_after_install(setup_calls, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)

    result = CliRunner().invoke(cli, ["colab-setup"])

    assert result.exit_code == 1
    assert "KCC binary (kcc-c2e) not found" in result.output
    assert len(setup_calls) == 3


def test_colab_setup_rejects_old_kcc_version(setup_calls, monkeypatch):
    run = subprocess.run

    def run_old_kcc(cmd, **kwargs):
        result = run(cmd, **kwargs)
        if cmd[0] == KCC_BIN:
            result.stdout = ""
            result.stderr = "comic2ebook v4.12"
        return result

    monkeypatch.setattr(subprocess, "run", run_old_kcc)
    result = CliRunner().invoke(cli, ["colab-setup"])

    assert result.exit_code == 1
    assert "KCC major version 4" in result.output


def test_colab_setup_reports_failure_from_kcc_help(setup_calls, monkeypatch):
    run = subprocess.run

    def run_broken_kcc(cmd, **kwargs):
        if cmd[0] == KCC_BIN:
            assert kwargs["check"]
            raise subprocess.CalledProcessError(4, cmd, stderr="dependency missing")
        return run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_broken_kcc)
    result = CliRunner().invoke(cli, ["colab-setup"])

    assert result.exit_code == 1
    assert "dependency missing" in result.output
