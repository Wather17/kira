"""Shared pytest isolation fixtures for offline, reproducible test runs."""

from pathlib import Path
import urllib.request

import pytest

from kira import upscaler as upscaler_module


@pytest.fixture(autouse=True)
def isolate_model_weights_and_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Prevent standard tests from downloading weights or writing outside tmp_path.

    Tests that specifically verify weight download behavior may still override
    ``urllib.request.urlretrieve`` with ``monkeypatch.setattr`` inside the test.
    """
    isolated_weights = tmp_path / "kira-weights"
    original_init = upscaler_module.MangaUpscaler.__init__

    def _isolated_init(self, *args, **kwargs):
        if kwargs.get("weights_dir") is None and kwargs.get("weights_path") is None:
            kwargs["weights_dir"] = isolated_weights
        return original_init(self, *args, **kwargs)

    def _block_download(url, *args, **kwargs):
        raise AssertionError(
            f"Unexpected remote model weight download during standard pytest run: {url}. "
            "Use an explicit fallback/stub backend or monkeypatch urlretrieve in download unit tests."
        )

    monkeypatch.setattr(upscaler_module.MangaUpscaler, "__init__", _isolated_init)
    monkeypatch.setattr(urllib.request, "urlretrieve", _block_download)
