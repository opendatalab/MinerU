from __future__ import annotations

from pathlib import Path

import pytest

import mineru.config as config_module


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(config_module.os.environ):
        if name.startswith("MINERU_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("MINERU_HOME", str(tmp_path))
    monkeypatch.setattr(config_module, "_loaded_config", None)


def test_empty_environment_variable_uses_interpolation_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "doclib:\n  endpoint_path: ${MINERU_TEST_ENDPOINT_PATH:-fallback.endpoint}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINERU_CONFIG", str(config_path))
    monkeypatch.setenv("MINERU_TEST_ENDPOINT_PATH", "")

    loaded = config_module.load_config()

    assert loaded.config.doclib.endpoint_path == "fallback.endpoint"
