"""Testes unitarios para carregamento de configuracoes via Pydantic Settings."""

from pathlib import Path

import pytest

from settings import LabSettings


def test_lab_settings_reads_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Arrange
    custom_db = tmp_path / "custom.db"
    custom_obs = tmp_path / "obsidian_dir"
    monkeypatch.setenv("LAB_DB_PATH", str(custom_db))
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OBSIDIAN_PROJECT_DIR", str(custom_obs))

    # Act
    cfg = LabSettings(_env_file=None)

    # Assert
    assert cfg.lab_db_path == custom_db
    assert cfg.ollama_url == "http://127.0.0.1:11434"
    assert cfg.catalog_path == custom_obs / "Catalogo de Problemas Reais.md"
    assert cfg.obsidian_panel_path == custom_obs / "Painel de Experimentos (SQLite).md"
