"""Testes unitarios para exportacao Markdown do painel SQLite (export_obsidian)."""

import sqlite3
from pathlib import Path

import pytest

import db_init
import export_obsidian


def test_clean_cell_sanitizes_pipes_and_newlines() -> None:
    assert export_obsidian._clean_cell(None) == "—"
    assert export_obsidian._clean_cell("  ") == "—"
    assert export_obsidian._clean_cell("linha1\nlinha2 | pipe") == "linha1 linha2 \\| pipe"


def test_format_metrics_handles_json_and_fallback() -> None:
    assert export_obsidian._format_metrics('{"tps": 48.8, "p95": 3.3}') == "`tps=48.8`, `p95=3.3`"
    assert export_obsidian._format_metrics("raw text") == "raw text"
    assert export_obsidian._format_metrics(None) == "—"


def test_fetch_markdown_report_contains_benchmarks_without_local_paths(tmp_path: Path) -> None:
    # Arrange
    db_path = tmp_path / "panel_test.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(db_init.SCHEMA_SQL)
        conn.execute(
            """
            INSERT INTO problems (code, title, front, score_total, baseline_desc, human_control)
            VALUES ('PROB-01', 'Triagem de Notas', 'Frente A', 39, 'Regex', 'Human-in-the-loop')
            """
        )
        conn.execute(
            """
            INSERT INTO benchmarks
                (model_name, num_ctx, prompt_count, ttft_ms_avg, tps_avg,
                 latency_p50_ms, latency_p95_ms, ram_free_mb, ollama_processor, ollama_size)
            VALUES ('qwen2.5:3b', 2048, 10, 342.3, 48.84, 2951.4, 3313.0, 14000.0, '100% GPU', '2.1 GB')
            """
        )
        conn.commit()

    # Act
    report = export_obsidian.fetch_markdown_report(db_path)

    # Assert
    assert "SQLite local (lab_experiments.db)" in report
    assert "## 🚀 Benchmarks de Modelos Locais" in report
    assert "`qwen2.5:3b`" in report
    assert "PROB-01" in report
    assert "D:\\" not in report
    assert "G:\\" not in report
    assert "Users\\" not in report


def test_fetch_markdown_report_raises_when_db_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        export_obsidian.fetch_markdown_report(tmp_path / "inexistente.db")
