"""Testes unitarios para a camada centralizada de repositorio SQLite (db_repo)."""

import json
import sqlite3
from pathlib import Path

import db_init
import db_repo


def test_save_experiment_links_problem_and_serializes_metrics(tmp_path: Path) -> None:
    # Arrange
    db_path = tmp_path / "repo_test.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(db_init.SCHEMA_SQL)
        conn.execute(
            """
            INSERT INTO problems (code, title, front, score_total, baseline_desc, human_control)
            VALUES ('PROB-01', 'Triagem', 'Frente A', 39, 'Regex', 'Human-in-the-loop')
            """
        )
        conn.commit()

    # Act
    db_repo.save_experiment(
        problem_code="PROB-01",
        hypothesis="Hipotese teste",
        baseline="Baseline teste",
        approach="Abordagem teste",
        metrics={"cat_macro_f1": 0.9354, "latency_ms": 21.2},
        decision="aprovado",
        evidence_level="teste_unitario",
        db_path=db_path,
    )

    # Assert
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT problem_id, approach, metrics_json, decision FROM experiments"
        ).fetchone()
    assert row is not None
    assert row[0] == 1
    assert row[1] == "Abordagem teste"
    assert json.loads(row[2]) == {"cat_macro_f1": 0.9354, "latency_ms": 21.2}
    assert row[3] == "aprovado"


def test_save_hardware_run_persists_telemetry(tmp_path: Path) -> None:
    # Arrange
    db_path = tmp_path / "hw_test.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(db_init.SCHEMA_SQL)

    # Act
    db_repo.save_hardware_run(
        run_label="ctx_8192",
        model_name="qwen2.5:3b",
        state="warm_start",
        cpu_pct=35.0,
        ram_used_mb=15000.0,
        ram_free_mb=14000.0,
        latency_ms=1234.567,
        notes="100% GPU",
        db_path=db_path,
    )

    # Assert
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT run_label, model_name, latency_ms, notes FROM hardware_runs"
        ).fetchone()
    assert row == ("ctx_8192", "qwen2.5:3b", 1234.57, "100% GPU")
