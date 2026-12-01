"""Testes unitarios para inicializacao de pastas e schema SQLite (db_init)."""

import sqlite3
from pathlib import Path

import db_init


def test_ensure_directories_creates_expected_tree(tmp_path: Path) -> None:
    # Act
    db_init.ensure_directories(tmp_path)

    # Assert
    for expected in ["db", "data/raw", "data/processed", "data/golden", "models", "reports", "src"]:
        assert (tmp_path / expected).is_dir()


def test_schema_creates_all_core_tables(tmp_path: Path) -> None:
    # Arrange
    db_path = tmp_path / "schema_test.db"

    # Act
    with sqlite3.connect(db_path) as conn:
        conn.executescript(db_init.SCHEMA_SQL)
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

    # Assert
    assert {"problems", "datasets", "experiments", "hardware_runs", "benchmarks"}.issubset(tables)
