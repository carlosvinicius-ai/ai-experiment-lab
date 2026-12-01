"""Testes unitarios para o modulo benchmark_runner (sem dependencia de Ollama ativo)."""

import sqlite3
from pathlib import Path

import pytest

import benchmark_runner


@pytest.mark.parametrize(
    ("values", "pct", "expected"),
    [
        ([], 50, 0.0),
        ([42.0], 95, 42.0),
        ([10.0, 20.0, 30.0, 40.0, 50.0], 50, 30.0),
        ([10.0, 20.0, 30.0, 40.0], 50, 25.0),
        ([100.0, 200.0, 300.0, 400.0, 500.0], 95, 480.0),
    ],
)
def test_percentile_calculation(values: list[float], pct: float, expected: float) -> None:
    # Act
    result = benchmark_runner.percentile(values, pct)

    # Assert
    assert result == pytest.approx(expected)


def test_ensure_and_save_benchmark(tmp_path: Path) -> None:
    # Arrange
    db_path = tmp_path / "test_lab.db"
    benchmark_runner.ensure_benchmarks_table(db_path)
    sample = {
        "model_name": "qwen2.5:3b",
        "num_ctx": 2048,
        "prompt_count": 10,
        "ttft_ms_avg": 342.3,
        "tps_avg": 48.84,
        "latency_p50_ms": 2951.4,
        "latency_p95_ms": 3313.0,
        "ram_free_mb": 14000.0,
        "ollama_processor": "100% GPU",
        "ollama_size": "2.1 GB",
    }

    # Act
    benchmark_runner.save_benchmark(db_path, sample)

    # Assert
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT model_name, tps_avg, ollama_processor FROM benchmarks"
        ).fetchone()
    assert row == ("qwen2.5:3b", 48.84, "100% GPU")


def test_get_installed_models_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"models": [{"name": "qwen2.5:1.5b"}, {"name": "qwen2.5:3b"}]}

    monkeypatch.setattr(benchmark_runner.httpx, "get", lambda url, timeout: FakeResponse())

    # Act
    models = benchmark_runner.get_installed_models()

    # Assert
    assert models == {"qwen2.5:1.5b", "qwen2.5:3b"}
