"""Camada de repositorio centralizada (Repository Pattern) para persistencia no SQLite do laboratorio."""

import json
import sqlite3
from pathlib import Path
from typing import Any

from settings import settings


def save_experiment(
    *,
    problem_code: str,
    hypothesis: str,
    baseline: str,
    approach: str,
    metrics: dict[str, Any],
    decision: str,
    evidence_level: str,
    db_path: Path | None = None,
) -> None:
    """Registra um experimento na tabela `experiments` vinculado ao `problem_code` (ex.: PROB-01)."""
    target_db = db_path or settings.lab_db_path
    with sqlite3.connect(target_db) as conn:
        row = conn.execute("SELECT id FROM problems WHERE code = ?", (problem_code,)).fetchone()
        problem_id = row[0] if row else None
        conn.execute(
            """
            INSERT INTO experiments
                (problem_id, hypothesis, baseline, approach, metrics_json, decision, evidence_level)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                problem_id,
                hypothesis,
                baseline,
                approach,
                json.dumps(metrics, ensure_ascii=False),
                decision,
                evidence_level,
            ),
        )
        conn.commit()


def save_benchmark(row: dict[str, Any], db_path: Path | None = None) -> None:
    """Persiste o resumo de uma execucao de benchmark na tabela `benchmarks`."""
    target_db = db_path or settings.lab_db_path
    with sqlite3.connect(target_db) as conn:
        conn.execute(
            """
            INSERT INTO benchmarks
                (model_name, num_ctx, prompt_count, ttft_ms_avg, tps_avg,
                 latency_p50_ms, latency_p95_ms, ram_free_mb, ollama_processor, ollama_size)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["model_name"],
                row["num_ctx"],
                row["prompt_count"],
                row["ttft_ms_avg"],
                row["tps_avg"],
                row["latency_p50_ms"],
                row["latency_p95_ms"],
                row["ram_free_mb"],
                row["ollama_processor"],
                row["ollama_size"],
            ),
        )
        conn.commit()


def save_hardware_run(
    *,
    run_label: str,
    model_name: str | None,
    state: str,
    cpu_pct: float,
    ram_used_mb: float,
    ram_free_mb: float,
    latency_ms: float,
    notes: str = "",
    vram_used_mb: float | None = None,
    db_path: Path | None = None,
) -> None:
    """Registra uma amostra de telemetria de hardware na tabela `hardware_runs`."""
    target_db = db_path or settings.lab_db_path
    with sqlite3.connect(target_db) as conn:
        conn.execute(
            """
            INSERT INTO hardware_runs
                (run_label, model_name, state, cpu_pct, ram_used_mb, ram_free_mb, vram_used_mb, latency_ms, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_label,
                model_name,
                state,
                cpu_pct,
                ram_used_mb,
                ram_free_mb,
                vram_used_mb,
                round(latency_ms, 2),
                notes,
            ),
        )
        conn.commit()
