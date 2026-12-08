"""Atividade Opcional 2 (Semana 03): Ingestao de API Publica Real (Arbeitnow) + Extracao Pydantic via Ollama (PROB-03)."""

import argparse
import html
import json
import re
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from lab_logging import get_logger
from llm_json_evaluator import percentile
from settings import ROOT_DIR, settings

logger = get_logger(__name__)
ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "reports" / "week_03_public_api_jobs.json"


class JobPostingExtract(BaseModel):
    """Contrato estruturado Pydantic para extracao de metadados de vagas reais (PROB-03)."""

    resumo_curto: str = Field(
        description="Resuma em 1 frase curta em portugues o foco principal desta vaga."
    )
    cargo_normalizado: str = Field(description="Titulo curto e limpo do cargo.")
    area_principal: Literal[
        "dados_ia", "engenharia_software", "infra_devops", "produto_gestao", "outro"
    ] = Field(description="Area principal da vaga.")
    modalidade: Literal["remoto", "hibrido", "presencial", "nao_informado"] = Field(
        description="Modalidade de trabalho informada na vaga."
    )
    senioridade: Literal["estagio_junior", "pleno", "senior_lead", "nao_informado"] = Field(
        description="Nivel de senioridade inferido pelo titulo ou requisitos."
    )
    principais_skills: list[str] = Field(
        description="Lista com ate 5 tecnologias ou competencias citadas na vaga."
    )


def strip_html(raw_html: str) -> str:
    """Remove tags HTML e normaliza espacos para enviar texto limpo ao SLM."""
    text = re.sub(r"<[^>]+>", " ", raw_html or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_arbeitnow_jobs(limit: int = 10) -> tuple[list[dict], dict]:
    """Consulta a API publica No Auth da Arbeitnow e retorna (vagas, metadados HTTP)."""
    t0 = time.perf_counter()
    resp = httpx.get(ARBEITNOW_API_URL, timeout=30.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()

    payload = resp.json()
    raw_jobs = payload.get("data", [])[:limit]
    http_meta = {
        "url": ARBEITNOW_API_URL,
        "status_code": resp.status_code,
        "content_type": resp.headers.get("content-type", "desconhecido"),
        "http_latency_ms": round(elapsed_ms, 1),
        "total_returned_api": len(payload.get("data", [])),
        "selected_count": len(raw_jobs),
    }
    return raw_jobs, http_meta


def parse_job_extract(raw_text: str) -> JobPostingExtract | None:
    """Valida a saida JSON do Ollama contra o contrato JobPostingExtract."""
    try:
        return JobPostingExtract.model_validate_json(raw_text.strip())
    except ValidationError:
        return None


def extract_single_job(job: dict, model: str, num_ctx: int = 4096) -> tuple[str, float]:
    """Envia uma vaga real para o Ollama com Constrained Decoding (JSON Schema)."""
    clean_desc = strip_html(job.get("description", ""))[:1000]
    remote_flag = "Sim" if job.get("remote") else "Nao especificado"
    tags = ", ".join(job.get("tags", [])[:6])
    prompt = (
        f"Titulo: {job.get('title', '')}\n"
        f"Empresa: {job.get('company_name', '')}\n"
        f"Local: {job.get('location', '')} | Remoto na API: {remote_flag}\n"
        f"Tags: {tags}\n"
        f"Descricao: {clean_desc}"
    )

    t0 = time.perf_counter()
    resp = httpx.post(
        f"{settings.ollama_url}/api/chat",
        json={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Voce extrai metadados estruturados de vagas de tecnologia para triagem de carreira. "
                        "Nunca invente skills que nao aparecam no texto. Responda estritamente no JSON Schema."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "format": JobPostingExtract.model_json_schema(),
            "stream": False,
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_ctx": num_ctx,
                "num_predict": 256,
            },
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    elapsed_s = time.perf_counter() - t0
    return resp.json().get("message", {}).get("content", ""), elapsed_s


def run_extraction_pipeline(
    jobs: list[dict], model: str = "qwen2.5:3b", num_ctx: int = 4096
) -> dict:
    """Processa a lista de vagas reais via Ollama + Pydantic e consolida metricas."""
    extracted: list[dict] = []
    latencies_s: list[float] = []
    valid_count = 0

    for idx, job in enumerate(jobs, start=1):
        raw_content, elapsed_s = extract_single_job(job, model=model, num_ctx=num_ctx)
        latencies_s.append(elapsed_s)
        parsed = parse_job_extract(raw_content)

        if parsed is not None:
            valid_count += 1
            record = {
                "idx": idx,
                "title_raw": job.get("title", ""),
                "company": job.get("company_name", ""),
                "url": job.get("url", ""),
                "valid_json": True,
                "latency_s": round(elapsed_s, 2),
                "extracted": parsed.model_dump(),
            }
            logger.info(
                "Vaga %02d/%02d | %s | area=%s | mod=%s | sen=%s | %.2fs",
                idx,
                len(jobs),
                parsed.cargo_normalizado[:40],
                parsed.area_principal,
                parsed.modalidade,
                parsed.senioridade,
                elapsed_s,
            )
        else:
            record = {
                "idx": idx,
                "title_raw": job.get("title", ""),
                "company": job.get("company_name", ""),
                "url": job.get("url", ""),
                "valid_json": False,
                "latency_s": round(elapsed_s, 2),
                "raw_preview": raw_content[:120],
            }
            logger.warning("Vaga %02d/%02d falhou validacao Pydantic.", idx, len(jobs))
        extracted.append(record)

    return {
        "model": model,
        "jobs_processed": len(jobs),
        "valid_json_pct": round((valid_count / len(jobs)) * 100.0, 2) if jobs else 0.0,
        "total_extract_time_s": round(sum(latencies_s), 2),
        "latency_p50_s": round(percentile(latencies_s, 50), 2),
        "latency_p95_s": round(percentile(latencies_s, 95), 2),
        "items": extracted,
    }


def save_api_experiment_to_db(db_path: Path, http_meta: dict, report: dict) -> None:
    """Registra o teste de ingestao de API publica + extracao estruturada em PROB-03."""
    metrics_payload = {
        "http_status": http_meta["status_code"],
        "http_latency_ms": http_meta["http_latency_ms"],
        "jobs_processed": report["jobs_processed"],
        "valid_json_pct": report["valid_json_pct"],
        "total_time_s": report["total_extract_time_s"],
        "p95_s": report["latency_p95_s"],
    }
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT id FROM problems WHERE code = 'PROB-03'").fetchone()
        problem_id = row[0] if row else None
        conn.execute(
            """
            INSERT INTO experiments
                (problem_id, hypothesis, baseline, approach, metrics_json, decision, evidence_level)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                problem_id,
                "API publica No Auth (Arbeitnow) + Constrained Decoding no qwen2.5:3b extrai metadados de vagas reais com 100% de aderencia ao contrato Pydantic.",
                "Leitura manual de vagas em portais",
                f"Arbeitnow API + {report['model']} (JobPostingExtract Pydantic)",
                json.dumps(metrics_payload, ensure_ascii=False),
                "validado_para_prob_03",
                "teste_integracao_api_publica_n10",
            ),
        )
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrator de Vagas da API Arbeitnow (Semana 03).")
    parser.add_argument("--limit", type=int, default=10, help="Numero de vagas para extrair.")
    parser.add_argument("--model", default="qwen2.5:3b", help="Modelo Ollama local.")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Janela de contexto.")
    parser.add_argument(
        "--save-db", action="store_true", help="Salva na tabela experiments (PROB-03)."
    )
    args = parser.parse_args()

    logger.info("=== Consultando API Publica No Auth: %s ===", ARBEITNOW_API_URL)
    jobs, http_meta = fetch_arbeitnow_jobs(limit=args.limit)
    logger.info(
        "HTTP %d | Content-Type: %s | Latencia: %.1f ms | Vagas na pagina: %d (selecionadas: %d)",
        http_meta["status_code"],
        http_meta["content_type"],
        http_meta["http_latency_ms"],
        http_meta["total_returned_api"],
        http_meta["selected_count"],
    )

    logger.info(
        "=== Extraindo %d vagas com %s (Pydantic Constrained Decoding) ===", len(jobs), args.model
    )
    report = run_extraction_pipeline(jobs, model=args.model, num_ctx=args.num_ctx)
    subprocess.run(["ollama", "stop", args.model], capture_output=True, check=False)

    logger.info(
        "Resumo API + SLM | JSON Valido: %.1f%% | Tempo total: %.2fs | p50=%.2fs | p95=%.2fs",
        report["valid_json_pct"],
        report["total_extract_time_s"],
        report["latency_p50_s"],
        report["latency_p95_s"],
    )

    full_payload = {"http_meta": http_meta, "extraction": report}
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT_PATH.write_text(
        json.dumps(full_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Vagas extraidas salvas em: %s", DEFAULT_OUTPUT_PATH)

    if args.save_db:
        save_api_experiment_to_db(settings.lab_db_path, http_meta, report)
        logger.info("Experimento PROB-03 registrado em %s", settings.lab_db_path)


if __name__ == "__main__":
    main()
