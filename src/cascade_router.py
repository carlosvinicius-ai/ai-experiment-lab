"""Atividade Opcional 1 (Semana 03): Roteador em Cascata (Regra Python -> SLM qwen2.5:3b nos casos ambiguos)."""

import argparse
import json
import sqlite3
import subprocess
import time
from pathlib import Path

from lab_logging import get_logger
from llm_json_evaluator import build_messages, call_ollama_chat, parse_triage_response, percentile
from rule_classifier import CATEGORY_KEYWORDS, classify_text, normalize_text
from settings import ROOT_DIR, settings
from triage_metrics import CATEGORIES, URGENCIES, TriageResult, compute_classification_metrics

logger = get_logger(__name__)
DEFAULT_GOLDEN_PATH = ROOT_DIR / "data" / "golden" / "golden_triage_30.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "reports" / "week_03_cascade_router.json"
SLM_FULL_BASELINE_S = 144.24  # Tempo real do qwen2.5:3b (few_shot_schema) nos 30 itens


def analyze_rule_confidence(text: str) -> tuple[bool, TriageResult, dict[str, int]]:
    """Avalia se a regra lexica tem correspondencia unica e sem conflito entre categorias."""
    norm = normalize_text(text)
    scores: dict[str, int] = {
        cat: sum(1 for kw in kws if kw in norm) for cat, kws in CATEGORY_KEYWORDS.items()
    }
    matched_categories = [cat for cat, count in scores.items() if count > 0]
    rule_pred = classify_text(text)

    # Confianca alta apenas quando exatamente 1 categoria teve correspondencia lexica (zero conflito)
    is_confident = len(matched_categories) == 1
    return is_confident, rule_pred, scores


def run_cascade_router(
    items: list[dict],
    model: str = "qwen2.5:3b",
    num_ctx: int = 4096,
    keep_rule_urgency: bool = True,
) -> dict:
    """Executa o roteador hibrido: regra rapida primeiro, SLM few-shot apenas nos casos incertos."""
    y_true_cat: list[str] = []
    y_pred_cat: list[str] = []
    y_true_urg: list[str] = []
    y_pred_urg: list[str] = []
    latencies_ms: list[float] = []
    routed_to_rule = 0
    routed_to_slm = 0
    valid_json_count = 0
    errors: list[dict] = []
    routing_log: list[dict] = []

    t_total = time.perf_counter()
    for item in items:
        t0 = time.perf_counter()
        is_confident, rule_pred, scores = analyze_rule_confidence(item["texto"])

        if is_confident:
            routed_to_rule += 1
            route = "rule"
            final_pred: TriageResult | None = rule_pred
        else:
            routed_to_slm += 1
            route = "slm"
            messages = build_messages(item["texto"], "few_shot_schema")
            raw = call_ollama_chat(model, messages, use_schema=True, num_ctx=num_ctx)
            slm_pred = parse_triage_response(raw)
            if slm_pred is not None and keep_rule_urgency:
                final_pred = TriageResult(
                    justificativa_curta=slm_pred.justificativa_curta,
                    categoria=slm_pred.categoria,
                    urgencia=rule_pred.urgencia,
                    requer_acao_humana=slm_pred.requer_acao_humana,
                )
            else:
                final_pred = slm_pred

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        y_true_cat.append(item["categoria"])
        y_true_urg.append(item["urgencia"])

        if final_pred is not None:
            valid_json_count += 1
            pred_cat = final_pred.categoria
            pred_urg = final_pred.urgencia
        else:
            pred_cat = "__invalid__"
            pred_urg = "__invalid__"

        y_pred_cat.append(pred_cat)
        y_pred_urg.append(pred_urg)

        routing_log.append(
            {
                "id": item["id"],
                "ambiguo": item["ambiguo"],
                "route": route,
                "scores": scores,
                "latency_ms": round(elapsed_ms, 2),
                "real": f"{item['categoria']} / {item['urgencia']}",
                "previsto": f"{pred_cat} / {pred_urg}",
            }
        )

        if pred_cat != item["categoria"] or pred_urg != item["urgencia"]:
            errors.append(routing_log[-1])

    total_s = time.perf_counter() - t_total
    cat_metrics = compute_classification_metrics(y_true_cat, y_pred_cat, CATEGORIES)
    urg_metrics = compute_classification_metrics(y_true_urg, y_pred_urg, URGENCIES)

    ambiguous_total = sum(1 for it in items if it["ambiguo"])
    ambiguous_hits = sum(
        1 for it, p in zip(items, y_pred_cat) if it["ambiguo"] and it["categoria"] == p
    )
    time_reduction_pct = (
        round((1.0 - (total_s / SLM_FULL_BASELINE_S)) * 100.0, 2)
        if SLM_FULL_BASELINE_S > 0
        else 0.0
    )

    return {
        "model": model,
        "total_items": len(items),
        "routed_to_rule": routed_to_rule,
        "routed_to_slm": routed_to_slm,
        "rule_pct": round((routed_to_rule / len(items)) * 100.0, 1),
        "valid_json_pct": round((valid_json_count / len(items)) * 100.0, 2),
        "total_time_s": round(total_s, 2),
        "time_reduction_vs_full_slm_pct": time_reduction_pct,
        "latency_p50_ms": round(percentile(latencies_ms, 50), 2),
        "latency_p95_ms": round(percentile(latencies_ms, 95), 2),
        "category_metrics": cat_metrics,
        "urgency_metrics": urg_metrics,
        "ambiguous_cat_accuracy": (
            round(ambiguous_hits / ambiguous_total, 4) if ambiguous_total else 0.0
        ),
        "errors": errors,
        "routing_log": routing_log,
    }


def save_router_to_db(db_path: Path, report: dict) -> None:
    """Persiste o experimento do Roteador em Cascata na tabela experiments do SQLite."""
    metrics_payload = {
        "valid_json_pct": report["valid_json_pct"],
        "cat_macro_f1": report["category_metrics"]["macro_f1"],
        "cat_accuracy": report["category_metrics"]["accuracy"],
        "urg_macro_f1": report["urgency_metrics"]["macro_f1"],
        "ambiguous_cat_acc": report["ambiguous_cat_accuracy"],
        "routed_rule_pct": report["rule_pct"],
        "total_time_s": report["total_time_s"],
        "time_reduction_pct": report["time_reduction_vs_full_slm_pct"],
    }
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT id FROM problems WHERE code = 'PROB-01'").fetchone()
        problem_id = row[0] if row else None
        conn.execute(
            """
            INSERT INTO experiments
                (problem_id, hypothesis, baseline, approach, metrics_json, decision, evidence_level)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                problem_id,
                "Roteador em cascata (Regra rapida nos casos unicos + qwen2.5:3b few-shot nos conflitos) reduz latencia total mantendo alta qualidade nos ambiguos.",
                "qwen2.5:3b full few_shot_schema (144.24s, Cat F1=0.8731)",
                f"Cascade Router (Rule + {report['model']} few_shot_schema)",
                json.dumps(metrics_payload, ensure_ascii=False),
                "arquitetura_recomendada_producao",
                "resultado_experimental_comparado_com_baseline",
            ),
        )
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Roteador em Cascata (Regra + SLM) — Semana 03.")
    parser.add_argument("--model", default="qwen2.5:3b", help="Modelo Ollama para casos ambiguos.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="Golden Set JSON.")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Janela de contexto.")
    parser.add_argument("--save-db", action="store_true", help="Salva na tabela experiments.")
    args = parser.parse_args()

    items = json.loads(args.golden.read_text(encoding="utf-8"))

    logger.info("=== Warmup do SLM de fallback: %s ===", args.model)
    call_ollama_chat(
        args.model,
        [{"role": "user", "content": "Responda apenas: ok"}],
        use_schema=False,
        num_ctx=args.num_ctx,
        num_predict=8,
    )

    logger.info("Executando Roteador em Cascata sobre %d itens...", len(items))
    report = run_cascade_router(items, model=args.model, num_ctx=args.num_ctx)
    subprocess.run(["ollama", "stop", args.model], capture_output=True, check=False)

    cat = report["category_metrics"]
    urg = report["urgency_metrics"]
    logger.info("=== Resultado do Roteador em Cascata ===")
    logger.info(
        "Roteamento: %d via Regra (%.1f%%) | %d via SLM %s",
        report["routed_to_rule"],
        report["rule_pct"],
        report["routed_to_slm"],
        args.model,
    )
    logger.info(
        "Tempo total: %.2fs (reducao de %.1f%% vs. %.2fs do SLM puro) | p50=%.1f ms | p95=%.1f ms",
        report["total_time_s"],
        report["time_reduction_vs_full_slm_pct"],
        SLM_FULL_BASELINE_S,
        report["latency_p50_ms"],
        report["latency_p95_ms"],
    )
    logger.info("Categoria Macro-F1:   %.4f (Acuracia: %.4f)", cat["macro_f1"], cat["accuracy"])
    logger.info("Urgencia Macro-F1:    %.4f (Acuracia: %.4f)", urg["macro_f1"], urg["accuracy"])
    logger.info("Acuracia Ambiguos(8): %.4f", report["ambiguous_cat_accuracy"])
    logger.info("Erros restantes (%d):", len(report["errors"]))
    for err in report["errors"]:
        logger.info(
            "  #%02d [%s] Real: %s | Previsto: %s",
            err["id"],
            err["route"].upper(),
            err["real"],
            err["previsto"],
        )

    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Relatorio detalhado salvo em: %s", DEFAULT_OUTPUT_PATH)

    if args.save_db:
        save_router_to_db(settings.lab_db_path, report)
        logger.info("Roteador em Cascata registrado em %s", settings.lab_db_path)


if __name__ == "__main__":
    main()
