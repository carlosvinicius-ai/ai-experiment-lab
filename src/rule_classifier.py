"""Baseline deterministico sem IA (regras por palavras-chave e regex) para triagem de 30 itens."""

import argparse
import json
import re
import sqlite3
import time
import unicodedata
from pathlib import Path

from lab_logging import get_logger
from settings import ROOT_DIR, settings
from triage_metrics import CATEGORIES, URGENCIES, TriageResult, compute_classification_metrics

logger = get_logger(__name__)
DEFAULT_GOLDEN_PATH = ROOT_DIR / "data" / "golden" / "golden_triage_30.json"

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "estudo_ia": (
        "llm",
        "ollama",
        "softmax",
        "logit",
        "quantizacao",
        "q4_k_m",
        "q8_0",
        "benchmark",
        "transformer",
        "prompting",
        "few-shot",
        "alucinac",
        "constrained decoding",
        "entropia",
        "machine learning",
        "estudar",
        "paper",
        "revisar",
        "qwen",
        "macro-f1",
    ),
    "infra_dados": (
        "etl",
        "parquet",
        "duckdb",
        "postgresql",
        "sql",
        "sqlite",
        "backup",
        "sha-256",
        "data warehouse",
        "data lake",
        "schema",
        "banco de dados",
        "contrato de dados",
        "indice",
        "servidor",
        "pipeline",
    ),
    "suporte_corp": (
        "chamado",
        "senha",
        "microsoft 365",
        "planner",
        "teams",
        "licenca",
        "impressora",
        "toner",
        "erp",
        "filial",
        "scrum",
        "sprint",
        "acesso",
        "firewall",
        "onedrive",
        "usuario",
        "colaborador",
    ),
    "pessoal_rotina": (
        "mercado",
        "cafe",
        "dentista",
        "exames",
        "fatura",
        "energia eletrica",
        "hamburgueria",
        "restaurante",
        "casamento",
        "convidados",
        "bufe",
        "treinar",
        "descansar",
        "agenda pessoal",
        "bateria",
        "assistencia",
    ),
}

HIGH_URGENCY_PATTERNS = (
    r"\burgente\b",
    r"\bfora do ar\b",
    r"\bfalhou\b",
    r"\bparou\b",
    r"\b98%\b",
    r"\bvence hoje\b",
    r"\bestufou\b",
    r"\btravou\b",
    r"\bbloqueou\b",
)

MEDIUM_URGENCY_PATTERNS = (
    r"\bamanha\b",
    r"\bhoje\b",
    r"\bsegunda-feira\b",
    r"\bbackup\b",
    r"\bauditar\b",
    r"\bcriar indice\b",
    r"\bpreparar\b",
    r"\borcamento\b",
    r"\bliberar\b",
    r"\bliberacao\b",
    r"\bacesso\b",
)

INFORMATIVE_PATTERNS = (
    r"\bestudar\b",
    r"\banotar\b",
    r"\brevisar\b",
    r"\bler documentacao\b",
    r"\bdescansar\b",
)


def normalize_text(text: str) -> str:
    """Remove acentos e converte para minusculas para matching deterministico."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def classify_text(text: str) -> TriageResult:
    """Classifica um texto usando apenas regras lexicas e regex (< 1 ms)."""
    norm = normalize_text(text)

    scores: dict[str, int] = {}
    matched_terms: dict[str, list[str]] = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in norm]
        scores[category] = len(hits)
        matched_terms[category] = hits

    best_category = max(CATEGORIES, key=lambda c: scores[c])
    best_hits = matched_terms[best_category]

    if any(re.search(pat, norm) for pat in HIGH_URGENCY_PATTERNS):
        urgencia = "alta"
    elif any(re.search(pat, norm) for pat in MEDIUM_URGENCY_PATTERNS):
        urgencia = "media"
    else:
        urgencia = "baixa"

    is_purely_informative = (
        urgencia == "baixa"
        and any(re.search(pat, norm) for pat in INFORMATIVE_PATTERNS)
        and best_category in ("estudo_ia", "pessoal_rotina")
    )
    requer_acao = not is_purely_informative

    terms_desc = ", ".join(best_hits[:3]) if best_hits else "nenhuma palavra-chave direta"
    return TriageResult(
        justificativa_curta=f"Regra lexica associou '{best_category}' ({terms_desc}) e urgencia '{urgencia}'.",
        categoria=best_category,  # type: ignore[arg-type]
        urgencia=urgencia,  # type: ignore[arg-type]
        requer_acao_humana=requer_acao,
    )


def evaluate_golden_set(golden_path: Path) -> dict:
    """Roda o classificador por regras sobre o Golden Set e retorna metricas e erros."""
    items = json.loads(golden_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    predictions = [classify_text(item["texto"]) for item in items]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_true_cat = [item["categoria"] for item in items]
    y_pred_cat = [pred.categoria for pred in predictions]
    y_true_urg = [item["urgencia"] for item in items]
    y_pred_urg = [pred.urgencia for pred in predictions]

    cat_metrics = compute_classification_metrics(y_true_cat, y_pred_cat, CATEGORIES)
    urg_metrics = compute_classification_metrics(y_true_urg, y_pred_urg, URGENCIES)

    errors = []
    for item, pred in zip(items, predictions):
        if item["categoria"] != pred.categoria or item["urgencia"] != pred.urgencia:
            errors.append(
                {
                    "id": item["id"],
                    "ambiguo": item["ambiguo"],
                    "texto": item["texto"],
                    "real": f"{item['categoria']} / {item['urgencia']}",
                    "previsto": f"{pred.categoria} / {pred.urgencia}",
                }
            )

    ambiguous_total = sum(1 for item in items if item["ambiguo"])
    ambiguous_cat_hits = sum(
        1
        for item, pred in zip(items, predictions)
        if item["ambiguo"] and item["categoria"] == pred.categoria
    )

    return {
        "total_items": len(items),
        "valid_json_pct": 100.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "category_metrics": cat_metrics,
        "urgency_metrics": urg_metrics,
        "ambiguous_cat_accuracy": round(ambiguous_cat_hits / ambiguous_total, 4)
        if ambiguous_total
        else 0.0,
        "errors": errors,
    }


def save_experiment_to_db(db_path: Path, report: dict) -> None:
    """Registra o resultado do baseline deterministico na tabela experiments do SQLite."""
    metrics_payload = {
        "valid_json_pct": report["valid_json_pct"],
        "cat_macro_f1": report["category_metrics"]["macro_f1"],
        "cat_accuracy": report["category_metrics"]["accuracy"],
        "urg_macro_f1": report["urgency_metrics"]["macro_f1"],
        "ambiguous_cat_acc": report["ambiguous_cat_accuracy"],
        "latency_total_ms": report["elapsed_ms"],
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
                "Baseline deterministico por palavras-chave classifica casos obvios em < 5 ms, mas perde desempenho em frases ambiguas.",
                "Regra lexica deterministica em Python (rule_classifier.py)",
                "Baseline Sem IA (palavras-chave + regex)",
                json.dumps(metrics_payload, ensure_ascii=False),
                "manter_como_baseline",
                "resultado_experimental_preliminar_n30",
            ),
        )
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline deterministico de triagem (Semana 03).")
    parser.add_argument(
        "--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="Caminho do Golden Set JSON."
    )
    parser.add_argument(
        "--save-db", action="store_true", help="Salva o resultado na tabela experiments do SQLite."
    )
    args = parser.parse_args()

    report = evaluate_golden_set(args.golden)
    cat = report["category_metrics"]
    urg = report["urgency_metrics"]

    logger.info("=== Baseline Sem IA (rule_classifier.py) — 30 Itens ===")
    logger.info("Tempo total:          %.3f ms", report["elapsed_ms"])
    logger.info("JSON Valido:          %.1f%%", report["valid_json_pct"])
    logger.info("Categoria Macro-F1:   %.4f (Acuracia: %.4f)", cat["macro_f1"], cat["accuracy"])
    logger.info("Urgencia Macro-F1:    %.4f (Acuracia: %.4f)", urg["macro_f1"], urg["accuracy"])
    logger.info("Acuracia Ambiguos(8): %.4f", report["ambiguous_cat_accuracy"])
    logger.info("Erros encontrados (%d):", len(report["errors"]))
    for err in report["errors"]:
        tag = "[AMBIGUO]" if err["ambiguo"] else "[DIRETO] "
        logger.info(
            "  #%02d %s Real: %s | Previsto: %s", err["id"], tag, err["real"], err["previsto"]
        )

    if args.save_db:
        save_experiment_to_db(settings.lab_db_path, report)
        logger.info("Baseline registrado em %s", settings.lab_db_path)


if __name__ == "__main__":
    main()
