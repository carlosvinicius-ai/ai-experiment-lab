"""Classificador de Machine Learning classico (TF-IDF + Regressao Logistica) com Validacao Cruzada 5-fold sem data leakage."""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from lab_logging import get_logger
from rule_classifier import normalize_text
from settings import ROOT_DIR, settings
from triage_metrics import CATEGORIES, URGENCIES, compute_classification_metrics

logger = get_logger(__name__)
DEFAULT_GOLDEN_PATH = ROOT_DIR / "data" / "golden" / "golden_triage_30.json"


def build_ml_pipeline() -> Pipeline:
    """Constroi pipeline TF-IDF (unigramas+bigramas) + Regressao Logistica balanceada."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_ml_cv(golden_path: Path, n_splits: int = 5) -> dict:
    """Executa validacao cruzada estratificada (out-of-fold) para categoria e urgencia."""
    items = json.loads(golden_path.read_text(encoding="utf-8"))
    texts = [normalize_text(item["texto"]) for item in items]
    y_true_cat = [item["categoria"] for item in items]
    y_true_urg = [item["urgencia"] for item in items]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    t0 = time.perf_counter()
    y_pred_cat = list(cross_val_predict(build_ml_pipeline(), texts, y_true_cat, cv=cv))
    y_pred_urg = list(cross_val_predict(build_ml_pipeline(), texts, y_true_urg, cv=cv))
    cv_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Mede latencia pura de inferencia de 30 itens com o pipeline ja treinado
    fitted_cat = build_ml_pipeline().fit(texts, y_true_cat)
    t_inf = time.perf_counter()
    _ = fitted_cat.predict(texts)
    infer_elapsed_ms = (time.perf_counter() - t_inf) * 1000.0

    cat_metrics = compute_classification_metrics(y_true_cat, y_pred_cat, CATEGORIES)
    urg_metrics = compute_classification_metrics(y_true_urg, y_pred_urg, URGENCIES)

    errors = []
    for item, pred_c, pred_u in zip(items, y_pred_cat, y_pred_urg):
        if item["categoria"] != pred_c or item["urgencia"] != pred_u:
            errors.append(
                {
                    "id": item["id"],
                    "ambiguo": item["ambiguo"],
                    "real": f"{item['categoria']} / {item['urgencia']}",
                    "previsto": f"{pred_c} / {pred_u}",
                }
            )

    ambiguous_total = sum(1 for item in items if item["ambiguo"])
    ambiguous_hits = sum(
        1 for item, p in zip(items, y_pred_cat) if item["ambiguo"] and item["categoria"] == p
    )

    return {
        "total_items": len(items),
        "n_splits": n_splits,
        "valid_json_pct": 100.0,
        "cv_elapsed_ms": round(cv_elapsed_ms, 2),
        "infer_elapsed_ms": round(infer_elapsed_ms, 3),
        "category_metrics": cat_metrics,
        "urgency_metrics": urg_metrics,
        "ambiguous_cat_accuracy": (
            round(ambiguous_hits / ambiguous_total, 4) if ambiguous_total else 0.0
        ),
        "errors": errors,
    }


def save_ml_to_db(db_path: Path, report: dict) -> None:
    """Registra o resultado de ML classico na tabela experiments do SQLite."""
    metrics_payload = {
        "valid_json_pct": report["valid_json_pct"],
        "cat_macro_f1": report["category_metrics"]["macro_f1"],
        "cat_accuracy": report["category_metrics"]["accuracy"],
        "urg_macro_f1": report["urgency_metrics"]["macro_f1"],
        "ambiguous_cat_acc": report["ambiguous_cat_accuracy"],
        "cv_elapsed_ms": report["cv_elapsed_ms"],
        "infer_elapsed_ms": report["infer_elapsed_ms"],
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
                "ML classico (TF-IDF + LogisticRegression em 5-fold CV) e ultrarrapido, mas sofre em regime de poucos dados (n=30) frente a SLMs pre-treinados.",
                "rule_classifier.py (Macro-F1=0.8708, 5.7ms)",
                "ML Classico (TF-IDF + LogisticRegression, 5-fold CV)",
                json.dumps(metrics_payload, ensure_ascii=False),
                "reavaliar_no_ciclo_03_com_mais_dados",
                "resultado_experimental_comparado_com_baseline",
            ),
        )
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classificador ML Classico (TF-IDF + Regressao Logistica) com 5-fold CV."
    )
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="Golden Set JSON.")
    parser.add_argument("--splits", type=int, default=5, help="Numero de folds estratificados.")
    parser.add_argument("--save-db", action="store_true", help="Salva na tabela experiments.")
    args = parser.parse_args()

    report = evaluate_ml_cv(args.golden, n_splits=args.splits)
    cat = report["category_metrics"]
    urg = report["urgency_metrics"]

    logger.info("=== ML Classico (TF-IDF + LogisticRegression | %d-fold CV) ===", args.splits)
    logger.info("Tempo CV (fit+pred):  %.2f ms", report["cv_elapsed_ms"])
    logger.info("Tempo inferencia(30): %.3f ms", report["infer_elapsed_ms"])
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
        save_ml_to_db(settings.lab_db_path, report)
        logger.info("Resultado de ML classico registrado em %s", settings.lab_db_path)


if __name__ == "__main__":
    main()
