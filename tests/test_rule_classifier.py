"""Testes unitarios para o baseline de regras (rule_classifier) e metricas (triage_metrics)."""

import json
from pathlib import Path

import pytest

import rule_classifier
from triage_metrics import CATEGORIES, TriageResult, compute_classification_metrics


def test_golden_triage_dataset_structure() -> None:
    # Arrange
    golden_path = (
        Path(__file__).resolve().parent.parent / "data" / "golden" / "golden_triage_30.json"
    )

    # Act
    items = json.loads(golden_path.read_text(encoding="utf-8"))

    # Assert
    assert len(items) == 30
    assert sum(1 for item in items if item["ambiguo"]) == 8
    for item in items:
        parsed = TriageResult(
            justificativa_curta="validacao de contrato",
            categoria=item["categoria"],
            urgencia=item["urgencia"],
            requer_acao_humana=item["requer_acao_humana"],
        )
        assert parsed.categoria in CATEGORIES


@pytest.mark.parametrize(
    ("texto", "expected_cat", "expected_urg"),
    [
        ("Estudar softmax e temperatura em LLMs locais no Ollama.", "estudo_ia", "baixa"),
        ("Pipeline ETL Parquet falhou no DuckDB em producao.", "infra_dados", "alta"),
        ("Usuario bloqueou a senha do Microsoft 365, acesso urgente.", "suporte_corp", "alta"),
        ("Pagar fatura de energia eletrica que vence hoje.", "pessoal_rotina", "alta"),
    ],
)
def test_classify_text_clear_cases(texto: str, expected_cat: str, expected_urg: str) -> None:
    # Act
    result = rule_classifier.classify_text(texto)

    # Assert
    assert isinstance(result, TriageResult)
    assert result.categoria == expected_cat
    assert result.urgencia == expected_urg


def test_compute_classification_metrics_perfect_and_imbalanced() -> None:
    # Arrange
    y_true = ["estudo_ia", "infra_dados", "suporte_corp", "pessoal_rotina"]
    y_pred_perfect = list(y_true)
    y_pred_collapsed = ["estudo_ia", "estudo_ia", "estudo_ia", "estudo_ia"]

    # Act
    perfect = compute_classification_metrics(y_true, y_pred_perfect, CATEGORIES)
    collapsed = compute_classification_metrics(y_true, y_pred_collapsed, CATEGORIES)

    # Assert
    assert perfect["accuracy"] == 1.0
    assert perfect["macro_f1"] == 1.0
    assert collapsed["accuracy"] == 0.25
    assert collapsed["macro_f1"] == pytest.approx(0.1)


def test_evaluate_golden_set_runs_fast_and_valid() -> None:
    # Act
    report = rule_classifier.evaluate_golden_set(rule_classifier.DEFAULT_GOLDEN_PATH)

    # Assert
    assert report["total_items"] == 30
    assert report["valid_json_pct"] == 100.0
    assert report["elapsed_ms"] < 50.0
    assert 0.0 <= report["category_metrics"]["macro_f1"] <= 1.0
