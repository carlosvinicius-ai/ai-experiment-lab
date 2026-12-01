"""Testes unitarios para o classificador de ML classico (TF-IDF + Regressao Logistica)."""

import ml_classifier


def test_evaluate_ml_cv_runs_without_leakage() -> None:
    # Act
    report = ml_classifier.evaluate_ml_cv(ml_classifier.DEFAULT_GOLDEN_PATH, n_splits=5)

    # Assert
    assert report["total_items"] == 30
    assert report["n_splits"] == 5
    assert report["valid_json_pct"] == 100.0
    assert 0.0 <= report["category_metrics"]["macro_f1"] <= 1.0
    assert 0.0 <= report["urgency_metrics"]["macro_f1"] <= 1.0
    assert report["infer_elapsed_ms"] < 500.0
