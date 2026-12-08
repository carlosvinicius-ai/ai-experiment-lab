"""Testes unitarios para o Roteador em Cascata (cascade_router) com Ollama mockado."""

import json

import pytest

import cascade_router


def test_analyze_rule_confidence_distinguishes_clear_vs_ambiguous() -> None:
    # Act
    conf_clear, pred_clear, _ = cascade_router.analyze_rule_confidence(
        "Estudar softmax e quantizacao no Ollama."
    )
    conf_conflict, _, _ = cascade_router.analyze_rule_confidence(
        "O banco SQLite do meu experimento de estudo precisa revisar ACID."
    )
    conf_none, _, _ = cascade_router.analyze_rule_confidence(
        "O relatorio do Power BI abriu vazio hoje cedo."
    )

    # Assert
    assert conf_clear is True
    assert pred_clear.categoria == "estudo_ia"
    assert conf_conflict is False
    assert conf_none is False


def test_run_cascade_router_routes_only_uncertain_items_to_slm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    items = [
        {
            "id": 1,
            "ambiguo": False,
            "texto": "Estudar softmax e temperatura no Ollama.",
            "categoria": "estudo_ia",
            "urgencia": "baixa",
        },
        {
            "id": 2,
            "ambiguo": True,
            "texto": "O relatorio do Power BI abriu vazio hoje cedo.",
            "categoria": "infra_dados",
            "urgencia": "alta",
        },
    ]
    slm_calls = {"count": 0}

    def fake_ollama(model, messages, use_schema, num_ctx=4096):
        slm_calls["count"] += 1
        return json.dumps(
            {
                "justificativa_curta": "Falha em relatorio de BI indica infra de dados.",
                "categoria": "infra_dados",
                "urgencia": "alta",
                "requer_acao_humana": True,
            }
        )

    monkeypatch.setattr(cascade_router, "call_ollama_chat", fake_ollama)

    # Act
    report = cascade_router.run_cascade_router(items, model="qwen2.5:3b", keep_rule_urgency=False)

    # Assert
    assert slm_calls["count"] == 1
    assert report["routed_to_rule"] == 1
    assert report["routed_to_slm"] == 1
    assert report["valid_json_pct"] == 100.0
    assert report["ambiguous_cat_accuracy"] == 1.0
