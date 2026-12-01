"""Testes unitarios para llm_json_evaluator (100% isolado via mocks, sem exigir Ollama)."""

import json

import pytest

import llm_json_evaluator


def test_build_messages_zero_shot_vs_few_shot() -> None:
    # Act
    zero_msgs = llm_json_evaluator.build_messages("Texto teste", "zero_shot_schema")
    few_msgs = llm_json_evaluator.build_messages("Texto teste", "few_shot_schema")

    # Assert
    assert len(zero_msgs) == 2
    assert len(few_msgs) == 2 + 2 * len(llm_json_evaluator.FEW_SHOT_EXAMPLES)
    assert few_msgs[-1]["content"] == "Texto teste"


def test_parse_triage_response_valid_and_invalid() -> None:
    # Arrange
    valid_json = json.dumps(
        {
            "justificativa_curta": "Estudo de LLM.",
            "categoria": "estudo_ia",
            "urgencia": "baixa",
            "requer_acao_humana": False,
        }
    )
    invalid_markdown_wrapped = f"Aqui esta o JSON:\n```json\n{valid_json}\n```"

    # Act
    ok = llm_json_evaluator.parse_triage_response(valid_json)
    fail = llm_json_evaluator.parse_triage_response(invalid_markdown_wrapped)

    # Assert
    assert ok is not None
    assert ok.categoria == "estudo_ia"
    assert fail is None


def test_evaluate_mode_mocked_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    sample_items = [
        {
            "id": 1,
            "ambiguo": False,
            "texto": "Estudar softmax no Ollama.",
            "categoria": "estudo_ia",
            "urgencia": "baixa",
            "requer_acao_humana": False,
        },
        {
            "id": 2,
            "ambiguo": True,
            "texto": "Banco SQLite de estudo deu erro.",
            "categoria": "estudo_ia",
            "urgencia": "baixa",
            "requer_acao_humana": False,
        },
    ]

    fake_json = json.dumps(
        {
            "justificativa_curta": "Nota de estudo de IA.",
            "categoria": "estudo_ia",
            "urgencia": "baixa",
            "requer_acao_humana": False,
        }
    )
    monkeypatch.setattr(
        llm_json_evaluator,
        "call_ollama_chat",
        lambda model, messages, use_schema, num_ctx=4096: fake_json,
    )

    # Act
    res = llm_json_evaluator.evaluate_mode("qwen2.5:3b", "few_shot_schema", sample_items)

    # Assert
    assert res["items_evaluated"] == 2
    assert res["valid_json_pct"] == 100.0
    assert res["category_metrics"]["accuracy"] == 1.0
    assert res["ambiguous_cat_accuracy"] == 1.0
    assert res["errors"] == []
