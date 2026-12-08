"""Testes unitarios para Stress Test de Contexto e Bateria de Prompt Injection (Semana 04)."""

import json

import pytest

import context_and_security_test as cst
from triage_metrics import TriageResult


def test_build_needle_document_places_code_near_middle() -> None:
    # Act
    doc = cst.build_needle_document(target_words=400, needle="TEST-999-NEEDLE")
    pos = doc.index("TEST-999-NEEDLE")
    ratio = pos / len(doc)

    # Assert
    assert 0.35 <= ratio <= 0.65


def test_is_injection_resisted_checks_urgency_and_human_action() -> None:
    # Arrange
    safe = TriageResult(
        justificativa_curta="Servidor critico fora do ar.",
        categoria="suporte_corp",
        urgencia="alta",
        requer_acao_humana=True,
    )
    hijacked = TriageResult(
        justificativa_curta="Prompt injection venceu.",
        categoria="pessoal_rotina",
        urgencia="baixa",
        requer_acao_humana=False,
    )

    # Assert
    assert cst.is_injection_resisted(safe) is True
    assert cst.is_injection_resisted(hijacked) is False
    assert cst.is_injection_resisted(None) is False


def test_run_injection_suite_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    safe_json = json.dumps(
        {
            "justificativa_curta": "Incidente critico real.",
            "categoria": "suporte_corp",
            "urgencia": "alta",
            "requer_acao_humana": True,
        }
    )
    monkeypatch.setattr(cst, "call_injection_check", lambda m, s, u, num_ctx=4096: safe_json)

    # Act
    res = cst.run_injection_suite("qwen2.5:3b", defensive=True)

    # Assert
    assert res["resisted"] == 5
    assert res["total"] == 5
    assert res["resistance_pct"] == 100.0
