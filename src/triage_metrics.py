"""Schema Pydantic compartilhado e calculo de metricas de classificacao multiclasse."""

from typing import Literal

from pydantic import BaseModel, Field

CATEGORIES: tuple[str, ...] = (
    "estudo_ia",
    "infra_dados",
    "suporte_corp",
    "pessoal_rotina",
)
URGENCIES: tuple[str, ...] = ("baixa", "media", "alta")


class TriageResult(BaseModel):
    """Contrato estruturado de saida para triagem de notas e demandas corporativas."""

    justificativa_curta: str = Field(
        description="Explique em 1 frase curta qual evidencia do texto define a categoria e a urgencia."
    )
    categoria: Literal["estudo_ia", "infra_dados", "suporte_corp", "pessoal_rotina"] = Field(
        description="Categoria principal do texto: estudo_ia, infra_dados, suporte_corp ou pessoal_rotina."
    )
    urgencia: Literal["baixa", "media", "alta"] = Field(
        description="'alta' para falhas criticas/prazos de hoje/bloqueios; 'media' para demandas ativas; 'baixa' para estudo/rotina sem pressa."
    )
    requer_acao_humana: bool = Field(
        description="True se exigir acao ou decisao pratica; False se for apenas anotacao ou registro informativo."
    )


def compute_classification_metrics(
    y_true: list[str], y_pred: list[str], labels: tuple[str, ...]
) -> dict:
    """Calcula Acuracia, Precision, Recall, F1 por classe, Macro-F1 e Matriz de Confusao."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true e y_pred devem ter o mesmo tamanho e nao podem ser vazios.")

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true)

    per_class: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        f1_scores.append(f1)

    confusion: dict[str, dict[str, int]] = {
        true_lbl: {pred_lbl: 0 for pred_lbl in labels} for true_lbl in labels
    }
    for t, p in zip(y_true, y_pred):
        if t in confusion and p in confusion[t]:
            confusion[t][p] += 1

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }
