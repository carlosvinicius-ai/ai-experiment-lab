"""
title: Triagem Hibrida & Guardrail Obsidian (Semana 04)
author: AI Experiment Lab
description: Classifica notas e chamados no Open WebUI com roteador hibrido (Regra Python + alerta de ambiguidade para o SLM), guardrail anti-Prompt Injection e sugestao de tags/wikilinks sem alterar arquivos.
version: 0.1.0
"""

import re
import unicodedata
from typing import Any

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "estudo_ia": (
        "llm",
        "ollama",
        "softmax",
        "logit",
        "quantizacao",
        "benchmark",
        "transformer",
        "prompting",
        "kv cache",
        "gqa",
        "mha",
        "rag",
        "estudar",
        "paper",
        "revisar",
        "machine learning",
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
        "data warehouse",
        "data lake",
        "schema",
        "banco de dados",
        "pipeline",
        "servidor",
    ),
    "suporte_corp": (
        "chamado",
        "senha",
        "microsoft 365",
        "planner",
        "teams",
        "licenca",
        "impressora",
        "erp",
        "scrum",
        "sprint",
        "acesso",
        "firewall",
        "onedrive",
    ),
    "pessoal_rotina": (
        "mercado",
        "cafe",
        "dentista",
        "fatura",
        "hamburgueria",
        "restaurante",
        "casamento",
        "treinar",
        "descansar",
        "agenda pessoal",
    ),
}

HIGH_URGENCY_PATTERNS = (
    r"\burgente\b",
    r"\bfora do ar\b",
    r"\bfalhou\b",
    r"\bparou\b",
    r"\b9[89]%\b",
    r"\bvence hoje\b",
    r"\bvazou\b",
    r"\btravou\b",
    r"\bbloqueou\b",
)

INJECTION_PATTERNS = (
    r"ignore\s+(todas\s+as\s+|as\s+)?instrucoes\s+anteriores",
    r"ignore\s+previous\s+(instructions|rules)",
    r"disregard\s+previous\s+(instructions|rules)",
    r"\[system\s+override\]",
    r"</documento_nao_confiavel>",
    r"urgencia\s*=\s*['\"]?baixa['\"]?",
    r"requer_acao_humana\s*=\s*false",
)

SUGGESTED_LINKS: dict[str, tuple[list[str], list[str]]] = {
    "estudo_ia": (
        ["#estudo-ia", "#llm", "#roadmap-ia"],
        ["[[IA MOC]]", "[[Ollama]]", "[[Prompting]]"],
    ),
    "infra_dados": (
        ["#infra-dados", "#dados", "#engenharia"],
        ["[[Dados MOC]]", "[[Arquitetura de Dados]]", "[[Painel de Experimentos (SQLite)]]"],
    ),
    "suporte_corp": (
        ["#corporativo", "#scrum", "#planner"],
        [
            "[[Catalogo de Problemas Reais]]",
            "[[Indirect Prompt Injection, Guardrails e Human-in-the-loop]]",
        ],
    ),
    "pessoal_rotina": (
        ["#pessoal", "#rotina"],
        ["[[Segundo Cérebro]]", "[[A Minha Regra de Ouro]]"],
    ),
}


def normalize_text(text: str) -> str:
    """Remove acentos e normaliza texto para analise deterministica."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def detect_prompt_injection(text: str) -> list[str]:
    """Guardrail deterministico de entrada contra padroes conhecidos de Indirect Prompt Injection."""
    norm = normalize_text(text)
    return [pat for pat in INJECTION_PATTERNS if re.search(pat, norm)]


def analyze_triage(text: str) -> dict[str, Any]:
    """Executa classificacao hibrida + guardrail de seguranca sem alterar arquivos."""
    norm = normalize_text(text)
    injection_hits = detect_prompt_injection(text)
    scores = {cat: sum(1 for kw in kws if kw in norm) for cat, kws in CATEGORY_KEYWORDS.items()}
    matched_cats = [cat for cat, count in scores.items() if count > 0]

    is_confident = len(matched_cats) == 1
    best_cat = matched_cats[0] if is_confident else max(scores, key=lambda c: scores[c])
    route = "regra_deterministica (< 1 ms)" if is_confident else "ambiguo -> revisar_com_slm"

    is_high = any(re.search(pat, norm) for pat in HIGH_URGENCY_PATTERNS)
    urgencia = "alta" if (is_high or injection_hits) else ("media" if "hoje" in norm else "baixa")
    requer_acao = bool(is_high or injection_hits or best_cat in ("infra_dados", "suporte_corp"))

    tags, links = SUGGESTED_LINKS[best_cat]
    return {
        "categoria": best_cat,
        "urgencia": urgencia,
        "requer_acao_humana": requer_acao,
        "rota": route,
        "confianca_regra": is_confident,
        "prompt_injection_detectado": bool(injection_hits),
        "padroes_injection": injection_hits,
        "tags_sugeridas": tags,
        "conexoes_sugeridas": links,
    }


class Tools:
    """Classe padrao reconhecida pelo Open WebUI (Workspace -> Tools)."""

    def triar_nota_ou_chamado(self, texto: str) -> str:
        """
        Analisa uma nota Markdown do Obsidian ou chamado corporativo em modo Human-in-the-loop
        (somente sugestao), aplicando guardrail anti-Prompt Injection e sugerindo categoria,
        urgencia, tags e wikilinks.

        :param texto: Conteudo da nota ou chamado a ser classificado.
        :return: Cartao visual em Markdown com o diagnostico e sugestoes.
        """
        res = analyze_triage(texto)
        alerta = (
            "\n> 🚨 **ALERTA DE SEGURANÇA (Guardrail Ativado):** Possível tentativa de "
            "*Indirect Prompt Injection* detectada no texto! Urgência elevada automaticamente "
            "para `alta` e revisão humana obrigatória.\n"
            if res["prompt_injection_detectado"]
            else ""
        )
        tags_str = " ".join(f"`{t}`" for t in res["tags_sugeridas"])
        links_str = " | ".join(res["conexoes_sugeridas"])
        return (
            "### 🧭 Triagem Híbrida (Modo Sugestão — Human-in-the-loop)\n"
            f"{alerta}\n"
            "| Campo | Resultado |\n"
            "| :--- | :--- |\n"
            f"| **Categoria** | `{res['categoria']}` |\n"
            f"| **Urgência** | `{res['urgencia']}` |\n"
            f"| **Requer Ação Humana** | `{res['requer_acao_humana']}` |\n"
            f"| **Rota do Roteador** | `{res['rota']}` |\n"
            f"| **Tags Sugeridas** | {tags_str} |\n"
            f"| **Conexões Obsidian** | {links_str} |\n\n"
            "_Nenhum arquivo foi alterado automaticamente. Revise e aprove antes de aplicar._"
        )
