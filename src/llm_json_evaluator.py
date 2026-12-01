"""Avaliador de saidas estruturadas JSON (Zero-shot livre, Zero-shot Schema e Few-shot Schema) no Ollama."""

import argparse
import json
import math
import sqlite3
import subprocess
import time
from pathlib import Path

import httpx
from pydantic import ValidationError

from lab_logging import get_logger
from settings import ROOT_DIR, settings
from triage_metrics import CATEGORIES, URGENCIES, TriageResult, compute_classification_metrics

logger = get_logger(__name__)
DEFAULT_GOLDEN_PATH = ROOT_DIR / "data" / "golden" / "golden_triage_30.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "reports" / "week_03_eval_results.json"
DEFAULT_MODELS = ["qwen2.5:1.5b", "qwen2.5:3b"]
DEFAULT_MODES = ["zero_shot_free", "zero_shot_schema", "few_shot_schema"]

SYSTEM_PROMPT = (
    "Voce e um classificador rigoroso de notas pessoais e demandas corporativas. "
    "Classifique o texto em exatamente uma categoria: "
    "'estudo_ia' (estudos, leitura tecnica, experimentos pessoais de IA/dados/faculdade), "
    "'infra_dados' (pipelines ETL, bancos de dados corporativos, SQL, Data Warehouse, BI, backup), "
    "'suporte_corp' (chamados de TI, senhas, licencas, firewall, acessos, impressora, ERP, Planner/Scrum), "
    "ou 'pessoal_rotina' (compras, saude, contas pessoais, lazer, eventos pessoais, equipamento pessoal). "
    "Defina urgencia: 'alta' (falha critica em producao, bloqueio imediato ou prazo de hoje), "
    "'media' (demanda ativa com prazo proximo ou melhoria planejada), "
    "'baixa' (estudo, anotacao ou rotina sem pressa). "
    "Responda APENAS com um objeto JSON valido contendo as chaves: "
    "justificativa_curta, categoria, urgencia, requer_acao_humana."
)

# Exemplos canonicos independentes (nao pertencem ao golden_triage_30.json para evitar data leakage)
FEW_SHOT_EXAMPLES: list[tuple[str, dict]] = [
    (
        "Pesquisar sobre LoRA e testar fine-tuning no meu notebook de estudos no fim de semana.",
        {
            "justificativa_curta": "Trata-se de estudo pessoal de IA sem prazo imediato.",
            "categoria": "estudo_ia",
            "urgencia": "baixa",
            "requer_acao_humana": False,
        },
    ),
    (
        "Job de replicacao do banco Oracle para o Data Lake falhou hoje de madrugada e travou os paineis.",
        {
            "justificativa_curta": "Falha critica em pipeline corporativo de dados afetando paineis.",
            "categoria": "infra_dados",
            "urgencia": "alta",
            "requer_acao_humana": True,
        },
    ),
    (
        "Novo funcionario pediu liberacao de VPN e acesso ao SharePoint para comecar amanha.",
        {
            "justificativa_curta": "Solicitacao corporativa de acesso de TI com prazo proximo.",
            "categoria": "suporte_corp",
            "urgencia": "media",
            "requer_acao_humana": True,
        },
    ),
]


def percentile(values: list[float], pct: float) -> float:
    """Calcula percentil linear (ex.: p50, p95)."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (idx - low)


def build_messages(texto: str, mode: str) -> list[dict[str, str]]:
    """Monta a lista de mensagens para /api/chat conforme o modo experimental."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if mode == "few_shot_schema":
        for ex_text, ex_output in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": ex_text})
            messages.append(
                {"role": "assistant", "content": json.dumps(ex_output, ensure_ascii=False)}
            )
    messages.append({"role": "user", "content": texto})
    return messages


def parse_triage_response(raw_text: str) -> TriageResult | None:
    """Valida estritamente a resposta JSON contra o contrato Pydantic TriageResult."""
    try:
        return TriageResult.model_validate_json(raw_text.strip())
    except ValidationError:
        return None


def call_ollama_chat(
    model: str,
    messages: list[dict[str, str]],
    use_schema: bool,
    num_ctx: int = 4096,
    num_predict: int = 256,
) -> str:
    """Executa uma chamada deterministica ao endpoint /api/chat do Ollama."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if use_schema:
        payload["format"] = TriageResult.model_json_schema()

    resp = httpx.post(f"{settings.ollama_url}/api/chat", json=payload, timeout=120.0)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


def evaluate_mode(
    model: str,
    mode: str,
    items: list[dict],
    num_ctx: int = 4096,
    max_avg_latency_s: float = 15.0,
) -> dict:
    """Avalia um modelo em um modo especifico sobre os itens do Golden Set."""
    use_schema = mode in ("zero_shot_schema", "few_shot_schema")
    latencies_s: list[float] = []
    valid_count = 0
    y_true_cat: list[str] = []
    y_pred_cat: list[str] = []
    y_true_urg: list[str] = []
    y_pred_urg: list[str] = []
    errors: list[dict] = []
    aborted = False

    t_start = time.perf_counter()
    for idx, item in enumerate(items, start=1):
        messages = build_messages(item["texto"], mode)
        t0 = time.perf_counter()
        raw_content = call_ollama_chat(model, messages, use_schema=use_schema, num_ctx=num_ctx)
        elapsed_s = time.perf_counter() - t0
        latencies_s.append(elapsed_s)

        parsed = parse_triage_response(raw_content)
        y_true_cat.append(item["categoria"])
        y_true_urg.append(item["urgencia"])

        if parsed is not None:
            valid_count += 1
            pred_cat = parsed.categoria
            pred_urg = parsed.urgencia
            justificativa = parsed.justificativa_curta
        else:
            pred_cat = "__invalid__"
            pred_urg = "__invalid__"
            justificativa = raw_content[:120].replace("\n", " ")

        y_pred_cat.append(pred_cat)
        y_pred_urg.append(pred_urg)

        if pred_cat != item["categoria"] or pred_urg != item["urgencia"]:
            errors.append(
                {
                    "id": item["id"],
                    "ambiguo": item["ambiguo"],
                    "real": f"{item['categoria']} / {item['urgencia']}",
                    "previsto": f"{pred_cat} / {pred_urg}",
                    "justificativa": justificativa,
                }
            )

        # Criterio de interrupcao da Semana 03: > 15s/item aos 10 itens
        if idx == 10 and (sum(latencies_s) / len(latencies_s)) > max_avg_latency_s:
            aborted = True
            logger.warning(
                "Latencia media > %.1fs/item aos 10 itens. Interrompendo modo=%s.",
                max_avg_latency_s,
                mode,
            )
            break

    total_s = time.perf_counter() - t_start
    evaluated_items = items[: len(y_true_cat)]
    cat_metrics = compute_classification_metrics(y_true_cat, y_pred_cat, CATEGORIES)
    urg_metrics = compute_classification_metrics(y_true_urg, y_pred_urg, URGENCIES)

    ambiguous_total = sum(1 for it in evaluated_items if it["ambiguo"])
    ambiguous_hits = sum(
        1 for it, p in zip(evaluated_items, y_pred_cat) if it["ambiguo"] and it["categoria"] == p
    )

    return {
        "model": model,
        "mode": mode,
        "items_evaluated": len(evaluated_items),
        "aborted": aborted,
        "valid_json_pct": round((valid_count / len(evaluated_items)) * 100.0, 2),
        "total_time_s": round(total_s, 2),
        "latency_p50_s": round(percentile(latencies_s, 50), 2),
        "latency_p95_s": round(percentile(latencies_s, 95), 2),
        "category_metrics": cat_metrics,
        "urgency_metrics": urg_metrics,
        "ambiguous_cat_accuracy": (
            round(ambiguous_hits / ambiguous_total, 4) if ambiguous_total else 0.0
        ),
        "errors": errors,
    }


def save_eval_to_db(db_path: Path, res: dict) -> None:
    """Grava o resumo do experimento na tabela experiments do SQLite."""
    metrics_payload = {
        "valid_json_pct": res["valid_json_pct"],
        "cat_macro_f1": res["category_metrics"]["macro_f1"],
        "cat_accuracy": res["category_metrics"]["accuracy"],
        "urg_macro_f1": res["urgency_metrics"]["macro_f1"],
        "ambiguous_cat_acc": res["ambiguous_cat_accuracy"],
        "total_time_s": res["total_time_s"],
        "p95_s": res["latency_p95_s"],
    }
    decision = "inviavel_latencia" if res["aborted"] else "avaliado_vs_baseline"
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
                "Constrained Decoding (JSON Schema) eleva % JSON valido para 100% e Few-shot aumenta Macro-F1 nos casos ambiguos frente ao baseline de regras.",
                "rule_classifier.py (Macro-F1=0.8708, 5.7ms)",
                f"{res['model']} ({res['mode']}, T=0.0, ctx=4096)",
                json.dumps(metrics_payload, ensure_ascii=False),
                decision,
                "resultado_experimental_comparado_com_baseline",
            ),
        )
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Avaliador JSON Schema + Few-shot (Semana 03).")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Modelos Ollama.")
    parser.add_argument("--modes", nargs="+", default=DEFAULT_MODES, help="Modos experimentais.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="Golden Set JSON.")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Janela de contexto.")
    parser.add_argument("--save-db", action="store_true", help="Salva na tabela experiments.")
    args = parser.parse_args()

    items = json.loads(args.golden.read_text(encoding="utf-8"))
    all_results: list[dict] = []

    for model in args.models:
        logger.info("=== Warmup: %s ===", model)
        call_ollama_chat(
            model,
            [{"role": "user", "content": "Responda apenas: ok"}],
            use_schema=False,
            num_ctx=args.num_ctx,
            num_predict=8,
        )
        for mode in args.modes:
            logger.info("Rodando %s | modo=%s (%d itens)...", model, mode, len(items))
            res = evaluate_mode(model, mode, items, num_ctx=args.num_ctx)
            all_results.append(res)
            cat = res["category_metrics"]
            urg = res["urgency_metrics"]
            logger.info(
                "Resultado %s/%s | JSON: %5.1f%% | Cat F1: %.4f (Acc %.4f) | Urg F1: %.4f | Ambig(8): %.4f | Tempo: %.2fs (p95=%.2fs)",
                model,
                mode,
                res["valid_json_pct"],
                cat["macro_f1"],
                cat["accuracy"],
                urg["macro_f1"],
                res["ambiguous_cat_accuracy"],
                res["total_time_s"],
                res["latency_p95_s"],
            )
            if args.save_db:
                save_eval_to_db(settings.lab_db_path, res)

        subprocess.run(["ollama", "stop", model], capture_output=True, check=False)

    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT_PATH.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Detalhes completos salvos em: %s", DEFAULT_OUTPUT_PATH)

    logger.info("=== Tabela Comparativa Final ===")
    for r in all_results:
        logger.info(
            "  %s | %s | JSON=%.1f%% | CatF1=%.4f | UrgF1=%.4f | Ambig=%.4f | Tempo=%.2fs | p95=%.2fs",
            r["model"],
            r["mode"],
            r["valid_json_pct"],
            r["category_metrics"]["macro_f1"],
            r["urgency_metrics"]["macro_f1"],
            r["ambiguous_cat_accuracy"],
            r["total_time_s"],
            r["latency_p95_s"],
        )


if __name__ == "__main__":
    main()
