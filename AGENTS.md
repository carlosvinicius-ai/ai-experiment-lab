# AGENTS.md — Instruções para Agentes de IA (`ai-experiment-lab`)

> "README para máquinas": este arquivo define regras executáveis, comandos exatos e limites de segurança para qualquer agente de IA (Antigravity, Claude Code, Codex, Cursor, GitHub Copilot, Gemini CLI) atuando neste repositório.

## Stack & Ambiente
- **Python**: `3.12` em ambiente virtual local (`.venv`).
- **Bibliotecas principais**: `pydantic` v2, `pydantic-settings`, `httpx`, `psutil`, `sqlite3` (stdlib), `pandas`, `matplotlib`, `seaborn`.
- **Qualidade & Testes**: `ruff` (lint + formatação) e `pytest` (testes unitários determinísticos).
- **Inferência local**: API REST do Ollama (`OLLAMA_URL` configurada via `.env`).

## Comandos Executáveis
- Ativar ambiente virtual (Windows PowerShell): `.\.venv\Scripts\Activate.ps1`
- Instalar dependências: `pip install -r requirements.txt`
- Verificar lint: `ruff check src tests`
- Verificar formatação: `ruff format --check src tests`
- Formatar automaticamente: `ruff format src tests`
- Rodar testes unitários (sem precisar do Ollama rodando): `pytest -q`
- Inicializar banco SQLite: `python src/db_init.py`
- Exportar painel Markdown local: `python src/export_obsidian.py`

## Padrões de Código (Bom vs. Ruim)
- **Configuração e caminhos**:
  - ✅ **Bom**: importar `settings` de `src/settings.py` (carregado via `.env` com `pydantic-settings`).
  - ❌ **Ruim**: hardcodear caminhos locais (`D:\...`, `G:\...`, `C:\Users\...`) em código, testes, relatórios ou notebooks.
- **SQLite**:
  - ✅ **Bom**: usar as funções centralizadas de `src/db_repo.py` (`save_experiment`, `save_benchmark`, `save_hardware_run`) com queries parametrizadas (`VALUES (?, ?)`), `with sqlite3.connect(...) as conn:` e `CREATE TABLE IF NOT EXISTS`.
  - ❌ **Ruim**: duplicar blocos `INSERT INTO experiments` nos scripts, colocar SQL dentro de `src/settings.py` ou interpolar f-strings em SQL.
- **Observabilidade e Logs**:
  - ✅ **Bom**: usar sempre `logger = get_logger(__name__)` de `src/lab_logging.py` (`logger.info`, `logger.warning`, `logger.error`) para ter timestamps, níveis e saída em tempo real sem buffering.
  - ❌ **Ruim**: usar `print()` solto em scripts de execução, benchmarks ou pipelines (exceto prompts interativos de `input()`).
- **Testes**:
  - ✅ **Bom**: seguir o padrão **AAA (Arrange, Act, Assert)**, usar `tmp_path` do `pytest` para SQLite temporário e mockar chamadas HTTP ao Ollama (`monkeypatch`) para rodar no GitHub Actions sem GPU.
  - ❌ **Ruim**: depender de `D:\` ou de um servidor Ollama ativo para testes unitários no CI.

## Fronteiras (Boundaries)
- **Always**:
  - Trabalhar em uma branch dedicada (`feat/...`, `fix/...`, `exp/...`, `docs/...`, `chore/...`) e integrar na `main` exclusivamente via **Pull Request**.
  - Rodar `ruff check src tests`, `ruff format --check src tests` e `pytest -q` antes de concluir qualquer alteração de código.
  - Usar `logging` (`get_logger(__name__)` de `src/lab_logging.py`) em vez de `print()` nos scripts do laboratório.
  - Atualizar `requirements.txt` e `.env.example` sempre que adicionar novas bibliotecas ou variáveis de ambiente.
- **Ask First**:
  - Antes de alterar schemas existentes do banco SQLite (`src/db_init.py`), adicionar dependências pesadas ou modificar workflows de CI.
  - Antes de executar `git push`, criar tags/releases ou apagar branches remotas.
- **Never**:
  - Fazer commit ou push direto na branch `main`.
  - Versionar `.env`, bancos `.db`/`.sqlite`, modelos `.gguf`, `reports/`, `data/raw/`, chaves `.key`/`.pem` ou caminhos pessoais da máquina.
  - Fabricar ou estimar resultados de benchmark: toda métrica registrada deve vir de execução real salva no SQLite.
