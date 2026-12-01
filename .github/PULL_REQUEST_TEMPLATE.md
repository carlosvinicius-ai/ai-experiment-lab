## Resumo
Descreva o objetivo técnico ou experimental deste Pull Request e vincule a Issue relacionada (ex.: `Closes #1`).

## Tipo de Alteração
- [ ] `feat`: Nova funcionalidade ou script do laboratório
- [ ] `exp`: Novo experimento, benchmark ou notebook de análise
- [ ] `fix`: Correção de bug ou segurança
- [ ] `docs`: Documentação, `README.md`, Model/Benchmark/Data Card
- [ ] `chore` / `refactor`: Dependências, CI/CD, governança ou refatoração

## Evidências & Reprodutibilidade (se aplicável)
- **Modelo / Hardware**: *(ex.: `qwen2.5:3b`, `100% GPU`, `num_ctx=2048`)*
- **Métricas principais**: *(ex.: `TTFT`, `TPS`, `p50`, `p95`, `Macro-F1`)*

## Checklist Obrigatório
- [ ] Alteração feita em branch dedicada (sem commit direto na `main`)
- [ ] `ruff check src tests` e `ruff format --check src tests` passando localmente
- [ ] `pytest -q` passando localmente (com novos testes quando aplicável)
- [ ] Nenhum segredo, caminho local pessoal ou arquivo proibido incluído (`.env`, `.db`, `.gguf`, `reports/`)
- [ ] `README.md`, `.env.example` ou `requirements.txt` atualizados se houve mudança de interface ou dependência
