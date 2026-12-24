# AGENTS.md — Contrato Arquitetural Vivo (`gguf-mlops-factory`)

> **Escopo:** Este arquivo define o contrato obrigatório de engenharia, arquitetura, governança e verificação para qualquer agente operando dentro do repositório `gguf-mlops-factory`.

---

## 1. Regras Invioláveis de Execução e Integridade

1. **ZERO DADOS SIMULADOS OU MOCKS FALSOS (Regra Absoluta):**
   - Nunca fabrique, resuma ou simule saídas de terminal, métricas de hardware, resultados de compilação ou execuções de testes.
   - Todo teste em `tests/` deve rodar contra telemetria real (`nvidia-smi`, `Get-CimInstance Win32_OperatingSystem`, volume `ReFS` em `V:\`), arquivos temporários reais (`tmp_path`), hashes `SHA-256` reais e entrypoints reais da CLI (`gguf-mlops-factory`).
   - Sempre exiba o output literal do terminal quando solicitado a validar comandos.

2. **Resolução Dinâmica e Zero Caminhos Fixos:**
   - Resolva a raiz do workspace dinamicamente via `$PWD` (`(Get-Location).Path`) no PowerShell, `Path.cwd()` / `GGUF_FACTORY_ROOT` no Python e `${workspaceFolder}` nas configurações de `.vscode/`.
   - É estritamente proibido gravar caminhos absolutos (`C:\...` ou `V:\...`) dentro de `src/` ou `tests/`.
   - Nunca crie arquivos ou pastas fora da raiz do projeto (`V:\projects\gguf-mlops-factory\`).

3. **Zero Docker e Zero Poluição Global:**
   - Nunca gere `Dockerfile` ou `docker-compose.yml`; toda execução ocorre nativamente no **Windows 11 Pro (Build 26300 / 26H2)** sobre **Dev Drive `V:` (`ReFS`)**.
   - Nunca instale pacotes no Python global (`C:\Program Files\Python315\`). Utilize exclusivamente `uv` (`uv sync`, `uv add`, `uv run`) dentro do `.venv` isolado do projeto.

4. **Guarda de Recursos de Hardware (Desktop Alvo):**
   - **CPU:** AMD Ryzen 7 5700X (8 Núcleos / 16 Threads — usar `-t 14` a `-t 16` em cargas nativas).
   - **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM, arquitetura Ampere `sm_86`, CUDA Toolkit v13.5).
   - **RAM:** 16 GB DDR4 — exigir `>= 8.0 GB` de memória física livre (`ResourceConstraintError`) antes de executar builds C++/CUDA pesados, conversões `BF16` ou geração de `imatrix`.

---

## 2. Arquitetura Canônica (`src-layout` — PEP 621 / PEP 735)

```text
gguf-mlops-factory/
├── .github/
│   └── skills/                        # Habilidades destiladas automaticamente (SKILL.md)
├── evals/
│   └── benchmarks.json                # Histórico empírico real (pp/tg tok/s) do llama-bench
├── src/
│   └── gguf_mlops_factory/
│       ├── __init__.py
│       ├── core/                      # Camada base imutável (zero acoplamento externo)
│       │   ├── __init__.py
│       │   ├── config.py              # Settings(BaseSettings) + resolução dinâmica GGUF_FACTORY_ROOT
│       │   ├── exceptions.py          # AppError, ResourceConstraintError, AdapterError, PipelineError
│       │   ├── interfaces.py          # Contratos plugáveis via typing.Protocol e TypedDict
│       │   └── logging.py             # Observabilidade estruturada com structlog
│       ├── adapters/                  # Conectores externos isolados
│       │   ├── __init__.py
│       │   ├── telemetry.py           # Leitura real via nvidia-smi + Windows CIM RAM + guard >= 8 GB
│       │   ├── llama_cpp.py           # Build CMake/CUDA (sm_86) + wrappers llama.cpp 1.2.0-dev
│       │   └── hf_hub.py              # Download/Upload acelerado (HF_HUB_ENABLE_HF_TRANSFER=1) + SHA-256
│       ├── features/                  # Casos de uso do pipeline de 7 estágios
│       │   ├── __init__.py
│       │   ├── preflight.py           # Estágio 1: Auditoria de RTX 3060, RAM livre, toolchain e ReFS V:\
│       │   ├── acquisition.py         # Estágio 2: Download de pesos HF + projetores multimodais (mmproj)
│       │   ├── conversion.py          # Estágio 3: Conversão HF safetensors -> GGUF BF16 (+ mmproj)
│       │   ├── calibration.py         # Estágio 4: Corpus cirúrgico (texto, código, raciocínio e âncoras)
│       │   ├── imatrix.py             # Estágio 5: Matriz de importância (.imatrix) ajustada à VRAM livre
│       │   ├── quantizer.py           # Estágio 6: Quantização multi-bit (Q4_K_M, Q5_K_M, Q6_K, Q8_0, IQ4_XS)
│       │   ├── publisher.py           # Estágio 7: Empacotamento portável, SHA256SUMS.json e publicação
│       │   └── orchestrator.py        # Máquina de estados sequencial com checkpoints e retomada
│       ├── evolution/                 # Ciclo contínuo de auto-auditoria e melhoria
│       │   ├── __init__.py
│       │   ├── benchmark.py           # Execução real do llama-bench (d=0, 4096, 16384) e detector de regressão
│       │   └── distiller.py           # Destilação de falhas e lições para AGENTS.md e .github/skills/
│       ├── cli.py                     # Interface de linha de comando (Typer + Rich)
│       └── main.py                    # Entrypoint principal exposto via [project.scripts]
├── tests/                             # Espelha src/ — suíte de testes unitários e reais (15/15 passing)
│   ├── adapters/
│   │   ├── test_telemetry_real.py
│   │   └── test_llama_cpp_and_hub_real.py
│   ├── features/
│   │   └── test_pipeline_real.py
│   └── cli/
│       └── test_cli_real.py
├── .env.example                       # Contrato público documentado de variáveis de ambiente
├── .gitignore                         # Exclusões de .venv, .env, caches, external/, data/ e outputs/
├── AGENTS.md                          # Este contrato arquitetural vivo
├── pyproject.toml                     # Fonte única (PEP 621 / PEP 735): deps, ruff, mypy, pytest, poe
└── README.md                          # Documentação técnica e guia operacional
```

---

## 3. Padrões de Código, Imports e CLI

- **Imports Explícitos de Pacote:** Dentro de `src/gguf_mlops_factory/` e `tests/`, utilize sempre imports absolutos do pacote (`from gguf_mlops_factory.core...`, `from gguf_mlops_factory.adapters...`, `from gguf_mlops_factory.features...`). Nunca use `from src.gguf_mlops_factory...` nem imports relativos quebrados entre subpacotes irmãos.
- **Tipagem Estrita (`mypy --strict`):** Todas as funções, métodos, fixtures e retornos devem possuir anotações completas de tipos (`-> None`, `TypedDict`, `Protocol`, `pathlib.Path`).
- **Observabilidade:** Nunca utilize `print()` em `core/`, `adapters/`, `features/` ou `evolution/`. Use `structlog` para eventos estruturados e `rich.console.Console` exclusivamente na camada `cli.py`.
- **Comandos Oficiais da CLI (`gguf-mlops-factory`):**
  - `uv run gguf-mlops-factory preflight` (ou `--no-enforce-ram-guard`)
  - `uv run gguf-mlops-factory build-toolchain` (ou `--force`)
  - `uv run gguf-mlops-factory run --repo-id <org/model> --slug <Model-Name>`
  - `uv run gguf-mlops-factory bench --model <path.gguf> --name <Model-Name> --quant-type <Q4_K_M>`
  - `uv run gguf-mlops-factory serve` (modo roteador com `--models-autoload`, `--models-memory-margin 512`, `--port 0`, `-c 0`, `-fit on`, `-fa on`, `-ctk q8_0 -ctv q8_0`, `-np -1`, `--spec-type ngram-mod`, `-cdisk data/prompt-cache`)

---

## 4. Fluxo de Auto-Evolução e Destilação

- Sempre que o motor nativo (`ggml-org/llama.cpp` 1.2.0-dev, commit `47bde17`) for recompilado ou um modelo quantizado for produzido, execute `llama-bench` com `-ngl -1 -fa on -ctk q8_0 -ctv q8_0` nas profundidades `-d 0`, `-d 4096` e `-d 16384` e persista `pp` e `tg` (tok/s) em `evals/benchmarks.json`.
- **Lição destilada (`draft-mtp` em modo roteador):** Em `llama.cpp 1.2.0-dev` (`47bde17`), `--spec-type draft-mtp,ngram-mod` aborta o carregamento (`exit status 1`) em modelos sem camadas MTP nativas (ex.: `Qwen2.5-3B-Instruct`). O padrão do modo roteador deve permanecer `spec_type="ngram-mod"`, ativando `draft-mtp` apenas explicitamente em modelos compatíveis.
- **Lição destilada (`-c 0` com `-fit on`):** `--ctx-size 0` solicita o contexto nativo do modelo (`n_ctx_train`), mas com `-fit on` o `llama-server` pode reduzir automaticamente até `--fit-ctx` (`4096`) para respeitar `--fit-target` (`512` MiB) na RTX 3060.
- Qualquer regressão de vazão (`> 5%`), falha de compilação CUDA ou erro recorrente deve ser registrado pelo módulo `evolution/distiller.py` como regra preventiva neste `AGENTS.md` ou como skill modular em `.github/skills/<nome>/SKILL.md`.

---

## 5. Gate Obrigatório de Conclusão (Definition of Done)

Nenhuma tarefa é considerada concluída até que o gate completo execute no terminal real dentro de `$PWD` com **código de saída `0`**:

```powershell
uv run poe check
```
