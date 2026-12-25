# AGENTS.md — Contrato Arquitetural Vivo (`gguf-mlops-factory`)

> **Escopo:** Este arquivo define o contrato obrigatório de engenharia, arquitetura, governança e verificação para qualquer agente operando dentro do repositório `gguf-mlops-factory`.

---

## 1. Regras Invioláveis de Execução e Integridade

1. **ZERO DADOS SIMULADOS OU MOCKS FALSOS (Regra Absoluta):**
   - Nunca fabrique, resuma ou simule saídas de terminal, métricas de hardware, resultados de compilação ou execuções de testes.
   - Sempre exiba o output literal do terminal quando solicitado a validar comandos.

2. **Resolução Dinâmica e Zero Caminhos Fixos:**
   - Resolva a raiz do workspace dinamicamente via `$PWD` (`(Get-Location).Path`) no PowerShell, `Path.cwd()` / `GGUF_FACTORY_ROOT` no Python e `${workspaceFolder}` nas configurações de `.vscode/`.
   - É estritamente proibido gravar caminhos absolutos (`C:\...` ou `V:\...`) dentro de `src/` ou `tests/`.

3. **Zero Docker e Zero Poluição Global:**
   - Toda execução ocorre nativamente no **Windows 11 Pro (Build 26300 / 26H2)** sobre **Dev Drive `V:` (`ReFS`)**.
   - Utilize exclusivamente `uv` (`uv sync`, `uv add`, `uv run`) dentro do `.venv` isolado do projeto.

4. **Guarda de Recursos de Hardware (Desktop Alvo):**
   - **CPU:** AMD Ryzen 7 5700X (8 Núcleos / 16 Threads — usar `-t 14` a `-t 16`).
   - **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM, arquitetura Ampere `sm_86`).
   - **RAM:** 16 GB DDR4 — exigir `>= 8.0 GB` livres (`ResourceConstraintError`), manter `--use-temp-file` na conversão e `--max-buffer-size 4096` na quantização.

---

## 2. Arquitetura Canônica (`src-layout` — PEP 621 / PEP 735)

```text
gguf-mlops-factory/
├── .github/workflows/ci.yml           # CI: ruff check, mypy --strict, pytest -m "not hardware"
├── evals/
│   ├── benchmarks.json                # Histórico empírico real (pp/tg tok/s) do llama-bench
│   └── quality.json                   # Histórico empírico real (PPL, Mean KLD, Same Top-P %)
├── src/
│   └── gguf_mlops_factory/
│       ├── core/                      # config.py, contracts.py, exceptions.py, fs.py, interfaces.py, logging.py
│       ├── adapters/                  # telemetry.py, llama_cpp/ (Papéis 1-5), hf_hub.py
│       ├── features/                  # preflight, acquisition, conversion, calibration,
│       │                              # imatrix, quantizer, quality, publisher, orchestrator
│       ├── registry/                  # store.py (SQLite WAL v3), catalog.py, ingestion.py
│       ├── api/                       # server.py (HTTP control plane), jobs.py (ThreadPoolExecutor limitado)
│       ├── evolution/                 # benchmark.py, distiller.py
│       ├── cli.py                     # Typer + Rich (preflight, build-toolchain, run, bench, serve, serve-api, eval-quality, registry)
│       └── main.py
├── tests/                             # 65/65 passing (ruff + mypy --strict + pytest)
├── AGENTS.md
├── pyproject.toml
└── README.md
```

---

## 3. Os 5 Papéis Alinhados ao `llama.cpp 1.2.0-dev` (`47bde17`)

- **Papel 1 — Build (`ensure_built` / `build-toolchain`):**
  - Verifica os 5 binários (`llama-server`, `llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-bench`).
  - Atualização incremental via `git pull --ff-only` (`--update`), validação prévia de `nvcc` e `cl.exe` (MSVC/Ninja).
  - Flags: `-DGGML_NATIVE=ON -DGGML_CUDA_FA_QUANTS=f16,q8_0,q4_0 -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF`.
- **Papel 2 — Conversão (`convert_to_gguf` / `convert_mmproj` / `ConversionOptions`):**
  - `--use-temp-file` padrão (proteção de RAM 16 GB), além de `--fp8-as-q8`, `--fuse-qkv`, `--fuse-gate-up-exps`, `--target-model-dir`, `--sentence-transformers-dense-modules`, `--split-max-size`, `--metadata`, `--no-mtp`, `--no-ple`, `--remote` e `--dry-run`.
- **Papel 3 — Calibração (`compute_imatrix` / `generate_imatrix`):**
  - Formato GGUF moderno (`.imatrix.gguf`, `--output-format gguf`), `--parse-special` ativo por padrão (essencial para tags `<|im_start|>`, `<|im_end|>`, `<|eot_id|>` do `calibration.py`).
  - Suporta `--dkl-probe`, `--probe-chunks`, `--no-ppl`, `--chunks`, `--from-chunk`, `--output-frequency`, `--save-frequency`, `--in-file`, `--nextn` e `--show-statistics`.
- **Papel 4 — Quantização & Qualidade (`quantize` / `QuantRecipe` / `run_perplexity` / `eval-quality`):**
  - `SUPPORTED_QUANTS`: `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ3_XXS`, `IQ3_XS`, `IQ3_M`, `IQ4_NL`, `IQ4_XS`.
  - Suporta `--target-bpw`, `--target-size` (mutuamente exclusivos), `--target-scoring {auto,estimated,measured}`, `--target-exclude`, `--state-file` (`.bpw_state`), `--tensor-type`, `--tensor-type-file`, `--token-embedding-type`, `--output-tensor-type`, `--max-buffer-size 4096`, `--leave-output-tensor`, `--pure` e `--dry-run`.
  - Validação `eval-quality` com cache de logits (`--save-all-logits`) e comparação `--kl-divergence --kl-divergence-base` gravada em `evals/quality.json`.
- **Papel 5 — Serving & Benchmark (`run_bench` / `build_serve_command` / `serve`):**
  - `run_bench`: `-ngl -1 -fa on -ctk q8_0 -ctv q8_0 -t {CPU_THREADS} -o json`.
  - `serve`: modo roteador padrão (`--models-dir`, `--models-autoload`, `--models-memory-margin 512`), `--port 0`, `-c 0`, `-fit on --fit-target 512 --fit-ctx 4096`, `-fa on -ctk q8_0 -ctv q8_0 -np -1 --cors-origins localhost`, `--spec-type ngram-mod` e `-cdisk data/prompt-cache --cache-disk-max-size 4096`.

---

## 4. Lições Destiladas da Validação Real

- **`GGML_CUDA_FA_QUANTS` > `GGML_CUDA_FA_ALL_QUANTS`:** o booleano antigo foi depreciado; usar `f16,q8_0,q4_0` evita fallback silencioso de FlashAttention para CPU sem o custo de compilar todos os kernels.
- **`draft-mtp` em modo roteador:** em `1.2.0-dev` (`47bde17`), `--spec-type draft-mtp,ngram-mod` aborta o carregamento (`exit status 1`) em modelos sem camadas MTP (ex.: `Qwen2.5-3B-Instruct`). O padrão deve permanecer `ngram-mod`.
- **`-c 0` com `-fit on`:** solicita o contexto nativo do modelo (`n_ctx_train`), mas o `--fit` pode reduzir até `--fit-ctx` (`4096`) para respeitar `--fit-target` (`512` MiB) na RTX 3060.
- **Regex de `Same top p:` no `llama-perplexity`:** a saída real inclui incerteza (`Same top p: 98.235 ± 0.584 %`, ou mojibake `┬▒` no console Windows); usar `[^\n%]*%` para parsing robusto.
- **Caminho real do corpus de calibração:** `calibration.py` grava em `data/calibration/<slug>_calibration.txt`.
- **Gate real de qualidade (`Qwen2.5-3B-Instruct-Q8_0`):** `Mean KLD = 0.001272`, `Same Top-P = 98.235%` (`PASS`).

---

## 5. Gate Obrigatório de Conclusão (Definition of Done)

```powershell
uv run poe check
```