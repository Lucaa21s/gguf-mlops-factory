# gguf-mlops-factory

Fábrica MLOps nativa em **Windows 11 + CUDA (`sm_86`)** para conversão, calibração cirúrgica com matriz de importância (`imatrix`), quantização multi-bit (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`), empacotamento verificável (`SHA-256`), benchmark empírico e serving em modo roteador com **`ggml-org/llama.cpp` 1.2.0-dev (`47bde17`)**.

---

## Requisitos de Ambiente

- **Sistema Operacional:** Windows 11 Pro (Build 26300 / 26H2) sobre Dev Drive `ReFS` (`V:\`).
- **Python & Gerenciador:** Python 3.13+ gerenciado exclusivamente via `uv` (`src-layout`, PEP 621 / PEP 735).
- **Hardware Alvo:**
  - **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM, arquitetura Ampere `sm_86`) + CUDA Toolkit.
  - **CPU / RAM:** AMD Ryzen 7 5700X (16 threads) + 16 GB RAM (guarda de segurança padrão: `>= 8.0 GB` livres).
- **Ferramentas Nativas:** `git`, `cmake` e compilador MSVC (`cl.exe` / `nvcc.exe`) disponíveis no ambiente.

---

## Configuração Inicial

1. Copie `.env.example` para `.env` na raiz do repositório e preencha seu `HF_TOKEN` (caso publique ou baixe modelos privados):
   ```powershell
   Copy-Item .env.example .env
   ```

2. Sincronize o ambiente virtual isolado (`.venv`) com `uv`:
   ```powershell
   uv sync
   ```

3. Valide o gate completo de qualidade (`ruff`, `mypy --strict` e `pytest`):
   ```powershell
   uv run poe check
   ```

---

## Comandos da CLI (`gguf-mlops-factory`)

### 1. Auditoria de Hardware e Toolchain (`preflight`)
Verifica telemetria real da GPU (`nvidia-smi`), memória física livre (`Win32_OperatingSystem`) e presença de `git` e `cmake`:
```powershell
uv run gguf-mlops-factory preflight
```
*(Para rodar sem bloquear quando a RAM livre estiver abaixo de 8.0 GB, utilize `--no-enforce-ram-guard`.)*

### 2. Compilação Nativa do `llama.cpp` com CUDA (`build-toolchain`)
Clona `ggml-org/llama.cpp` em `external/llama.cpp` e compila os binários nativos (`llama-quantize.exe`, `llama-imatrix.exe`, `llama-bench.exe`, `llama-server.exe`) para `sm_86`:
```powershell
uv run gguf-mlops-factory build-toolchain
```

### 3. Execução Completa do Pipeline de 7 Estágios (`run`)
Executa aquisição, conversão para GGUF (`bf16` + `mmproj` automático em modelos multimodais), corpus de calibração, cálculo de `.imatrix`, quantização multi-bit e empacotamento `SHA256SUMS.json` com retomada automática por checkpoints:
```powershell
uv run gguf-mlops-factory run `
  --repo-id Qwen/Qwen2.5-3B-Instruct `
  --slug Qwen2.5-3B-Instruct `
  --quant Q4_K_M `
  --quant Q5_K_M `
  --quant Q8_0
```

### 4. Benchmark Empírico (`bench`)
Executa `llama-bench` com `-ngl -1 -fa on -ctk q8_0 -ctv q8_0` nas profundidades `-d 0`, `-d 4096` e `-d 16384` (espelhando produção) e registra `pp` e `tg` (tok/s) em `evals/benchmarks.json`:
```powershell
uv run gguf-mlops-factory bench `
  --model outputs/Qwen2.5-3B-Instruct-release/Qwen2.5-3B-Instruct-Q4_K_M.gguf `
  --name Qwen2.5-3B-Instruct `
  --quant-type Q4_K_M
```

### 5. Serving Inteligente em Modo Roteador (`serve`)
Inicia o `llama-server.exe` em modo roteador com carregamento sob demanda (`--models-autoload`), despejo LRU por margem de VRAM (`--models-memory-margin 512`), porta automática (`--port 0`), contexto nativo do modelo (`-c 0`) protegido por auto-fit (`-fit on --fit-target 512 --fit-ctx 4096`), Flash Attention (`-fa on`), KV cache `q8_0` (`-ctk q8_0 -ctv q8_0`), slots unificados (`-np -1`), especulação `ngram-mod` sem arquivo extra e cache persistente em disco (`-cdisk data/prompt-cache --cache-disk-max-size 4096`):
```powershell
uv run gguf-mlops-factory serve
```

Opções úteis:
- **Modelo específico (fora do modo roteador):**
  ```powershell
  uv run gguf-mlops-factory serve -m outputs/Qwen2.5-3B-Instruct/Qwen2.5-3B-Instruct-Q8_0.gguf
  ```
- **Modelos com camadas MTP nativas:**
  ```powershell
  uv run gguf-mlops-factory serve --spec-type draft-mtp,ngram-mod
  ```
  *(Não use `draft-mtp` em modelos sem camadas MTP, como `Qwen2.5-3B-Instruct`, pois o `llama-server` aborta o carregamento.)*
- **Modelo draft externo:**
  ```powershell
  uv run gguf-mlops-factory serve -m modelo.gguf -md draft.gguf --draft-max 8 --draft-min 2
  ```
- **Limitar contexto manualmente (ou desativar auto-fit):**
  ```powershell
  uv run gguf-mlops-factory serve -c 16384
  uv run gguf-mlops-factory serve -c 0 --no-fit
  ```

---

## Estrutura do Projeto

- `src/gguf_mlops_factory/core/`: Configurações (`pydantic-settings`), exceções tipadas, protocolos (`TypedDict`/`Protocol`) e logs estruturados (`structlog`).
- `src/gguf_mlops_factory/adapters/`: Integração real com `nvidia-smi`/CIM Windows, `cmake`/`llama.cpp` (`run_bench`, `build_serve_command`, `serve`) e `huggingface-hub` (`hf_transfer`).
- `src/gguf_mlops_factory/features/`: Os 7 estágios do pipeline e o orquestrador com persistência de estado.
- `src/gguf_mlops_factory/evolution/`: Benchmark empírico (`llama-bench`) e destilação automática de lições para `AGENTS.md` e `.github/skills/`.
- `tests/`: Suíte de testes reais contra telemetria, filesystem e CLI.
