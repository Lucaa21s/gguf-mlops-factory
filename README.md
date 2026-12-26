# gguf-mlops-factory

Fábrica MLOps para adquirir modelos do Hugging Face, convertê-los em GGUF com
`llama.cpp`, calibrar, quantizar, avaliar, registrar e disponibilizar artefatos
versionados. O foco é execução local com NVIDIA CUDA, proveniência verificável,
recuperação de falhas e consumo explícito por versão.

**Estado atual:** Fase 7 integrada ([PR #12](https://github.com/Lucaa21s/gguf-mlops-factory/pull/12)).
O [CI da Fase 7](https://github.com/Lucaa21s/gguf-mlops-factory/actions/runs/51914466385)
validou Ruff, mypy estrito e **238 testes portáteis em cada sistema (Windows e
Linux)**, com seis testes de hardware excluídos por sistema. Isso não certifica
um build CUDA nativo, uma avaliação real ou uma publicação no Hub.

**Próxima etapa:** [Fase 8 — execução local e governança de releases](docs/PHASE_8_LOCAL_AGENT.md).
Esse documento é o roteiro executável para o agente de IA local, com comandos,
requisitos, prioridades, regras de segurança, critérios de aceitação e instruções
para reportar resultados. A Fase 8 ainda não está implementada ou validada.

## Sumário

- [Arquitetura e estado funcional](#arquitetura-e-estado-funcional)
- [Ambiente e configuração](#ambiente-e-configuração)
- [Fluxo operacional](#fluxo-operacional)
- [Comandos da CLI](#comandos-da-cli)
- [Identidade e integridade dos artefatos](#identidade-e-integridade-dos-artefatos)
- [Registry e Model Capability Catalog](#registry-e-model-capability-catalog)
- [API, jobs e recuperação](#api-jobs-e-recuperação)
- [Testes e validação](#testes-e-validação)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Roadmap e agentes](#roadmap-e-agentes)

## Arquitetura e estado funcional

```mermaid
flowchart TD
    HF[Hugging Face: revisão fixa] --> A[Aquisição e verificação do snapshot]
    T[llama.cpp: commit e identidade do build] --> C[Conversão BF16/F16]
    A --> C
    C --> I[Calibração e imatrix opcionais]
    C --> Q[Quantização]
    I --> Q
    Q --> P[Empacotamento e SHA-256]
    P --> R[Release local imutável e Registry]
    C --> E[Avaliação: baseline e corpus independente]
    R --> E
    R --> B[Benchmark e perfis de execução]
    E --> G[Gate de qualidade por artefato]
    G -->|Aprovado e upload solicitado| H[Hub: commit e build fixos]
    R --> S[Serving por caminho explícito ou roteador]
    R --> K[Model Capability Catalog]
    E --> K
    API[API local e jobs persistentes] --> A
    API --> K
```

| Recurso | Estado e limites da Fase 7 |
|---|---|
| Aquisição e conversão | Implementadas; revisão resolvida para SHA, inventário validado. Execução nativa requer modelo suportado e recursos. |
| Toolchain CUDA | Identidade de commit, configuração CMake e hashes de binários/bibliotecas; não é build bit a bit reproduzível em qualquer host. |
| Calibração, imatrix e quantização | Implementadas, com receita e corpus identificados; validação nativa da versão atual pendente. |
| Release local | Bundle v2 versionado, manifesto, checksums, staging e promoção por rename. |
| Qualidade e benchmark | Protocolos e observações registrados; aprovação numérica separada do manifesto. |
| Publicação no Hub | Upload versionado e verificação do inventário remoto; gate opcional, não obrigatório no fluxo legado. |
| Registry e catálogo | SQLite schema 5, correlação por artefato, capacidades declaradas e perfis medidos/estimados diferenciados. |
| API e jobs | Control plane local, persistência, cancelamento cooperativo, retry explícito, autenticação opcional local. |
| Serving | Início do `llama-server`, modelo explícito ou roteador; ainda não seleciona apenas releases aprovados pelo gate. |
| Governança e promoção | Planejada para Fase 8; não há lifecycle de promoção/rollback, política de retenção de artefatos ou attestations remotas. |

A aplicação é especializada em artefatos GGUF, não é um framework geral de
agentes, um serviço multi-tenant ou um orquestrador de GPU distribuído.

## Ambiente e configuração

### Perfil e requisitos

- Python 3.13 (versão utilizada pela CI; `pyproject.toml` aceita 3.13+) e `uv`.
- Windows 11 + NVIDIA CUDA é o ambiente-alvo original. Perfil de referência:
  RTX 3060 de 12 GiB (Ampere, `sm_86`), Ryzen 7 5700X (16 threads), 16 GiB RAM,
  armazenamento local/Dev Drive. **Não são requisitos universais**; adapte ao host.
- Linux tem suporte portátil testado, binários sem `.exe`, telemetria via
  `/proc/meminfo` e locks POSIX; o fluxo CUDA completo precisa ser validado no host.
- Native build: `git`, `cmake`, `nvcc`, compilador C/C++ compatível com CUDA,
  `ninja` (preferido quando disponível). No Windows, use ambiente MSVC x64
  (Developer PowerShell/Command Prompt; `VsDevCmd.bat -arch=x64 -host_arch=x64`).
- Driver NVIDIA funcional (`nvidia-smi`). Rede para dependências, Hub e Git do
  llama.cpp; token do Hub apenas quando necessário. Verifique licença, acesso e
  arquitetura suportada na revisão do conversor escolhida.
- Espaço de armazenamento: snapshots, baseline GGUF, imatrix, quantizações,
  logits, staging e bundle são arquivos separados. O mínimo de disco do preflight
  não dimensiona o espaço de pico. Reserve margem antes de executar; use um único
  volume local para `data/release-staging` e `outputs`.

### Instalação e teste portátil

Na raiz do checkout, copie o exemplo de ambiente somente se `.env` não existir:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv python install 3.13
uv sync --locked --group dev --python 3.13
uv run --no-sync poe check-portable
```

Equivalente em Bash (Linux):

```bash
[ -f .env ] || cp .env.example .env
uv python install 3.13
uv sync --locked --group dev --python 3.13
uv run --no-sync poe check-portable
```

Use `uv run --no-sync` após sincronizar para evitar mudanças implícitas no
ambiente. Não edite `uv.lock` manualmente. `--locked` falha se o lockfile
precisar de atualização. Não instale ou atualize componentes nativos do sistema
sem autorização; um host sem pré-requisitos deve reportar bloqueio.

### Configurações efetivas

`core/config.py` é a fonte dos defaults; `.env.example` documenta parte deles.
Variáveis de processo podem sobrescrever `.env` da pasta de trabalho.

| Variável | Default | Uso |
|---|---|---|
| `GGUF_FACTORY_ROOT` | diretório de trabalho atual | Isola `external`, `data`, `outputs` e `evals`. Crie a pasta antes do preflight. |
| `HF_TOKEN` | vazio | Acesso a modelos privados/gated ou publicação autorizada. |
| `LLAMA_CPP_COMMIT` | não fixado | Configure SHA completo de 40 caracteres para execução reproduzível. |
| `CUDA_ARCHITECTURES` | `86` | Arquitetura CUDA da GPU; não suponha `86` em outro host. |
| `CPU_THREADS` | `14` | Threads e paralelismo solicitado de compilação. |
| `MIN_FREE_RAM_GB` | `8.0` | Guarda de memória RAM livre. |
| `MIN_FREE_VRAM_MB` | `4096` | Guarda de VRAM livre (MiB). |
| `MIN_FREE_DISK_GB` | `20.0` | Guarda mínima de espaço livre (não é estimador de pico). |
| `NATIVE_EVAL_TIMEOUT_SECONDS` | `7200` | Timeout para cada subprocesso de qualidade/benchmark. |
| `LOG_LEVEL`, `LOG_FORMAT` | `INFO`, `console` | Use `json` para logs estruturados. |
| `API_HOST`, `API_PORT` | `127.0.0.1`, `8088` | Listener do control plane. |
| `API_KEY`, `API_READ_KEY` | vazio | Chaves distintas de operador e leitor. |
| `API_MAX_CONNECTIONS` | `16` | Conexões HTTP simultâneas. |
| `API_MAX_PENDING_JOBS` | `32` | Jobs pendentes, incluindo ativos. |
| `API_MAX_RETAINED_JOBS` | `10000` | Limite de histórico, sem expurgo automático. |
| `LLAMA_API_KEY` | vazio | Chave independente do servidor de inferência. |

`HF_HUB_ENABLE_HF_TRANSFER=1` está no `.env.example`; o comportamento efetivo
depende da versão instalada do SDK e do ambiente do processo. Não imprima
`HF_TOKEN`, chaves ou o conteúdo de `.env`; nunca faça commit desses valores.

## Fluxo operacional

Exemplo local de referência (PowerShell). Substitua os valores indicados pelos
inputs aprovados e existentes. O `repo-id` abaixo é exemplo, não garantia de
compatibilidade, acesso ou licença; comece com um modelo pequeno e uma revisão
imutável. Use uma raiz de execução nova e isolada para experimentos, fora do
checkout se quiser preservar os históricos rastreados em `evals/`. Configure explicitamente
`GGUF_FACTORY_ROOT` se usar uma pasta diferente do checkout; crie-a e provisione os
corpora no volume autorizado antes dos comandos.

```powershell
$ErrorActionPreference = 'Stop'
# SHA completos, obtidos das fontes aprovadas; não use "main" neste ensaio.
$env:LLAMA_CPP_COMMIT = '<40-character-llama-cpp-commit>'
$ModelRevision = '<40-character-model-commit>'
$RepoId = 'Qwen/Qwen2.5-3B-Instruct'
$Slug = 'Qwen2.5-3B-Instruct'
# Arquivos UTF-8 reais, distintos, dentro da raiz da fábrica.
$Root = uv run --no-sync python -c 'from gguf_mlops_factory.core.config import settings; print(settings.GGUF_FACTORY_ROOT)'
if ($LASTEXITCODE -ne 0 -or -not $Root) { throw 'Could not resolve factory root.' }
$Root = $Root.Trim()
$Calibration = Join-Path $Root 'data/calibration/calibration.txt'
$Evaluation = Join-Path $Root 'data/calibration/evaluation.txt'

uv run --no-sync gguf-mlops-factory preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
uv run --no-sync gguf-mlops-factory build-toolchain --pin-commit $env:LLAMA_CPP_COMMIT
if ($LASTEXITCODE -ne 0) { throw 'Toolchain build failed.' }
uv run --no-sync gguf-mlops-factory run --repo-id $RepoId --revision $ModelRevision --slug $Slug --outtype bf16 --quant Q4_K_M --external-corpus $Calibration
if ($LASTEXITCODE -ne 0) { throw 'Pipeline failed.' }
```

**Pare a cada código de saída diferente de zero.** Em scripts PowerShell, teste
`$LASTEXITCODE` após comandos nativos; em Bash, use `set -euo pipefail`. Não
reduza as guardas de recursos para contornar uma falha. O `run` acima não faz upload.

O comando retorna `outputs/<slug>-release/<build_id>/`. Obtenha o baseline do
checkpoint, não de um caminho legado ou de um GGUF com nome parecido:

```powershell
$State = Get-Content -Raw (Join-Path $Root "data/state/$Slug.json") | ConvertFrom-Json
$Bundle = $State.bundle_dir
$Base = $State.base_gguf
$Manifest = Get-Content -Raw (Join-Path $Bundle 'MANIFEST.json') | ConvertFrom-Json
$Weights = @($Manifest.files | Where-Object { $_.role -eq 'weights' })
```

Verifique `run_fingerprint`, `model_revision`, `build_id`, a identidade do
baseline e o inventário do manifesto antes de usar esses caminhos. A visão
`data/state/<slug>.json` é a **última** execução; mantenha o checkpoint canônico
`data/runs/<slug>/<fingerprint>/PIPELINE_STATE.json` associado ao build. Não
prossiga se não for possível confirmar essa associação.

```powershell
if ($Weights.Count -eq 0) { throw 'No weight artifacts in release.' }
foreach ($Weight in $Weights) {
    $Model = Join-Path $Bundle $Weight.filename
    uv run --no-sync gguf-mlops-factory eval-quality --base-model $Base --model $Model --eval-file $Evaluation --name $Slug --quant-type $Weight.quant_type --ctx-size 512
    if ($LASTEXITCODE -ne 0) { throw 'Quality execution failed.' }
    uv run --no-sync gguf-mlops-factory bench --model $Model --name $Slug --quant-type $Weight.quant_type --depth 0
    if ($LASTEXITCODE -ne 0) { throw 'Benchmark execution failed.' }
}
uv run --no-sync gguf-mlops-factory registry show-manifest $Manifest.build_id
if ($LASTEXITCODE -ne 0) { throw 'Manifest lookup failed.' }
uv run --no-sync gguf-mlops-factory registry reconcile-releases
if ($LASTEXITCODE -ne 0) { throw 'Release reconciliation failed.' }
uv run --no-sync gguf-mlops-factory registry gate-release $Bundle --eval-file $Evaluation --ctx-size 512 --max-kld 0.05 --min-top-p 95
if ($LASTEXITCODE -ne 0) { throw 'Release gate blocked or failed.' }
```

O gate deve retornar `pass` e código zero para todos os pesos. O relatório é
separado do release. Um eventual upload, somente com aprovação do operador,
licença verificada e destino controlado:

```powershell
uv run --no-sync gguf-mlops-factory registry gate-release $Bundle --eval-file $Evaluation --ctx-size 512 --max-kld 0.05 --min-top-p 95 --publish-repo org/repo
```

Repita exatamente o protocolo de avaliação (incluindo `--chunks`, se usado,
`CPU_THREADS` e toolchain). O comando de upload refaz o gate. Não publique
se os critérios falharem. Para um procedimento completo, incluindo Bash,
execução E2E e tarefas de evolução, consulte o [runbook da Fase 8](docs/PHASE_8_LOCAL_AGENT.md).

## Comandos da CLI

Consulte `uv run --no-sync gguf-mlops-factory --help` e o `--help` de cada
subcomando para os argumentos efetivamente expostos em `cli.py`.

| Comando | Responsabilidade |
|---|---|
| `preflight` | Telemetria de NVIDIA, RAM, disco, `git`/`cmake`; inicializa diretórios locais. |
| `build-toolchain` | Clona/fixa/compila/reutiliza o llama.cpp verificado. |
| `run` | Pipeline completo, da aquisição à entrega local; upload legado opcional. |
| `eval-quality` | Perplexidade (PPL), Mean KLD, Same Top-P e evidência do protocolo. |
| `bench` | Observações de prompt/geração em tokens/s. |
| `registry` | Importação, reconciliação, catálogo, perfis, gate e migração. |
| `serve` | Inicia o `llama-server` (inferência). |
| `serve-api` | API HTTP de catálogo e jobs (control plane). |

### Toolchain verificado

```powershell
uv run --no-sync gguf-mlops-factory build-toolchain --pin-commit $env:LLAMA_CPP_COMMIT
```

Opções existentes: `--pin-commit`, `--fa-quants f16,q8_0,q4_0`,
`--fa-all-quants`, `--force`, `--update`. `--update` executa Git pull
fast-forward e invalida a reutilização; `--force` também força rebuild. Evite
ambas em um ensaio de versão fixa. Um prefixo hexadecimal local de 7–40
caracteres é aceito, mas para buscar uma revisão ausente use SHA completo.
Sem pin da CLI vale `LLAMA_CPP_COMMIT`. Sem nenhum pin explícito, a revisão
não fica fixada antecipadamente. A identidade é registrada depois do build.

O build ativa CUDA, `GGML_NATIVE`, Flash Attention para os KV selecionados,
`LLAMA_BUILD_TOOLS`, `LLAMA_BUILD_SERVER`, configura Release, desabilita testes,
exemplos e curl. Verifica cinco binários essenciais: `llama-server`,
`llama-quantize`, `llama-imatrix`, `llama-perplexity` e `llama-bench`
(com `.exe` no Windows), além dos binários opcionais detectados. O stamp é
`external/llama.cpp/build/.factory-toolchain.json`. Receitas legadas, divergentes
ou sem stamp causam recompilação limpa do **diretório de build gerado**; arquivos
rastreáveis do checkout modificado são preservados e a operação falha. Alterar
configuração nativa ou receita pode mudar a identidade e invalidar caches.

### Conversão, calibração e quantização

`run` aceita `--repo-id`, `--revision`, `--slug`, `--outtype` (default `bf16`),
`--quant` repetível, `--imatrix/--no-imatrix` (default habilitado),
`--external-corpus`, `--publish-repo` e a guarda de RAM. Quantizações suportadas:
`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ3_XXS`, `IQ3_XS`, `IQ3_M`, `IQ4_NL`,
`IQ4_XS`. Defaults: `Q4_K_M`, `Q5_K_M`, `Q8_0`; Q8_0 não recebe imatrix na
quantização. O corpus sintético é fallback, não evidência de representatividade.

As classes internas `ConversionOptions`, `ImatrixRecipe` e `QuantRecipe`
modelam opções avançadas como divisão GGUF, parsing especial, DKL probe,
`target_bpw`, `target_size`, tipos individuais de tensor e estado de busca.
**Essas opções não são flags públicas de `run` na versão atual.** As ferramentas
adicionais (`fit-params`, batched bench, split/merge, LoRA, completion) estão no
adapter, sem comandos CLI dedicados. Não confunda suporte do adapter com
suporte completo de ponta a ponta para cada arquitetura/modelo.

### Qualidade e gate de release

A avaliação chama `llama-perplexity` com logits do baseline e KLD para o modelo
quantizado. Os logs ficam em `evals/quality.json`, e a evidência de um artefato
resolvido sem ambiguidade também é registrada no SQLite. O cache está em
`data/evaluation-cache/<fingerprint>/baseline.logits` e `identity.json`, com
protocolo, SHA-256 e tamanho verificados. Identidade de baseline/corpus/target,
logits, parâmetros e toolchain é verificada antes/depois; caches legados não
comprovam identidade. Métricas ausentes/inválidas recebem `unknown`.

`eval-quality` usa contexto 512 por padrão e thresholds KLD `--warn-kld 0.05`
/ `--max-kld 0.10`. A execução do comando não equivale à aprovação: resultados
`warn`, `fail` ou `unknown` podem ser registrados sem erro de processo.
`registry gate-release` usa uma política independente (`--max-kld 0.05`,
`--min-top-p 95`, `--max-ppl` opcional). Exige PPL válida e completa, Mean KLD e
Same Top-P de cada peso, com observação compatível mais recente, hashes do bundle,
corpus distinto da calibração registrada, baseline, parâmetros e toolchain
correspondentes. Um hash diferente não demonstra independência estatística.
Políticas devem ser estabelecidas antes das medições, não ajustadas para passar.

`evals/gates/<build_id>/<report_id>.json` contém o relatório identificado por
digest. O gate não modifica `MANIFEST.json`, `build_id` ou `validation_status`
do build (`unvalidated` no pipeline). Não certifica capacidades funcionais,
multimodalidade, tool calling, embeddings ou throughput. A publicação via
`registry gate-release ... --publish-repo` é **opt-in** e bloqueada se não passar.
`run --publish-repo` permanece **sem gate** por compatibilidade; não use esse
atalho quando a política exigir qualificação prévia. O relatório não acompanha
o bundle no upload, nem é uma atestação externa assinada.

### Benchmark

```powershell
uv run --no-sync gguf-mlops-factory bench --model $Model --name $Slug --quant-type Q4_K_M --depth 0
```

Profundidades default: 0, 4096, 16384; `--depth` repetível permite teste menor.
Prompt 512 tokens, geração 128, cinco repetições, `-ngl -1`, Flash Attention,
KV cache q8_0 e threads configuradas. Cada profundidade exige medições válidas
`pp` e `tg`; registre o protocolo e o hardware/driver observado para interpretar.
`evals/benchmarks.json` e Registry schema 5 preservam as observações. Comparações
modernas exigem protocolo correspondente e evidência disponível de hardware;
não compare resultados legados ou ambientes distintos como regressões válidas.

### Serving

Use um GGUF específico após qualificação, em loopback:

```powershell
uv run --no-sync gguf-mlops-factory serve --model $Model --host 127.0.0.1 --port 8080 --ctx-size 2048
```

`serve` sem `--model` usa o roteador com `--models-dir` (default `outputs`),
autoload e margem de VRAM 512 MiB. A porta default é 0 (automática), contexto 0
(nativo), fit ativo, Flash Attention `on`, `q8_0` para KV, paralelismo `-1`,
`ngram-mod`, cache local de prompts em `data/prompt-cache` (limite solicitado de
4096 ao binário). Opções de draft externo (`-md`, `--draft-max`, `--draft-min`),
`--spec-type`, `--mmproj`, `--chat-template-file`, etc. dependem do suporte da
revisão do llama.cpp e do modelo. O roteador ainda não consulta aprovação do
Registry/gate; não presuma que todos os arquivos em `outputs` sejam elegíveis.

Chave de inferência: `LLAMA_API_KEY` via variável de ambiente. A CLI sinaliza
bind externo sem chave, mas não o bloqueia no serving. Não exponha diretamente
à Internet; use autenticação, TLS e firewall. O servidor de inferência não é a
API de jobs. Serving não compartilha o lock de execução nativa do pipeline;
impeça disputa de GPU com builds/eval/bench no mesmo host.

## Identidade e integridade dos artefatos

### Layout de execução

| Caminho relativo à raiz da fábrica | Conteúdo |
|---|---|
| `external/llama.cpp/` | checkout nativo, `build/.factory-toolchain.json` |
| `data/upstream/v2/<repo-hash>/<revision>/` | snapshot verificado de revisão fixa |
| `data/runs/<slug>/<fingerprint>/` | intermediários e `PIPELINE_STATE.json` canônico |
| `data/state/<slug>.json` | visão da última execução e compatibilidade de migração |
| `data/release-staging/` | staging temporário no mesmo volume de outputs |
| `outputs/<slug>-release/<build_id>/` | bundle v2 com GGUF, `MANIFEST.json`, `SHA256SUMS.json` |
| `data/evaluation-cache/<fingerprint>/` | logits e metadados verificados |
| `data/registry.sqlite3` | Registry local |
| `data/jobs.sqlite3` | histórico/eventos de jobs da API |
| `data/pipeline.lock` | lock exclusivo do pipeline, qualidade, benchmark e gate |
| `evals/` | históricos JSON, gates e hipóteses de regras |

`build_id` é `build-` + SHA-256 completo da proveniência/inventário do release;
`run_fingerprint` é outra identidade (32 caracteres hex do hash canônico das
entradas efetivas, versão 5 no pipeline atual). Não os intercambie. Os builds
legados não são sobrescritos. O Publisher copia os arquivos, não usa hardlinks,
verifica os hashes e promove o staging por rename. Se o bundle existe, verifica
antes de reutilizar. Divergências não são reparadas por sobrescrita automática.

### Snapshot de origem

Refs mutáveis (branch/tag) são resolvidas para um SHA completo antes da aquisição.
A fábrica verifica o inventário com tamanho e OID Git (SHA-1 de blob) para arquivos
Git comuns, ou SHA-256 LFS, mais SHA-256 local dos bytes de todos os arquivos.
Rejeita caminhos inseguros, colisões de nomes inclusive entre Windows/Linux,
links/junções, extras, digest divergente e metadados insuficientes; `.cache/huggingface/`
é excluído do inventário. Há uma tentativa de download forçado somente de
arquivos ausentes/divergentes. Arquivos extras não são excluídos automaticamente.

`upstream_snapshot_id` integra o fingerprint v5 (com ou sem imatrix), estado e
manifesto, junto com o inventário remoto/local. A origem é revalidada após nova
conversão e antes de publicar. Há custo de leitura sequencial dos pesos grandes,
sem carregar todos os bytes em RAM. A confiança ainda depende dos metadados do
Hub e do ambiente de execução; não há assinatura externa ou sandbox.

### Corpus e receita de imatrix

O corpus UTF-8 externo preserva bytes originais, o sintético é gravado em UTF-8.
Origem, hash, tamanho, receita efetiva e parâmetros são capturados antes de
identificar a execução. A seleção pela VRAM disponível ocorre uma vez:

| VRAM livre (MiB) | Contexto | Camadas GPU solicitadas |
|---:|---:|---:|
| >= 10000 | 1024 | 99 |
| 6000–9999 | 512 | 64 |
| abaixo de 6000 | 256 | 32 |

A guarda mínima de VRAM continua aplicável; os valores são parâmetros
solicitados, não medições de offload real. Alterações de corpus/receita geram
outra identidade; corromper intermediários invalida as etapas dependentes.
Inputs e artefatos são revalidados antes de publicar. O fingerprint v5 incorpora
também o snapshot upstream mesmo quando não usa imatrix.

### Publicação remota

O adapter verifica o bundle e publica em `builds/<build_id>/` em um commit
condicionado ao SHA anterior de `main` **do repositório do modelo no Hub**.
Um caminho já publicado é verificado, não sobrescrito; o inventário da versão
resultante é reconsultado e a URL aponta para commit específico. A criação de
repo pede privacidade por padrão; um repo preexistente preserva sua visibilidade.
Confira destino e licença antes de upload. Não há registro durável do estado
operacional da publicação remota, workflow de promoção ou rollback de aliases.
O gate apenas retorna a URL ao usuário/log e registra aprovação local separada.
Hashes e registro não substituem backup, armazenamento WORM ou atestação assinada.

## Registry e Model Capability Catalog

O Registry SQLite utiliza WAL e **schema 5**. Migra dados anteriores sem inventar
proveniência. A entrega local registra o manifesto; uma reimportação v2 exige
bundle completo, e v1 é aceito como metadado legado. Um build antigo sem evidência
integral exige o manifesto original para reimportação compatível.

```powershell
uv run --no-sync gguf-mlops-factory registry import-manifest (Join-Path $Bundle 'MANIFEST.json')
uv run --no-sync gguf-mlops-factory registry show-manifest $Manifest.build_id
uv run --no-sync gguf-mlops-factory registry reconcile-releases
uv run --no-sync gguf-mlops-factory registry migrate-history
```

Reconciliação sem `--repair` verifica bundles v2 no outputs configurado e informa
`registered`, evidência ausente, conflitos, inválidos, ausentes ou localização
desconhecida. A abertura do banco pode inicializar/migrar schema; não é auditoria
estritamente read-only do banco. `--repair` é explícito: registra somente bundles
íntegros compatíveis, não apaga ou sobrescreve conflitos e não publica novamente.
Migração de histórico só correlaciona quando a resolução de artefato é inequívoca;
observações antigas não passam retroativamente a comprovar gates.

### Catálogo e perfis

Exemplo de **declaração**, não de capacidade certificada:

```powershell
uv run --no-sync gguf-mlops-factory registry add-capability --model-id org/model --architecture llama --max-context 32768 --modalities text --quants Q4_K_M,Q5_K_M --vram Q4_K_M=7600,Q5_K_M=9000
```

Para registrar uma medição do peso exato (valores ilustrativos, substitua pelos
observados):

```powershell
uv run --no-sync gguf-mlops-factory registry add-resource-profile --model-id org/model --quant Q4_K_M --artifact-id '<artifact_id>' --measured --vram-mb 7600 --context-size 8192 --gpu-name 'NVIDIA GeForce RTX 3060' --source manual
```

Consulte o catálogo com filtros no mesmo artefato e avaliação:

```powershell
uv run --no-sync gguf-mlops-factory registry search --modality text --min-context 8192 --max-vram-mb 8192 --quant Q4_K_M --max-mean-kld 0.05 --min-top-p 95 --require-registered-artifact --measured-vram-only --eval-file-sha256 '<corpus_sha256>' --eval-context-size 512
```

- `capability_scope` diferencia declaração de metadados; `available_quants` é
  declarado manualmente, `registered_quants` corresponde aos pesos registrados.
  `match_scope` distingue correspondências de declaração e artefato.
- Os filtros de build, revisão, quantização, qualidade e recursos referem-se ao
  mesmo artefato; filtros de qualidade também à mesma avaliação. `--build-id`,
  `--model-revision`, `--build-validation-status`, `--baseline-sha256`,
  `--evaluation-status` e `--gpu-name` permitem restringir evidência.
- Sem pesos registrados, uma declaração pode atender consultas compatíveis;
  `--require-registered-artifact` exclui esse caso. Registro não implica presença
  física; faça reconciliação. O catálogo não infere capacidades pelo nome.
- Perfis sem ID de artefato são estimados/legados no nível modelo/quantização;
  `evidence_scope` distingue isso. Medições por artefato exigem GPU e contexto.
  `--measured-vram-only` exige medição; contexto desconhecido não satisfaz um
  contexto mínimo. O operador mede e cadastra; não há medição automática de VRAM
  pelo catálogo. `matching_artifacts` e `matching_resource_profiles` mostram as
  evidências correspondentes. A aprovação do gate não altera o status do build.

## API, jobs e recuperação

```powershell
uv run --no-sync gguf-mlops-factory serve-api --host 127.0.0.1 --port 8088
```

Com chaves configuradas, o operador pode alterar jobs e o leitor pode consultar.
`Authorization: Bearer ...` ou `X-API-Key` (não ambos). Sem chave, modo local
loopback é permitido; bind externo exige chave de operador. Prefira configurar
chaves por ambiente, nunca argumentos de processo. A API é para operadores
confiáveis, não para Internet aberta: TLS, rate limit e autenticação externa
por usuário/multi-tenant não são implementados.

| Endpoint | Acesso com chaves |
|---|---|
| `GET /health` | Público, estado resumido |
| `GET /ready`, `GET /metrics` | Leitor ou operador |
| `GET /models`, `GET /jobs`, `GET /jobs/{job_id}` | Leitor ou operador |
| `POST /catalog/query` | Leitor ou operador |
| `POST /builds`, `POST /jobs/{job_id}/retry`, `POST /jobs/{job_id}/cancel` | Operador |

`GET /models`, `GET /jobs`, `POST /catalog/query` aceitam paginação via
`?offset=0&limit=100` (máximo 500); `count` é página, `total` é total. A consulta
interna do catálogo ainda pode carregar todos os resultados. `/ready` verifica
manager e bancos, não certifica CUDA, disco, rede ou capacidade de build.
`/metrics` fornece agregados HTTP/jobs; contadores HTTP são reiniciados com o
processo, histórico de jobs persiste. `X-Request-ID` e logs estruturados correlacionam
requisições e jobs. Logs de API excluem headers/corpo/URL bruta; proteja logs
locais e não use dados sensíveis em corpus/prompts.

A API valida parâmetros de build, quantizações/revisões, rejeita propriedades
JSON desconhecidas/ambíguas e payload acima de 1 MiB, não permite desativar
guarda de RAM. Corpora externos devem ficar dentro de `data/api-corpora/`,
`.txt` de até 64 MiB, inclusive em retries. Não é proteção contra um adversário
com acesso de escrita local. Limites: 503 quando conexões ou histórico se
esgotam, 429 quando a fila pendente atinge capacidade. Limite de histórico não
é rotina de limpeza. Backups consistentes dos bancos são necessários.

### Retomada e falhas

- `serve-api` usa uma única instância por banco de jobs via lock de SO. Ao
  reiniciar, jobs ativos/enfileirados tornam-se `interrupted` ou `cancelled`
  quando havia pedido de cancelamento. Nada é disparado automaticamente.
- Retry explícito cria ID com `parent_job_id`; se a origem já foi resolvida,
  reutiliza o SHA. Receitas/corpus/toolchain alterados podem gerar outra execução.
- Cancelamento enfileirado é imediato, ativo é cooperativo entre etapas. Uma
  publicação concluída antes da observação do cancelamento continua bem-sucedida.
  Falha de persistência fecha admissão de novos jobs.
- Pipeline, qualidade, benchmark e gate compartilham `data/pipeline.lock`.
  O lock dura a vida da operação, não deve ser removido. Não cobre comandos
  independentes de toolchain/serving, raízes distintas nem processos órfãos.
- Após interrupção, examine processos nativos antes do retry; a retomada do
  fingerprint reaproveita apenas arquivos verificados. `reconcile-releases`
  diagnostica inconsistências; `--repair` somente após revisão e backup.
- O timeout nativo de qualidade/benchmark não supervisiona a árvore de filhos
  de todas as etapas. Não existe recuperação distribuída nem rotina de expurgo.

## Testes e validação

| Comando | Escopo |
|---|---|
| `uv run --no-sync poe check-portable` | Ruff, mypy strict, pytest excluindo `hardware`; usado como gate portátil. |
| `uv run --no-sync poe check-hardware` | Seleciona testes `hardware`; o E2E nativo precisa de opt-in adicional. |
| `uv run --no-sync poe check` | Todos os testes, lint e tipos; pode falhar sem hardware adequado. |

Os testes portáteis verificam contratos, integração local com SQLite, migrações,
proveniência, cache, corrupção, concorrência, segurança da API e gates; chamadas
nativas/Hub nessas verificações são simuladas quando necessário. Nomes de testes
com `real` não garantem GPU ou acesso remoto. A CI usa Windows e Linux com
Python 3.13 e lockfile. Os JSON históricos em `evals/` incluem observações
anteriores ao protocolo moderno, algumas com PPL ausente; não são prova de
qualificação do HEAD atual. Não sobrescreva essas fixtures/históricos ao validar.

### E2E nativo opt-in

`tests/features/test_native_release_e2e.py` executa aquisição por SHA, conversão,
calibração externa, imatrix, Q4_K_M, empacotamento, avaliação, benchmark e gate,
**sem upload**. Usa raiz temporária do pytest (pode recompilar/baixar do zero).
Forneça corpora reais independentes, acesso, espaço, toolchain e modelo pequeno
compatível. Se quiser escolher o volume temporário utilize `--basetemp` com
um caminho **novo e exclusivo**, pois pytest pode removê-lo ao inicializar.

Variáveis obrigatórias:

| Variável | Valor |
|---|---|
| `GGUF_NATIVE_E2E` | `1` (sem isso, o teste é pulado) |
| `GGUF_E2E_REPO_ID` | `org/model` aprovado |
| `GGUF_E2E_MODEL_REVISION` | SHA de 40 caracteres do modelo |
| `GGUF_E2E_LLAMA_COMMIT` | SHA de 40 caracteres do llama.cpp |
| `GGUF_E2E_CALIBRATION_FILE` | Arquivo de calibração absoluto |
| `GGUF_E2E_EVAL_FILE` | Arquivo de avaliação absoluto e independente |
| `GGUF_E2E_MAX_KLD` | Opcional, default `0.10` |
| `GGUF_E2E_MIN_TOP_P` | Opcional, default `90` |

```powershell
uv run --no-sync pytest --strict-markers -m hardware -rs tests/features/test_native_release_e2e.py
```

Exija que o teste tenha sido **executado e aprovado**, e não `skipped`. O teste
E2E usa thresholds próprios, não os defaults do comando `registry gate-release`.
O runbook da Fase 8 inclui preparação, coleta de evidência, ensaio manual e
critérios de interrupção, incluindo como registrar bloqueios sem simular sucesso.

## Estrutura do projeto

```text
src/gguf_mlops_factory/
  core/         # settings, contratos, locks, hash/fs e evidência de release/avaliação
  adapters/     # HF, integridade upstream, telemetria e llama_cpp modular
  features/     # pipeline e estágios, empacotamento, qualidade e release gate
  registry/     # SQLite, catálogo, matching, ingestão e reconciliação
  api/          # HTTP local, política de entrada, jobs e job_store
  evolution/    # benchmark comparável, regressões e destilação de hipóteses
  cli.py        # comandos Typer
  main.py       # entrypoint
.github/
  agents/       # instruções de especialistas locais (orquestrador, auditor etc.)
  workflows/    # CI portátil
tests/         # adaptadores, API, CLI, features, Registry e hardening
docs/          # runbook da Fase 8
evals/         # observações históricas (dados locais modernos podem ser gerados)
```

A destilação de regressões registra hipóteses em `evals/pending_rules.md`;
`AGENTS.md` e módulos em `.github/skills/` só são escritos por chamadas
explícitas dos helpers. Não promova automaticamente lições de uma única
medição nem trate o mecanismo como autoalteração validada do código.

## Roadmap e agentes

| Entrega | Prioridade | Estado |
|---|---|---|
| 8.0 — inspeção do host e baseline portátil | P0 | Planejada |
| 8.1 — validação nativa e coleta de evidência | P0 | Teste existente; execução local pendente |
| 8.2 — lifecycle, aprovação, promoção e rollback | P0 | Planejada |
| 8.3 — recibos e reconciliação de publicação remota | P1 | Planejada |
| 8.4 — retenção e limpeza segura com dry-run | P1 | Planejada |
| 8.5 — recuperação operacional e CI hardware opt-in | P1 | Planejada |

**Agente local:** leia [docs/PHASE_8_LOCAL_AGENT.md](docs/PHASE_8_LOCAL_AGENT.md)
e as regras de `.github/agents/`. Comece pela inspeção do ambiente, preserve a
`main`, alterações do usuário e artefatos existentes. Execute apenas tarefas
realmente autorizadas, sem downloads/compilações pesadas, publicação, expurgo ou
alterações de sistema não aprovadas. Código, docstrings, testes, erros e commits
em inglês; relatórios e comunicação em português do Brasil.
