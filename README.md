# gguf-mlops-factory

Fábrica MLOps nativa em **Windows 11 + CUDA (`sm_86`)** alinhada ao **`ggml-org/llama.cpp` 1.2.0-dev (`47bde17`)** para compilação incremental, conversão HF → GGUF, calibração com `imatrix` GGUF (`--parse-special` / `--dkl-probe`), quantização dinâmica (`--target-bpw` / `--tensor-type` / I-quants), validação empírica de qualidade (`PPL` + `Mean KLD`), benchmark e serving em modo roteador.

---

## Requisitos de Ambiente

- **Sistema Operacional:** Windows 11 Pro (Build 26300 / 26H2) sobre Dev Drive `ReFS` (`V:\`).
- **Python & Gerenciador:** Python 3.13+ gerenciado exclusivamente via `uv` (`src-layout`, PEP 621 / PEP 735).
- **Hardware Alvo:**
  - **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM, arquitetura Ampere `sm_86`) + CUDA Toolkit.
  - **CPU / RAM:** AMD Ryzen 7 5700X (16 threads) + 16 GB RAM (guarda de segurança padrão: `>= 8.0 GB` livres).
- **Ferramentas Nativas:** `git`, `cmake`, `nvcc`, `ninja` e compilador MSVC (`cl.exe` via Developer Command Prompt / `VsDevCmd.bat -arch=x64 -host_arch=x64`).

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

3. Valide o gate portátil de qualidade (sem GPU NVIDIA ou CIM do Windows):
   ```powershell
   uv sync --locked --group dev
   uv run --no-sync poe check-portable
   ```

4. Em um host Windows com CUDA e os requisitos de hardware acima, execute os testes reais:
   ```powershell
   uv run --no-sync poe check-hardware
   ```
   Use `uv run --no-sync poe check` para executar o gate completo, incluindo os testes de hardware. A CI executa apenas o gate portátil em Linux e Windows; isso não certifica uma execução de conversão ou quantização com GPU.

---

## Comandos da CLI (`gguf-mlops-factory`)

### 1. Auditoria de Hardware e Toolchain (`preflight`)
Verifica telemetria real da GPU (`nvidia-smi`), memória física livre (`Win32_OperatingSystem`) e presença de `git` e `cmake`:
```powershell
uv run gguf-mlops-factory preflight
```
*(Use `--no-enforce-ram-guard` se a RAM livre estiver abaixo de 8.0 GB.)*

### 2. Compilação Nativa Verificada do `llama.cpp` (`build-toolchain`) — Papel 1
Verifica todos os 5 binários essenciais (`llama-server.exe`, `llama-quantize.exe`, `llama-imatrix.exe`, `llama-perplexity.exe`, `llama-bench.exe`), valida `nvcc`/`cl.exe` no Windows e compila com `-DGGML_NATIVE=ON -DGGML_CUDA_FA_QUANTS=f16,q8_0,q4_0 -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF`:
```powershell
uv run gguf-mlops-factory build-toolchain
uv run gguf-mlops-factory build-toolchain --update            # git pull --ff-only + recompilação limpa
uv run gguf-mlops-factory build-toolchain --fa-all-quants     # FlashAttention para todos os tipos de KV
uv run gguf-mlops-factory build-toolchain --fa-quants f16,q8_0,q4_0
uv run gguf-mlops-factory build-toolchain --force             # rebuild completo do zero
```

O build reutilizável precisa de um checkout Git limpo e de um registro
`external/llama.cpp/build/.factory-toolchain.json`. O registro é emitido somente após
compilação bem-sucedida, verificação do commit, leitura das opções efetivas do CMake e
hash SHA-256 dos executáveis e bibliotecas compartilhadas encontrados no build.
O manifesto de release produzido pelo pipeline inclui essa identidade e seu digest.

Builds legados sem registro, corrompidos ou incompatíveis são recompilados **do zero**:
o diretório gerado `external/llama.cpp/build/` é substituído, sem remover os modelos
ou o checkout de origem. Se houver arquivos de origem modificados, a operação falha
sem descartá-los. Sem opção explícita de FlashAttention, uma receita registrada é
reutilizada; para voltar à receita padrão use `--fa-quants f16,q8_0,q4_0`.
A opção `--pin-commit` aceita SHA completo ou prefixo hexadecimal conhecido localmente
(7 a 40 caracteres); para buscar uma revisão ausente, informe o SHA completo.
O valor `LLAMA_CPP_COMMIT` é respeitado quando não há pin explícito.
O registro é uma verificação local de integridade, não uma assinatura externa ou
garantia de compilação bit a bit em outras máquinas.

### 3. Execução Completa do Pipeline (`run`) — Papéis 2, 3 e 4
Executa aquisição, conversão HF → GGUF (`ConversionOptions` com `--use-temp-file` padrão, suporte a `--fp8-as-q8`, `--fuse-qkv`, `--fuse-gate-up-exps`, `--target-model-dir`, `--sentence-transformers-dense-modules`, `--split-max-size`, `--metadata`, `--no-mtp`, `--no-ple`, `--remote` e `--dry-run`), calibração `imatrix` em formato GGUF (`.imatrix.gguf`, `--parse-special` ativo e suporte a `--dkl-probe` / `--probe-chunks` / `--in-file` / `--no-ppl`), quantização multi-bit (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ3_XXS`, `IQ3_XS`, `IQ3_M`, `IQ4_NL`, `IQ4_XS` via `QuantRecipe` com `--target-bpw`, `--target-size`, `--target-scoring`, `--tensor-type`, `--tensor-type-file`, `.bpw_state` e `--max-buffer-size 4096`) e empacotamento `SHA256SUMS.json`:
```powershell
uv run gguf-mlops-factory run `
  --repo-id Qwen/Qwen2.5-3B-Instruct `
  --slug Qwen2.5-3B-Instruct `
  --quant Q4_K_M `
  --quant Q5_K_M `
  --quant Q8_0
```

### 4. Validação de Qualidade (`eval-quality`) — Papel 4
Gera e faz cache dos logits do modelo base (`BF16`/`F16`) em `data/interim/<nome>/<nome>.baseline.logits` e avalia cada quantização via `llama-perplexity --kl-divergence`, salvando `PPL`, `Mean KLD` e `Same Top-P %` em `evals/quality.json`:
```powershell
uv run gguf-mlops-factory eval-quality `
  --base-model data/interim/Qwen2.5-3B-Instruct/Qwen2.5-3B-Instruct-bf16.gguf `
  --model outputs/Qwen2.5-3B-Instruct-release/<build_id>/Qwen2.5-3B-Instruct-Q8_0.gguf `
  --eval-file data/calibration/Qwen2.5-3B-Instruct_calibration.txt `
  --name Qwen2.5-3B-Instruct `
  --quant-type Q8_0 `
  --chunks 2
```
*(Resultado real validado na RTX 3060 para `Qwen2.5-3B-Instruct-Q8_0`: **`Mean KLD = 0.001272`**, **`Same Top-P = 98.235%`**, status `PASS`.)*

### 5. Benchmark Empírico (`bench`) — Papel 5
Executa `llama-bench` com `-ngl -1 -fa on -ctk q8_0 -ctv q8_0` nas profundidades `-d 0`, `-d 4096` e `-d 16384` e registra `pp` e `tg` (tok/s) em `evals/benchmarks.json`:
```powershell
uv run gguf-mlops-factory bench `
  --model outputs/Qwen2.5-3B-Instruct-release/<build_id>/Qwen2.5-3B-Instruct-Q8_0.gguf `
  --name Qwen2.5-3B-Instruct `
  --quant-type Q8_0
```

### Identidade de execução

O comando `run` aceita `--revision` (branch, tag ou SHA completo do Hugging Face).
Referências mutáveis são resolvidas para o SHA antes da aquisição, e o manifesto registra
esse SHA. Os snapshots ficam em `data/upstream/v2/<repo-hash>/<revision>/` e os artefatos
intermediários do pipeline em `data/runs/<slug>/<fingerprint>/`, sem reutilizar os diretórios
legados de outras revisões. O bundle final fica em
`outputs/<slug>-release/<build_id>/`, onde `build_id` é o SHA-256 completo (com
prefixo `build-`) da proveniência e do inventário registrados no manifesto v2.
Substitua `<build_id>` nos exemplos pelo diretório retornado pelo comando `run`.
Releases legados não são migrados nem sobrescritos.

O Publisher copia os artefatos (sem hardlinks), verifica o manifesto e todos os
hashes em `data/release-staging/` e promove o diretório completo por rename
atômico. Esses diretórios devem estar no mesmo volume. Uma nova tentativa verifica
e reutiliza o release íntegro, inclusive após falha de registro ou publicação;
um release divergente é rejeitado sem reparo automático. O custo dessa proteção
é espaço adicional no disco para as cópias. Backups e permissões do sistema de
arquivos continuam necessários: hashes não substituem assinatura ou armazenamento WORM.

No Hugging Face, novos releases ocupam `builds/<build_id>/` e são publicados
em um único commit condicionado ao SHA anterior. Um caminho já existente é
verificado, não sobrescrito; o log retorna uma URL vinculada ao commit exato.
Os exemplos de consumo devem apontar para o build desejado, não para uma
suposta versão mais recente. A importação de manifestos v2 exige o bundle
completo; manifestos v1 permanecem importáveis como metadados legados.

#### Integridade do snapshot upstream

Antes de usar um snapshot, a fábrica consulta o inventário completo de arquivos
com metadados do commit exato no Hugging Face Hub. Cada arquivo é verificado
pelo tamanho e pelo OID Git (SHA-1 de blob, para arquivos Git comuns) ou pelo
SHA-256 LFS (para arquivos LFS). O SHA-256 dos bytes locais de todos os arquivos
também é calculado, incluindo arquivos de configuração, tokenizers, shards e
arquivos em subdiretórios. Não são usados timestamps ou o cache de metadados do
SDK como prova de integridade.

A verificação rejeita caminhos inseguros, colisões de nomes entre Windows e
Linux, links simbólicos/junções, arquivos inesperados, metadados incompletos e
conteúdo divergente. Há uma tentativa de download forçado apenas para cada
arquivo ausente ou divergente, sempre na revisão fixada. Arquivos extras não
são apagados; inspecione o diretório e mova os arquivos inesperados antes de
tentar novamente. Somente os metadados internos em `.cache/huggingface/` são
excluídos do inventário de arquivos do modelo.

A identidade `upstream_snapshot_id` integra o fingerprint versão 5 (inclusive
para execuções sem imatrix), o estado e o manifesto de publicação, junto com
os hashes, tamanhos e evidências remotas de todos os arquivos. Builds de
versões anteriores não são retomados pela primeira vez com essa nova
identidade; snapshots existentes são verificados e podem ser reutilizados.
A origem é revalidada depois de uma nova conversão, antes de registrar seu
resultado, e antes de publicar. Isso exige leituras sequenciais adicionais dos
pesos grandes, mas não os carrega inteiramente em RAM.

A verificação depende da disponibilidade e da integridade dos metadados
retornados pelo Hub; não é uma atestação assinada independente nem verifica
semântica/arquitetura de todos os formatos de modelo. Repositórios sem
metadados de digest suportados falham de forma explícita. O bloqueio entre
processos para eliminar janelas de concorrência permanece uma etapa separada.

#### Identidade da calibração e imatrix

Quando `imatrix` está habilitada, o pipeline captura o corpus antes de calcular o
fingerprint. O SHA-256, o tamanho, a origem (externa ou sintética) e a receita
efetiva da imatrix são registrados no estado da execução e em `MANIFEST.json`.
O corpus externo UTF-8 mantém seus bytes originais, inclusive as quebras de linha;
o corpus sintético é gravado diretamente em UTF-8. A decisão adaptativa de
contexto e camadas na GPU é tomada uma única vez por execução:

| VRAM livre | Contexto | Camadas solicitadas na GPU |
|---|---:|---:|
| >= 10000 MiB | 1024 | 99 |
| 6000–9999 MiB | 512 | 64 |
| < 6000 MiB | 256 | 32 |

A receita também registra threads, formato de saída, opções de parsing, probe e
chunks. Variações de VRAM dentro da mesma faixa não invalidam o cache; mudanças
de receita ou conteúdo geram outro fingerprint. O corpus materializado e a
imatrix são verificados antes da publicação. Arquivos corrompidos em uma
retomada invalidam as etapas dependentes, e novas tentativas de imatrix usam
diretórios separados. Execuções antigas com imatrix são invalidadas uma vez
pela nova versão do fingerprint; execuções sem imatrix mantêm a identidade
anterior.

A receita registra os argumentos solicitados ao llama.cpp, não o offload real,
nem comprova a representatividade estatística ou a reprodutibilidade bit a bit
da calibração. O bloqueio entre processos continua sendo uma etapa separada.

### 6. Serving Inteligente em Modo Roteador (`serve`) — Papel 5
Inicia o `llama-server.exe` em modo roteador com carregamento sob demanda (`--models-autoload`), despejo LRU por margem de VRAM (`--models-memory-margin 512`), porta automática (`--port 0`), contexto nativo (`-c 0`) protegido por auto-fit (`-fit on --fit-target 512 --fit-ctx 4096`), Flash Attention (`-fa on`), KV cache `q8_0` (`-ctk q8_0 -ctv q8_0`), slots unificados (`-np -1`), especulação `ngram-mod` e cache persistente em disco (`-cdisk data/prompt-cache --cache-disk-max-size 4096`):
```powershell
uv run gguf-mlops-factory serve
```

Opções úteis:
- **Modelo específico:** `uv run gguf-mlops-factory serve -m outputs/Qwen2.5-3B-Instruct-release/<build_id>/Qwen2.5-3B-Instruct-Q8_0.gguf`
- **Modelos com camadas MTP nativas:** `uv run gguf-mlops-factory serve --spec-type draft-mtp,ngram-mod`
- **Modelo draft externo:** `uv run gguf-mlops-factory serve -m modelo.gguf -md draft.gguf --draft-max 8 --draft-min 2`
- **Limitar contexto manualmente:** `uv run gguf-mlops-factory serve -c 16384`

---

## Estrutura do Projeto

- `src/gguf_mlops_factory/core/`: Configurações (`pydantic-settings`), contratos (`contracts.py`), helpers seguros de filesystem/hash (`fs.py`), exceções tipadas, protocolos (`TypedDict`/`Protocol`) e logs estruturados (`structlog`).
- `src/gguf_mlops_factory/adapters/`: Integração real com `nvidia-smi`/CIM Windows, pacote modular `llama_cpp/` (Papéis 1 a 5) e `huggingface-hub` (`hf_transfer`).
- `src/gguf_mlops_factory/features/`: Os estágios do pipeline (`preflight`, `acquisition`, `conversion`, `calibration`, `imatrix`, `quantizer`, `quality`, `publisher`, `orchestrator`).
- `src/gguf_mlops_factory/registry/`: Registry SQLite em WAL (`store.py`), catálogo de capacidades (`catalog.py`) e ingestão/migração (`ingestion.py`).
- `src/gguf_mlops_factory/api/`: Control plane HTTP stdlib (`server.py`) com limite de payload/autenticação e gerenciador assíncrono limitado/cancelável (`jobs.py`).
- `src/gguf_mlops_factory/evolution/`: Benchmark empírico (`llama-bench`) e destilação automática de lições para `evals/pending_rules.md`, `AGENTS.md` e `.github/skills/`.
- `.github/workflows/ci.yml`: Gate de CI portátil em Linux e Windows, com lockfile validado, lint, tipagem e testes sem hardware específico.
- `tests/`: Suíte de testes unitários, integração, segurança e confiabilidade; testes de hardware real são marcados com `hardware`.


## Registry SQLite e Model Capability Catalog

A publicação local registra automaticamente o `MANIFEST.json` no banco
`data/registry.sqlite3`. Manifestos já existentes podem ser importados explicitamente:

```powershell
uv run gguf-mlops-factory registry import-manifest .\outputs\model-release\<build_id>\MANIFEST.json
```

Registre metadados funcionais e estimativas de memória:

```powershell
uv run gguf-mlops-factory registry add-capability `
  --model-id org/model `
  --architecture llama `
  --max-context 32768 `
  --modalities text,image `
  --quants Q4_K_M,Q5_K_M `
  --vram Q4_K_M=7600,Q5_K_M=9000
```

Consulte o catálogo combinando modalidade, contexto, quantização, VRAM e métricas
de avaliação:

```powershell
uv run gguf-mlops-factory registry search `
  --modality text `
  --modality image `
  --min-context 8192 `
  --max-vram-mb 8192 `
  --quant Q4_K_M `
  --max-mean-kld 0.05 `
  --min-top-p 95 `
  --eval-file-sha256 <CORPUS_SHA256> `
  --eval-context-size 4096
```

Migre históricos legados quando os artefatos puderem ser resolvidos sem ambiguidade:

```powershell
uv run gguf-mlops-factory registry migrate-history
```

O Registry usa o schema SQLite v4. A migração preserva registros anteriores e
não inventa evidência ausente: o manifesto completo de um build já existente só
fica disponível após a reimportação do original, compatível com os dados
anteriores. Novas publicações preservam o manifesto integral, incluindo
toolchain, calibração, snapshot upstream e inventário.

```powershell
uv run gguf-mlops-factory registry show-manifest <build_id>
```

O catálogo não infere capacidades a partir do nome do modelo. Os metadados
funcionais são declarações no nível do modelo (`capability_scope`), não
certificações de cada build. `available_quants` contém a declaração manual e
`registered_quants` contém as quantizações dos pesos registrados. Se existirem
pesos registrados, os filtros de quantização, qualidade e VRAM selecionam
artefatos concretos; sem pesos, somente a declaração do modelo pode satisfazer
consultas compatíveis. O campo `match_scope` distingue esses casos. Use
`--require-registered-artifact` para excluir declarações sem artefato, e
`--build-id`, `--model-revision` ou `--build-validation-status` para restringir
a versão. Registro não garante que o arquivo ainda exista no disco.

Registre uma medição de memória de um artefato específico (o ID completo é
retornado em `matching_artifacts`):

```powershell
uv run gguf-mlops-factory registry add-resource-profile `
  --model-id org/model `
  --quant Q4_K_M `
  --artifact-id <artifact_id> `
  --measured `
  --vram-mb 7600 `
  --context-size 8192 `
  --gpu-name "NVIDIA GeForce RTX 3060" `
  --source manual
```

Uma medição antiga sem ID continua armazenada no nível do modelo/quantização,
mas não comprova a VRAM de um build específico. Perfis estimados nesse nível
continuam utilizáveis, identificados pelo campo `evidence_scope`. Medições
vinculadas a artefatos exigem GPU e contexto explícitos. O filtro
`--measured-vram-only` exige uma medição mesmo sem limite de VRAM;
`--gpu-name` restringe a GPU. Uma medição com contexto desconhecido não satisfaz
um contexto mínimo explícito. A medição é cadastrada pelo operador; o catálogo
não mede VRAM automaticamente.

Os filtros de qualidade, versão e perfis de recursos são correlacionados ao
mesmo artefato. Os filtros de qualidade também precisam corresponder à mesma
avaliação (incluindo corpus, baseline e contexto, quando informados).
As estimativas e medições mínimas retornadas referem-se aos candidatos
selecionados, enquanto `matching_resource_profiles` identifica os perfis que
atendem às restrições. A API `POST /catalog/query` aceita os mesmos filtros
por meio de `RegistryQuery`.


## Recuperação de jobs e reconciliação de releases

O comando `serve-api` persiste os jobs, solicitações de cancelamento, resultados
e eventos em `data/jobs.sqlite3`, separado do Registry. Uma única instância
possui o banco por vez, por meio de um lock do sistema operacional. O lock
permanece até os workers ativos terminarem. Instâncias embutidas de
`JobManager` podem optar pelo armazenamento persistente com `database_path`.

Após uma interrupção do processo, jobs que estavam enfileirados ou executando
são marcados `interrupted` (ou `cancelled` quando havia cancelamento
explicitamente solicitado). Nenhum build é disparado automaticamente no
reinício. Consulte `GET /jobs/<job_id>` e solicite
`POST /jobs/<job_id>/retry` para criar uma nova tentativa, com ID próprio e
`parent_job_id` apontando para a tentativa anterior. O endpoint
`POST /builds` aceita também `revision`; a primeira execução registra o
SHA de origem antes do pipeline e a tentativa seguinte reutiliza esse SHA
quando disponível. Se ainda não existia SHA resolvido, a referência será
resolvida na tentativa seguinte. Alterações no corpus, receitas ou toolchain
podem resultar em outro fingerprint; não é uma promessa de replay bit a bit.

O cancelamento de um job ainda enfileirado é imediato. Durante a execução é
cooperativo; se a publicação terminou com sucesso antes do cancelamento surtir
efeito, o resultado bem-sucedido e seu diretório são preservados. Em falha de
persistência, o gerenciador deixa de aceitar jobs; uma retomada explícita pode
ser necessária. Jobs anteriores à adoção da persistência não são recuperáveis.

A execução do pipeline usa um lock exclusivo por raiz da fábrica para evitar
duas execuções simultâneas sobre caches e checkpoints compartilhados. O estado
canônico é armazenado em `data/runs/<slug>/<fingerprint>/PIPELINE_STATE.json`;
`data/state/<slug>.json` permanece como visão da última execução e origem
de migração compatível. Retomar um fingerprint anterior reaproveita somente
os artefatos existentes e verificados pelo pipeline. O lock não gerencia
processos nativos órfãos nem outros comandos que não executem o orquestrador.

Verifique a consistência física dos releases v2 no diretório de outputs:

```powershell
uv run gguf-mlops-factory registry reconcile-releases
```

A auditoria verifica o inventário e os hashes dos bundles, compara-os com
os registros e relata releases ausentes, corrompidos, conflitantes ou sem
proveniência completa. Para registrar evidência ausente de um bundle íntegro,
execute explicitamente:

```powershell
uv run gguf-mlops-factory registry reconcile-releases --repair
```

A reparação não apaga arquivos, não sobrescreve registros conflitantes nem
publica novamente no Hub. A auditoria considera o layout versionado dentro
do outputs configurado; arquivos legados ou bundles externos não são
migrados automaticamente. A abertura do Registry pode inicializar ou migrar
o schema, mas o modo sem `--repair` não registra releases.

## Segurança e operação da API

O control plane é destinado a operadores confiáveis. Por padrão, escuta em
`127.0.0.1:8088`; binds fora do loopback exigem `API_KEY`. Configure uma chave
de operador longa e aleatória via ambiente (não por argumento de linha de
comando, que pode aparecer na lista de processos). Opcionalmente, configure
`API_READ_KEY`, distinta da primeira, para acesso somente de leitura. As duas
aceitam `Authorization: Bearer ...` **ou** `X-API-Key`, não ambos simultaneamente.
O modo local sem chave permanece disponível para desenvolvimento.

| Endpoint | Acesso com chaves configuradas |
|---|---|
| GET /health | Público; estado resumido |
| GET /ready, GET /metrics | Leitor ou operador |
| GET /models, GET /jobs, GET /jobs/{job_id} | Leitor ou operador |
| POST /catalog/query | Leitor ou operador |
| POST /builds, POST /jobs/{job_id}/retry, POST /jobs/{job_id}/cancel | Operador |

Use proxy reverso com TLS, firewall e limites de taxa e de duração de conexão
para acesso remoto; a API stdlib não implementa TLS, identidade por usuário,
isolamento multi-tenant ou rate limit por IP. Não exponha o listener HTTP
diretamente à Internet. Em modo autenticado, detalhes de carga saem de
`/health` e ficam em `/metrics`. As listas `/models`, `/jobs` e
`/catalog/query` aceitam `?offset=0&limit=100` (máximo 500 por página);
`count` é o tamanho da página e `total` é o número de resultados. A paginação
do catálogo limita a resposta, mas não evita a leitura integral da consulta
interna ao Registry.

A API rejeita propriedades de build desconhecidas, quantizações não suportadas,
JSON ambíguo, revisões inválidas, payloads maiores que 1 MiB e desativação da
proteção de RAM. Para corpus externos, provisionar apenas arquivos `.txt` não
sensíveis em `data/api-corpora/` (máximo 64 MiB por arquivo). O caminho pode
ser relativo à pasta ou absoluto, desde que resolva dentro dela. A política
também é aplicada a retries e novamente antes do worker da CLI iniciar.
A pasta deve permanecer sob controle do operador; a API não protege contra
um adversário com acesso local de escrita ou substituições durante a execução.
O comando local `run` mantém suas opções existentes.

Os limites configuráveis incluem:
- `API_MAX_CONNECTIONS=16`: excesso de conexões recebe 503 antes de criar thread.
- `API_MAX_PENDING_JOBS=32`: trabalhos pendentes (incluindo execução) recebem
  429 quando a capacidade se esgota.
- `API_MAX_RETAINED_JOBS=10000`: a CLI recusa novos jobs com 503 ao alcançar o
  limite de histórico; não apaga tentativas, releases ou evidências existentes.

O limite de histórico é uma política conservadora de retenção, não uma rotina
de expurgo. Monitore a capacidade, ajuste-a conforme recursos e mantenha backups
consistentes dos bancos SQLite com a API parada. Arquivamento seletivo, expurgo,
quotas por usuário e armazenamento distribuído não são implementados.

`/ready` verifica se o gerenciador está ativo e se os bancos são legíveis;
não garante GPU, espaço em disco, conectividade com o Hub ou capacidade
de aceitar um novo build. `/metrics` fornece contagens de status HTTP agregadas
por classe, rejeições de conexões e contagens de jobs por estado/capacidade
sem IDs de usuário ou modelo. Os contadores HTTP são reiniciados com o processo;
o histórico de jobs é persistido. As respostas incluem `X-Request-ID`.
Configure `LOG_FORMAT=json` para logs estruturados; os logs de API não incluem
headers, corpo ou URL bruta e correlacionam submissões e retries pelo ID de job.
As mensagens de falha da API não incluem exceções internas de armazenamento.
Proteja também os logs de pipeline e os arquivos locais; não são um sandbox
para modelos ou executáveis de origem desconhecida.

## Qualificação do release e benchmarks reproduzíveis

O comando `run` continua gerando um bundle local v2 imutável e registrando
seu manifesto como `unvalidated`. A qualificação é uma evidência **separada**:
um gate aprovado não altera o manifesto, o build ID nem declara capacidades
funcionais ou multimodais que não tenham sido testadas.

Use o baseline exato registrado como pai do release (consulte o checkpoint
`data/runs/<slug>/<fingerprint>/PIPELINE_STATE.json`, campo `base_gguf`).
Escolha um corpus de avaliação representativo, **independente** da calibração.
Execute uma avaliação para cada GGUF de pesos do bundle:

```powershell
uv run gguf-mlops-factory eval-quality --base-model <base.gguf> --model <release>/model-Q4_K_M.gguf --eval-file <evaluation.txt> --name model --quant-type Q4_K_M --ctx-size 512
uv run gguf-mlops-factory bench --model <release>/model-Q4_K_M.gguf --name model --quant-type Q4_K_M --depth 0
uv run gguf-mlops-factory registry gate-release <release> --eval-file <evaluation.txt> --ctx-size 512 --max-kld 0.05 --min-top-p 95
```

Repita `eval-quality` para todas as quantizações do release. Se usar
`--chunks` na avaliação, informe o mesmo valor no gate. O critério também
permite um teto opcional `--max-ppl`. Os limites são decisões configuráveis
do operador, não garantias universais de qualidade. O gate verifica os hashes
de todos os artefatos do bundle, a evidência do Registry, o baseline, corpus,
contexto, chunks, threads e identidade completa do toolchain. A observação
compatível mais recente tem precedência: evidência ausente, métricas inválidas,
corpus idêntico à calibração, ou resultado abaixo dos critérios bloqueiam
a aprovação. Relatórios são salvos em `evals/gates/<build_id>/<report_id>.json`,
fora do bundle imutável. O comando retorna código diferente de zero se bloqueado.

Para publicar **somente após aprovação**, adicione a opção
`--publish-repo org/repo` ao comando `registry gate-release`. O comando
`run --publish-repo` legado continua disponível por compatibilidade e não
executa o gate automaticamente. Em produção, use o caminho de publicação
qualificada; não confunda a aprovação numérica de pesos com validação de
chat, embeddings, tool calling ou projetores multimodais.

O cache de logits usa SHA-256 integral de baseline e corpus, parâmetros de
avaliação e identidade do build nativo. O arquivo de logits e sua informação
de tamanho/hash são verificados antes de reutilização; caches antigos não
são usados como evidência. Os inputs e a identidade nativa são revalidados
após a execução. Avaliações modernas registram a identidade do alvo, dados,
logits, protocolo, limites e métricas em um registro distinto por observação.
Histórico legado não certifica gates. A interpretação de PPL/KLD/top-p
não substitui testes de tarefa; a execução usa a política de offload padrão
do binário no teste de qualidade, sem promessa de igualdade bit a bit entre
drivers e hardwares.

O benchmark fixa prompt de 512 tokens, geração de 128 tokens, cinco
repetições, KV cache q8_0, Flash Attention e as threads configuradas.
Cada profundidade requer observações de prompt e geração válidas. O
schema 5 do Registry preserva benchmarks antigos e adiciona o protocolo
JSON das novas observações, com identidade do artefato, toolchain, parâmetros
e informações de CPU/GPU/driver disponíveis. Regressões modernas só são
comparadas com protocolos correspondentes e evidência de hardware disponível;
resultados históricos sem proveniência não certificam essas comparações.
O gate atual usa métricas de qualidade, não um mínimo de throughput.

Qualidade e benchmark compartilham o lock de execução do pipeline, incluindo
a gravação do histórico, e cada subprocesso dessas duas operações tem um
timeout configurável por `NATIVE_EVAL_TIMEOUT_SECONDS` (padrão 7200 segundos).
Isso não constitui um supervisor de processos órfãos. A leitura de RAM no
Linux utiliza `MemAvailable` em `/proc/meminfo` (telemetria do host, não
uma quota de cgroup); Windows mantém CIM.

### Validação nativa opcional

A suíte portátil não baixa modelos nem executa GPU. O teste
`tests/features/test_native_release_e2e.py` é opt-in e utiliza uma raiz
temporária isolada. Ele executa aquisição por SHA, conversão, calibração
externa, imatrix, Q4_K_M, empacotamento, avaliação, benchmark e gate,
sem realizar upload. Requer GPU NVIDIA, CUDA/toolchain compatível, disco,
rede para o Hub e o llama.cpp, um modelo pequeno suportado e corpora
independentes suficientemente extensos. Configure:

- `GGUF_NATIVE_E2E=1`
- `GGUF_E2E_REPO_ID`
- `GGUF_E2E_MODEL_REVISION` (SHA completo de 40 caracteres)
- `GGUF_E2E_LLAMA_COMMIT` (SHA completo de 40 caracteres)
- `GGUF_E2E_CALIBRATION_FILE` e `GGUF_E2E_EVAL_FILE`
- Opcionalmente `GGUF_E2E_MAX_KLD=0.10` e `GGUF_E2E_MIN_TOP_P=90`

```powershell
uv run pytest --strict-markers -m hardware tests/features/test_native_release_e2e.py
```

Não execute sem reservar os recursos e verificar a origem e licença do modelo.
A aprovação exige que as métricas reais cumpram os critérios informados.
