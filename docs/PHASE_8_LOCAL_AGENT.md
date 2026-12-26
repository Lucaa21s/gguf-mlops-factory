# Fase 8 — Runbook para o agente de IA local

**Status:** planejamento e instruções de execução. As atividades abaixo não
foram concluídas pelo agente que documentou a Fase 7. O PR #12 foi integrado
na `main`; o commit de referência da integração é
`0762f793a4d4915cbd84692431820989da5b00a7`. Revalide o HEAD real antes de agir.

## 1. Missão e regras

Você é o agente técnico local do `gguf-mlops-factory`. Seu objetivo é fechar a
lacuna entre testes portáteis e operação comprovada em hardware real, e evoluir
qualificação, promoção, publicação, retenção e recuperação de releases sem
romper os contratos existentes. Leia também [README.md](../README.md) e as
instruções dos agentes em [`.github/agents/`](../.github/agents/).

- Comunicação e relatório em **pt-BR**. Código, docstrings, testes, mensagens
  de erro e commits em **inglês**.
- Preserve `main`, alterações locais do usuário, lockfile e dados existentes.
  Trabalhe em branch de feature a partir da `main` atualizada e verificada.
  Não faça merge, force-push, reset destrutivo, stash automático ou alteração
  direta de `main`. Não faça commit/push/PR sem autorização conforme as regras
  do repositório. Se trabalhar com especialistas, não editem o mesmo arquivo
  simultaneamente; quando não houver especialistas, opere sequencialmente.
- Não invente SHA, métricas, capacidade de modelo, resultados de testes ou logs.
  Distinga `passed`, `failed`, `skipped`, `blocked` e `not run`. Não considere
  os registros históricos em `evals/` como prova para o código atual.
- Downloads, compilação nativa e execução intensiva precisam de autorização
  explícita para os inputs, orçamento de disco/RAM/VRAM, janela de execução e
  raiz de teste. Instalações de driver/CUDA/MSVC e alterações de sistema também
  precisam de consentimento separado. Não desative guardas para forçar sucesso.
- Publicação remota, mudança de visibilidade, arquivos apagados, expurgo e
  execução de testes destrutivos fora de fixture isolada exigem autorização
  separada. Não revele tokens, dados privados, conteúdo de `.env`, corpora ou
  credenciais nos logs, PR ou relatório. Se o recurso/credencial faltar, pare e
  explique precisamente como o operador pode fornecê-lo.
- Valide cada passo antes de avançar; corrija a causa de falhas com reprodução
  mínima, testes e diff pequeno. Não reescreva o projeto nem invente uma nova
  arquitetura sem evidência concreta de necessidade.

## 2. Dependências e entregas

| Ordem | Subfase | Saída esperada | Dependência |
|---|---|---|---|
| 8.0 | Diagnóstico local | Inventário, baseline CI/portátil, recursos e inputs autorizados | HEAD verificado |
| 8.1 | Ensaio nativo | Evidência E2E real, release reconciliado e qualificado, smoke de serving/retry | 8.0 |
| 8.2 | Governança | Registro transacional de promoção e rollback, seleção explícita | 8.1; use evidências reais para priorizar |
| 8.3 | Publicação | Recibo idempotente e reconciliação remota | 8.2 |
| 8.4 | Retenção | Inventário de dependências, planos dry-run e aplicação opt-in segura | 8.2–8.3 |
| 8.5 | Recuperação/CI | Exercícios de falha em fixture, CI portátil verde, procedimento opt-in nativo | 8.1–8.4 |

A primeira autorização para executar este runbook não é autorização ampla
para operações irreversíveis. Se 8.1 estiver bloqueada por hardware, reporte;
pode preparar testes portáteis/planejamento das subfases seguintes apenas se
autorizado, sem proclamar a etapa nativa concluída. Não avance de forma
silenciosa sobre um gate obrigatório.

## 3. Fase 8.0 — Preparação do host

1. No checkout existente, examine a árvore e os arquivos locais, branches e
   instruções. Use inicialmente operações somente de leitura:

   ```text
   git status --short --branch
   git branch --show-current
   git log -5 --oneline
   git rev-parse HEAD
   git remote -v
   ```

   Confirme repositório `Lucaa21s/gguf-mlops-factory` e Fase 7 integrada. Se houver
   alterações não suas, não as mova, apague ou inclua em commit. Confirme a base
   remota e o CI mais recente (via GitHub ou CLI autenticada) antes de abrir
   branch. Após autorização e com checkout adequado, uma opção é
   `git fetch origin` seguido de `git switch -c feat/phase-8-operations origin/main`.
   Se a branch já existir, inspecione-a e reutilize apenas quando apropriado;
   evite criar outra que duplique trabalho existente. Não execute o comando
   automaticamente sobre um checkout sujo. Se este runbook ainda estiver em
   PR, leia o arquivo na branch de documentação ou peça ao operador para
   integrá-la antes de iniciar a implementação.
2. Identifique sistema, CPU, RAM disponível, GPU(s), driver, VRAM disponível,
   compute capability, disco/volume livre e limite real de memória (inclusive
   cgroup se Linux em container). Não deduza do perfil RTX 3060 do README.
   Liste versões existentes de `uv`, Python, Git, CMake, Ninja, CUDA e compilador.
   Não instale ferramentas do sistema sem autorização. Verifique processos
   concorrentes de inferência e builds; não finalize processos de terceiros.

   Windows (Developer PowerShell x64 com MSVC):

   ```powershell
   uv --version
   git --version
   cmake --version
   ninja --version
   nvcc --version
   Get-Command cl.exe
   nvidia-smi
   Get-CimInstance Win32_OperatingSystem | Select-Object BuildNumber,TotalVisibleMemorySize,FreePhysicalMemory
   Get-PSDrive -PSProvider FileSystem
   ```

   Linux (Bash):

   ```bash
   uv --version
   git --version
   cmake --version
   ninja --version
   nvcc --version
   cc --version
   nvidia-smi
   grep -E '^(MemTotal|MemAvailable):' /proc/meminfo
   df -h .
   ```

   Se `ninja` não estiver disponível, verifique a estratégia de gerador do
   CMake; não presuma que o comando faltante é necessariamente fatal. Não
   publique a saída completa de variáveis de ambiente. Registre só o necessário.
3. Se autorizado a sincronizar dependências do projeto, execute a partir da raiz
   de código (PowerShell ou Bash), sem atualizar o lockfile:

   ```text
   uv python install 3.13
   uv sync --locked --group dev --python 3.13
   uv run --no-sync poe check-portable
   git status --short
   ```

   Registre os resultados de Ruff, mypy e pytest. Referência histórica: 238
   passados e 6 excluídos em cada SO no PR #12; use o resultado real do HEAD.
4. Solicite/valide os inputs antes de qualquer download ou build nativo:

   | Entrada requerida | Critério |
   |---|---|
   | Raiz de execução | Nova/exclusiva, fora do checkout ou em área local autorizada; mesmo volume para staging e outputs. |
   | Modelo | Repo Hugging Face de pequeno porte (adequado à RAM/VRAM/disco), acesso e licença revisados, arquitetura suportada no conversor escolhido. |
   | Revisão do modelo | SHA completo de 40 hex, existente na origem. Sem `main`/tag mutável. |
   | Toolchain | SHA completo de 40 hex do llama.cpp confiável e compatível, `CUDA_ARCHITECTURES` efetivo do host. |
   | Calibração | `.txt` UTF-8 existente, representativo, sem dados pessoais/segredos; fonte/licença e SHA-256. |
   | Avaliação | `.txt` UTF-8 existente, conjunto independente (sem reusar calibração), suficiente para gerar chunks; fonte/licença e SHA-256. |
   | Política | PPL completa, teto Mean KLD, piso Same Top-P; fixados antes do ensaio (exemplo 0.05 e 95%, com justificativa do domínio). |
   | Orçamento | Cota de disco de pico (pesos, cópias, logits, build e temporários), tempo disponível e guardas de recursos respeitadas. |

   Hashes diferentes são necessários, mas não comprovam independência das
   amostras; descreva origem, divisão de dados e verificação de sobreposição.
   Utilize corpora do operador ou de fonte licenciada e não confidencial; não
   improvise textos de calibração como evidência representativa. Se o agente
   não puder verificar licença, download/rede ou espaço, status `blocked`.

## 4. Fase 8.1 — Validação nativa real

### 4.1 Teste automatizado existente

O teste `tests/features/test_native_release_e2e.py` é a primeira prova nativa.
Selecione **somente** este teste antes de executar suítes de hardware mais amplas.
Ele cria uma raiz própria via `tmp_path`, inclusive checkout/compilação e
snapshot, copia corpora, quantiza Q4_K_M e testa qualidade/benchmark/gate. Não
faz upload. Não execute simultaneamente com outro build ou servidor de GPU.

Prepare as variáveis de processo com os valores **já validados e autorizados**.
Não copie os placeholders literalmente. Valide todos os caminhos como absolutos,
novos quando exigido e dentro do volume autorizado, sem symlinks/junções nos
pais; confirme os dois SHAs por regex de 40 hex e consulta à fonte. As instruções PowerShell e Bash são
alternativas; os comandos seguintes assumem que você está na raiz de código.

```powershell
$ErrorActionPreference = 'Stop'
$env:GGUF_NATIVE_E2E = '1'
$env:GGUF_E2E_REPO_ID = '<approved-org/model>'
$env:GGUF_E2E_MODEL_REVISION = '<40-hex-model-sha>'
$env:GGUF_E2E_LLAMA_COMMIT = '<40-hex-llama-sha>'
$env:GGUF_E2E_CALIBRATION_FILE = '<absolute-calibration.txt>'
$env:GGUF_E2E_EVAL_FILE = '<absolute-evaluation.txt>'
$env:GGUF_E2E_MAX_KLD = '0.05'
$env:GGUF_E2E_MIN_TOP_P = '95'
# Defina CUDA_ARCHITECTURES, CPU_THREADS conforme a máquina; mantenha guardas.
$env:LOG_FORMAT = 'json'
# Use uma pasta temporária nova (pytest pode apagar basetemp existente).
$TestTemp = '<new-absolute-exclusive-pytest-directory>'
if (Test-Path -LiteralPath $TestTemp) { throw 'Pytest directory must be new.' }
uv run --no-sync pytest --strict-markers -m hardware -rs --basetemp $TestTemp tests/features/test_native_release_e2e.py
if ($LASTEXITCODE -ne 0) { throw 'Native E2E failed.' }
```

```bash
# Defina os valores reais; rode em shell de execução dedicado.
set -euo pipefail
export GGUF_NATIVE_E2E=1
export GGUF_E2E_REPO_ID='<approved-org/model>'
export GGUF_E2E_MODEL_REVISION='<40-hex-model-sha>'
export GGUF_E2E_LLAMA_COMMIT='<40-hex-llama-sha>'
export GGUF_E2E_CALIBRATION_FILE='<absolute-calibration.txt>'
export GGUF_E2E_EVAL_FILE='<absolute-evaluation.txt>'
export GGUF_E2E_MAX_KLD=0.05 GGUF_E2E_MIN_TOP_P=95
export LOG_FORMAT=json
# Exporte CUDA_ARCHITECTURES e CPU_THREADS ajustados ao host.
TEST_TEMP='<new-absolute-exclusive-pytest-directory>'
if [[ -e "$TEST_TEMP" || -L "$TEST_TEMP" ]]; then
    printf 'Pytest directory must be new.\n' >&2; exit 1
fi
uv run --no-sync pytest --strict-markers -m hardware -rs --basetemp "$TEST_TEMP" tests/features/test_native_release_e2e.py
```

Se o operador optar pelos defaults do teste (KLD <= 0.10, Top-P >= 90%),
registre essa política **antes** do ensaio, em vez de modificar o limite após
resultado ruim. Um `skipped` por falta de opt-in não é aprovação. Se falhar,
registre etapa, comando, código de saída, trecho de log sanitizado e causa
provável baseada em evidência. Inspecione o código (adaptador/parser/receita)
e o binário real antes de ajustar testes. Não relaxe a política, não altere
manifestos/checkpoints para contornar erros nem desative o teste para passar.

### 4.2 Ensaio operacional CLI (raiz persistente isolada)

Após aprovação do E2E, use o mesmo modelo/toolchain/corpora. Este ensaio gera
outros artefatos e **pode baixar e compilar novamente**; confirme orçamento.
Se não houver recursos para uma segunda execução, preserve a raiz do pytest e
use a evidência real obtida para planejar, registrando o ensaio manual pendente.
Não copie uma build nativa para outro checkout e não reutilize um stamp sem
verificar identidade. Crie uma raiz nova sob um volume aprovado, copie corpora
para dentro (o pipeline requer contenção do corpus de calibração), use nomes
neutros e estabeleça `GGUF_FACTORY_ROOT` explicitamente. Este diretório é local
não versionado. Mantenha `.env` no checkout; não copie credenciais para relatórios.

PowerShell (variáveis `GGUF_E2E_*` desta seção já configuradas):

```powershell
$ErrorActionPreference = 'Stop'
$env:GGUF_FACTORY_ROOT = '<new-absolute-authorized-factory-root>'
if (Test-Path -LiteralPath $env:GGUF_FACTORY_ROOT) { throw 'Factory root must be new.' }
New-Item -ItemType Directory -Path (Join-Path $env:GGUF_FACTORY_ROOT 'data/calibration') -Force | Out-Null
$Calibration = Join-Path $env:GGUF_FACTORY_ROOT 'data/calibration/calibration.txt'
$Evaluation = Join-Path $env:GGUF_FACTORY_ROOT 'data/calibration/evaluation.txt'
Copy-Item -LiteralPath $env:GGUF_E2E_CALIBRATION_FILE -Destination $Calibration
Copy-Item -LiteralPath $env:GGUF_E2E_EVAL_FILE -Destination $Evaluation
$env:LLAMA_CPP_COMMIT = $env:GGUF_E2E_LLAMA_COMMIT
$Slug = 'phase8-native'
function Invoke-Factory {
    uv run --no-sync gguf-mlops-factory @args
    if ($LASTEXITCODE -ne 0) { throw "Factory command failed (exit $LASTEXITCODE)." }
}
Invoke-Factory preflight
Invoke-Factory build-toolchain --pin-commit $env:LLAMA_CPP_COMMIT
Invoke-Factory run --repo-id $env:GGUF_E2E_REPO_ID --revision $env:GGUF_E2E_MODEL_REVISION --slug $Slug --outtype bf16 --quant Q4_K_M --external-corpus $Calibration
$State = Get-Content -Raw (Join-Path $env:GGUF_FACTORY_ROOT "data/state/$Slug.json") | ConvertFrom-Json
$Bundle = $State.bundle_dir
$Base = $State.base_gguf
$Manifest = Get-Content -Raw (Join-Path $Bundle 'MANIFEST.json') | ConvertFrom-Json
$Weights = @($Manifest.files | Where-Object { $_.role -eq 'weights' })
```

Bash equivalente:

```bash
set -euo pipefail
export GGUF_FACTORY_ROOT='<new-absolute-authorized-factory-root>'
if [[ -e "$GGUF_FACTORY_ROOT" || -L "$GGUF_FACTORY_ROOT" ]]; then
    printf 'Factory root must be new.\n' >&2; exit 1
fi
mkdir -p "$GGUF_FACTORY_ROOT/data/calibration"
CAL="$GGUF_FACTORY_ROOT/data/calibration/calibration.txt"
EVAL="$GGUF_FACTORY_ROOT/data/calibration/evaluation.txt"
cp -- "$GGUF_E2E_CALIBRATION_FILE" "$CAL"
cp -- "$GGUF_E2E_EVAL_FILE" "$EVAL"
export LLAMA_CPP_COMMIT="$GGUF_E2E_LLAMA_COMMIT"
SLUG=phase8-native
factory() { uv run --no-sync gguf-mlops-factory "$@"; }
factory preflight
factory build-toolchain --pin-commit "$LLAMA_CPP_COMMIT"
factory run --repo-id "$GGUF_E2E_REPO_ID" --revision "$GGUF_E2E_MODEL_REVISION" --slug "$SLUG" --outtype bf16 --quant Q4_K_M --external-corpus "$CAL"
STATE="$GGUF_FACTORY_ROOT/data/state/$SLUG.json"
BUNDLE=$(uv run --no-sync python -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8"))["bundle_dir"])' "$STATE")
BASE=$(uv run --no-sync python -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8"))["base_gguf"])' "$STATE")
```

**Ponto de controle:** confirme que o checkpoint canônico existe e corresponde
à visão `data/state`, SHA de modelo, pin de llama.cpp, `run_fingerprint`,
`bundle_dir` e baseline. Compare SHA-256 do baseline com `parent_artifacts`
(role `base_gguf`) do manifesto, hashes dos corpora, inventário e identidade do
stamp. Use `registry show-manifest` e `registry reconcile-releases`; apenas
`registered` para o build esperado é aceitável. Se a reconciliação apontar
outros problemas, não execute `--repair` automaticamente. Confirme que a lista
de pesos não está vazia. Cada peso deve ser avaliado pelo caminho do bundle,
não por arquivo em `interim` ou apenas por nome/quantização.

O agente pode executar a verificação abaixo com `uv run --no-sync python -`
(alimente o script pelo stdin, usando here-string em PowerShell ou heredoc em
Bash). Ela lê o checkpoint e o manifesto, usa o verificador real do projeto e
não modifica o release. Execute após o `run`, com a mesma raiz e as variáveis
`GGUF_E2E_*` desta seção. Se falhar, pare antes de avaliar.

```python
import json
import os
from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.fs import compute_file_sha256
from gguf_mlops_factory.core.release import verify_release_bundle

slug = "phase8-native"
root = settings.GGUF_FACTORY_ROOT
state = json.loads((root / "data" / "state" / f"{slug}.json").read_text(encoding="utf-8"))
canonical = root / "data" / "runs" / slug / state["run_fingerprint"] / "PIPELINE_STATE.json"
if json.loads(canonical.read_text(encoding="utf-8")) != state:
    raise SystemExit("Last-run state does not match canonical checkpoint.")
bundle = Path(state["bundle_dir"])
manifest = verify_release_bundle(bundle)
identity = LlamaCppAdapter().get_build_identity()
base = Path(state["base_gguf"])
baseline_hash = compute_file_sha256(base)
parents = [p.sha256 for p in manifest.parent_artifacts if p.role == "base_gguf"]
calibration = root / "data" / "calibration" / "calibration.txt"
evaluation = root / "data" / "calibration" / "evaluation.txt"
calibration_hash = compute_file_sha256(calibration)
evaluation_hash = compute_file_sha256(evaluation)
checks = (
    manifest.schema_version == "2.0" and manifest.model_slug == slug,
    manifest.model_id == os.environ["GGUF_E2E_REPO_ID"],
    manifest.upstream_snapshot is not None
    and manifest.upstream_snapshot_id == state["upstream_snapshot_id"],
    manifest.model_revision == state["model_revision"] == os.environ["GGUF_E2E_MODEL_REVISION"],
    manifest.run_fingerprint == state["run_fingerprint"],
    bundle.name == manifest.build_id,
    manifest.toolchain_versions.llama_cpp_commit == identity.llama_cpp_commit
    == os.environ["GGUF_E2E_LLAMA_COMMIT"],
    manifest.toolchain_versions.llama_cpp_build_id == identity.build_id
    == state["llama_cpp_build_id"],
    state["base_gguf_sha256"] == baseline_hash,
    parents == [baseline_hash],
    manifest.calibration is not None and manifest.calibration.corpus_sha256 == calibration_hash,
    calibration_hash == compute_file_sha256(Path(os.environ["GGUF_E2E_CALIBRATION_FILE"])),
    evaluation_hash == compute_file_sha256(Path(os.environ["GGUF_E2E_EVAL_FILE"])),
    calibration_hash != evaluation_hash,
    any(item.role == "weights" for item in manifest.files),
)
if not all(checks):
    raise SystemExit("Release, input or toolchain evidence does not match.")
print(json.dumps({
    "build_id": manifest.build_id,
    "manifest_id": manifest.manifest_id,
    "run_fingerprint": manifest.run_fingerprint,
    "toolchain_build_id": identity.build_id,
    "upstream_snapshot_id": manifest.upstream_snapshot_id,
    "baseline_sha256": baseline_hash,
    "calibration_sha256": calibration_hash,
    "evaluation_sha256": evaluation_hash,
}, indent=2))
```

```powershell
if ($Weights.Count -eq 0) { throw 'No weight artifacts in release.' }
foreach ($Weight in $Weights) {
    $Model = Join-Path $Bundle $Weight.filename
    Invoke-Factory eval-quality --base-model $Base --model $Model --eval-file $Evaluation --name $Slug --quant-type $Weight.quant_type --ctx-size 512
    Invoke-Factory bench --model $Model --name $Slug --quant-type $Weight.quant_type --depth 0
}
Invoke-Factory registry show-manifest $Manifest.build_id
Invoke-Factory registry reconcile-releases
Invoke-Factory registry gate-release $Bundle --eval-file $Evaluation --ctx-size 512 --max-kld $env:GGUF_E2E_MAX_KLD --min-top-p $env:GGUF_E2E_MIN_TOP_P
```

Para o ensaio Bash de **uma quantização Q4_K_M** selecionada acima, confirme a
existência desse peso no manifesto antes de usar seu caminho:

```bash
MODEL="$BUNDLE/$SLUG-Q4_K_M.gguf"
BUILD_ID=$(uv run --no-sync python -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8"))["build_id"])' "$BUNDLE/MANIFEST.json")
test -f "$MODEL"
factory eval-quality --base-model "$BASE" --model "$MODEL" --eval-file "$EVAL" --name "$SLUG" --quant-type Q4_K_M --ctx-size 512
factory bench --model "$MODEL" --name "$SLUG" --quant-type Q4_K_M --depth 0
factory registry show-manifest "$BUILD_ID"
factory registry reconcile-releases
factory registry gate-release "$BUNDLE" --eval-file "$EVAL" --ctx-size 512 --max-kld "$GGUF_E2E_MAX_KLD" --min-top-p "$GGUF_E2E_MIN_TOP_P"
```

Se quiser limitar chunks, use o mesmo `--chunks` na avaliação e no gate. Não
mude `CPU_THREADS`, corpus ou toolchain entre eles. `eval-quality` pode retornar
zero mesmo com observações `unknown`/`fail`: inspecione o relatório do gate,
que precisa ter `status: pass`, critérios explícitos e um resultado por peso.
Bench precisa de medições positivas de `pp` e `tg` e protocolo completo;
throughput não é critério do gate atual. Registre os hashes originais dos
arquivos; não edite o bundle para incluir logs.

### 4.3 Verificações de reutilização, serving e recuperação (após gate)

- Reexecute o mesmo `run` sem publicar, com inputs, configuração e faixa de
  VRAM/receita adaptativa iguais. Capture o segundo `run_fingerprint`/`build_id`
  e logs de reaproveitamento. Se diferentes, explique o que mudou (incluindo
  receita efetiva, build nativo ou snapshot), não force o mesmo ID. Confirme por nova reconciliação. Não prometa igualdade bit a bit de
  recompilação em outra máquina.
- Se houver recursos e autorização, libere os demais consumidores de GPU e
  execute `serve --model <peso-exato> --host 127.0.0.1 --port <porta-livre>
  --ctx-size 2048 --spec-type none` em processo supervisionado. Descubra a API
  efetiva do llama-server da revisão fixada (por exemplo, `/health`, `/v1/models`
  e `/v1/chat/completions` se suportados). Use prompt curto e não sensível,
  limite de tokens, timeout e valide estrutura, resposta não vazia e status HTTP.
  Finalize só o processo iniciado pelo ensaio; não alegue capacidades além do
  smoke test. Se envolver `mmproj`, teste multimodalidade separadamente.
- Repita a reconciliação e valide que o manifesto/checksum do bundle não mudou.
  Exercícios de falha e cancelamento devem usar raiz temporária/fixtures e
  dados descartáveis autorizados. Não provoque falhas em produção, não remova
  locks, não mate processos indiscriminadamente.
- Se e somente se o operador autorizar envio remoto e destino de teste, verifique
  acesso/licença e repo privado controlado, execute o mesmo `registry gate-release`
  adicionando `--publish-repo org/repo`. Confira a URL por SHA e os arquivos
  remotos contra manifesto e `SHA256SUMS.json`. Não use `run --publish-repo` para
  qualificar. A publicação não é requisito para o E2E local; se não autorizada,
  marque `not run`. Não presuma privacidade de repo preexistente.

**Aceitação 8.1:** teste nativo realmente passou em pelo menos um host aprovado;
manifesto v2, toolchain e origens verificadas; hashes dos corpora; um peso
qualificado; benchmark válido; relatório do gate, logs e evidências sanitizados
reconciliáveis. Ensaio CLI/reuso/serving e publicação são discriminados no
relatório, não simulados. Resultado em um host não certifica o outro SO.

## 5. Fase 8.2 — Governança de lifecycle e promoção (implementação proposta)

Pontos de partida: `core/contracts.py`, `core/release.py`,
`features/release_gate.py`, `registry/store.py`, `registry/catalog.py`, `cli.py`.
Antes de alterar, leia as migrations, contratos de artefato e os testes de
`tests/features/test_release_quality_gate.py`, `tests/registry/`.

- Preserve o bundle imutável e status registrado no manifesto. Adicione
  evidência operacional em tabelas/migration aditiva e/ou objeto próprio;
  diferencie registro, qualificação, promoção e publicação. Não sobrescreva
  `MANIFEST.json`, `SHA256SUMS.json` nem transforme declaração em certificação.
- Proponha explicitamente estados/transições e nomes de canais (por exemplo
  candidato e aprovado como **conceitos**, não comandos existentes). Um canal
  deve apontar para `build_id`/artefato(s) e `report_id` verificados. Sem gate
  aprovado compatível e bundle íntegro, falhe fechado. Defina o efeito de uma
  nova avaliação negativa, ausência do arquivo, revogação e rollback de canal.
  O rollback é alteração de referência transacional com evento auditável, não
  recriar/patchear ou apagar releases passados.
- Valide novamente o relatório e a evidência do Registry (não confie só em um
  JSON que diga `pass`), hashes, política, corpus, toolchain e observações
  autoritativas. Registre política, timestamp UTC, origem do evento e motivo.
  Considere concorrência com pipeline/qualidade/gate, transações SQLite e CAS
  na atualização de canal; não crie bypass de API ou promova implicitamente ao
  executar `run`. Preserve a publicação legada documentada até decisão explícita
  de mudança de contrato.
- Exponha primeiro operações CLI de consulta/promoção/rollback explícitas;
  integre filtros ou endpoints de forma compatível, autenticados conforme papel.
  Se integrar serving, seleção de canal deve resolver o peso exato e rejeitar
  ausente/corrompido, sem mudar o roteador legado silenciosamente.

**Testes exigidos:** migration de schema 5 com históricos; idempotência;
rejeição de relatório adulterado, modelo/corpus/política incompatíveis e
observação negativa recente; colisões de canal e concorrência; recuperação de
transação; rollback para build íntegro e qualificado; permissão de operador;
nenhuma mutação do bundle, compatibilidade dos consumidores e catálogo.

## 6. Fase 8.3 — Publicação remota auditável (implementação proposta)

Preserve o CAS/commit condicionado, caminhos `builds/<build_id>/` e verificação
já existentes em `adapters/hf_hub.py`; integre `features/release_gate.py` e
Registry. Defina recibo operacional durável contendo build ID, manifesto,
report/política autorizadora, repositório, revisão/commit exato do Hub, URL,
instante, tentativa, resultado e inventário/digests verificados. Não registre
credenciais ou afirme assinatura remota. Um upload pode ter sido concluído no
Hub quando o registro local falhou; reconciliar consultando revisão/inventário
real antes de tentar novamente. Distinguir `pending`, `verified`, `failed` e
incerto por evidência, sem sobrescrever histórico ou conteúdo remoto.

Teste com SDK simulado: falhas de rede antes/depois do commit, concorrência de
parent SHA, confirmação do inventário incorreto/ausente, retry/reconciliação
idempotentes, alvo errado e gate não aprovado, sem chamadas ao Hub no teste
portátil. Um teste de Hub real só em destino aprovado pelo operador; documentação
não deve exigir token no CI público.

## 7. Fase 8.4 — Retenção segura (implementação proposta)

Primeiro implemente auditoria e **dry-run somente**. Inventarie `data/runs`,
snapshots, baseline, imatrix, cache de logits, staging, logs/gates, bundle,
manifests/Registry, publicações e jobs. Defina dependências de builds promovidos,
políticas de promoção, jobs ativos/retry/avaliação e retenção mínima. Não determine
que um arquivo é órfão apenas pelo nome, mtime ou idade. Dados sem referência
inequívoca, symlinks/junções ou paths ambíguos ficam protegidos.

Relatório do plano: caminho validado, identidade/hash (quando necessário),
bytes, idade/proveniência disponível, motivo, referenciadores e condição de
proteção. Exclua diretórios externos, credenciais, bancos, fonte llama.cpp,
outputs e artefatos ativos do escopo inicial de limpeza. Preserve registros e
trilha de auditoria. Faça backup e revalide o plano contra estado atual e locks
antes de qualquer aplicação. Uma limpeza destrutiva real deve ser opt-in e
aprovada por lista exata de candidatos; não implemente nem execute expurgo
irrestrito ou periódico nesta primeira entrega. Considere quarentena/rename
no mesmo volume e falha de disco sem remover dados produtivos.

**Testes exigidos:** dry-run sem exclusão, referências transitivas, job ativo,
release qualificado/promovido, arquivo mudado depois do plano, path traversal,
link/junção, lock concorrente e falha parcial/retomada. Windows/Linux, sempre
em `tmp_path` criado pelo teste.

## 8. Fase 8.5 — Operação, falhas e CI (implementação proposta)

- Audite `core/locking.py`, `features/orchestrator.py`, adapters nativos,
  API `jobs.py`/`job_store.py` e `registry/reconciliation.py`. Diferencie lock
  de processo e ciclo de vida de subprocessos; especifique encerramento seguro
  de processos pertencentes ao job (Windows e POSIX), timeout e cooperação.
- Reproduza em fixtures: interrupção entre quantização e staging, falha depois
  da promoção local e antes do Registry, arquivo corrompido, indisponibilidade
  do Hub, queda de processo API com jobs pendentes, restart e retry; conflitos
  de promoção e publicação. Prove que evidência íntegra é reaproveitada, não
  há duplicação/confusão de estados e divergências são rejeitadas.
- Mantenha a CI portátil padrão em Windows e Linux, `uv sync --locked`, Ruff,
  mypy strict e pytest sem hardware. Não dependam de rede real/modelo/GPU nos
  testes portáteis. Inclua hardware opt-in via documentação ou workflow
  `workflow_dispatch` **somente** após autorização de runner próprio isolado,
  quotas/timeout, inputs fixos, credenciais controladas e política de acesso.
  Não execute código de PRs não confiáveis em hosts com GPU ou segredos; não
  configure/registre um runner na máquina do usuário sem consentimento.
- Documente procedimentos de backup, verificação, recuperação e riscos em README.
  Marque as funcionalidades novas somente depois de implementação e teste.

## 9. Relatório obrigatório e critérios de conclusão

Para cada subfase, informe: estado (`passed`, `failed`, `blocked`, `skipped`,
`not run`), decisão/justificativa, arquivos/linhas relevantes, comandos reais,
resultado e evidências. Registre:

- Branch, SHA do factory, sistema, GPU/driver/CUDA, compiladores, recursos
  iniciais/de pico observados (quando medidos), datas UTC e orçamento.
- Modelo, licença/revisão, upstream snapshot ID, SHA de llama.cpp, build ID do
  toolchain/stamp, `run_fingerprint`, release `build_id`/`manifest_id`, hashes do
  baseline, pesos, corpora e imatrix. Não copie corpora/segredos para evidência.
- Gate: `report_id`, status, política, IDs de avaliação/fingerprints e
  PPL/KLD/top-P por peso. Benchmark: profundidade, pp/tg e protocolo/hardware.
  Indique o que foi simulado versus executado de verdade.
- Job/retry IDs, eventos, resultado de reconciliação, smoke serving e publicação
  (commit remoto/inventário apenas se autorizada/executada). Liste caminhos
  locais de logs/artefatos protegidos; não anexe pesos ou bancos ao PR.
- Diferenças de código, testes novos, status de CI em ambos SO, riscos restantes,
  tarefas pendentes e decisões que exigem o operador.

| Gate de encerramento | Exigência |
|---|---|
| Base | `main` preservada, branch limpa das mudanças do usuário, baseline comprovado |
| Nativo | E2E executado e aprovado + evidências reais (caso contrário, fase não certificada) |
| Implementação | Contratos compatíveis, migrations seguras, testes positivos/negativos e documentação atualizada |
| Segurança | Nenhum upload/expurgo não aprovado; sem segredos, sem perda de evidências |
| CI | Ruff/mypy/pytest portáteis aprovados em Windows/Linux; hardware opt-in identificado separadamente |
| Revisão | PR incremental, se autorizado, sem merge automático; aguardar operador |

## 10. Prompt inicial para o agente local

> Leia `README.md`, `docs/PHASE_8_LOCAL_AGENT.md` e as instruções aplicáveis de
> `.github/agents/`. Assuma a Fase 8 do gguf-mlops-factory. Primeiro execute a
> inspeção não destrutiva da Fase 8.0 e confirme o HEAD e o CI. Identifique os
> inputs e recursos existentes no meu host; solicite apenas os que faltarem ou
> as autorizações necessárias. Após minha autorização para dependências,
> downloads/builds e a janela de GPU, execute a Fase 8.1, preserve as evidências
> de cada etapa e pare se algum gate falhar. Não publique ou apague nada sem
> aprovação específica. A seguir proponha e implemente incrementalmente as
> Fases 8.2 a 8.5, mediante autorização e critérios deste runbook. Preserve main,
> compatibilidade e os arquivos locais existentes. Código, docstrings, testes,
> erros e mensagens de commit em inglês; comunicação em pt-BR. Nunca invente
> métricas ou commits; apresente relatório de resultados reais e limitações.
