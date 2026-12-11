# Exportação `.ort` para ORT Mobile + bancada de variantes (Python)

Data: 2026-12-11 · Status: rascunho para aprovação

## Intenção

Um colega afirmou que modelos no formato `.ort` desempenham melhor em mobile,
sem apresentar os testes. O app de produção é **nativo Android e iOS**, sobre
libs que já existem e exigem **ORT Mobile**. Queremos:

1. verificar a afirmação com números próprios, medidos no aparelho;
2. deixar no SDK a capacidade de gerar e comparar as variantes, para que o
   teste seja repetível por qualquer consumidor — não um script avulso.

O SDK **não roda no celular** (Python e web, não nativo). Na fase 1 ele é a
ferramenta de build e de medição de referência no desktop; o número que decide
vem do aparelho, carregando os **mesmos arquivos** pelas libs nativas.

## Objetivos

- `export_ort`: converter `.onnx` → `.ort` com o conversor oficial do ONNX
  Runtime, gerando também o `required_operators.config` (insumo do build
  reduzido do ORT Mobile) e oferecendo os estilos de otimização `fixed` e
  `runtime` (NNAPI/CoreML).
- `convert_to_fp16`: promover a conversão FP16 do `scripts/prepare_browser_bench.py`
  a API pública.
- `benchmark_model`: medir uma variante com o mesmo pré/pós-processamento do
  `predict()` — criação de sessão, latência p50/p95 por etapa, tamanho do
  arquivo.
- Target `make mobile-variants` que gera a matriz de variantes, mede todas e
  imprime/grava a tabela comparativa.

## Não-objetivos

- Harness de medição no aparelho (Android/iOS). Fica com as libs nativas
  existentes; o SDK entrega os arquivos e o relatório de referência.
- Suporte a `.ort` no `sdk-js-web` (fase 2, só se os números do aparelho
  justificarem — ver "Fase 2").
- Compilar o ORT Mobile reduzido. O SDK gera o `.config`; o build é do time
  mobile.
- Escolher variante automaticamente. O SDK compara; quem decide é o humano.

## Anti-objetivos (falha mesmo funcionando)

- Publicar recomendação "use `.ort`" baseada só em número de desktop.
- Variante `.ort` perder `task`, `names` ou as marcas do SDK
  (`ort_vision_sdk.graph_optimization`, `ort_vision_sdk.quantization`) — as
  libs nativas e o próprio benchmark dependem delas.
- Comparar variantes que não são do mesmo modelo/calibração (a matriz sai de
  uma única fonte, numa única execução).
- Quebrar o web: nada muda em `sdk-js-web/src/`.

## Restrições

- Paridade: as 3 funções são **build-time e só Python**; entram em
  `PYTHON_ONLY` de `tests/test_public_surface.py` com o motivo escrito, e o
  corpo do commit explica a assimetria (hook de paridade avisa).
- Dependência: o conversor vem dentro do wheel `onnxruntime`
  (`onnxruntime.tools.convert_onnx_models_to_ort`) — sem lib nova. FP16 precisa
  de `onnx`. Novo extra `mobile = ["onnx>=1.16.0"]`, no mesmo padrão de
  `[quantize]`/`[compose]`; import tardio com `ImportError` que diz o
  `pip install` certo.
- Regras globais do repo: docstring Google em inglês (pacote publicado), sem
  comentário inline, tudo tipado, arquivo < 1000 linhas, gate
  `make validate-python`, docs bilíngues `mkdocs build --strict`, README +
  CHANGELOG `[Unreleased]` no mesmo commit da superfície.

## Fatos já verificados (2026-12-11, ORT 1.28.0)

- `.ort` gerado de um `.onnx` marcado pelo `optimize_model` mantém
  `custom_metadata_map` completo (`task`, `names`, marca) lido por
  `InferenceSession.get_modelmeta()`.
- O `OrtSession` do Python só passa o caminho ao `InferenceSession` e lê
  metadata pela API do ORT → as tasks carregam `.ort` sem mudança (confirmar
  em teste).
- O web **não** carrega `.ort` útil hoje: `sdk-js-web/src/core/metadata.ts`
  parseia o protobuf ONNX à mão (metadata, shapes, dtype de entrada).

## Alvo confirmado: `IAgro-Solutions/famachapp`

Lido do repositório (2026-12-11):

- Flutter `2.30.0+50`, `flutter_ort_plugin` `v1.0.2` (git, `certainlyWrong`).
- Já embarca `assets/models/ort/detect.ort` e `classify.ort`.
- **ORT 1.24.1** nos dois sistemas: iOS pelo pod oficial `onnxruntime-c`
  (build completo); Android por `jniLibs` próprios do plugin, estratégia
  padrão `standard` (só CPU) — o app não passa `ORT_STRATEGY=providers`.
- O app não configura EP → **CPU**. NNAPI/CoreML/XNNPACK não estão em uso.
- Build completo → o aparelho carrega `.onnx` **e** `.ort`: a comparação
  direta no aparelho é possível.
- Detalhe observado: `loadModel` cria a sessão **duas vezes** (uma síncrona só
  para ler nomes, outra no isolate). Se o ganho alegado do `.ort` for de
  start-up, esse custo duplicado entra na conta do aparelho.

Consequências para o design:

- Conversão com o **ORT 1.28** (o do venv do SDK — decisão do usuário,
  2026-12-11). O `report.json` grava a versão que converteu. **Risco
  registrado:** `.ort` é compatível só para frente (runtime ≥ conversor); o app
  hoje roda 1.24.1, então o teste no aparelho pode exigir subir o
  `onnxruntime` do plugin para 1.28 — se o `.ort` não carregar na 1.24.1, essa
  é a causa, não o formato.
- Matriz padrão só com estilo **`fixed`** (CPU). `style="runtime"` continua
  disponível na API para quem usar NNAPI/CoreML, fora da matriz.
- `.config` continua sendo gerado (custo zero), mas não é o foco: o app usa
  build completo. `enable_type_reduction` e fixação de shape ficam fora.
- Fonte natural para a primeira medição: os `detect.onnx`/`classify.onnx` do
  projeto, comparados com os `.ort` que o app já embarca.

## Abordagens consideradas

| | Abordagem | Trade-off |
|---|---|---|
| A | `export_ort` fino via `session.save_model_format=ORT` | Zero dep, pouco código; **não** gera `required_operators.config` nem estilo `runtime` — mede a coisa errada para ORT Mobile. |
| **B** | **Envolver o conversor oficial + FP16 + benchmark na API pública** | Entrega o que ORT Mobile pede; precisa do extra `[mobile]`; superfície pública maior (3 funções). |
| C | Só scripts no repo (estender `prepare_browser_bench.py`) | Mais barato; fica fora do SDK — contraria o pedido de embutir. |

**Escolhida: B** (decisão do usuário).

## Design

### Módulos novos (`sdk-python/src/ort_vision_sdk/`)

Cada um com docstring de módulo no padrão de `optimize.py`/`quantize.py`
(o porquê, números medidos quando houver, "isto é build step").

**`ort_format.py` — `export_ort`**

```python
OrtOptimizationStyle = Literal["fixed", "runtime"]

@dataclass(frozen=True)
class OrtExport:
    model: Path              # o .ort
    operators_config: Path   # required_operators[...].config ao lado

def export_ort(
    model: str | Path,
    output: str | Path,
    *,
    style: OrtOptimizationStyle = "fixed",
) -> OrtExport: ...
```

- Chama a função programática `convert_onnx_models_to_ort` do ORT (não
  subprocess). Ela escreve temporários **ao lado da entrada** (estilo
  `runtime`) e imprime no stdout: copiar a entrada para um diretório
  temporário próprio, rodar com `contextlib.redirect_stdout`, e mover os
  artefatos para `output` e `<output sem sufixo>.required_operators.config`.
- **Sem parâmetro `level`** (decisão do builder-check): o conversor lê o nível
  só da env var `ORT_CONVERT_ONNX_MODELS_TO_ORT_OPTIMIZATION_LEVEL`, global ao
  processo — mexer nela não é thread-safe. Usa o padrão do conversor (`all`).
  O NCHWc específico de CPU já fica fora para qualquer `target_platform`
  diferente de `amd64`, então `all` aqui é portátil.
- `target_platform="arm"` sempre: o alvo é mobile ARM; o efeito é ligar
  `session.qdqisint8allowed`, que só muda modelo QDQ (variante INT8). Consequência
  documentada: o INT8 `.ort` medido no desktop leva ajuste de QDQ pensado para ARM.
- O conversor importa `onnx` (via `onnx_model_utils`) → `export_ort` também
  exige o extra `[mobile]`.
- `fixed`: otimizações aplicadas na conversão — bom para EP de CPU (XNNPACK
  incluso). `runtime`: grava otimizações para reaplicar no aparelho depois do
  particionamento NNAPI/CoreML — evita que nós `com.microsoft` fundidos caiam
  na CPU.
- Pós-condição testada: metadata do `.onnx` de entrada presente no `.ort`.
- Entrada INT8 (marca `quantization`) e FP16 são aceitas; nenhum aviso
  preventivo — o objetivo é medir.

**`fp16.py` — `convert_to_fp16`**

```python
def convert_to_fp16(model: str | Path, output: str | Path) -> Path: ...
```

- `onnxruntime.transformers.float16.convert_float_to_float16(...,
  keep_io_types=True)` — entrada/saída float32, as tasks alimentam o mesmo
  tensor. Mesmo código de `scripts/prepare_browser_bench.py`, que passa a
  importar daqui.
- Preserva metadata (verificar `onnx.save` mantém `metadata_props`; teste).

**`benchmark.py` — `benchmark_model`**

```python
@dataclass(frozen=True)
class StageStats:
    p50: float
    p95: float

@dataclass(frozen=True)
class BenchmarkReport:
    model: Path
    size_bytes: int
    session_ms: float                 # criação da task (sessão inclusa)
    stages: dict[Stage, StageStats]   # load/preprocess/inference/postprocess
    total: StageStats
    runs: int
    providers: list[str]

def benchmark_model(
    model: str | Path,
    images: Sequence[ImageInput],
    *,
    task: QuantizeTask | None = None,
    runs: int = 50,
    warmup: int = 5,
    providers: list[str] | None = None,
) -> BenchmarkReport: ...
```

- Constrói a task certa (`Detector`/`Segmenter`/`Classifier`) a partir de
  `task` ou da metadata `task`. Hoje essa resolução está dentro de
  `quantize._task_preprocess`, que também recusa entrada não-float32: extrair
  a resolução do nome da task para um helper compartilhado e deixar a recusa
  de float32 só no `quantize_model` (benchmark aceita FP16/INT8).
- `predict()` devolve lista; `speed` vem de cada resultado → p50/p95 por etapa;
  imagens percorridas em ciclo; `warmup` descartado.
- Sem I/O além de ler o modelo; não imprime nada — formatação é do script.

### Script e Makefile

- `scripts/mobile_variants.py --model X --image Y [--calibration DIR]
  [--set NAME] [--runs N]` → `bench/mobile/<set>/` (gitignored):
  `model.onnx`, `model.opt.onnx`, `model.int8.onnx`, `model.fp16.onnx`, e para
  cada um `*.ort` (estilo `fixed`) + `.config`; mede tudo com
  `benchmark_model` (CPU) e grava `report.json` + tabela no stdout.
- `make mobile-variants MODEL=... IMAGE=... [CALIBRATION=dir]`.
- Esses mesmos arquivos são os que o time mobile carrega no aparelho; o
  `report.json` é a referência de desktop ao lado do número do aparelho.

### Superfície pública

Re-export em `ort_vision_sdk/__init__.py` (`X as X` + `__all__`):
`export_ort`, `OrtExport`, `convert_to_fp16`, `benchmark_model`,
`BenchmarkReport`, `StageStats`. Todos em `PYTHON_ONLY` com motivo.

### Testes (`sdk-python/tests/`)

Sobre os `tiny_*.onnx` existentes:
- `export_ort` em `fixed` e `runtime`: arquivo e `.config` existem; metadata
  preservada; `Classifier`/`Detector`/`Segmenter` sobre o `.ort` devolvem os
  **mesmos números fixos** do `test_e2e_onnx.py`.
- `convert_to_fp16`: entrada/saída float32, metadata preservada, saída perto
  da FP32 (tolerância explícita).
- `benchmark_model` com `runs=2, warmup=1`: estrutura completa, valores ≥ 0,
  `size_bytes` igual ao arquivo, task inferida da metadata; erro claro sem
  `task` e sem metadata.
- Extra ausente → `ImportError` com instrução de instalação (monkeypatch).

### Docs

- Página nova `docs/guia/mobile.md` + `.en.md` (nav após "Meia precisão"):
  quando `.ort` ajuda (build reduzido, ORT Mobile), `fixed` × `runtime`, como
  gerar a matriz, como levar ao aparelho, e o aviso de que número de desktop
  não decide. Tutorial progressivo no padrão do site.
- `referencia/python(.en).md`, `instalacao` (extra `[mobile]`), README,
  `sdk-python/CHANGELOG.md` `[Unreleased]`.

## Fase 2 (condicional, fora deste trabalho)

Se o aparelho mostrar ganho relevante: avaliar `.ort` no web — parser de
metadata FlatBuffers ou fallback explícito sem metadata — com paridade de
volta em pauta.

## Decisões deixadas ao builder

- Nome exato do arquivo `.config` e do subdiretório temporário.
- Formato da tabela impressa pelo script.
- Se `benchmark_model` aceita `SessionOptions`; padrão é não aceitar.
