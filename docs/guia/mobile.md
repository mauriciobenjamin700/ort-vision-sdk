# Mobile nativo (.ort)

Apps Android e iOS costumam rodar modelos pelo **ORT Mobile**, e o ORT Mobile
tem um formato próprio: o `.ort`. A pergunta que aparece logo é: *trocar o
`.onnx` pelo `.ort` deixa o app mais rápido?*

Este guia mostra como gerar os arquivos, medir as variantes e levar **os mesmos
arquivos** ao aparelho, que é onde a resposta está.

Você vai, em ordem:

1. converter um modelo com `export_ort`;
2. medir com `benchmark_model`;
3. gerar a matriz inteira com `make mobile-variants`;
4. carregar os arquivos no celular.

!!! info "O SDK não roda dentro do app nativo"
    Ele é a ferramenta de **build** (gera os arquivos) e de **referência**
    (mede no seu computador). No aparelho, quem carrega o `.ort` é a biblioteca
    nativa que o seu app já usa.

## Quando o `.ort` ajuda

| Situação | O que o `.ort` traz |
| --- | --- |
| Build reduzido (*minimal build*) do ONNX Runtime | É o formato que ele carrega, e o caminho para um binário menor. |
| Tempo de partida | A sessão tende a ser criada mais rápido, porque o grafo já vem preparado. |
| Latência de inferência | **Não presuma ganho.** Meça no aparelho. |

Um app com o build completo do ONNX Runtime carrega os dois formatos, então dá
para comparar `.onnx` e `.ort` lado a lado, sem recompilar o ONNX Runtime.

## Instalando

```bash
pip install "ort-vision-sdk[mobile]"
```

O extra traz o `onnx`, que o conversor oficial do ONNX Runtime importa. É uma
dependência só de build.

## Convertendo um modelo

```python
from ort_vision_sdk import export_ort

exported = export_ort("detector.onnx", "mobile/detector.ort")

print(exported.model)             # mobile/detector.ort
print(exported.operators_config)  # mobile/detector.required_operators.config
```

Você recebe **dois arquivos**:

- o `.ort`, que vai para o app. A metadata do modelo (`task`, `names` e as
  marcas do SDK) vai junto;
- o `.required_operators.config`, a lista de operadores que o modelo usa. Ele só
  serve para quem compila um ONNX Runtime reduzido (opção
  `--include_ops_by_config` do build), que assim inclui apenas o necessário. Com
  o build completo, ignore.

### `fixed` ou `runtime`

```python
from ort_vision_sdk import export_ort

export_ort("detector.onnx", "cpu/detector.ort", style="fixed")
export_ort("detector.onnx", "nnapi/detector.ort", style="runtime")
```

| `style` | Quando as otimizações acontecem | Use quando o app roda em |
| --- | --- | --- |
| `"fixed"` (padrão) | na conversão | CPU, inclusive XNNPACK |
| `"runtime"` | no aparelho, depois que o acelerador escolhe seus nós | **NNAPI** ou **CoreML** |

Com `fixed`, a conversão pode fundir operadores em versões que só a CPU
executa. Para NNAPI e CoreML, use `runtime`.

!!! note "Por que não existe um parâmetro `level`"
    O conversor do ONNX Runtime só lê o nível de otimização de uma variável de
    ambiente, global ao processo, e alterá-la por dentro do SDK não seria seguro
    entre threads; vale o padrão do conversor (`all`).

### A versão do runtime precisa acompanhar

!!! warning "Converta com a versão do ONNX Runtime do app"
    O conversor é o `onnxruntime` instalado na sua máquina. O recomendado é
    instalar nele a mesma versão que o app usa, num ambiente virtual separado
    para a conversão:

    ```bash
    pip install "ort-vision-sdk[mobile]" "onnxruntime==1.24.1"
    ```

    Troque `1.24.1` pela versão do seu app (o SDK exige `>=1.17.0`). Isso
    elimina uma fonte de variação entre o que você mede e o que o app carrega.
    Para conferir o que está instalado:

    ```python
    import onnxruntime

    print(onnxruntime.__version__)
    ```

    A garantia oficial de compatibilidade é outra, e continua valendo: o
    runtime que carrega o `.ort` deve ser **igual ou mais novo** que o que
    converteu.

    Num teste em desktop, o ONNX Runtime 1.24.1 (build completo) carregou
    arquivos `.ort` convertidos no 1.28. O carregador do ORT Mobile para
    Android e iOS **não** foi testado, então não conte com isso no app. Se o
    `.ort` não carregar no aparelho, olhe a versão antes de culpar o formato.

Os detalhes de cada símbolo estão na
[referência da API](../referencia/python.md#otimizacao-de-grafo-offline).

## Medindo com `benchmark_model`

```python
from ort_vision_sdk import benchmark_model, export_ort

exported = export_ort("classifier.onnx", "classifier.ort")

for path in ("classifier.onnx", exported.model):
    report = benchmark_model(path, ["foto.jpg"], runs=50)
    print(
        report.model.name,
        f"{report.size_bytes / 1024:.1f} KB",
        f"sessão {report.session_ms:.1f} ms",
        f"inferência p50 {report.stages['inference'].p50:.2f} ms",
        f"total p95 {report.total.p95:.2f} ms",
    )
```

A medição passa pela própria tarefa, com pré e pós-processamento, e a tarefa é
lida da metadata do modelo. Se o seu `.onnx` não declara `task`, passe
`task="classify"`, `"detect"` ou `"segment"`.

!!! info "`session_ms` não é a partida a frio do app"
    É a mediana de `session_runs` criações (5 por padrão), feitas **depois** de
    uma criação de aquecimento que não é cronometrada. Serve para comparar
    variantes entre si. A primeira abertura do app paga custos que esse número
    não inclui.

## A matriz inteira: `make mobile-variants`

Comparar só `.onnx` e `.ort` é metade da história: otimização offline, INT8 e
FP16 também mudam o resultado. O repositório tem um alvo que gera tudo de uma
vez, a partir de **um único** modelo FP32.

Ele faz parte do repositório, não do pacote instalado pelo `pip`:

```bash
git clone https://github.com/mauriciobenjamin700/ort-vision-sdk
cd ort-vision-sdk
uv venv sdk-python/.venv
uv pip install --python sdk-python/.venv/bin/python -e "sdk-python[mobile,quantize]"

make mobile-variants MODEL=caminho/detector.onnx IMAGE=caminho/foto.jpg \
    CALIBRATION=caminho/calibracao/ SET=detector
```

| Variável | Para que serve |
| --- | --- |
| `MODEL` | O export FP32 em `.onnx` (obrigatória). |
| `IMAGE` | A imagem usada na medição (obrigatória). |
| `CALIBRATION` | Pasta com imagens que calibram o INT8. |
| `SET` | Nome da pasta de saída (`default` se omitida). |
| `TASK` | `detect`, `segment` ou `classify`, se a metadata não disser. |
| `RUNS` | Quantas chamadas de `predict()` medir (50). |

!!! warning "Calibração decide a acurácia do INT8"
    Sem `CALIBRATION`, só a `IMAGE` calibra o modelo: serve para medir tempo,
    não diz nada sobre acurácia. Use algumas dezenas de imagens parecidas com as
    de produção, e valide a acurácia antes de publicar.

A saída fica em `bench/mobile/<set>/`:

```text
bench/mobile/detector/
├── model.onnx          model.ort          # como exportado
├── model.opt.onnx      model.opt.ort      # otimizado offline
├── model.int8.onnx     model.int8.ort     # quantizado
├── model.fp16.onnx     model.fp16.ort     # meia precisão
├── model*.required_operators.config       # um por .ort
└── report.json                            # versão do ORT, medições, puladas
```

A tabela comparativa sai no terminal, e o `report.json` guarda os números por
etapa. Os `.ort` da matriz usam o estilo `fixed` (CPU); para NNAPI/CoreML,
chame `export_ort(..., style="runtime")` você mesmo.

!!! warning "`model.fp16.ort` não é uma variante FP16"
    Um `.ort` no estilo `fixed` gerado de uma fonte FP16 fica com **pesos FP32
    e nós `Cast`**, com cerca do dobro do tamanho do `.onnx` FP16. Num
    classificador, `model.fp16.onnx` tinha 3,1 MB e `model.fp16.ort`, 6,3 MB
    (o `model.ort` FP32, 6,2 MB); num detector, 5,4 MB viraram 10,9 MB (FP32:
    10,7 MB). A causa provável: a conversão `fixed` roda as otimizações com os
    kernels de CPU da máquina x86, que não tem `Conv` em FP16. Então o ONNX
    Runtime insere os `Cast` e o *constant folding* grava os pesos em FP32.

    Para comparar FP16 no aparelho, use o `model.fp16.onnx` (ou um `.ort`
    gerado com `style="runtime"`, que não foi medido aqui).

!!! tip "Comece de um export FP32"
    Se o modelo já é FP16 (Ultralytics `half=True`), não há como quantizá-lo nem
    convertê-lo de novo. As variantes INT8 e FP16 são puladas com o aviso
    `source model is already FP16`, e você compara só quatro arquivos. Veja
    [Meia precisão](meia-precisao.md).

## Levando para o aparelho

Copie para o app **os mesmos arquivos** que foram medidos. Num app Flutter,
normalmente é a pasta de assets; para um teste rápido no Android:

```bash
adb push bench/mobile/detector/. /data/local/tmp/modelos/
```

Para a comparação valer:

- use um **aparelho físico**, em build de *release*;
- mantenha o mesmo execution provider, o mesmo número de threads e a mesma
  imagem em todas as variantes;
- meça a criação da sessão separada da inferência, e descarte as primeiras
  execuções;
- compare o tempo de `run` com a coluna `inference`, não com a `total`: o
  pré-processamento do app não é o do SDK.

## Número de desktop não decide

!!! warning "A resposta sobre mobile só sai do aparelho"
    A tabela do seu computador mostra como as variantes se comportam **naquela
    CPU**. ARM, XNNPACK, NNAPI e CoreML podem ordenar os mesmos arquivos de
    outro jeito.

Para você ver o tamanho do cuidado, esta é **uma** medição, num desktop x86
(CPU, ORT 1.28.0, 50 execuções), com um detector FP32. É um dado, não um
veredito sobre celulares:

| Arquivo | Tamanho (KB) | Sessão (ms) | Inferência p50 (ms) |
| --- | ---: | ---: | ---: |
| `model.onnx` | 10356 | 18,7 | 17,80 |
| `model.ort` | 10448 | 7,1 | 22,21 |
| `model.int8.onnx` | 3122 | 46,7 | 8,74 |
| `model.int8.ort` | 3355 | 13,1 | 8,43 |

O que apareceu nos quatro conjuntos de modelos medidos:

- a sessão do `.ort` foi criada **mais rápido**;
- o `.ort` sem INT8 teve inferência **cerca de 25% a 55% mais lenta** que o
  `.onnx` correspondente; o INT8 empatou;
- o `.ort` gerado de uma fonte FP16 ficou com cerca do **dobro do tamanho**,
  porque os pesos voltam para FP32.

Parte da diferença de inferência é do próprio desktop: ao carregar um `.onnx`
no x86, o ONNX Runtime aplica otimizações de layout específicas dessa CPU, que o
`.ort` (convertido para ARM) não leva. Nos modelos FP32, o `.onnx` carregado sem
elas (nível `extended`) levou praticamente o mesmo tempo que o `.ort`. No
celular essa conta é outra, e só a medição lá responde.

## Recap

- `export_ort` gera o `.ort` e o `.required_operators.config`; `fixed` para
  CPU, `runtime` para NNAPI/CoreML.
- Converta com a **mesma versão** do ONNX Runtime do app; a garantia oficial é
  que o runtime do app seja **igual ou mais novo** que o que converteu.
- `benchmark_model` mede pela tarefa; `session_ms` é criação aquecida, não
  partida a frio.
- `make mobile-variants` gera e mede a matriz em `bench/mobile/<set>/`.
- Leve os mesmos arquivos ao aparelho e decida pelo número de lá. 📱
