# Model formats, import and model hub developer reference

Detail for [ADR 0001](../../ADRs/0001%20-%20Model%20formats%20import%20and%20model%20hub.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0001 | SameDiff file format proposal | Accepted |
| ADR-0035 | SameDiff Unified Container Format | Implemented |
| ADR-0034 | FlatBuffers Modernization | Implemented |
| ADR-0002 | Onnx runtime module | Implemented |
| ADR-0003 | Import IR | Implemented |
| ADR-0004 | Import IR | Implemented |
| ADR-0005 | Interpreter | Rejected |
| ADR-0009 | Import node pre processing | Discussion |
| ADR-0101 | TorchScript and Safetensors Import to SameDiff | Accepted |
| ADR-0052 | GGML/GGUF Model Import | Implemented |
| ADR-0053 | GGML Quantization Handling | Implemented |
| ADR-0054 | GGML Architecture Detection | Implemented |
| ADR-0013 | Model Hub Zoo Download Implementation | Accepted |
| ADR-0014 | Replace old model zoo | Accepted |
| ADR-0076 | OmniHub Model Repository Abstraction | Accepted |
| ADR-0015 | Replace old model zoo | Discussion |
| ADR-0011 | Model Hub Zoo - Download | Superseded by ADR-0013 and ADR-0076. |
| ADR-0012 | Model Hub Zoo Download Implementation | Superseded by ADR-0013 (in this document). |

## SameDiff file format proposal (ADR-0001)

**Former status:** Accepted. No amendment or supersession is stated.

SameDiff graphs must be serializable and readable from C++ and Java. The decision replaces FlatBuffers-only
storage with Zip plus FlatBuffers: FlatBuffers holds the graph only, parameters are stored separately, and one
file can hold several named tags (such as FP32 and INT8 variants, or checkpoints). Loading uses the newest tag by
default.

### Zip layout (ADR-0001 Zip Structure)

`tags.txt` lists the tags. Each `<tag>/` holds `graph.fb`, `trainingConfig.fb`, `params.txt` with `params/*.fb`,
and `updater.txt` with `updater/*.fb`. `params.txt` maps variable names to files, because some names are not valid
file names, and may point at another tag's file (`shared_param <other_tag_name>/7`).

### Graph structure (ADR-0001 Graph Structure)

The graph is a variable list and an operation list. Arguments are four name and value array pairs matched by index:
`iArgNames`/`iArgs`, `tArgNames`/`dArgs` (double, as the source gives it), `bArgNames`/`bArgs` and
`dArgNames`/`dArgs`. The pairs defer the named-to-positional mapping and keep room to add it later.

**Implementation state:** The source does not state whether this layout is implemented or replaced by ADR-0035.

**Open work:** Non-array parameter types (for example `map_param 0 MAP`); the source defers them.

## SameDiff Unified Container Format (ADR-0035)

**Former status:** Implemented.

Chunked FlatBuffers arrays over 2 GB needed several files and offered weak support for very large models, sharding
and metadata. The decision is one container holding graph and arrays, with optional externalization and sharding,
and full backward compatibility.

### Container formats (ADR-0035 Key Components)

- SDNB (`.sdnb`): single-file, section-based container (header, metadata, graph, arrays), memory-mapped for large
  arrays, within 32-bit FlatBuffers limits.
- SDZ (`.sdz`): a compressed ZIP of SDNB files; shard 0 holds the graph.
- Both support sharding, with a 1 GB maximum shard size and a shard count computed from variable sizes.
- Metadata is extensible as in GGUF and can be added after save without reserializing parameters.

### Header and loading (ADR-0035 Implementation Details)

The SDNB header holds `MAGIC_BYTES` ("SDNB"), `VERSION`, `MANIFEST_OFFSET`, `MANIFEST_LENGTH` and
`METADATA_OFFSET`. Loading routes a ZIP to `SDZSerializer.load`, a valid SDNB file to `SameDiffSerializer.load`,
and a sharded base name to `SameDiffSerializer.loadSharded`. Anything else throws
`UnsupportedOperationException("Unrecognized model format")`. SDZ loading reads shard 0 first and deletes its
temporary directory. ZIP handling must guard against zip slip and validate the ZIP structure.

### Trade-offs (ADR-0035 Trade-offs)

The graph stays 32-bit FlatBuffers, and sharding removes the 2 GB array limit. ZIP costs load speed and extraction
space in exchange for single-file deployment; the source reports a typical 30-50% size reduction. Cross-platform
compatibility is preferred over platform-specific optimization. Existing models load unchanged. Use SDNB for
training, SDZ for deployment, and sharding above memory limits.

**Implementation state:** Implemented.

## FlatBuffers Modernization (ADR-0034)

**Former status:** Implemented.

libnd4j schemas used FlatBuffers 1.12.0 `Sequence` patterns, which an upgrade needed replaced. The decision is vector
syntax, `flatc` run directly from CMake, and generated Java in the nd4j-api package.

### Schema and generation rules (ADR-0034 Implementation Details)

- Schemas use `[FlatArray]` instead of `Sequence<FlatArray>`, in namespace `graph` without an `sd` prefix.
- CMake runs `flatc` through `execute_process`, not a custom target, with `FLATC_PATH` set, after flatc is built.
- Schemas live in `libnd4j/include/graph/scheme/*.fbs`; Java is generated under
  `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/graph/`.

**Implementation state:** Implemented.

**Open work:** Updating existing schemas and legacy code, and testing all serialization paths.

**Rejected alternatives:** A custom CMake target (less direct control, harder to debug); manual file generation
(error-prone); a separate build step (synchronization risk).

## Onnx runtime module (ADR-0002)

**Former status:** Implemented.

nd4j needed to run ONNX models compatibly with onnxruntime, the reference runtime. The decision is javacpp's
onnxruntime bindings, modeled on `nd4j-tensorflow`, with INDArray as the interchange format.

### Runner API (ADR-0002 Decision)

A `GraphRunner`-style API exposes `run(Map<String,INDArray>)`, which returns the outputs as a
`Map<String,INDArray>`. The user picks the onnxruntime build (CPU, GPU and so on) through Maven.

**Implementation state:** Implemented.

## Import IR (ADR-0003)

**Former status:** Implemented.

nd4j ops take ordered, index-based arguments. That suits execution but not file formats built on named attributes
(ONNX, TensorFlow, Keras). The decision is a symbol-based mapping in libnd4j, in protobuf, as an intermediary
representation (IR). A translation layer maps named attributes to ordered arguments. The IR schema is
`src/main/proto/nd4j/nd4j.proto`. The source calls it a workaround that may later become a file format.

### Consequences (ADR-0003 Consequences, Appendix A)

Advantages: backward compatibility, easy interop, and protobuf code generation for other languages. Drawbacks:
another format, migration risk, and up-front work to index existing ops; compatibility is handled by an opset schema
similar to ONNX's. libnd4j reads arguments by position through macros such as `INT_ARG(0)`, so each argument list
needs an explicit mapping.

**Implementation state:** Implemented.

## Import IR: mapping rules (ADR-0004)

**Former status:** Implemented. The source's title is "Import IR"; this section covers its mapping-rule subject.

A `MappingProcess` is a list of `MappingRule`s that transform an op definition's attributes into nd4j arguments. Its
mapping context holds rule arguments, the current node and the whole graph. Input is a framework protobuf; output is
an import IR op descriptor (ADR-0003).

### Rules and adapters (ADR-0004 Implementation details)

- A `MappingRule` converts attributes to `ArgDescriptor`s (`convert`) and back (`convertReverse`).
- Wrapper types (IRNodeDef, IRTensor, IROpList, IRAttrDef, IRAttrValue, IROpDef, IRDataType, IRGraph) share one
  interface. Rules serialize through `serialize()` and `load()`.
- A type that does not map one-to-one needs an adapter function. Supported: Long/Int, Double/Float, String,
  Boolean, Bytes, NDArrays.
- The Kotlin interfaces in the appendices are labelled theoretical; the source does not state they are the shipped API.

### Consequences (ADR-0004 Consequences)

Advantages: a language-neutral description of transforms and a replacement for the old import code. Disadvantages:
more complexity, and a risk of new errors from the rewrite.

**Implementation state:** Implemented.

**Rejected alternatives:** A direct Java mapping implementation, which the source calls the more straightforward option.

## Interpreter (ADR-0005)

**Former status:** Rejected. The source does not state the reason.

The proposal was an interpreter that applies the import IR (ADR-0003) and mapping-rule IR (ADR-0004) in both
directions between a framework format and nd4j's file format. Nodes become op descriptors through mapping rules,
then `CustomOp`s added with `SameDiff.addArgsFor`.

**Implementation state:** Rejected; the source records no implementation.

**Open work:** The source names framework compatibility, testing and missing ops. The last is deferred to a new ADR
that the source does not name.

**Rejected alternatives:** The interpreter design described above.

## Import node pre processing (ADR-0009)

**Former status:** Discussion.

Framework versions change, and imported graphs then need migrations. The decision adds a node
pre-processor, discovered through annotation scanning, that upgrades nodes during import.

### 1. Rule discovery

A rule is marked `NodePreProcessor(nodeTypes: Array<String>, frameworkName: String)`. `nodeTypes`
names the operation types to scan. `frameworkName` filters rules when several import modules are
on the classpath.

### 2. Processing hook

A rule implements `NodePreProcessorHook<NODE_TYPE, TENSOR_TYPE, ATTRIBUTE_TYPE,
ATTRIBUTE_VALUE_TYPE, DATA_TYPE>` with `modifyNode(node: IRNode<...>, graph: IRGraph<...>):
IRNode<...>`. The hook may modify the graph, for example by adding nodes when an attribute becomes
an input.

### Consequences

Advantages: op-specific upgrades without changing the import framework. Costs: a third hook kind
to learn, difficulty for users unfamiliar with graphs, and test effects of modifying the graph
after creation.

**Implementation state:** the source does not state it; the status is Discussion.

## TorchScript and Safetensors Import to SameDiff (ADR-0101)

**Former status:** Accepted.

PyTorch models ship as TorchScript (`.pt`) and Safetensors (`.safetensors`) files. The decision
adds an `nd4j-torchscript` module with format readers, architecture detection, op mapping and
weight transformation. `TorchScriptModelImport` is the public facade (`importModel`,
`inspectModel`, `convertToSDZ`).

### Safetensors layout

An 8-byte little-endian `uint64` header size, a JSON header mapping each tensor to `dtype`,
`shape` and `data_offsets`, then the raw tensor data. Dtypes map F32 to FLOAT, F16 to HALF, BF16
to BFLOAT16, F64 to DOUBLE, I64 to LONG, I32 to INT, I16 to SHORT, I8 to BYTE, U8 to UBYTE and
BOOL to BOOL.

### TorchScript layout

A `.pt` file is a ZIP archive with `data.pkl` (pickled structure), `data/` (tensor storage),
`constants.pkl` and `version`. The pickle protocol must be parsed to recover the graph and the
tensor storage locations.

### Weight transformations

Conv2D weights permute `(2, 3, 1, 0)`, from `[out, in, kH, kW]` to `[kH, kW, in, out]`. Linear
weights transpose from `[out, in]` to `[in, out]`.

### Op mapping and architecture detection

`OpMappingRegistry` maps `aten::` operations to SameDiff (for example `aten::conv2d` to
`sd.cnn().conv2d()`) and focuses on CNN operations. `ArchitectureRegistry` detects ResNet, VGG and
EfficientNet from tensor-name patterns. `GenericCNNArchitecture` is the fallback.

### Tensor name normalization

Replace `.` with `_`, replace `::`, `-` and `/` with `_`, and prefix `t_` when the name starts
with a digit.

### Consequences

Positive: access to the PyTorch ecosystem, Safetensors avoids pickle's security risk, and
memory-mapped reading suits large models. Negative: limited op coverage, dynamic TorchScript
features may not translate, and `.pt` pickles can execute arbitrary code. Risks: PyTorch format
changes, small numerical differences, and unmapped ops that fail or give wrong results.

**Implementation state:** the source does not state it; the status is Accepted.

## GGML/GGUF Model Import (ADR-0052)

**Former status:** Implemented.

Quantized LLMs ship as GGML and GGUF files, which ND4J/SameDiff could not import. The decision adds
an `nd4j-ggml` module (entry point `GGMLModelImport`, exception `GGMLImportException`) that imports
models into SameDiff, converts them to SDZ and inspects metadata without a full import.

### Format detection and I/O

Legacy GGML (`ggml`, `ggmf`, `ggjt`) and GGUF are both supported. `GGMLFormatDetector` detects the
format from magic bytes. Models of 7B+ parameters are read through memory mapping
(`FileChannel.MapMode.READ_ONLY`), not loaded whole.

### Quantization and architecture

Quantized weights are handled by `ConversionOptions.quantizationMode` (see GGML Quantization
Handling below). Graph building goes through the architecture registry (see GGML Architecture
Detection below). Tensor names map from GGML to SameDiff, for example `blk.0.attn_q.weight` to
`model.layers.0.self_attn.q_proj.weight`.

### Consequences

Advantages: access to pre-quantized models, fine-tuning of dequantized models with SameDiff
autodiff, SDZ conversion, and JVM deployment without Python. Drawbacks: dequantization removes the
memory saving, ND4J has no native quantized inference, initial coverage is the LLaMA family, and
new GGUF quantization types need ongoing support.

**Implementation state:** Implemented (status line); LLaMA-family coverage first. Other
architectures still need implementation.

## GGML Quantization Handling (ADR-0053)

**Former status:** Implemented.

ND4J has no quantized tensor operations, so quantized GGML weights must be dequantized or kept as
raw data. A 7B LLaMA model needs about 28 GB at FP32 and about 4 GB at Q4_0. The decision offers
dequantization to full precision (the default), a choice of output precision, and preservation of
quantization metadata.

### Dequantizer contract

`Dequantizer` declares `getQuantType()`, `getBlockSize()`, `getBytesPerBlock()`,
`float[] dequantize(byte[] quantizedData, long numElements)` and
`INDArray dequantizeToArray(byte[], long[], DataType)`. `DequantizerFactory` keeps one
implementation per type, and `getDequantizer` throws `IllegalArgumentException` for a type with
none. Registered types are Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K. The
I-quantization types named in the context are not in that list.

### Block layouts

- Q4_0: 18 bytes per 32 elements, an FP16 scale and 32 4-bit values centred at 8.
- Q8_0: 34 bytes per 32 elements, an FP16 scale and 32 8-bit values.
- Q4_K: 256-element super-blocks with FP16 `d` and `dmin`, 12 bytes of 6-bit scales, 12 bytes of
  6-bit mins and 128 bytes of 4-bit values. The source's heading gives 144 bytes per super-block,
  but these fields sum to 156.

### Output precision

`QuantizationMode` offers `DEQUANTIZE_TO_FLOAT32` (for training), `DEQUANTIZE_TO_FLOAT16` (a
balance), `DEQUANTIZE_TO_BFLOAT16` (for certain hardware) and `PRESERVE_QUANTIZATION`.
`ConversionOptions.targetDataType` sets the output type.

### Quantization preservation (design only)

`QuantizationInfo` would hold `quantType`, `scales`, `zeroPoints` and `blockSize` for future native
support. The source does not state that it is implemented.

### Consequences

Dequantizing Q4_0 to FP32 raises tensor memory 8x, and dequantized models need full-precision
compute. FP16 halves the FP32 footprint. Output follows llama.cpp's algorithms. Mean absolute
reconstruction error runs from about 0.001 (Q8_0) to 0.020 (Q2_K).

**Implementation state:** Implemented (status line); the factory lists the ten types above.

## GGML Architecture Detection (ADR-0054)

**Former status:** Implemented.

GGUF metadata names the architecture, so the importer must detect it, map tensor names, build the
graph and set parameters such as RoPE and normalization. The decision uses the Strategy pattern: a
`ModelArchitecture` interface, an `ArchitectureRegistry` and an `ArchitectureConfig`.

### Architecture interface and registry

`ModelArchitecture` declares `getName()`, `getSupportedVariants()`, `canHandle(GGMLMetadata)`,
`getConfig(GGMLMetadata)`, `buildGraph(GGMLMetadata, Map<String, INDArray>, ConversionOptions)` and
`getTensorNamePatterns()`. `ArchitectureRegistry` stores each handler under its name and variants.
The original sketch tries a direct lookup, then every handler's `canHandle`, then `generic`. The
amendment below is the current rule.

#### Amendment: exact name resolution

- A registered name (primary name or variant, compared case-insensitively) resolves to its handler
  when that handler's `canHandle` accepts the metadata. `LLaMAArchitecture` and
  `Qwen3VLArchitecture` claim only their registered variants.
- An unregistered `llama*` or `qwen*` name (for example `qwen3next`, `qwen35moe`, `qwen2moe`,
  `qwen3moe`, `qwen2vl`) is refused with `UnsupportedArchitectureException`. `GGMLToSameDiffConverter`
  reports it as a `GGMLImportException` that names the architecture and the trunk pieces it needs,
  before any tensor is read.
- The LLaMA trunk is not a valid build for these names. Its MoE feed-forward mixes every expert by
  its full softmax weight, and it lacks the shared-expert gate and grouped gated-delta heads.
- Any other unregistered name goes to the registered handlers' name rules and tensor probes.
  `GenericArchitecture` takes what no handler claims.

### Configuration and handlers

`ArchitectureConfig` holds hidden size, layer count, attention and KV heads (GQA), intermediate and
vocabulary sizes, context length, `layerNormEpsilon` (default 1e-5) and `ropeFreqBase` (default
10000.0). `LLaMAArchitecture` claims `llama`, `llama2`, `llama3`, `mistral`, `mixtral`,
`codellama`, `vicuna` and `alpaca`, and maps names such as `blk.{layer}.attn_q.weight` to
`model.layers.{layer}.self_attn.q_proj.weight`. `GenericArchitecture` (name `generic`) makes every
weight a `sd.constant`, for inspection and weight extraction only.

### Consequences

Advantages: new handlers implement `ModelArchitecture`, detection needs no user input, and variants
share a handler. Drawbacks: only the LLaMA family is fully implemented at first, the design depends
on correct GGUF metadata, and some graphs are complex to build.

**Implementation state:** Implemented (status line). The LLaMA family is fully implemented and the
generic fallback exists. The amendment refers to `Qwen3VLArchitecture` as an existing handler.

**Open work:** BERT, GPT-2, Falcon, Phi, Gemma and Qwen are listed as future architectures. The
`llama*` and `qwen*` MoE names need the shared-expert gate and grouped gated-delta heads, which the
source says are missing.

**Rejected alternatives:** building unregistered `llama*` or `qwen*` MoE names on the LLaMA trunk,
because it mixes experts incorrectly.

## Model Hub Zoo Download Implementation (ADR-0013)

**Former status:** Accepted.

OmniHub models need a scalable Java download interface, because the number of pretrained models is
large. The decision adds a `Pretrained` namespace with `samediff()` and `dl4j()` accessors, for
example `Pretrained.samediff().resnet18(..).create()`. This supplants the old DL4J model zoo.

### Generation and locations

The accessors are generated with poet from a Kotlin DSL, like the codegen work. Model configurations
and setup code instantiate models locally from a `.omnihub` directory pulled from a GitHub
repository. `OMNIHUB_HOME` sets the local directory. `OMNIHUB_URL` sets the zoo URL, default
`https://media.githubusercontent.com/media/KonduitAI/omnihub-zoo/main`. The prose gives the default
directory as `$HOME/.omnihub`; the code sample writes `$USER/.omnihub`. Each namespace resolves
models from its own URL subfolder (`/samediff` or `/dl4j`), and converted models go to
`$HOME/.omnihub/samediff` and `$HOME/.omnihub/dl4j`.

### Consequences

Advantages: Java consumes models, the zoo repository uses git LFS, and more models become usable
without manual conversion. Disadvantages: the conversion workflow is not fully automated and needs
manual curation, the tool does not cover new models as they appear, and models may need manual
fixes.

**Implementation state:** the source does not state it; the status is Accepted.

**Open work:** conversion automation and coverage of new models, per the disadvantages above.

## Replace old model zoo (ADR-0014)

**Former status:** Accepted. The source states no amends or supersedes relation.

The legacy `deeplearning4j-zoo` hand-implements a few models, has no SameDiff support, and does not benefit
from outside model innovation. The decision replaces it with OmniHub: models move from Azure storage to the
`omnihub-zoo` GitHub repository, from which users download selected pretrained models.

### Zoo replacement (ADR-0014)

- Old zoo URL calls are redirected to the new location so user workflows are not disrupted.
- `ZooModel` is extended to support OmniHub, with an `OmniHubZooModel` bridge interface as the transition path.
- Recorded advantages: lower maintenance cost, more models, SameDiff support. Recorded disadvantages: potential
  bugs, manual upload of new models, and the risk in migrating the `ZooModel` interface.

**Implementation state:** The source does not record completion.

## OmniHub Model Repository Abstraction (ADR-0076)

**Former status:** Accepted. ADR-0011 is recorded as superseded by ADR-0013 and this ADR.

`OmniHubUtils` hardcodes the GitHub and HuggingFace sources with no abstraction, so each new source needs code
changes. The decision adds a `ModelRepository` interface, a priority-based `ModelRepositoryRegistry`, and GitHub
and HuggingFace implementations of the interface.

### ModelRepository interface (ADR-0076)

- A `ModelRepository` has a `name` and a `priority` (lower is tried first).
- `resolve` resolves a named model by name and framework. `resolveHuggingFace` resolves a HuggingFace repo ID
  and file pattern.

### Registry and defaults (ADR-0076)

- The registry tries repositories in priority order until one succeeds, giving automatic fallback.
- Defaults: the HuggingFace repository at priority 10 checks a configurable organization for named models; the
  GitHub repository at priority 20 falls back to the `omnihub-zoo` raw-file source.
- The organization comes from the system property `omnihub.hf.org` or the environment variable `OMNIHUB_HF_ORG`.

### Integration and DSL (ADR-0076)

- Existing public `OmniHubUtils` methods are unchanged. `loadFromRepository` targets one named repository and
  bypasses the fallback chain.
- `OmniHubUtils.setRegistry()` replaces the registry. `ModelRepositoryRegistry.getDefault().addRepository()`
  extends it.
- `Model` gains an optional `repository` field. `GGUFModel` and `SafeTensorsModel` default to `"huggingface"`;
  `DL4JModel` and `SameDiffModel` default to `null`, which uses the full chain.
- Recorded disadvantages: `canResolve` for HuggingFace makes a HEAD request, adding latency when a model exists
  only on GitHub; priority values are conventions, not enforced ordering.

**Implementation state:** The source lists the new classes and the modified files and does not record completion.

## Replace old model zoo (ADR-0015)

**Former status:** Discussion.

Download logic for Strumpf test resources, the legacy zoo, OmniHub and datasets has grown complex to maintain.
The decision hosts all resources on GitHub LFS behind one `Resource` abstraction.

### Resource abstraction (ADR-0015)

- A `Resource` knows its base URL and cache directory and applies common download and retry logic. The cache is
  exposed so users can delete it.
- Verification uses md5sum for all resources and is optional: a null or empty checksum skips it. Zoo md5 checking
  is deferred because the legacy zoo uses Adler checksums.
- Five resource types: Omnihub, Datasets, Dl4j zoo, Strumpf, and Custom (user-given URL and destination).

Recorded advantages: lower hosting cost, one module, backwards compatibility kept. Recorded disadvantages:
potential bugs and migration time.

**Implementation state:** Status is Discussion; the source does not record implementation.
**Open work:** The source's TODO list: a centralized MD5 sum directory; a `.dl4jresources` config file listing
directories; a config format for directories and types; extra checks for old default directories; pre-cataloging
from prior releases' dataset directories.

## Model Hub Zoo - Download (ADR-0011)

**Former status:** Superseded by ADR-0013 and ADR-0076.

Model hubs publish large binary models. The decision interoperates with them through an integrated Python library
that downloads models and stages them into a form the model import framework can load.

### Download and storage (ADR-0011)

- A Python `ModelHub` downloads models. The `StorageType` enum (`COMPRESSED`, `UNCOMPRESSED`) selects the access form.
- Models are stored uncompressed under their original names, one directory per framework, in `.modelhub` under
  $USER by default. `MODELHUB_PATH` overrides it.
- Stored copies are kept apart from the framework's own cache, so users can work around bugs or use the underlying
  library elsewhere.

### Staging (ADR-0011)

- Staging is a second step that adjusts each downloaded model to its end form. For TensorFlow, models are frozen first.

**Implementation state:** The source does not record implementation, nor which rules survive the supersession.

## Model Hub Zoo Download Implementation (ADR-0012)

**Former status:** Superseded by ADR-0013.

The proposal covers interop with five ecosystems. Each is specified as download, loading and staging, following ADR-0011.

### Per-ecosystem rules (ADR-0012)

| Ecosystem | Rule |
|---|---|
| ONNX | GitHub repository download; uncompressed models only. |
| TensorFlow | TF Hub; uncompressed `pb` models; a staged model is frozen for direct import. |
| PyTorch | Converted to ONNX; serve archives are extracted to reach the model. |
| Hugging Face | Git repositories via the HF Hub SDK; PyTorch and TensorFlow first. Paths are repository plus `framework_name`; `AutoModel` and `AutoTFModel` convert to ONNX and `saved_model` to `pb`. |
| Keras | `.h5` archives, cached through the Keras applications library. |

Recorded disadvantages: different work per ecosystem; APIs change; preprocessing does not guarantee import; users
still need input and output knowledge.

**Implementation state:** The source does not record implementation.
**Open work:** JAX support, deferred until JAX is implemented in model import.

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the idea or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

No anchor of these former ADRs is cited from source code.
