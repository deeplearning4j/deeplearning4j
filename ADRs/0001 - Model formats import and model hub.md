# ADR 0001: Model formats, import and the model hub

## Status

Mixed; each area below states its own. Recorded as implemented: the unified SameDiff container (ADR-0035), the
FlatBuffers schema generation (ADR-0034), the ONNX runtime (ADR-0002), the import IR and its mapping rules (ADR-0003,
ADR-0004), and the GGML and GGUF import with its quantization handling (ADR-0052, ADR-0053, ADR-0054). The interpreter
(ADR-0005) is rejected. The TorchScript and Safetensors import (ADR-0101) is accepted, and its implementation state is
not stated.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/model-formats/`](../docs/model-formats/README.md). Consolidated 2026-12-11 from 18 former ADRs; the
originals are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

SameDiff graphs must be readable and writable from C++ and Java, and chunked FlatBuffers arrays over 2 GB needed several
files. ONNX models must run compatibly with onnxruntime, the reference runtime, but nd4j ops take ordered arguments while
ONNX, TensorFlow and Keras use named attributes. GGML and GGUF models could not be imported, and ND4J has no quantized
tensor operations. The legacy zoo hand-implements a few models and has no SameDiff support.

## Decision: the idea

1. **SameDiff graphs are stored in one container of graph and arrays.** The container can be externalized and sharded,
   and existing models load unchanged. (ADR-0035, ADR-0001)
2. **FlatBuffers schemas use vector syntax, and flatc runs from CMake.** (ADR-0034)
3. **ONNX models run through the onnxruntime bindings, with INDArray as the interchange format.** (ADR-0002)
4. **Import goes through a protobuf intermediate representation with mapping rules.** Named attributes become ordered
   arguments, and types that do not map one-to-one need an adapter. (ADR-0003, ADR-0004)
5. **Other import proposals are not built.** The interpreter is rejected, and the node pre-processor is in discussion.
   (ADR-0005, ADR-0009)
6. **TorchScript and Safetensors load through their own module.** The nd4j-torchscript module reads both formats and
   maps `aten::` operations to SameDiff. (ADR-0101)
7. **GGML and GGUF models are imported per architecture.** Quantized weights are dequantized to full precision by
   default. (ADR-0052, ADR-0053, ADR-0054)
8. **Pretrained models come from a priority-ordered repository chain.** OmniHub replaces the legacy zoo. (ADR-0013,
   ADR-0014, ADR-0076)

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| SameDiff container serializers | Read and write the SDNB and SDZ forms | `SameDiffSerializer` and `SDZSerializer` in `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/autodiff/samediff/serde/` |
| FlatBuffers schemas | Graph, array and container schemas | `libnd4j/include/graph/scheme/*.fbs`, for example `graph.fbs` and `container.fbs` |
| ONNX runtime runner | Runs an ONNX model through the onnxruntime bindings | `nd4j/nd4j-onnxruntime/src/main/java/org/nd4j/onnxruntime/runner/OnnxRuntimeRunner.java` |
| Import IR schema | The protobuf intermediate representation: op and argument descriptors, mapper definitions | `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/protobuf/nd4j/op.proto` and `mapper.proto` in the same directory (the ADR names `nd4j.proto`, which is not in the tree) |
| Mapping process and rules | Convert framework attributes to ordered arguments and back | `MappingProcess.kt` and `MappingRule.kt` under `nd4j/samediff-import/samediff-import-api/src/main/kotlin/org/nd4j/samediff/frameworkimport/` |
| TorchScript facade | Public entry point (`importModel`, `inspectModel`, `convertToSDZ`) | `nd4j/nd4j-torchscript/src/main/java/org/nd4j/torchscript/TorchScriptModelImport.java` |
| Op mapping | Maps `aten::` operations to SameDiff | `nd4j/nd4j-torchscript/src/main/java/org/nd4j/torchscript/convert/OpMappingRegistry.java` |
| GGML import | Entry point and format detection from magic bytes | `nd4j/nd4j-ggml/src/main/java/org/nd4j/ggml/GGMLModelImport.java` and `nd4j/nd4j-ggml/src/main/java/org/nd4j/ggml/format/GGMLFormatDetector.java` |
| Dequantization | One dequantizer per type, chosen by a factory | `nd4j/nd4j-ggml/src/main/java/org/nd4j/ggml/quantization/DequantizerFactory.java` |
| LLaMA architecture | Handler for the LLaMA family | `nd4j/nd4j-ggml/src/main/java/org/nd4j/ggml/architecture/LLaMAArchitecture.java` |
| OmniHub | Download entry point and the repository registry | `omnihub/src/main/java/org/eclipse/deeplearning4j/omnihub/OmniHubUtils.java` and `omnihub/src/main/java/org/eclipse/deeplearning4j/omnihub/repository/ModelRepositoryRegistry.java` |

## The areas

### 1. SameDiff file and container formats, FlatBuffers

Former ADRs: 0001, 0035, 0034. Detail: [README.md](../docs/model-formats/README.md).

- ADR-0001 proposed a ZIP of FlatBuffers graphs, separate parameter files and named tags, loading the newest tag by default.
- ADR-0035 adds the SDNB single-file container and the SDZ ZIP of SDNB shards, with sharding above a 1 GB maximum shard size.
- ADR-0034 replaces the `Sequence` patterns of the FlatBuffers 1.12.0 schemas with vector syntax, and runs flatc from CMake.

State: ADR-0035 and ADR-0034 are implemented. ADR-0001 is accepted, and the source does not state whether ADR-0035
replaces its layout. Open: updating legacy schemas and code, testing all serialization paths (ADR-0034), and non-array
parameter types (ADR-0001).

### 2. ONNX runtime, the import IR and mapping rules, TorchScript and safetensors

Former ADRs: 0002, 0003, 0004, 0005, 0009, 0101. Detail: [README.md](../docs/model-formats/README.md).

- ADR-0002 runs ONNX models through javacpp's onnxruntime bindings, with a runner that takes and returns `Map<String,INDArray>`.
- ADR-0003 adds a protobuf import IR, because ONNX, TensorFlow and Keras use named attributes and nd4j ops take ordered arguments.
- ADR-0004 defines mapping rules that convert attributes to argument descriptors and back.
- ADR-0005 proposed an interpreter that applies the IR in both directions. It is rejected.
- ADR-0009 proposes a node pre-processor, found by annotation scanning, that upgrades nodes during import.
- ADR-0101 adds the nd4j-torchscript module, with format readers, architecture detection, op mapping and weight transforms.

State: ADR-0002, ADR-0003 and ADR-0004 are implemented. ADR-0005 is rejected, and the source records no implementation.
ADR-0009 is in discussion and ADR-0101 is accepted; the source does not state the implementation state of either.

### 3. GGML and GGUF import, quantization handling, architecture detection

Former ADRs: 0052, 0053, 0054. Detail: [README.md](../docs/model-formats/README.md).

- ADR-0052 adds the nd4j-ggml module. `GGMLModelImport` imports models into SameDiff, converts them to SDZ and inspects
  metadata. Models of 7B parameters and more are memory mapped.
- ADR-0053 dequantizes quantized weights to full precision by default, with a choice of output precision. The factory
  registers ten types, Q4_0 to Q6_K. Quantization preservation is design only.
- ADR-0054 detects the architecture from GGUF metadata through a `ModelArchitecture` interface and an
  `ArchitectureRegistry`, with exact name resolution. Unregistered `llama*` and `qwen*` MoE names are refused with
  `UnsupportedArchitectureException`, because the LLaMA trunk is not a valid build for them.

State: ADR-0052, ADR-0053 and ADR-0054 are implemented by their status lines. The LLaMA family is fully implemented, and
the generic fallback exists. BERT, GPT-2, Falcon, Phi, Gemma and Qwen are listed as future architectures. The source does
not state that quantization preservation is implemented.

### 4. Model zoo and OmniHub

Former ADRs: 0013, 0014, 0076, 0015, 0011, 0012. Detail: [README.md](../docs/model-formats/README.md).

- ADR-0013 adds a `Pretrained` namespace with `samediff()` and `dl4j()` accessors, which supplants the old DL4J zoo.
- ADR-0014 replaces the legacy `deeplearning4j-zoo` with OmniHub, which moves models to the omnihub-zoo GitHub repository.
- ADR-0076 adds a `ModelRepository` interface and a priority-based `ModelRepositoryRegistry`, with GitHub and HuggingFace
  implementations and automatic fallback.
- ADR-0015 proposes one `Resource` abstraction on GitHub LFS for all downloads, with optional md5 verification.
- ADR-0011 proposed a Python `ModelHub`, and ADR-0012 set download, loading and staging rules for five ecosystems. ADR-0011
  is superseded by ADR-0013 and ADR-0076, and ADR-0012 by ADR-0013. Both are kept for the record.

State: ADR-0013 and ADR-0014 are accepted. The source does not state the implementation of ADR-0013, and it records no
completion of ADR-0014. ADR-0076 is accepted, and the source does not record its completion. ADR-0015 is in discussion.
The source does not record the implementation of ADR-0011 or ADR-0012. Open: conversion automation and coverage of new
models (ADR-0013), JAX support (ADR-0012), and the TODO list of ADR-0015.

## Related ADRs

ADR 0048 (SameDiff graph API and execution), ADR 0096 (LLM and VLM inference, which consumes imported models), ADR 0109
(SDX runtime, serving and AOT export) and ADR 0166 (type system) are the related decisions. This ADR does not restate
their rules.
