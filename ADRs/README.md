# Architecture Decision Records

This directory holds the Architecture Decision Records (ADRs) for Deeplearning4j. Each ADR covers one
architectural area and states the decisions that are current, why they were made, what is implemented and
what is still open.

**Last updated:** 2026-12-11

## Consolidation of 2026-12-11

Until 2026-12-11 this directory held 203 files (5.4 MB), one per decision, many of them long dated journals.
They were collapsed into the 24 ADRs listed below. The files were removed from the directory, but no ADR's
content was discarded: every former ADR, including the rejected and superseded ones, is a section of one of
the 24.

The compiled-execution area follows one rule: **one ADR for KernelSpec, one ADR per lowering backend, and no ADR
per feature.**

- [ADR 0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) is the KernelSpec ADR. It states the model (one op
  table, rows composed from primitives, one dispatcher, lanes that only lower, admission equals build, native as
  the oracle), how it is implemented, and the main decision of each area: rows and primitives, the lowering
  pipeline, admission, kernel selection, compiled artifacts, coverage. Those areas are sections of it, not
  separate ADRs.
- An ADR states the high-level idea and how it is implemented. Rule-by-rule detail belongs in a developer
  reference under `docs/`. Fourteen ADRs have one, holding the detail of their former ADRs and the index of the
  anchors that code cites; the ADR index below links each ("Detail"). The largest is
  [`docs/kernelspec/`](../docs/kernelspec/README.md) for ADR 0141. The ten ADRs without a reference are short
  enough to carry their detail inline.
- Each lowering backend has one ADR that holds everything specific to it: 0071 Triton, 0175 NVRTC and PTX,
  0110 Vulkan, 0160 Level Zero, 0185 MLX, 0085 CPU MLIR, 0072 TPU, 0098 OpenVINO, 0088 Hexagon. The vendor
  delegation backends (oneDNN, cuDNN, MIOpen, ACL, NNAPI, Accelerate) share ADR 0159.
- The other ADRs each cover one architectural area outside lowering (model formats, SameDiff, DSP, memory,
  LLM inference, type system, numerics, build, testing and so on).

Nothing was renumbered:

- Each ADR keeps the number of a former ADR it holds, so `ADR-0141` or `ADR-0110` in a source comment still names
  a file here.
- Every other former number is a section of one of the 24. The [former ADR map](#former-adr-map) lists where each
  one went.
- Source code cites ADRs by anchor as well (`ADR-0184 decision 5`, `ADR-0203 §7`, `ADR-0159 §3w`). Source files
  were not edited. A **Legacy anchor index** maps every anchor cited by code to the section that now holds its
  content, and the section heading carries the anchor text literally, so a text search for `ADR-0184 decision 5`
  lands on it. The index is at the end of the ADR, or in the README of the ADR's developer reference when it has
  one.
- The originals are in git history at commit `aafc8b26e8`. To read one:
  `git show "aafc8b26e8:ADRs/<original file name>"` (list them with `git ls-tree --name-only aafc8b26e8 ADRs/`).

The consolidated text is a condensation. Dated journal entries, work-unit ledgers, test-run tallies and long code
listings were dropped; where a later entry changed an earlier rule, only the current rule is stated. When a
detail matters and is not here, read the original at the commit above.

## ADR index

| ADR | Area | Former ADRs it holds |
|---|---|---|
| [0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) | Model formats, import and model hub: SameDiff file and container formats, FlatBuffers, ONNX/TensorFlow import IR, TorchScript and safetensors, GGML/GGUF import, model zoo and OmniHub. Detail: [`docs/model-formats/`](../docs/model-formats/README.md) | 0001-0005, 0009, 0011-0015, 0034, 0035, 0052-0054, 0076, 0101 |
| [0010](0010%20-%20Testing%20and%20CI.md) | Testing and CI: test layout, JUnit 5 tags, native tests in platform-tests, accelerator CI tiers, sccache, per-backend build pipelines for shared working trees | 0006, 0010, 0056, 0095, 0102, 0195 |
| [0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) | SameDiff graph API and execution: execution framework, graph optimizer, shape inference, random state, control flow and its gradients, UDFs, views, indexing. Detail: [`docs/samediff/`](../docs/samediff/README.md) | 0008, 0018-0023, 0048, 0062, 0100, 0126, 0129, 0190 |
| [0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) | Debugging, diagnostics and profiling: lifecycle tracking, sanitizers, pointer tracking, DSP diagnostics, op timing, execution traces, backtraces, log analysis. Detail: [`docs/debugging/`](../docs/debugging/README.md) | 0024-0027, 0032, 0037, 0049-0051, 0078, 0092 |
| [0061](0061%20-%20DSP%20execution%20engine.md) | DSP execution engine: DynamicShapePlan, plan structure and execution state, CUDA graph capture and replay, pointer stability, buffer coloring, plan disk persistence, execution-mode auction; graph capabilities (data-dependent output extents, runtime operand guards, list-valued slots for TensorArray and list ops, if/else as native branch regions). Detail: [`docs/dsp/`](../docs/dsp/README.md) | 0061, 0066, 0079-0082, 0084, 0089, 0093, 0094, 0103, 0144, 0145, 0152, 0153 |
| [0065](0065%20-%20Memory%20management.md) | Memory management: multi-GPU memory, CUDA async pool, device transfer, workspaces, buffer reuse, GC pressure, shape buffer trie, OpaqueNDArray. Detail: [`docs/memory/`](../docs/memory/README.md) | 0003b, 0024b, 0028, 0033, 0060, 0063, 0065, 0070, 0083, 0086, 0090 |
| [0071](0071%20-%20Triton%20backend.md) | Lowering backend: Triton (CUDA, AMD and Intel targets) and ZLUDA: the Triton graph backend, its preservation and performance contract, tile-config PGO, AMD lowering, the ZLUDA transpiler. Detail: [`docs/triton/`](../docs/triton/README.md) | 0071, 0087, 0104, 0117, 0136 |
| [0072](0072%20-%20TPU%20backend.md) | Lowering backend: TPU (StableHLO over PJRT) | 0072 |
| [0077](0077%20-%20Training%20and%20PEFT.md) | Training and PEFT: mixed-precision training, LoRA fused matmul, PEFT and distillation, QLoRA on quantized weights | 0057, 0068, 0077, 0108 |
| [0085](0085%20-%20CPU%20MLIR%20backend.md) | Lowering backend: CPU MLIR JIT | 0085 |
| [0088](0088%20-%20Hexagon%20backend.md) | Lowering backend: Hexagon NPU | 0088 |
| [0096](0096%20-%20LLM%20and%20VLM%20inference.md) | LLM and VLM inference: generation pipeline, VLM pipeline and OCR ops, decode path, session continuation, masked multi-position decode, KV cache managers, INT8 KV decode, attention, M-RoPE, constrained decoding, sampled speculative verification, ModelOpt packed inference, quantized and mixed-storage GEMM/GEMV, MoE expert capacity, TRT-LLM parity ops. Detail: [`docs/llm-inference/`](../docs/llm-inference/README.md) | 0064, 0067, 0069, 0096, 0097, 0105-0107, 0111 (constrained decoding), 0118, 0119, 0122, 0123, 0125, 0127, 0176, 0186, 0188, MTP repair plan |
| [0098](0098%20-%20OpenVINO%20backend.md) | Backend: OpenVINO | 0098 |
| [0109](0109%20-%20SDX%20runtime%20serving%20and%20AOT%20export.md) | SDX runtime, serving and AOT export: self-contained runtime SDK and SDZ deployment, serving protocol (REST and gRPC), multi-platform AOT export of the Java LLM stack, op definition resolver and AOT generation | 0073, 0074, 0109, 0114 |
| [0110](0110%20-%20Vulkan%20backend.md) | Lowering backend: Vulkan: the backend, device management and multi-device semantics, Java layer, kernel registration and test evidence, SPIR-V and pipeline disk caches, lowering ABI hash. Detail: [`docs/vulkan/`](../docs/vulkan/README.md) | 0110, 0111 (Vulkan), 0112 (Vulkan), 0115, 0192 |
| [0131](0131%20-%20Native%20op%20contracts.md) | Native op contracts: dense framework-allocated outputs, scatter and gather index semantics, segment ops, dynamic partition and stitch, image resize kernels, pooling window rules, einsum, convolution type rules, loss weights, legacy Poisson and Gamma sampling, string storage and movement, CPU parallel loops. Detail: [`docs/native-op-contracts/`](../docs/native-op-contracts/README.md) | 0128, 0130-0134, 0149, 0171-0173, 0181, 0198, 0199 |
| [0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) | **KernelSpec: the op IR, lowering and admission.** One op table, rows composed from primitives, one dispatcher and emitter, lane token tables, admission equals build. Areas: the meta emitter; rows, RowGraph and the primitive set; the staged lowering pipeline and plan lifecycle; admission; kernel selection, routing and dispatch; compiled artifacts and runtime shape tables; coverage reporting. Detail: [`docs/kernelspec/`](../docs/kernelspec/README.md) | 0055, 0058, 0059, 0113, 0116, 0135, 0137-0139, 0141-0143, 0146, 0148, 0150, 0151, 0156, 0161-0163, 0167-0170, 0184, 0187, 0189, 0191, 0194, 0200-0202, 0204, 0205 |
| [0159](0159%20-%20Delegation%20backends.md) | Delegation backends (oneDNN, oneDNN Graph, cuDNN, MIOpen, ACL, NNAPI, Accelerate): vendor op inventories and the unified builder contract, completions and parity bound classes, the NORM region, the oneDNN source contract, derived registration, capability certificates from vendor authority. Detail: [`docs/delegation-backends/`](../docs/delegation-backends/README.md) | 0155, 0157-0159, 0164, 0197 |
| [0160](0160%20-%20Level%20Zero%20backend.md) | Lowering backend: Intel Level Zero: the SPIR-V kernel-flavor producer and the Intel Triton lane on the Level Zero chip | 0160, 0193 |
| [0166](0166%20-%20Type%20system.md) | Type system: type promotion, central dtype admission, element types and conversions, scalar operand types, integer and bool storage, selective rendering and template instantiation. Detail: [`docs/type-system/`](../docs/type-system/README.md) | 0030, 0031, 0039, 0047, 0140, 0154, 0165, 0166, 0174, 0203 |
| [0175](0175%20-%20NVRTC%20and%20PTX%20backends.md) | Lowering backends: the NVRTC and PTX JIT lanes | 0175 |
| [0179](0179%20-%20Numerics.md) | Numerics: correctly rounded libm leaves, project-owned log2 and log10, fold order as a lane property, NaN-first max, min and argmax, two-product materialization and lane arithmetic policy, underflow widening on flushing devices, device-driven compute widening. Detail: [`docs/numerics/`](../docs/numerics/README.md) | 0147, 0177-0180, 0182, 0196 |
| [0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) | Build, packaging and platform support: native link and packaging contracts, classifiers, Maven repository assembly, CUDA compute profiles, Android NDK, GraalVM, Java 9+, namespace migration. Detail: [`docs/build-and-packaging/`](../docs/build-and-packaging/README.md) | 0007, 0016, 0036, 0038, 0041, 0042, 0045, 0046, 0091, 0099, 0112 (LlamaCpp removal), 0120, 0121, 0124, 0183 |
| [0185](0185%20-%20MLX%20backend.md) | Lowering backend: MLX (Apple Metal, CPU and CUDA) | 0185 |

## How to resolve an old citation

1. Find the number in the [former ADR map](#former-adr-map) and open the ADR it points to.
2. For a citation with an anchor (`decision 5`, `§3w`, `Phase 2`, `M5`, `rule 2`), search that file for the
   literal text, for example `ADR-0184 decision 5`, or use the Legacy anchor index at the end of the file. If the
   ADR has a developer reference (the "Detail" link in the index above), use the index in that reference's `README.md`
   instead: it names the file and heading.
3. If the consolidated text is too terse, read the original with `git show` at commit `aafc8b26e8`.

A few comments and documents name an old file instead of a number, for example
`ADRs/0126 - Random state in SameDiff execution.md` or `ADRs/mtp-reference-contract-repair-plan.md`. Resolve them
by the number, or by the name in the last row of the map.

## Numbering notes

- **Never filed.** ADR-0181 (pooling window rules; code cites `rule 1`, `rule 2`, `rule 5`) and ADR-0204 (keyed
  fold and run-time input scalars; code cites `(a)`, `(f)`, `(2b)`) are cited by source code but no file was
  ever committed. Their sections, in `docs/native-op-contracts/02-image-pooling-conv-loss-random.md` (ADR 0131)
  and in `docs/kernelspec/02-rows-and-primitives.md` (ADR 0141), are reconstructed from the code comments that
  cite them and say so.
- **Labels that only code defines.** Some anchors cited by code were work-unit labels that the ADR text never
  defined: ADR-0184 `P1`-`P4`, `D4`, `D6`; ADR-0205 `P16`; ADR-0148 `Decision 3d`; ADR-0194 `R1`, `R2`, `R5`;
  ADR-0166 `Section 8`; ADR-0141 `F2`; ADR-0137 `Decision addendum`. Each has a short section, marked as
  reconstructed from the citing code, in the ADR that holds its number, or in that ADR's developer reference
  when it has one.
- **Duplicate numbers.** Two files carried 0111 (Vulkan device management; constrained decoding) and two carried
  0112 (Vulkan Java layer and kernels; LlamaCpp platform removal). The Vulkan pair is in ADR 0110, constrained
  decoding in ADR 0096 and the LlamaCpp removal in ADR 0183. A citation of `ADR-0111` or `ADR-0112` must be read
  by its subject.
- **A citation that names the wrong ADR.** `docs/REMOTE_CONFLICT_REVIEW_RESULTS.md` cites `ADR-0124 §F.1`;
  ADR-0124 has no section F. The text it means is ADR-0136 §F.1, in `docs/triton/01-backend-and-contract.md`
  (ADR 0071).
- **Suffixes.** 0003b (ARM Compute padded buffers) and 0024b (workspaces) are the older duplicates of 0003 and
  0024; both are in ADR 0065.
- Numbers 0017, 0029, 0040, 0043, 0044 and 0075 were never assigned or were removed before this consolidation.

## Adding or changing a decision

Do not create an ADR for a feature. An ADR states the high-level idea, the decision and how it is implemented; it
does not carry rule-by-rule or line-by-line detail. State the current rule, not the history.

- A change to the KernelSpec model or to the main decision of one of its areas goes in ADR 0141. A detailed rule
  about ops, rows, primitives, lowering stages, admission, kernel selection, artifacts or coverage goes in the
  matching file of `docs/kernelspec/`.
- A rule that holds for one backend only goes in that backend's ADR.
- Create a new ADR only for a new lowering backend or a new architectural area.
- When a comment in code cites a decision, cite it by a heading that exists in the file it names.

## Former ADR map

| Former ADR | Former title | Now in |
|---|---|---|
| 0001 | SameDiff file format proposal | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0002 | Onnx runtime module | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0003 | Import IR | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0003b | Libnd4j NdArray padded buffers, strides for Arm_Compute Library wrapper | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0004 | Import IR | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0005 | Interpreter | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0006 | Junit 5 tag usage | [ADR-0010](0010%20-%20Testing%20and%20CI.md) |
| 0007 | Nd4j Classifiers | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0008 | Nd4j eager shape computation | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0009 | Import node pre processing | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0010 | Testing | [ADR-0010](0010%20-%20Testing%20and%20CI.md) |
| 0011 | Model Hub Zoo - Download | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0012 | Model Hub Zoo Download Implementation | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0013 | Model Hub Zoo Download Implementation | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0014 | Replace old model zoo | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0015 | Replace old model zoo | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0016 | Java 9+ Support | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0018 | SDValue | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0019 | Invoke | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0020 | Control flow | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0021 | Create View | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0022 | Dynamic Indexing | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0023 | UDFs | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0024 | Graph Execution Trace Collection and Reproduction | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0024b | Workspaces | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0025 | JavaCPP Pointer Tracking with AspectJ | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0026 | LIbnd4j method backtraces | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0027 | Implement ND4J Log Analyzer for Operation Execution Analysis | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0028 | Refactor nd4j to Centralize Offset Storage and Introduce OpaqueNDArray | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0030 | Publish a Smaller Artifact with Limited Type Support | [ADR-0166](0166%20-%20Type%20system.md) |
| 0031 | Handling Type Combinations and Template Instantiations with Macros | [ADR-0166](0166%20-%20Type%20system.md) |
| 0032 | C++ Print Debugging Utilities | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0033 | Shape Buffer Trie Implementation | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0034 | FlatBuffers Modernization | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0035 | SameDiff Unified Container Format | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0036 | Migrate Project Namespaces to org.eclipse.deeplearning4j using OpenRewrite | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0037 | Integration of ppstep Preprocessor Debugger with Recording Capabilities for libnd4j | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0038 | Namespace Migration from org.deeplearning4j to org.eclipse.deeplearning4j | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0039 | Selective Rendering Type System for libnd4j | [ADR-0166](0166%20-%20Type%20system.md) |
| 0041 | CUDA Architecture Target Reduction | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0042 | Android NDK Migration from r21d to r27d | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0045 | Android Cross-Compilation Toolchain Modernization | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0046 | CUDA Macro Standardization | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0047 | Comprehensive Template Instantiation Migration for Type Alias Coverage | [ADR-0166](0166%20-%20Type%20system.md) |
| 0048 | Improved SameDiff Execution Framework | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0049 | AddressSanitizer Memory Leak Detection | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0050 | Clang Sanitizers for JNI Memory Debugging | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0051 | NDArray and DataBuffer Lifecycle Tracking for Memory Leak Detection | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0052 | GGML/GGUF Model Import | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0053 | GGML Quantization Handling | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0054 | GGML Architecture Detection | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0055 | Kernel Selection and Dynamic Plugin Loading System | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0056 | libnd4j Native Test Integration with Java Platform Tests | [ADR-0010](0010%20-%20Testing%20and%20CI.md) |
| 0057 | Mixed Precision Training Support for SameDiff | [ADR-0077](0077%20-%20Training%20and%20PEFT.md) |
| 0058 | Multi-Backend Kernel Selection and Management | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0059 | Multi-Backend Op Execution System | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0060 | CUDA Async Memory Pool | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0061 | DynamicShapePlan (DSP) Execution | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0062 | Java-Side Shape Inference | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0063 | ArrayCacheMemoryMgr Buffer Reuse | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0064 | VLM Inference Pipeline | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0065 | Multi-GPU Memory Management | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0066 | InferenceSession Autoregressive Optimization | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0067 | Scaled Dot-Product Attention Optimization | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0068 | LoRA Fused MatMul | [ADR-0077](0077%20-%20Training%20and%20PEFT.md) |
| 0069 | OCR Operations | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0070 | GC Pressure Optimization | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0071 | Triton Graph Backend | [ADR-0071](0071%20-%20Triton%20backend.md) |
| 0072 | TPU Backend | [ADR-0072](0072%20-%20TPU%20backend.md) |
| 0073 | DSP Self-Contained Runtime SDK and SDZ Deployment | [ADR-0109](0109%20-%20SDX%20runtime%20serving%20and%20AOT%20export.md) |
| 0074 | SDX Runtime Serving Protocol (REST + gRPC) | [ADR-0109](0109%20-%20SDX%20runtime%20serving%20and%20AOT%20export.md) |
| 0076 | OmniHub Model Repository Abstraction | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0077 | PEFT and Knowledge Distillation Extensions | [ADR-0077](0077%20-%20Training%20and%20PEFT.md) |
| 0078 | DSP Diagnostic Framework Extensions | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0079 | NativeDynamicShapePlan Structural Refactoring | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0080 | Triton Fusion Replay Correctness and Accuracy Validation | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0081 | DSP View Shape Correctness and Execution Comparison Diagnostics | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0082 | CUDA Graph Replay Pointer Stability and Frozen Steady-State | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0083 | Thread-Local Cast Cache Leak Prevention | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0084 | DSP Execution State Simplification | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0085 | MLIR JIT Compilation Backend | [ADR-0085](0085%20-%20CPU%20MLIR%20backend.md) |
| 0086 | Multi-Backend Workspace System | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0087 | ZLUDA Transpiler Support for AMD and Intel GPUs | [ADR-0071](0071%20-%20Triton%20backend.md) |
| 0088 | Hexagon-MLIR NPU Backend | [ADR-0088](0088%20-%20Hexagon%20backend.md) |
| 0089 | CUDA Graph Capture, Replay, and Gap Op Orchestration | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0090 | Device Transfer Management Framework | [ADR-0065](0065%20-%20Memory%20management.md) |
| 0091 | LlamaCpp, OneDNN, and cuDNN Backend Classifiers | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0092 | Op Execution Timing Tracker | [ADR-0051](0051%20-%20Debugging%20diagnostics%20and%20profiling.md) |
| 0093 | DSP Plan Disk Persistence | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0094 | DSP Buffer Coloring, Pooling, and Passivation | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0095 | sccache CI Build Caching | [ADR-0010](0010%20-%20Testing%20and%20CI.md) |
| 0096 | LLM Generation Pipeline | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0097 | Decode Path Performance Optimizations | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0098 | OpenVINO CPU Graph Backend | [ADR-0098](0098%20-%20OpenVINO%20backend.md) |
| 0099 | GraalVM Native Image Support | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0100 | SameDiff Graph Optimizer | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0101 | TorchScript and Safetensors Import to SameDiff | [ADR-0001](0001%20-%20Model%20formats%20import%20and%20model%20hub.md) |
| 0102 | Accelerator and CPU-Architecture CI Test Tiers | [ADR-0010](0010%20-%20Testing%20and%20CI.md) |
| 0103 | DSP Execution-Mode Auction and Per-Unit Performance Ledger | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0104 | Triton Tile-Config Profile-Guided Optimization (PGO) | [ADR-0071](0071%20-%20Triton%20backend.md) |
| 0105 | Generation Session Continuation (Resume / Incremental Decode) | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0106 | Consolidated Masked Multi-Position Decode Substrate (Beam, Contrastive, Speculative) | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0107 | INT8 Quantized KV Decode Path (V2) | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0108 | QLoRA on Runtime-Quantized (ggml_qmatmul) Base Weights | [ADR-0077](0077%20-%20Training%20and%20PEFT.md) |
| 0109 | Multi-Platform AOT Export of the Java LLM Stack (SDX) | [ADR-0109](0109%20-%20SDX%20runtime%20serving%20and%20AOT%20export.md) |
| 0110 (Vulkan) | Standalone Vulkan Backend | [ADR-0110](0110%20-%20Vulkan%20backend.md) |
| 0111 (Vulkan) | Vulkan Device Management and Multi-Device Semantics | [ADR-0110](0110%20-%20Vulkan%20backend.md) |
| 0111 (constrained decoding) | Constrained Decoding (JSON / Tool-Call) v1 | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0112 (LlamaCpp removal) | LlamaCpp Platform Removal and Native Parity | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0112 (Vulkan) | Vulkan Java Layer, Kernel Registration, and Test Evidence | [ADR-0110](0110%20-%20Vulkan%20backend.md) |
| 0113 | Single-Source Op Definition and System-Wide Source Collapse | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0114 | Op Definition Resolver and AOT Generation — Specification | [ADR-0109](0109%20-%20SDX%20runtime%20serving%20and%20AOT%20export.md) |
| 0115 | Vulkan SPIR-V and Pipeline Disk Cache | [ADR-0110](0110%20-%20Vulkan%20backend.md) |
| 0116 | Kernel Expression DSL for the Emitter Lane | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0117 | Triton AMD Lowering for ZLUDA/AMD DSP Dispatch | [ADR-0071](0071%20-%20Triton%20backend.md) |
| 0118 | Virtual-Memory-Reserved Growable KV Cache (CUDA VMM) | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0119 | Unified KvCacheManager Facade over InGraphKvState (Hybrid-Recurrent Android Decode) | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0120 | Canonical full Maven repository assembly | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0121 | Native BLAS API package ownership | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0122 | ModelOpt Qwen packed inference | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0123 | Weight-only quantized GEMM on tensor cores | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0124 | CUDA compute profiles | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0125 | TRT-LLM parity ops on the central type system | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0126 | Random state in SameDiff execution | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0127 | Mixed-storage GEMV | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0128 | Scatter and gather index semantics | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0129 | Gradients exposed by the zero-gradient check | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0130 | Legacy Poisson and Gamma random ops sample | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0131 | Framework-allocated op outputs are dense | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0132 | Segment op semantics | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0133 | Dynamic partition and stitch semantics | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0134 | Image resize and crop_and_resize kernels | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0135 | Staged Lowering Pipeline and DSP Plan Integration | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0136 | Triton Lane Preservation and Performance Contract | [ADR-0071](0071%20-%20Triton%20backend.md) |
| 0137 | Lowering Plan Compiler and Emitter Interfaces | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0138 | Lowering Phases 2-7 Increment Plan | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0139 | Unified Plan Lifecycle and Array Management Across Lowering Backends | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0140 | Scalar op operand types | [ADR-0166](0166%20-%20Type%20system.md) |
| 0141 | One Meta Emitter | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0142 | CPU-AUTO profitability floor and GEM_AUTO ranking | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0143 | IEEE remainder and cyclic bit rotation in the KernelSpec DSL | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0144 | Data-dependent output extents as a graph-backend capability | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0145 | Runtime operand guards for data-dependent argument checks | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0146 | Parallel multi-program GRID reduction in the KernelSpec DSL | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0147 | Native two-product materialization and lane arithmetic policy | [ADR-0179](0179%20-%20Numerics.md) |
| 0148 | DenseRecurrenceContract for GEMM-based recurrent cells | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0149 | Einsum native contract fixes | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0150 | Ops described by shared primitives and contracts | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0151 | Op and backend coverage reporting | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0152 | List-valued DSP slots for TensorArray and list ops | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0153 | If/else control flow as native DSP branch regions | [ADR-0061](0061%20-%20DSP%20execution%20engine.md) |
| 0154 | Central element types, conversion compositions and reduction identity | [ADR-0166](0166%20-%20Type%20system.md) |
| 0155 | Derived registration for delegation backends | [ADR-0159](0159%20-%20Delegation%20backends.md) |
| 0156 | Composite row programs and derived backward | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0157 | Delegation completions and parity bound classes | [ADR-0159](0159%20-%20Delegation%20backends.md) |
| 0158 | NORM region for delegation backends | [ADR-0159](0159%20-%20Delegation%20backends.md) |
| 0159 | Delegation op inventory and unified backend builder contract | [ADR-0159](0159%20-%20Delegation%20backends.md) |
| 0160 | Level Zero SPIR-V Kernel-Flavor Producer | [ADR-0160](0160%20-%20Level%20Zero%20backend.md) |
| 0161 | Row type signatures and value-typed template IR | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0162 | Shared stage geometry | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0163 | Runtime per-helper-engine selection for eager dispatch | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0164 | Backend capability certificates from vendor authority | [ADR-0159](0159%20-%20Delegation%20backends.md) |
| 0165 | Every dtype transition is one ConversionRule node | [ADR-0166](0166%20-%20Type%20system.md) |
| 0166 | Type promotion as a join on DataType | [ADR-0166](0166%20-%20Type%20system.md) |
| 0167 | Per-op routing policy | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0168 | Central dispatch graph | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0169 | KernelSpec rows for every declarable op | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0170 | Legacy op identity derived from native tables | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0171 | CPU parallel loops on the shared worker pool | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0172 | Convolution type rules and the pinned MLIR broadcast fold | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0173 | Loss op weights and per-example contract | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0174 | Integer and bool storage in legacy functors and absolute index reductions | [ADR-0166](0166%20-%20Type%20system.md) |
| 0175 | Persistent JIT artifact cache for NVRTC and PTX | [ADR-0175](0175%20-%20NVRTC%20and%20PTX%20backends.md) |
| 0176 | M-RoPE follows HF semantics and rope math has one source | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0177 | Determinate-underflow widening on flushing devices | [ADR-0179](0179%20-%20Numerics.md) |
| 0178 | Device-driven compute widening and exact wide-type emulation | [ADR-0179](0179%20-%20Numerics.md) |
| 0179 | Correctly rounded libm leaves on every backend | [ADR-0179](0179%20-%20Numerics.md) |
| 0180 | Fold order is a lane property decided at graph build | [ADR-0179](0179%20-%20Numerics.md) |
| 0181 | Pooling window rules (never filed; reconstructed from code citations) | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0182 | Max, min and argmax are NaN-first | [ADR-0179](0179%20-%20Numerics.md) |
| 0183 | Native link and runtime-packaging contracts | [ADR-0183](0183%20-%20Build%20packaging%20and%20platform%20support.md) |
| 0184 | KernelSpec scope: delegation is an op list, rows compose primitives | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0185 | MLX ordered regions give native association on every device class | [ADR-0185](0185%20-%20MLX%20backend.md) |
| 0186 | MoE expert capacity | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0187 | Dense linear algebra rows are central carried programs | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0188 | Sampled speculative verification on the Vulkan chip | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
| 0189 | Device-profile override | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0190 | Control-flow gradients | [ADR-0048](0048%20-%20SameDiff%20graph%20API%20and%20execution.md) |
| 0191 | One artifact layer for every compiled engine | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0192 | Vulkan lowering ABI hashes the emitter only | [ADR-0110](0110%20-%20Vulkan%20backend.md) |
| 0193 | Intel Triton lane on the Level Zero chip | [ADR-0160](0160%20-%20Level%20Zero%20backend.md) |
| 0194 | Compiled kernels read runtime shape info | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0195 | Per-backend pipelines and scheduled header windows | [ADR-0010](0010%20-%20Testing%20and%20CI.md) |
| 0196 | Project-owned log2 and log10 in templatemath.h | [ADR-0179](0179%20-%20Numerics.md) |
| 0197 | oneDNN source contract and failed-compile delivery | [ADR-0159](0159%20-%20Delegation%20backends.md) |
| 0198 | String storage is dense C at offset 0 | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0199 | String movement through one mapped write | [ADR-0131](0131%20-%20Native%20op%20contracts.md) |
| 0200 | KernelSpec primitive consolidation, RowGraph composition, and delegation boundary | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0201 | Compositional admission and retirement of the decline infrastructure | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0202 | Fast Scoped Kernel Emitter Coverage and Catalog Telemetry | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0203 | Central native dtype admission | [ADR-0166](0166%20-%20Type%20system.md) |
| 0204 | Keyed fold and run-time input scalars (never filed; reconstructed from code citations) | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| 0205 | Slice-granular runtime-coordinate STORE_AT in RowGraph loops | [ADR-0141](0141%20-%20KernelSpec%20IR%20and%20lowering.md) |
| mtp-reference-contract-repair-plan | MTP reference-contract repair plan | [ADR-0096](0096%20-%20LLM%20and%20VLM%20inference.md) |
