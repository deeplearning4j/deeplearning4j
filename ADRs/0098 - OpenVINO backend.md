# ADR 0098: Backend: OpenVINO

## Status

Consolidated 2026-12-11 from the ADRs listed below, then regrouped so that the KernelSpec model is one ADR
and every lowering backend has its own. Each section states the former status of the ADR it came from. The
pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0098 | OpenVINO CPU Graph Backend | Implemented |

## Reading guide

Everything specific to this backend. The model every backend follows is in ADR 0141 ("Decision: the model"): the
backend lowers KernelSpec primitives and owns no op definitions. The first sections are the former ADRs that were
about this backend. The sections titled "parts specific to this backend" hold sub-sections that were filed inside a
general ADR under a heading that names this backend; they are moved verbatim and keep their anchors.

## 1. OpenVINO CPU Graph Backend (ADR-0098)

**Former status:** Implemented. Proposed April 2026.

OneDNN's Graph API covers about 40 ops, leaving most transformer segments unfusible; OpenVINO opset13 covers about
200. The decision is `OpenVinoGraphBackend`, a `GraphBackend`, placed before OneDNN in the CPU chain.

### Chain and mixed segments (ADR-0098)
- `getCpuGraphBackendChain()` orders MLX, OpenVINO, OneDNN, ACL, NNAPI, ArmHybrid, MLIR. `SLOT_BY_SLOT` leaves it
  empty; `TRITON` and `CUDA_GRAPHS` bypass it on CUDA builds only.
- Ops opset13 cannot map split a segment into OV islands separated by NativeRange blocks. Execution interleaves
  `ov::InferRequest` calls with `NativeSlotExecutor` callbacks, so no segment falls back to fully unfused execution.

### Runtime and caching (ADR-0098)
- LATENCY performance mode. THROUGHPUT is rejected because it replicates model buffers and causes out-of-memory
  failures. Hyper-threading is off, CPU pinning is on, and only P-cores are used on hybrid CPUs.
- If `dnnl_get_effective_cpu_isa` finds neither AVX512-FP16 nor AMX-FP16, FP16 parameters are promoted to FP32 per island.
- Segment LRU (`cacheLru_` / `cache_`) has no entry limit; a 772-entry limit thrashed on a 1913-slot Qwen model.
  `modelCache_` shares one `ov::CompiledModel` across identically structured layers.
- Disk cache: `openvino_model` KernelArtifactStore tier under `<replay cache root>/openvino` (ADR-0115).
  `~/.nd4j/openvino_cache` is retired.

**Implementation state:** Implemented.

**Rejected alternatives:** THROUGHPUT performance mode; a segment cache with an entry limit.

## 2. One Meta Emitter: parts specific to this backend (ADR-0141)

Filed in former ADR-0141, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### OpenVINO operand storage

Lane tables (`holdsInputs`, `holdsOutputs`, `holdsBoundedInput`) declare storage.
`operandStorageRejection` is the single check for admission, emission and the compile-time scan.

## 3. KernelSpec scope: delegation is an op list, rows compose primitives: parts specific to this backend (ADR-0184)

Filed in former ADR-0184, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### OpenVINO storage bitcast

A held storage view may carry a token no opset op carries. `ExprOp::BITCAST` maps onto
`openVinoStorageRetype` (`kexprBitcast`) as `StorageBitcastOp`, a bit reinterpretation with no
arithmetic that holds a narrow-float or 8-byte result StorageExact.

- INTEGRAL results of 8, 16 or 32 bits return to the i32 carrier canonically: INT16 sign-extended,
  UINT16 zero-extended, UINT32 bit-preserving.
- `admitOpenVinoBitcast` refuses unknown result types, sides without an OpenVINO element, unequal
  storage widths, and BOOL except BOOL into an integer. A 16-bit Select producer stays a build error.
