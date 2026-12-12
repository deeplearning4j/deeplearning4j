# Delegation backends developer reference: completions, the NORM region, the oneDNN source contract, vendor-only rules

This file is detail for [ADR 0159](../../ADRs/0159%20-%20Delegation%20backends.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0157 | Delegation completions and parity bound classes | Implemented (`DelegationCompletion.h`); amended by ADR-0184 (2026-11-18) and on 2026-11-25. |
| ADR-0158 | NORM region for delegation backends | Proposed. |
| ADR-0197 | oneDNN source contract and failed-compile delivery | Proposed (2026-11-26). |

## Delegation completions and parity bound classes (ADR-0157)

**Former status:** Implemented (`DelegationCompletion.h`); amended by ADR-0184 (2026-11-18) and on
2026-11-25. Extends ADR-0155 Section 9 and ADR-0158.

A vendor result is never repaired natively, and parity is bit-exact. The only tolerances are
`TranscendentalUlpBounds.h` and `MatmulContractionBound`; no per-op bound class exists. Constant outputs
and the softmax row policy are held in one central registry.

### Registry and constant outputs (ADR-0157 Decision)

`DelegationCompletion.h` matches a resolved-call attribute and runs a `DelegationCompletionFn`.
`completeConstantOutputs` zero-fills the outputs named by `constant_outputs` after the vendor returns
`Status::OK`; it reads and rewrites no vendor result. A completion that cannot run is a defect, never a
silent skip.

### Softmax row policy: removed (ADR-0157 Status)

Supersedes: the pre-call `delegationDomainRejection` admission, which declined calls holding a
non-finite element or a shift below `sd_exp`'s domain edge. A vendor softmax now runs on every row, and
its difference from the bounded policy is a parity tolerance, never a decline.

### Numerics (ADR-0157 Numerics)

Approximation permission stays in `ProgramApiMapping::approximateTranscendental`. oneDNN exp (single-float
`ln2f` reduction) is declared 2 + 4 ULP and measured 3 at x = 87; oneDNN elu's `EXPM1` is declared 3.5
ULP. cuDNN and MIOpen declare no bound and stay UNTESTED.

**Implementation state:** one registry entry; the source does not say whether `eluFixup` was removed.

**Open work:** two-constant `ln2` reduction for oneDNN exp; vendor `expm1` for elu; cuDNN measurement.

**Rejected alternatives:** a per-op bound class (withdrawn by ADR-0184); a hybrid vendor correction that
runs the vendor and then recomputes elements natively.

## NORM region for delegation backends (ADR-0158)

**Former status:** Proposed. `NormRegion.h` and `impl/NormRegion.cpp` are implemented. Amended by ADR-0184: a vendor
entry is translated directly, not through ADR-0157 completions.

`RowProgramKind::NORM` has no case, so every normalization row declines, and the hand-written vendor softmax,
layer_norm and batchnorm files diverge from native. The decision is one central `NORM/1` region.

### NORM/1 is a pure projection (ADR-0158)
`projectNormRegion` reads only `d.norm`, `d.normProgram` and `d.row->reduceBlock`. The shared `compute_type`,
`storage_type`, `input_*` and `output_*` tail is appended after it returns. For `LOG_SOFTMAX_BP`, `result.inputs`
holds only `dataSrc` and `params[0]`, so the dead `params[1]` is never reachable.

### norm_kind is derived, never guessed (ADR-0158)
`classifyNormRegionKind` derives `NormRegionKind` only from `KernelSpec::normExpansion` (seven values, 1:1;
`LAYER_NORM` and `FUSED_LAYER_NORM` become `LAYER_NORM_STORED` and `LAYER_NORM_FUSED`) or from an authored
`KernelSpec::normAuthored.build`, matched by function pointer to `softmaxBpProgram`, `rmsNormBpProgram`,
`logSoftmaxBpProgram` or `batchnormBpProgram`. Forward batchnorm alone has `suppliedMoments == true` and
`storesParamGradients == false`. Admission never calls `normParameterAxes`, which throws;
`normParameterHasCentralCoordinateMap` declines instead.

### Builders, numerics and fail-closed gate (ADR-0158)
Five builders emit `ProgramApiMapping`s: `normSoftmaxMapping`, `normSoftmaxBpMapping`, `normRowMapping`,
`batchnormMapping` and `batchnormBpMapping`. `normSoftmaxMapping` always sets `approximateTranscendental = true`;
`normSoftmaxBpMapping` does so for the log form only; `approxRsqrt` is declared per call site. `normSoftmaxMapping`
clears `mapping.semantic` when `delegationCompletionMissingForApi(policy, api)` (ADR-0157) reports a missing
completion, so the row stays `NATIVE`.

**Implementation state:** The status line says the `RowDispatch.cpp:1636` hook is wired; the hunk section leaves it
to the parent. The source does not settle which holds, nor reconcile ADR-0184 with the ADR-0157 gate.

**Open work:** Once the hook lands, migrate oneDNN `softmax.cpp` and `log_softmax.cpp` first, then `layer_norm.cpp`
(onto `normRowMapping`), MIOpen softmax, and ACL and Accelerate softmax. Batchnorm (2–4 parameters) waits: both
builders fix `operands = {0}`, so a conversion needs a per-combination table or a `ProgramApiMapping` extension.

## oneDNN source contract and failed-compile delivery (ADR-0197)

**Former status:** Proposed (2026-11-26). Ruling: patch the pinned oneDNN 3.8.1 rather than bump it, since no release
fixes the defect.

`cache_t::get_or_create` publishes the creator's promise before `create()` runs. If `create()` throws, later readers
get `std::future_error` "Broken promise", and the poisoned entry stays cached.

### Patch contract (ADR-0197)
`cmake/patch_onednn.cmake` is the `onednn_external` `PATCH_COMMAND`, following `patch_openvino.cmake`: digest and
pinned-version checks, integrity-checked baseline, external-edit refusal, fail-closed anchors, and publish only after
every anchor validates. A oneDNN bump must re-validate every anchor or the build fails.

### Failed-compile delivery (ADR-0197)
A throwing `create()` calls `set_exception(std::current_exception())`, drops the entry and rethrows.
`remove_if_invalidated` treats the exception-holding future as invalidated, so waiters get the original error and a
recompile reruns `create()`. The script's SHA256 is part of the `source-patch=<digest>` cache key; an unpatched
artifact is never reused.

**Implementation state:** The source does not state whether the patch exists. Its witness,
`OneDnnGraphCompileFailureDeliveryTest`, expects one failing Select compiled twice under one key, and a valid Select
under another key.

**Rejected alternatives:** Bumping oneDNN, since no release fixes the defect.

## One Meta Emitter: parts specific to this backend (ADR-0141)

Filed in former ADR-0141, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### oneDNN Graph IOTA (2026-10-30)

`OneDnnGraphKernelExprLane.cpp`: `TensorOp::IOTA` changes from `.reject()` to `.supply(...)`, because the lane's
constant path is FLOAT32-only.

**Implementation state:** Shipped: the monoid, extra-slot generalization, both floors, `StageSchedule.h`, the Triton
grid-stride loop, the IOTA supply. Not implemented: `DEVICE_BLOCK` admission, Triton/Vulkan attention wiring.
Only the IOTA syntax check is recorded as passing.

**Open work:** ATTENTION `DEVICE_BLOCK` geometry and per-KV reader; Vulkan `requiredBytes` formula; CUDA build and
attention parity tests; `StageScheduleGridStrideParityTest` on a green Vulkan build; `KernelLaneCoverageTest` rows.

**Rejected alternatives:** one `ONLINE_SOFTMAX` pass for logsumexp or softmax (changes rounding); a materialized
QK^T MATMUL before REDUCE (defeats online softmax); ATTENTION through `ReduceContract`.

### Vendor (oneDNN) helpers: registration and mappings

- A row gets a derived oneDNN helper only when its sample resolves a vendor mapping. Registration probes each
  placement a broadcasting binary row can take.
- Binary rows are {ADD, SUB, MUL, DIV} times six admitted placement pairs. Clamp bounds named by
  `clamp_bound_inputs` join the operand order.
- `reshapedView` returns nothing unless the reshape shares its buffer; the composition then declines.
- `select` and `Where` share `truthSelectionSignatures()`; a DOUBLE condition is admitted beside every float value type.
- Quantized convolution mappings read output and accumulator types from the contract's decode.
- Supersedes: every mapping must consume every projection-tail attribute, which left 48 mappings dead
  (`DELEGATION_MAPPING_ATTRIBUTE_OMITTED`). `resolveProgramRegionMapping` no longer requires it.

### oneDNN Graph has no exact bf16/f16 copy
On oneDNN 3.8.1 a same-dtype bf16/f16 Reorder turns -0.0 into +0.0 and flushes denormals; no measured copy
form is exact, so `materializeOutput` throws `OneDnnNarrowFloatCopyLimit`. Rule: on a lane hosting native
regions, `oneDnnCopyLimitVerdict` answers `RouteVerdict::supply(SUPPLY_PRECISION, ...)`, keeping every bit.
Supersedes: a `libraryLimit` decline that split segments around HALF/BFLOAT16 forwards. Removed: the
assumption that oneDNN Graph copies bf16/f16 bytes unchanged.

### NNAPI BFLOAT16: exact widen, narrow declined

Bytes are the only route (16-bit CAST never reaches INT32 or FLOAT32). WIDEN is exact: the input binds as
its bytes (`kNnapiBf16Bytes*`), and `nnapiBf16Widen` rebuilds FLOAT32 by a copying lookup. NARROW is declined
(`nnapiBf16NarrowLimit`): native keeps the sign of zero, which no NNAPI value operation observes.
Admissible only after a Tensor G3 device fact: DIV(1, -0) = -inf and subnormal comparisons kept.

## DenseRecurrenceContract for GEMM-based recurrent cells: parts specific to this backend (ADR-0148)

Filed in former ADR-0148, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### oneDNN (Decision 10)

- `platform/mkldnn/gru.cpp` adds a layer binding beside the single-step `gruCell`/`gruMKLDNN`, which stays. `gruGatePermuteColumns` maps native `[reset, update, cell]` to oneDNN `[update, reset, cell]`. `lbr_gru_forward` or `gru_forward` follows `linearBeforeReset`.
- `PLATFORM_CHECK` declines `hasSeqLen` and non-zero `numI()`/`numT()`, and requires FLOAT32.
- `lstmLayer` requires `cellClip == 0`. oneDNN 3.8.1's `dnnl_lstm_forward_primitive_desc_create` has no clip parameter, and native clamps the cell every step.

## Compositional admission and retirement of the decline infrastructure: parts specific to this backend (ADR-0201)

Filed in former ADR-0201, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### oneDNN Graph NaN repair removed (ADR-0201 DWU-1.3)

The `oneDnnReduceMaxMinFacts()` startup probe and the host `ReduceMax`/`ReduceMin` repair pass
(`oneDnnNanTestAvailable`, `oneDnnFirstNanExtreme`) are removed. `ReduceMax` and `ReduceMin` stay on the op
list with `FIRST_NAN_EXACT` declared statically. The NaN-first contract of `INC-513fe7ccf87b` holds through
the in-lane integer-key composition, with no host sync and no second pass.
