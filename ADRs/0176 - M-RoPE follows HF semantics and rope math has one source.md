# ADR 0176: M-RoPE follows HF semantics and rope math has one source

## Status

Accepted (2026-11-14, working tree, not committed; results updated 2026-11-16): built and measured on CPU and CUDA,
`fused_qk_norm_rope` green on both. On Vulkan the op passes, and its row fails one of its cells (FLOAT, below).

- CPU (nd4j-native, batch c6a7a362-ropeops): `KernelSpecCatalogConsistencyTest` 2/2, `FusedLlmOpsLayoutTest` 7/7
  (HF reference for both layouts, frequency-base test, section-unit / negative / odd-width rejections),
  `TestGemma4Ops` 53/53, `TestQwen3VLVideoGeneration#testFusedMRoPEOpCreation` 1/1. Lane parity: every
  `fused_mrope`, `fused_rope`, `fused_rope_bp`, `dual_rope`, `rope`, `rope_bp` row passes on CPU_MLIR, MLX,
  ONEDNN_GRAPH and OPENVINO in FLOAT, HALF, BFLOAT16 and DOUBLE (full `KernelSpecLaneRowParityTest` sweep 4bbd58c4-b72rp).
- CUDA (nd4j-cuda-12.9, build c6a7a362-cu1, batch c6a7a362-cu1-ropeops): `KernelSpecCatalogConsistencyTest` 2/2,
  `FusedLlmOpsLayoutTest` 14/14, `TestGemma4Ops` 106/106, `TestQwen3VLVideoGeneration#testFusedMRoPEOpCreation` 1/1.
- CUDA lanes (build c6a7a362-qknr-cu, batch c6a7a362-qknr-cu-rows): `KernelSpecLaneRowParityTest` filtered to
  `fused_mrope`, `fused_rope`, `fused_rope_bp`, `dual_rope`, `rope`, `rope_bp`, `fused_qk_norm_rope`: 89 cases, 0
  failures; `fused_qk_norm_rope` is CENTRAL_TYPED_ADMISSION and bit-exact on Triton, NVRTC and PTX in FLOAT, HALF,
  BFLOAT16 and DOUBLE.
- `fused_qk_norm_rope` op (CUDA batch c6a7a362-qknr-cu-ops): `FusedQkNormRopeTest` 12/12, `FusedLlmOpsLayoutTest`
  58/58, `TestGemma4Ops` 124/124.
- Reference harness, CPU and CUDA (builds c6a7a362-qknr-cpu2 and c6a7a362-qknr-cu2, gate catalog reports): both
  `fused_qk_norm_rope` graphs, the primary and the position alternative, are FAITHFUL in F32, F16, BF16 and F64 (the alternative was REPLAY_FAILED before the
  `rowGraphSampleRow` arity fix below).
- `fused_qk_norm_rope` op, CPU (nd4j-native, b7 install, batch c6a7a362-qknr-cpu-ops5): `KernelSpecCatalogConsistencyTest`
  2/2, `FusedQkNormRopeTest` 6/6, `FusedLlmOpsLayoutTest` 29/29.
- `fused_qk_norm_rope` CPU lanes (4bbd58c4's 08:50 CPU build, batch c6a7a362-qknr-cpu-rows4): KernelSpec gate 0 issues
  over 6 lanes; `KernelSpecLaneRowParityTest` filtered to `fused_qk_norm_rope`: 32 cases, 0 failures, 5 lanes confirmed.
- CUDA rerun on 6263c9eb's cu2 (the NVRTC BITCAST fix that cleared the 13 `kv_scatter_dynamic` EMISSION_DEFECTs which
  had failed every CUDA gate): batch c6a7a362-qknr-cu-ops5 `FusedQkNormRopeTest` 12/12, `FusedLlmOpsLayoutTest` 58/58
  (gate reused, 0 issues); batch c6a7a362-qknr-cu-rows5 KernelSpec gate 0 issues over 3 lanes,
  `KernelSpecLaneRowParityTest` filtered to `fused_qk_norm_rope`: 22 cases, 0 failures, 3 lanes confirmed.
- Vulkan (nd4j-vulkan, RTX 4090, build c6a7a362-vkgb9, method-level batch c6a7a362-vkgb9-delta2, no gate):
  `FusedQkNormRopeTest` 12/12, `FusedLlmOpsLayoutTest#outputsOfAnotherTypeHoldTheStagedResult*` 2/2.
  `KernelSpecLaneRowParityTest` filtered to the changed rows: 42 cases, 11 failures.
  - 10 are `fused_gelu` / `fused_gelu_bp`: FLOAT32 flush-to-zero of the clamped sigmoid. ADR 0177 covers them, built
    in c6a7a362-vkgb10.
  - 1 is `VULKAN/fused_qk_norm_rope/FLOAT`: 15 of 64 elements are not bit-exact. Elements [2..7] sit at position 0,
    where the rotation is the identity, so the drift comes from the `rms_norm` member: Vulkan's OpFDiv / OpSqrt are
    not correctly rounded.
  - K2 holds: the row is bit-exact with native on CPU_MLIR, MLX and TRITON, NVRTC, PTX.
  - The open defect is a generic gap, not this row. Ulp bounds (`CONTRACT_ROW_ULP`, `fmaSum`) are declared only for
    rows with an expression body (`KernelSpecConsistency.cpp`, `KernelSpec.cpp`). So norm, rotation and RowGraph
    composite rows hold every lane to bit-exactness, which a lane without correctly rounded division and square root
    cannot meet.
- Earlier, batch c6a7a362-qknr-vk-ops never reached the Vulkan tests: its KernelSpec gate hung in the Vulkan MLIR
  canonicalizer (every Vulkan batch with `--gate` runs it first). Method-level batches without the gate replaced it.

## Context

`fused_mrope` (Qwen2-VL / Qwen2.5-VL / Qwen3-VL multimodal rotary embedding) did not compute what HF transformers
computes, and the rotary math was restated by hand at about ten native sites in three algebraic forms.

- **Section units.** The op required `sectionT + sectionH + sectionW == head_dim`. HF's `mrope_section` counts
  rotation pairs and sums to `head_dim / 2` (Qwen3-VL: head_dim 128, `[24, 20, 20]`; Qwen2.5-VL: head_dim 128,
  `[16, 24, 24]`). A real Qwen3-VL configuration was rejected, and the defaults `24/20/20` only fit head_dim 64.
- **Frequencies.** Native took the frequency over the pair's index inside its section and the section width
  (`1 / base^(2 * local / sectionSize)`). HF takes one global frequency per pair, `1 / base^(2p / head_dim)`, and
  only chooses which position stream (temporal, height, width) drives pair `p`.
- **Interleaved layout.** The interleaved kernels (CPU and CUDA) ignored `freqBase` and the sections: they used base
  10000, `section = p % 3`, `local = p / 3`, width `(head_dim + 2) / 3`. Qwen3-VL passes `rope_theta = 5e6`, so
  it ran with the wrong frequencies. `RotationContract.h` copied the defect ("the interleaved native kernel fixes
  its base at 10000"), so every compiled lane reproduced it, and its interleaved `local = p / 3.0` was a floating
  quotient where native used integer division.
- **`FusedMRoPE.forQwen25VL`** passed `24/20/20` and base 10000 instead of Qwen2.5-VL's `16/24/24`, 1e6.
- **`fused_qk_norm_rope`** read its cos/sin cache at `d / 2` in split-half (NeoX) mode, where the pair index is
  `d % (head_dim / 2)`, and read out of bounds for an odd head width in interleaved mode. (No op or Java binding calls
  this helper today; see the decision below.)
- **Duplication.** The inverse frequency, the selected frequency and the pair rotation (forward and backward) were
  written out separately in `fused_rope` / `fused_rope_bp` / `fused_rope_cached`, `dual_rope`, `fused_mrope` and
  `fused_qk_norm_rope`, CPU and CUDA, some with materialized sums and some without.

## Decision

### M-RoPE semantics are HF's

- Element `p < head_dim / 2` pairs with `p + head_dim / 2`; pair `p` rotates by `position * 1/freqBase^(2p/head_dim)`.
- The sections count pairs, are nonnegative and sum to `head_dim / 2`; `head_dim` is even. The op validates this.
- Stream assignment (HF's `mrope_section` recomposition):
  - contiguous: `p < T` temporal, `p < T + H` height, else width;
  - interleaved: height when `p % 3 == 1` and `p < 3H`, width when `p % 3 == 2` and `p < 3W`, else temporal.
- `freqBase` (HF `rope_theta`) applies to both layouts. Position tensors may be any numeric type (widened from INT).
- `FusedMRoPE.forQwen3VL` = `24/20/20`, interleaved, 5e6; `forQwen25VL` = `16/24/24`, contiguous, 1e6.

### One source for rope math

`ops/declarable/helpers/rotary_embedding_math.h` (`SD_HOST_DEVICE`, header-only) holds:

- `ropeInverseFrequency(base, scale, pair, width)` = `scale / base^(2 * pair / width)`;
- `ropeSelectedFrequency(base, scale, pair, width)` = `base^(-2 * pair / width) * scale`;
- `ropeRotatePair` / `ropeRotatePairBackward`, each product rounded before the sum (`sd_add_materialized`);
- `mropeStreamOfPair(p, T, H, W, interleaved)`.

Every native rope kernel, CPU and CUDA, calls them. Each function states the matching `RotationContract.h` program
(`inverseFrequencyRotationAngle`, `selectedFrequencyRotationAngle`, `makeRotationSpec`'s element program,
`sectionedRotationAssignmentProgram`), and the two change together.

### `fused_qk_norm_rope` is a declarable op defined as rms_norm then fused_rope

The orphaned `fusedQkNormRope` helper becomes the op `fused_qk_norm_rope` (`headers/llm.h`,
`generic/nn/fused_llm_ops.cpp`), exposed through op-codegen (`NeuralNetwork.kt` → `SDNN` / `NDNN`) and
`FusedQkNormRope.java`.

- Inputs: `q [b, s, Hq, D]`, `k [b, s, Hk, D]`, `gammaQ [D]`, `gammaK [D]`, optional scalar start position of any
  numeric type (read on the device; a float truncates). Q and K may differ in head count and dtype; gammas are any
  float type. iArgs `[ropeType, positionOffset, rotaryDims]`, tArgs `[epsilon, freqBase, freqScale]`.
- Each output equals `fused_rope(rms_norm(x, gamma, epsilon))` bit for bit: the norm folds its sum of squares in
  `AggregateType<promote_type3<T,G,T>>` with `rms_norm`'s row-block fold, stores the normalized value in `T`, and
  rotates it with `rotary_embedding_math.h` in `AggregateType<T>`; elements past `rotaryDims` keep the normalized
  value. The effective rotary width must be even.
- The helper takes one head tensor per call; the CUDA kernel uses `rms_norm`'s launch dimensions
  (`rms_norm_launch.cuh`, shared with `rms_norm.cu`).
- Its KernelSpec row is a composite (ADR-0156): `rms_norm` → `fused_rope` per tensor, with a 5-input alternative for
  the position tensor, so every compiled lane gets the op from existing rows. `RowDispatchTemplates.h` now binds a
  NORM part's outputs to scratch when the part writes scratch rather than a real output.
- `fused_rope` / `fused_rope_bp` helpers take `double` base/scale (they narrowed to `float` before).
- A row graph's probe sample takes the graph's own arity (`rowGraphSampleRow` sets `numInputs = realInputs`). The
  position alternative is the first alternative with more real inputs than its row's minimum; probed at the row's
  four inputs it lost the position operand. Every primary composite already has `realInputs == numInputs`.

### The contract composes sectioned rotation from the plain one

Since the local index is `p` and the width is the head width for every layout, a sectioned row differs from
`fused_rope` only in the position it reads. `sectionedRotationAssignmentProgram` now returns only the selected
position; every row shares one angle program, `angle(position, pair)` over the scalar width, and the sectioned
contract binds `{base, 1, head_dim}` like the unsectioned rows. The hooks in `ShapeConstantStageHooks.h` no longer
carry a sectioned `local` / `width` path. The `fused_mrope` KernelSpec sample is head_dim 128.

## Consequences

- `fused_mrope` outputs change for every configuration that was previously accepted (section-local frequencies are
  gone), and any caller passing element-unit sections now fails validation; it must pass HF's pair counts. The only
  in-repo callers are the `FusedMRoPE` presets and tests, which are updated.
- Rope kernels that previously summed products without materialization (CPU `fused_rope*`) now round each product
  before the sum, as the contract and the CUDA kernels already did. That is bit-identical where the build disables
  contraction and agrees with the contract where it does not.
- Changing rope math means editing `rotary_embedding_math.h` and the corresponding `RotationContract.h` program; lane
  parity (`KernelSpecLaneRowParityTest`) compares the two.
