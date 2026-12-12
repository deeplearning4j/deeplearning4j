# ADR 0131: Native op contracts

## Status

Mixed; each area below states its own. ADR-0131 is in effect. ADR-0198 and ADR-0172 are proposed. ADR-0171 and
ADR-0173 are implemented on CPU (ADR-0173 also on CUDA), and both are uncommitted.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/native-op-contracts/`](../docs/native-op-contracts/README.md). Consolidated 2026-12-11 from 13 former
ADRs; the originals are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Framework-allocated outputs copied the strides of a shape descriptor, so a stepped view could address memory past its
buffer. Scatter, gather, segment and partition ops left repeated and out-of-range indices to each kernel, and CUDA lost
updates on repeated destinations. The resize ops handled only a few dense image sizes. The convolution rows failed per
backend on dtypes, and the ten loss ops disagreed on weights. Legacy Poisson and Gamma ops evaluated a cumulative
distribution function (CDF) instead of sampling. Native code read string slots in C order and ignored strides, while
Java views carried them. CPU code ran an OpenMP team beside its own thread pool.

## Decision: the idea

1. **A framework-allocated output is a new dense array.** It takes the dense strides of its descriptor's shape, data type
   and order. A view-producing shape function must prove the view against its input before it claims one. (ADR-0131)
2. **Index ops pair indices with slices by one rule.** Index k names slice `indices[k]`. Repeated updates apply in index
   order, scatter skips out-of-range indices, gather-family ops write zeros, and negative indices are never wrapped.
   (ADR-0128)
3. **Segment and partition ops have one arithmetic and one id rule.** CPU and CUDA share the policy structs, segment ops
   throw on an invalid id rather than drop it, and dynamic_partition drops out-of-range indices. (ADR-0132, ADR-0133)
4. **Value inputs take the op's compute type in the body.** Index, shape, axis and condition inputs are never converted.
   Staged float outputs and recurrent cells use the join of their floating value inputs (ADR-0166). (ADR-0131)
5. **Image and convolution ops each have one dtype contract.** Resize keeps floating storage and computes wider. A device
   without float64 declines bilinear rather than running it in FLOAT32, and convolution output types follow one rule.
   (ADR-0134, ADR-0172)
6. **Pooling and loss rules are stated once.** An empty pooling window gives +0 with no gradient. The ten loss ops share
   one weights contract and one device-side mean path. (ADR-0181, ADR-0173)
7. **Legacy random ops sample, and each element draws from its own counter.** Results do not depend on how threads or CUDA
   blocks split the work. The einsum defects are fixed in shared paths. (ADR-0130, ADR-0149)
8. **String storage is dense C at offset 0, and string movement is one mapped write.** Native refuses any other string
   layout, and CPU parallel loops run on one worker pool with no OpenMP parallel region. (ADR-0198, ADR-0199, ADR-0171)

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Dense output allocation | Dense strides for framework-allocated outputs | `libnd4j/include/helpers/DenseOutputShape.h`; `Shape.allocationShapeInfo` in nd4j-api |
| View proof | Checks a candidate view against its input before claiming it | `libnd4j/include/helpers/reshapeNoCopy.h` |
| Value-input stage | Converts VALUE inputs to the compute type before the body runs | `libnd4j/include/ops/declarable/helpers/value_input_stage.h`; `DeclarableOp::execute` in `libnd4j/include/ops/declarable/impl/DeclarableOp.cpp` |
| Index and segment rules | Shared segment policy and the shared index-read program | `libnd4j/include/ops/declarable/helpers/segment_semantics.h`; `libnd4j/include/graph/kernelspec/MapTemplates.h`; `libnd4j/include/graph/kernelspec/IndexMovement.h` |
| Resize and convolution | Per-axis resize math; convolution schedule | `libnd4j/include/ops/declarable/helpers/image_resize.h`; `libnd4j/include/graph/kernelspec/impl/ConvolutionSchedule.cpp` |
| Random sampling | One counter-based sampler for CPU and CUDA | `libnd4j/include/ops/random_ops.h` (`CounterSampling`); `libnd4j/include/ops/declarable/helpers/random_samplers.h` |
| String movement | One mapped write per output (`strings::writeMapped`) | `libnd4j/include/helpers/StringMovement.h`; `BaseNDArray` in nd4j-api |
| CPU worker pool | `samediff::Threads` running on `samediff::ThreadPool` | `libnd4j/include/execution/Threads.h`; `libnd4j/include/execution/impl/Threads.cpp` |
| Tests | Witnesses (platform-tests) | `DenseOpOutputTest`, `ScatterSemanticsTest`, `StringMovementP2Test`, `LegacyPoissonGammaSamplerTest` |

## The areas

### 1. Dense outputs, scatter and gather, segment ops, partition and stitch

Former ADRs: 0131, 0128, 0132, 0133. Detail: [01-outputs-and-index-ops.md](../docs/native-op-contracts/01-outputs-and-index-ops.md).

- ADR-0131 makes each framework-allocated output dense, unless a shape function proves a view.
- ADR-0128 fixes the index-to-slice pairing, applies repeated updates in index order, and sets the zero-fill rule for
  gather-family ops.
- ADR-0132 gives the segment ops one arithmetic on every backend, throws on an invalid id, and follows TensorFlow's
  product gradient.
- ADR-0133 fixes the pairing for dynamic_partition and dynamic_stitch and removes the unreachable stitch backprop.

State: ADR-0131 is in effect; its VALUE-input part is amended by ADR-0166. ADR-0128 is accepted and stated for the CPU,
CUDA, Triton, Vulkan and KernelSpec lanes; MLX scatter emission has not been executed. ADR-0132 is accepted; tied
elements each get the whole gradient, where TensorFlow divides it. ADR-0133 is accepted, with no open work stated.

### 2. Image resize, pooling windows, einsum, convolution types, loss weights, legacy random sampling

Former ADRs: 0134, 0181, 0149, 0172, 0173, 0130. Detail: [02-image-pooling-conv-loss-random.md](../docs/native-op-contracts/02-image-pooling-conv-loss-random.md).

- ADR-0134 fixes the dtype, layout, launch and arithmetic contracts of the resize ops and crop_and_resize, and the
  spatial-transform gather leaves.
- ADR-0181 gives the pooling window rules: an empty window gives +0, and max folds seed from the first in-range tap. It
  was never filed; the rules are reconstructed from the code comments that cite it.
- ADR-0149 fixes four defects in the native einsum reference: batch-label broadcast, repeated-label diagonals, typed
  accumulation and chain safety.
- ADR-0172 sets one convolution type rule, and fixes a pinned MLIR broadcast fold in the compiler package patch.
- ADR-0173 gives the ten loss ops one weights contract, fixes mean_pairwssqerr_loss above rank 2, and runs both means
  on the device.
- ADR-0130 makes legacy Poisson (op 15) and Gamma (op 16) return samples, and states the modern random_poisson and
  random_gamma contract.

State: ADR-0134 is accepted; no ARM build or test ran. ADR-0181 has no recorded status; the citing code applies the rules.
ADR-0149 is accepted and records no run. ADR-0172 is proposed; its CPU artifact passed 26 convolution cells with 0
failures, and descriptor widening is not done. ADR-0173 is accepted and implemented on CPU and CUDA. ADR-0130 is accepted.

### 3. String storage and movement, CPU parallel loops

Former ADRs: 0198, 0199, 0171. Detail: [03-strings-and-parallel-loops.md](../docs/native-op-contracts/03-strings-and-parallel-loops.md).

- ADR-0198 makes string storage dense 'c' at offset 0. Native refuses other views, and callers copy them with `dup()`.
- ADR-0199 moves every string through `strings::writeMapped`, which writes each output once from an index map and
  validates every entry before the write.
- ADR-0171 runs CPU parallel work on the shared `samediff::ThreadPool`. Idle workers sleep on a condition variable, and
  no libnd4j source opens an OpenMP parallel region.

State: ADR-0198 is proposed; the source records no completion, and its witness is StringViewStorageContractTest. ADR-0199
is accepted; units 3 and 4 are decided and witnessed by StringMovementP2Test and StringMovementP3Test. Unit 5 is open:
a string-I/O op must become a host boundary in the DynamicShapePlan (DSP) segmenter. ADR-0171 is implemented on CPU in
the working tree, not committed. The DSP regression gate passed on CUDA build 6. Vulkan and TPU are not rebuilt or tested
with this change.

## Related ADRs

ADR 0141 (KernelSpec) requires every compiled lane to match the native op these contracts define. ADR 0166 covers the
type system and amends the VALUE-input part of ADR-0131. ADR 0179 covers numerics, and ADR 0159 covers
delegation backends.

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0181 rule 5`. The headings that carry those
anchors are in the developer reference, and
[its index](../docs/native-op-contracts/README.md#legacy-anchor-index) lists every cited anchor with its file and heading.
