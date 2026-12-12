# Native op contracts developer reference: image resize, pooling windows, einsum, convolution types, loss weights, legacy random sampling

This file is detail for [ADR 0131](../../ADRs/0131%20-%20Native%20op%20contracts.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0134 | Image resize and crop_and_resize kernels | Accepted (2026-10-04). |
| ADR-0181 | Pooling window rules (never filed; reconstructed from code citations) | Never filed; reconstructed from code citations |
| ADR-0149 | Einsum native contract fixes | Accepted (2026-10-22). |
| ADR-0172 | Convolution type rules and the pinned MLIR broadcast fold | Proposed (2026-11-12). |
| ADR-0173 | Loss op weights and per-example contract | Accepted (2026-11-12); implemented on CPU and CUDA; not committed. |
| ADR-0130 | Legacy Poisson and Gamma random ops sample | Accepted (2026-10-03). |

## Image resize and crop_and_resize kernels (ADR-0134)

**Former status:** Accepted (2026-10-04).

The resize ops and `crop_and_resize` handled only dense C-ordered images of a few sizes. Nearest launches skipped
images from index `outH * outW`, views lost their buffer offset, bicubic relied on a `__syncthreads()` that does not
order other blocks, and `crop_and_resize` read box indices out of bounds. The decision fixes the dtype, layout,
launch and arithmetic contracts below.

### Resize dtype contract (ADR-0134)

- The six resize ops preserve floating storage: HALF, BFLOAT16, FLOAT32 and DOUBLE each keep their dtype.
- Integer images produce FLOAT32, except nearest (`resize_nearest_neighbor`, `image_resize` nearest), which keeps
  the integer type. Shape functions, descriptors, Java inference and KernelSpec rows state the same rule.
- Work type is `floatAccumulatorOf(storageType, FloatAccumulatorPolicy::WIDEN_HALF_BF16)`: FLOAT32 for HALF,
  BFLOAT16 and FLOAT32; DOUBLE for DOUBLE. Only the final store narrows to output storage.
- Bilinear is one DOUBLE contract on every lane. A device without float64 declines it at admission; it is never
  evaluated in FLOAT32. Validation and scratch allocation precede CPU parallel loops.

### Layout and launches (ADR-0134)

- Kernels use each array's own buffer pointer (view offset included) and its strides. A 3D image is a batch of one.
- One thread per output pixel, per output row (area) or per box (crop). `resizeNeighborDims` gives
  blocks = min(ceil(pixels / 256), 65535), 256 threads, no dynamic shared memory.
- `GRID_SIZE_IMAGE_RESIZE_NEIGHBOR` sets the block count and `BLOCK_SIZE_IMAGE_RESIZE_NEIGHBOR` the thread count.

### Arithmetic (ADR-0134)

- Nearest copies the source index from its rounding mode, clamped to the image. An optimized CPU helper (oneDNN,
  ARM Compute Library) is admitted per axis only when its index equals `helpers::resizeNearestSourceIndex`. Helpers
  reject `align_corners` with `half_pixel_centers`, as the op does.
- Bilinear rounds each subtraction, multiplication and addition separately, with no implicit multiply-add
  contraction. Supersedes a split in which CPU ran in DOUBLE and CUDA in FLOAT32, about 10^3 ulp apart.
- Bicubic uses the host coefficient table and `getWeightsAndIndices`; a sample position selects the nearest table
  entry, ties to even. Unknown coordinate modes are `BAD_INPUT`.
- Area uses the same overlap coordinates on both backends. CUDA keeps `ceil(heightScale) + 2` input-row cache
  entries per output row. Supersedes a `[batch, outH, outW]` row cache that overran.
- crop_and_resize computes in DOUBLE for DOUBLE images or boxes, in float otherwise, rounding each operation
  separately. A box index naming no image, and any position outside the image (including NaN), gives the
  extrapolation value before any floor, ceil or index conversion.
- The method (`0` bilinear, `1` nearest) is validated before outputs are allocated. Unknown methods are rejected,
  not read as nearest.

### Temporaries (ADR-0134)

- CUDA temporaries are `PointersManager` allocations, freed stream-ordered behind the kernels. Supersedes
  `CudaMemoryPool::free` after a synchronization that capture skips. Launches never synchronize.

### Shared helpers (ADR-0134)

- `helpers/SpatialSamplingPrimitives.h` serves only grid_sample. The resize and crop ops were not migrated onto it,
  since its arithmetic would change their numerics.
- Per-axis resize math is single-sourced in `image_resize.h` as `SD_HOST_DEVICE` functions
  (`computeBilinearAxisTap`, `resizeNearestAxisIndex`, `resizeAreaAxisCache`, `resizeAreaAxisSpan`,
  `resizeAreaSpanWeight`).

### grid_sample fixes (ADR-0134)

- 3D was unimplemented; `gridSample3D_` and `gridSample3DKernel` now exist on both backends.
- Bicubic (mode 2) returned 0; it now uses `sdGridSampleBicubic2D`. Rank 5 takes the trilinear path.
- CUDA reflection padding read out of bounds. Both backends use `sdResolvePaddedIndex` on integer taps after floor.

### Data-dependent gather leaves (ADR-0134)

- `ExprOp::OUTPUT_COORD` is the coordinate along one output axis, `(flatIndex / stride[axis]) % extent[axis]`.
  `ExprOp::OUTPUT_EXTENT` is the axis element count.
- `ExprOp::INPUT_GATHER` reads an input at per-axis child coordinates and never clamps; the row's padding math
  resolves the coordinate first.
- `SpatialTransformStageHooks.h` builds one `ExprGraph` per call from `d.spatialTransformer`.
  `admitSpatialTransform` declines when a lane rejects the graph.
- Spatial-transform compute equals storage, so HALF and BFLOAT16 compute at their own width, because
  `INPUT_GATHER` has no in-graph widen or narrow. Supersedes an admission check that declined when
  `ExprLaneTable::suppliesType(t)` was false; `true` now declines.

**Implementation state:** `OUTPUT_COORD` is mapped on every real lane; `OUTPUT_EXTENT` on all but oneDNN Graph.
`INPUT_GATHER` is mapped on CPU-MLIR, Vulkan, Triton, NVRTC, PTX, OpenVINO, MLX, StableHLO/TPU, ACL and NNAPI.
oneDNN Graph keeps `.supply()` only, so its affine_grid and grid_sample stay native. No ARM build or test ran.

**Open work:** The source states no vendored oneDNN Graph gather op. The ARM resize helpers are not build- or
test-validated.

**Rejected alternatives:** forcing the resize ops onto `SpatialSamplingPrimitives.h`; a native `roi_align` (no such
op exists in the tree); oneDNN `GenIndex` for `OUTPUT_COORD`
(its `s32` output cannot reach float in that op set); a FLOAT32 rebind of spatial-transform compute.

### INPUT_GATHER on StableHLO, OpenVINO and MLX (implemented, 2026-10-31)
These lanes map `INPUT_GATHER` as one flat gather over a rank-1 operand; no new primitive is added. oneDNN Graph
keeps `.supply()`, since vendored 3.8.1 has no gather token. The fused-member inliner declines a body that reaches
`INPUT_GATHER`, because fused inputs are not dispatch-kernel ordinals.

### affine_grid output shares theta's dtype (implemented, 2026-10-31)
The output is `theta`'s floating dtype, in the shape function and in `AffineGrid.calculateOutputDataTypes`.
Supersedes: a hardcoded FLOAT32 output.

### INPUT_GATHER coordinates are signed 64-bit on NVRTC and PTX (2026-11-14)
Each gather coordinate becomes a signed 64-bit position before `loadTensor`, as Triton and CPU-MLIR do:
`nvInputGather` converts to `long long`, and `ptxInputGather` casts with `ptxCastStorage(..., INT64)`. A type with
no INT64 conversion throws; it is never reinterpreted.

### image_resize follows its own argument contract (2026-11-14)
Native `image_resize` is a separable span gather, so one non-finite pixel turns its row and column into NaN. The
central program had mapped it to `resize_bilinear`. `KernelSpec::resizeArgConvention` (`RESIZE_IMAGES` or
`IMAGE_RESIZE`) selects the argument contract, decoded by `WindowInvocation.h`'s `describeImageResize`.
`ResizeTemplates.h`'s `emitSpanStage` reproduces the gather. Lanczos and Gaussian decline, since their weights depend
on host `sin`/`exp`.

### Reference harness declines (2026-11-15)
A lane whose admission returns `PRESENTATION_DECLINES` holds no implementation of the program; the presenting lane
is the oracle. `NO_PROGRAM` names only a row with no program.

**Implementation state:** The coordinate tests and the 2026-11-15 harness change are not yet built or run.
**Open work:** `ImageResizeParityTest` and `imageResizeCentralProgramMatchesNative` need the parent-owned CPU/CUDA
build and test gate.
**Rejected alternatives:** A hand-rolled lane-forcing test; `KernelSpecLaneRowParityTest` (ADR-0141) covers the rows.

## Pooling window rules (never filed; reconstructed from code citations) (ADR-0181)

**Former status:** Never filed; reconstructed from the code comments that cite it.

### Window in the padding is empty (ADR-0181 rule 1)
A window with no in-range tap lies wholly in the padding; its shared in-range tap count is 0. Its forward value is +0
and it contributes no gradient. An exclude-padding average never divides; its empty sum is +0.

### Arithmetic type follows the pool role (ADR-0181 rule 2)
Backward passes and averages compute in `AccT`; a max forward computes in its storage type. A pool tuple takes its
compute type from `storage`.

### Max fold is seeded by the first in-range tap (ADR-0181 rule 5)
Max pooling reads no seed and no type-extreme constant. Taps fold in ascending `(kh, kw)` order (`WindowMaxFold`);
gradients fold in ascending `(od, oh, ow)` order in `AccT`. The NaN and tie rule is ADR-0182's
`sd::math::sd_nanFirstMaxReplaces`.

**Implementation state:** The source records no status; the citing code applies the rules.
**Rejected alternatives:** Routing float `MAX_POOL` and `MAX_POOL_BP` to oneDNN, which seeds `lowest()` and ignores NaN.

## Einsum native contract fixes (ADR-0149)

**Former status:** Accepted (2026-10-22).

Four defects in the native einsum reference (`helpers/impl/einsum.cpp`) were inherited by every lane. The fixes go in the shared paths.

### Item A: batch-label broadcast resolution
Equal sizes keep their size; if either is 1 the other wins; any other mismatch throws. Contracted labels must match
exactly. `broadcastViewOverLeadingAxes` builds a stride-0 view.

### Item B: general repeated-label diagonal
`takeIntraOperandDiagonal` handles any repeated label up to rank 4 and throws an `EINSUM:` error above that. It
replaces the `"ii->"` and `"ii->i"` special cases. `std::string::find` returned only first occurrences.

### Item C: typed accumulation
`takeIntraOperandDiagonalTyped_<T>` runs over `SD_COMMON_TYPES`, with `reduced` built from `operand->dataType()`. The
`double` round-trip, which lost INT64 and UINT64 precision beyond 2^53, is removed.

### Item D: chain safety
The diagonal pass runs inside `einsumTwoInputs`, so every pairwise step of an N-input chain resolves repeated labels.

**Implementation state:** The ADR is accepted. The source names the `EinsumTrsmLaneParityTest` cases and records no run.
**Rejected alternatives:** Fixing only the entry point or only the first pair, which leaves later steps unprotected.

## Convolution type rules and the pinned MLIR broadcast fold (ADR-0172)

**Former status:** Proposed (2026-11-12).

The convolution rows failed per backend on dtypes. The dtype contract was written three times per op, validation
depended on the route, and a Triton-CPU compiler defect was read as a dtype defect. The decision is one type rule and a compiler-package fix.

### Convolution type rule
The forward output is FLOAT32 for the quantized pair (UINT8 or INT8 data, INT8 weights); otherwise it is
`helpers::matmulOutputType(data, weights)`. Every gradient output has `gradO`'s type. Integer-output, non-pooling
convolution cells are compared raw-bit exact.

### Descriptors and lane schedules follow the rule
Descriptors are widened, never narrowed: weights, bias and `gradO` are `{ALL_FLOATS, ALL_INTS}`, and outputs are
`{ALL_FLOATS, ALL_INTS}`. A lane schedule admits one floating or one integer type across its operands and declines
otherwise.

### Compiler defects are fixed in the compiler package (ADR-0172 contexts 4 and 5)
`ShapeCastBroadcastFolder` folds `shape_cast(broadcast(x))` without a stride check. The fix is the
`SD_SHAPE_CAST_BROADCAST_STRIDES_V1` check in `libnd4j/cmake/patch_external_llvm_coexistence.cmake`. Every LLVM recipe
revision moves, so an unpatched package is not reused. The emitter is not changed to avoid the pattern, because any
other expanded tile of that shape would hit it again.

**Implementation state:** Landed: `ConvolutionSchedule.cpp`, the CMake patch and recipe revisions, and
`ConvGemmLaneParityTest`. CPU artifact, 2026-11-12: Triton `conv2d` and `conv3dnew`, 26 cells, 0 failures (17 failed
before the rebuild). Descriptor widening is not done; CUDA, cuda-cudnn and TPU trees are not rebuilt.
**Open work:** Descriptor widening and the `conv1d` quantized-pair rule. BOOL weights throw on uniform-BOOL calls except
`deconv2d_tf`. Integer data with HALF or BFLOAT16 weights is not compared.

## Loss op weights and per-example contract (ADR-0173)

**Former status:** Accepted; implemented on CPU and CUDA; not committed.

The ten loss ops (`mean_sqerr_loss`, `absolute_difference_loss`, `cosine_distance_loss`, `hinge_loss`,
`huber_loss`, `log_loss`, `log_poisson_loss`, `mean_pairwssqerr_loss`, `sigm_cross_entropy_loss`,
`softmax_cross_entropy_loss`) disagreed on accepted weights and had pairwise and softmax defects. The
decision sets one weights contract, one type rule and one device-side mean path for all ten.

### Weights (ADR-0173)

A weights array is one element of any rank (`[]`, `[1]`, `[1, 1]`), shared by every loss, or an array of
the per-example rank that broadcasts to the loss. `softmax_cross_entropy_loss` and its gradient accept any
array that broadcasts to the per-example loss, in every reduction mode. A one-element weight is a rank-0
scalar (`helpers::lossScalarWeights`, `helpers/LossReduceFold.h`) and counts once per loss: the weight sum
is `w * N` and the non-zero count is `N`. Gradient ops accumulate `dL/dweights` in a rank-0 array and
assign it to the output, keeping the input's shape.

### Types (ADR-0173)

The loss is held in the predictions' floating type. Labels and weights of another type are converted
first. Every op accepts weights of any type.

### mean_pairwssqerr_loss (ADR-0173)

The per-example loss is the mean over pairs `i < j` of `((p_i - p_j) - (l_i - l_j))^2`, computed as
`(n * sum(d^2) - sum(d)^2) * 2 / (n * (n - 1))` with `d = p - l`, sums over all axes but batch. The output
shape is `[batch, 1, ..., 1]`. An example of one element has no pair: the scale is 0 (`DivideNoNan`), so
its loss and derivatives are 0. Supersedes the `sizeAt(1)` pair count and the axis-1-only sum, which were
wrong above rank 2.

### Device means and graph shapes (ADR-0173)

Both mean reductions run the denominator, division, derivative scaling and `dL/dweights` on the device,
through `helpers::lossMeanDenominator`, `helpers::lossWeightedMean` and `helpers::lossMeanGradient`. A zero
denominator gives zero via `DivideNoNan`. The former host branch on `sum == 0` failed under CUDA graph
capture: the host copy is stale there and every replay returned 0. Rank- or shape-dependent decisions in
the Java second-order ops are graph operations whenever the static shape is unknown
(`BaseLossBp.weightsAtLossShape`).

**Consequences:** Previously rejected inputs are accepted. Results change only for `mean_pairwssqerr_loss`
above rank 2 and for softmax mean-by-count with a `[1]` weight.
**Implementation state:** CPU and CUDA witnesses pass with 0 failures and 0 errors (`LossGradientContractRegressionTest`,
`SecondOrderGradientTestLoss`, `DspHostReadbackGapContractTest#testWeightedLossMatchesSlotBySlotEveryStep`).
**Open work:** None; the status records nothing pending.

## Legacy Poisson and Gamma random ops sample (ADR-0130)

**Former status:** Accepted (2026-10-03). Builds on ADR-0126 (random state in SameDiff execution) and the
Philox generator (`RandomGenerator`).

Legacy random ops 15 (`PoissonDistribution`) and 16 (`GammaDistribution`) evaluated a CDF at their input
instead of sampling. They now return samples.

### Sampling rules (ADR-0130)

- Poisson: element e of z is a Poisson(lambda) sample; lambda is the first extra argument, or element e of
  x. Knuth's method below lambda 10 (at most 64 draws); PTRS from 10 on (at most 32 attempts, then
  floor(lambda)). A lambda that is not positive gives 0.
- Gamma: element e of z is a Gamma(alpha, beta) sample; element e of x replaces alpha and element e of y
  replaces beta, when given. Marsaglia and Tsang (at most 16 attempts, then `d`, which the source does not
  define); a shape below 1 is boosted. A rate that is not positive gives NaN; otherwise a shape that is not
  positive gives 0.
- Element e takes its j-th uniform from counter `j * n + e`, so results do not depend on how threads or
  CUDA blocks split the work. Loops are bounded. The generator is rewound once per fill.
- One implementation, `CounterSampling` (`random_ops.h`), serves the CPU loop and the CUDA kernel.

### Java surface (ADR-0130)

`PoissonDistribution` and `GammaDistribution` (`org.eclipse.deeplearning4j.nd4j.linalg.api.ops.random.impl`)
are registered for deserialization. Parameter arrays must match the output's shape and are cast to its
type. `NativeOpExecutioner::execRandom` now rejects an x or y of another type; it used to read their bits.

### Modern ops (ADR-0130)

`random_poisson` and `random_gamma` keep their contract in `helpers/random_samplers.h`: lambda 0 gives 0,
a negative or NaN lambda gives NaN, and a non-positive shape or rate gives NaN. `RandomGenerationContract`
states both as one algorithm with two schedules; each schedule has its own dispatch key in
`KernelSpecOpTable.cpp`.

**Implementation state:** Accepted. The source describes the behaviour as in place and names
`LegacyPoissonGammaSamplerTest` as its witness.
