# ADR 0134: Image resize and crop_and_resize kernels

## Status

Accepted (2026-10-04). Renumber on merge if 0134 is taken (0131 to 0133 are ADRs of the same batch).

## Context

The image resizes of `helpers/cuda/image_resize.cu` and `helpers/cpu/image_resize.cpp` (`resize_nearest_neighbor`,
`resize_bilinear`, `resize_bicubic`, `resize_area`, `resize_images`, `image_resize`) and `crop_and_resize`
worked only for dense C-ordered images of a few sizes:

- **Nearest launch.** The kernel handled one image per block with the rows on `threadIdx.x`, and
  `resizeNeighborDims` returned `(outH * outW, batch)` for a `<<<x, y>>>` launch: images from index
  `outH * outW` on were never written (silently), a batch of 1025 or more was an invalid launch, and the
  intended launch (a block per image, a thread per pixel) is invalid from 33 x 33 outputs on.
- **Views and layouts.** The nearest, bilinear and bicubic kernels read and wrote `getDataBuffer()`
  pointers (a view's offset dropped) and indexed dense C order; the area resize wrote its output as a dense C
  array although the shape function keeps the input's order.
- **Bicubic.** The advance values were computed by one thread after a `__syncthreads()` that does not order
  other blocks (wrong from 129 output columns); the main kernel needed one thread per block, took 512 bytes
  of dynamic shared memory for `16 * channels` bytes (an overflow from 33 channels) and its 3-channel branch
  was selected for 100 (a typo). Both backends wrote floats through the output's buffer whatever its type
  (the op allows DOUBLE), and `resizeBicubicFunctor`, which `resize_images` calls, was an empty stub.
- **Area.** The CUDA row cache was `[batch, outH, outW]` while every output row needs
  `ceil(heightScale) + 1` entries: a row longer than the output width overran the pool; the launches were
  literal `<<<128, 128, 2048>>>` and `<<<128, 128, 256>>>` (the named keys were ignored).
- **Capture.** Temporaries were released with `CudaMemoryPool::free` after a synchronization that is skipped
  during a capture, while the recorded kernels still referenced them.
- **crop_and_resize.** The box indices were read linearly; an index outside the batch read out of bounds (below
  zero) or left the crop unwritten; the sample positions were float for DOUBLE images and the horizontal
  weight of an integer image was computed as an integer (0).

## Decision

### Resize dtype contract

All six resize operations (`resize_images`, `image_resize`, `resize_bilinear`, `resize_bicubic`,
`resize_area`, `resize_nearest_neighbor`) preserve floating input storage: HALF, BFLOAT16, FLOAT32 and
DOUBLE each produce the same dtype. Integer images produce FLOAT32, except under nearest-neighbor
resizing (`resize_nearest_neighbor`, and `image_resize` with its nearest method): nearest copies source
values, so an integer image keeps its own storage type by default and may also write any integer output
(amended 2026-11-25; `resize_images` keeps the FLOAT32 default because its method may be a value input,
but admits an integer output for nearest). Nearest's coordinates use FLOAT32 work for an integer output.
The native shape functions, descriptors, Java output inference and KernelSpec rows express the same rule.
Coordinate, coefficient and accumulator precision follows the central
`floatAccumulatorOf(storageType, FloatAccumulatorPolicy::WIDEN_HALF_BF16)` policy: HALF, BFLOAT16 and
FLOAT32 use FLOAT32 work; DOUBLE uses DOUBLE work. Integer images use their FLOAT32 output as the
work-type storage selector. Separable weights and intermediate buffers use that same work type; only the
final store narrows to output storage. Input and output storage are independently selected template
parameters on CPU and CUDA. Bilinear interpolation (`resize_bilinear`, and `resize_images` with its
bilinear method) is one DOUBLE contract on every artifact and every lane: its coordinate scales, sample
positions, weights and four-sample cascade are DOUBLE for every storage type, on CPU, on CUDA and in the
shared emitters alike; only the final store narrows to output storage. A lane on a device without
float64 declines the bilinear program at admission through its per-node DOUBLE capability check; it never
evaluates it in FLOAT32. The other resize programs resolve the storage-dependent policy per
instantiation, so FLOAT32 nearest, bicubic and area resize does not require Vulkan `shaderFloat64`.

Dtype validation, typed-buffer resolution and scratch allocation precede CPU parallel loops. Workers use
only validated pointers and strides, so a mismatched typed accessor cannot throw out of a parallel region.

### Layout

Every kernel and loop reads the input and writes the output through their strides, from the arrays' own
buffer pointers (the offset of a view included): C, F, permuted and stepped layouts give the same results.
The area resize accumulates into a dense array and assigns it to an output of another layout. A 3D image is
a batch of one; the size arguments of `resize_nearest_neighbor` are `(height, width)`, as its size input.
Bicubic column/channel offsets remain `LongType` through the shared interpolation accessor (no 32-bit narrowing).

### Launches

One thread per output pixel, striding over `batch * outH * outW`, the channels in a loop (nearest,
bilinear, bicubic); one thread per output row of an image (area); a block per box with its threads striding
over the crop's pixels (crop). The dimensions come from `resizeNeighborDims` (blocks = min(ceil(pixels / 256),
65535), 256 threads, no dynamic shared memory) and the named keys `image_resize`,
`image_resize_interp_weights` and `image_resize_fill_interp` (x = blocks, y = threads). Environment overrides
of `resizeNeighborDims` follow the keys' names: `GRID_SIZE_IMAGE_RESIZE_NEIGHBOR` is the number of blocks and
`BLOCK_SIZE_IMAGE_RESIZE_NEIGHBOR` the threads (the old producer had them the other way round).

### Arithmetic

- Nearest copies; the source index of an output index is the scaler's value rounded by the nearest mode
  (floor, round prefer floor, round prefer ceil, ceil) and clamped to the image.
- The optimized CPU helpers of `resize_nearest_neighbor` (oneDNN, ARM Compute Library) compute their own source
  index, so each is admitted per axis only when its index equals the op's (`helpers::resizeNearestSourceIndex`,
  the three modes of the op) for every output row and every output column: O(height + width) at admission,
  exact by construction in every mode, and in bounds because the op's index is clamped while the vendor's is not.
  oneDNN reads `roundf((y + 0.5) * in / out - 0.5)` in float; it is given the image's own strides in its
  `{N, C, H, W}` dim order (the former helper described the NHWC image as dense NCHW, and read and wrote the
  wrong elements), takes rank 3 and 4 images and views, FLOAT32 only. NEScale reads `floor((y + offset) * ratio)`,
  or `floor(|v| + 0.5)` with aligned corners, with `SamplingPolicy::CENTER` for half pixel centers and `TOP_LEFT`
  otherwise; the former helper ignored both boolean arguments and passed `true` as `use_padding` where a comment
  named it `align_corners`. Both reject `align_corners` with `half_pixel_centers`, which the op rejects: an
  admitted helper runs instead of the op body and its validation.
- There is no oneDNN or ARM `resize_bilinear` helper (both interpolate in f32, the op in DOUBLE) and no ARM
  `crop_and_resize` helper: NECropKernel rounds each box corner to a whole pixel before NEScale rescales the crop,
  where the op samples the box's continuous positions with separately rounded arithmetic, and it clamps a box
  index past the batch (a read past the images) where the op extrapolates. The ARM helpers were checked against
  the ACL sources (`nearest_neon_scale`, `CpuScaleKernel`, `ScaleUtils`, `NECropResize`, `NECropKernel`); no ARM
  build or test runs on the x86 hosts that validated this ADR.
- Bilinear computes its scales, positions, weights and sample cascade in DOUBLE on CPU, on CUDA and in
  every shared emitter. Each subtraction, multiplication and addition rounds separately (no implicit
  multiply-add contraction); conversion to output storage is final. This replaces an earlier split in
  which the CPU helper ran its cascade in DOUBLE while CUDA and the shared emitters ran it in the FLOAT32
  work type, and every artifact computed positions and weights in that work type: the artifacts disagreed
  with one another, and the FLOAT32 weights left FLOAT32 results about 10^3 ulp from the same op
  evaluated in DOUBLE (the reference oracle's widened truth on the 4x4 to 6x5 sample).
- Bicubic interpolates in the storage-dependent work type (FLOAT32, or DOUBLE for DOUBLE images),
  rounding each product and each left-to-right sum separately, with the
  host-computed coefficient table and the Keys weights of `getWeightsAndIndices`, and stores once in the
  output dtype defined above. A sample position selects the nearest table entry, ties to even. Unknown
  coordinate modes are `BAD_INPUT`. `resizeBicubicFunctor` (`resize_images`) uses asymmetric coordinates,
  repeated borders and the ordinary coefficient -0.75.
- CPU bicubic coefficient-table workers own disjoint half-open index ranges over all `kTableSize + 1` entries,
  including the final endpoint; adjacent workers no longer concurrently write the same entry.
- Area uses the same overlap coordinates, edge weights and bounds on both backends, computed and accumulated
  in FLOAT32 for HALF/BFLOAT16/FLOAT32/integer images and DOUBLE for DOUBLE images, then stored once in
  the output dtype defined above. Each edge product, row product and sum rounds
  separately (`reproducible::multiply`/`add`). CPU scratch is allocated before parallel execution; the CUDA
  kernel keeps `ceil(heightScale) + 2` input-row cache entries per output row.
- `crop_and_resize` computes positions and interpolation in double when the images or the boxes are DOUBLE and
  in float otherwise. Every scalar operation rounds separately in that computation type, including coordinate
  scaling and interpolation, using the existing `reproducible_math.h` primitives shared by CPU and CUDA. Output
  storage retains the image dtype, as does Java output inference. A box whose index names no image of the batch,
  and every position outside the image (including NaN/nonfinite coordinates), gives the extrapolation value on
  both backends, before any floor/ceil/index conversion.
- Boxes must be floating-point; indices and crop sizes must be integers. Image rank 4, boxes shape `[N,4]`,
  sufficient box indices, positive image height/width, positive crop height/width, and the optional method
  (`0` bilinear or `1` nearest) are validated before shape metadata is indexed or outputs are allocated. Unknown
  methods are rejected, not interpreted as nearest. TensorFlow Java import also rejects unknown method names.

### Temporaries

CUDA temporaries (weights, tables, the cache pool, the resize state) are `PointersManager` allocations
(capture workspace while recording, freed stream-ordered behind the kernels otherwise); launch errors are
checked unless a graph capture is active; no launch synchronizes. The one barrier is before the copy of a
staged area result into an output that is not a dense array: an NDArray op on the output's own context, which
need not be the helper's stream (skipped during a capture).

### Shared grid_sample sampling primitive (2026-10-30, linalg-ctc-worker)

`helpers/SpatialSamplingPrimitives.h` is the shared sampling primitive for grid_sample's own per-element,
data-dependent neighborhood gather (unnormalize a `[-1, 1]` grid coordinate, floor it, resolve each integer tap's
index against a padding mode -- zeros/border/reflection, each with an align_corners variant -- then a weighted-tap
gather: 1 nearest, 4 bilinear/2D, 8 trilinear/3D, 16 bicubic/2D). `SD_HOST_DEVICE`/`SD_INLINE` throughout, so the
CPU `.cpp` and the CUDA `.cu` both instantiate the identical algorithm with no duplicated source. grid_sample's CPU
and CUDA helpers remain its only callers: resize_bilinear/resize_nearest/resize_bicubic/resize_area and
crop_and_resize do not share grid_sample's coordinate-transform shape (a fixed per-axis scale and a named
coordinate-transformation mode, not a normalized-continuous-coordinate unnormalize; resize's padding is an
unconditional clamp, not a selectable zeros/border/reflection mode; crop_and_resize's coordinate transform is
box-relative and computed through the `reproducible::` deterministic-arithmetic namespace throughout, which this
primitive's plain arithmetic does not use) -- forcing them onto `SpatialSamplingPrimitives.h` would not be the same
arithmetic in the same order, it would silently change their numerics. None of the five was migrated onto this
file for that reason.

### Shared axis math for resize_bilinear, resize_nearest and resize_area (2026-10-31, linalg-resize-worker)

What was actually duplicated -- verified by reading both backends side by side -- is three small pieces of
per-axis coordinate/clamp glue that `helpers/cpu/image_resize.cpp` and `helpers/cuda/image_resize.cu` each
re-derived independently (a host loop and a device kernel computing the identical formula), not the
`reproducible::`-based scaler math itself (`LegacyScaler`/`HalfPixelScaler`/`HalfPixelScalerNN`), which was already
declared once in `image_resize.h` and called unchanged by both backends. Each piece is now one `SD_HOST_DEVICE`
function in `image_resize.h`, beside the file's own pre-existing single-source primitives for the same ops
(`getWeightsAndIndices` for bicubic, `computePatchSum`/`computePatchSumOf3Channels` for area) -- the
architecturally consistent home for resize's own math, not `SpatialSamplingPrimitives.h`:
- `computeBilinearAxisTap<Scaler>`: resize_bilinear's raw bottom/top tap index and fractional weight. Replaces
  cpu/image_resize.cpp's `computeInterpolationWeights` host-loop body and cuda/image_resize.cu's
  `computeInterpolationWeights` kernel body (which additionally folded a caller-chosen stride into the two
  indices; callers still apply that themselves).
- `resizeNearestAxisIndex<Scaler>`: resize_nearest's single source index for every `NearestMode`. Replaces
  cpu/image_resize.cpp's `resizeNeighborImpl` inline switch and cuda/image_resize.cu's `nearestSourceIndex`, which
  was `SD_DEVICE`-only -- the CPU side could never have called it even if it had tried.
- `resizeAreaAxisCache` / `resizeAreaAxisSpan` / `resizeAreaSpanWeight`: resize_area's per-axis overlap cache and
  row/column span bounds. Replaces cpu/image_resize.cpp's `cachingProcedure` loop body and the start of its
  `batchProcess` y-loop, and cuda/image_resize.cu's `fillInterpolationCache` kernel body and the start of
  `resizeAreaKernel`'s y-loop.

resize_bicubic's coordinate transform, cubic-coefficient table and exclude_outside handling (`getWeightsAndIndices`,
already `SD_HOST_DEVICE` in `image_resize.h`) and crop_and_resize's coordinate transform and bilinear lerp
(`cropResizeScale`/`cropResizeCoordinate`/`imageResizeLerp`, also already `SD_HOST_DEVICE` in `image_resize.h`)
were checked against both backends and found already single-sourced: cuda/image_resize.cu's `cropAndResizeKernel`
and `bicubicInterpolateKernel` call the identical header functions cpu/image_resize.cpp does. Neither needed a
change. **roi_align does not exist as a native op in this codebase** -- no `helpers/cpu` or `helpers/cuda` source,
no `CUSTOM_OP_IMPL`, confirmed by a repo-wide search. The one `RoiAlign` in the tree is
`samediff-import-onnx`'s `RoiAlign.kt`, an ONNX-import-time graph composition into existing SameDiff ops, not a
kernel. This ADR's prior revision, and the dispatch brief that cited it, named a "roi_align (their own
helpers/cpu and helpers/cuda sources)" migration target that does not exist; this revision corrects that instead
of fabricating the native op to satisfy it.

Tests: `ImageResizeParityTest`'s existing every-mode sweeps for resize_nearest (`image_resize` op, every
`coordinate x nearestMode` pair), resize_bilinear (`align_corners x half_pixel_centers`) and resize_area now also
run at FLOAT16 input (`data()`'s values are exact eighths under 128, so a FLOAT16 cast loses no precision the Java
reference would need to model). Under the resize dtype contract above, a floating image keeps its dtype and an
integer image (nearest-neighbor included) produces FLOAT32. resize_nearest copies the selected element (no
interpolation), so that sweep keeps its existing zero-tolerance `assertArrayEquals`; resize_bilinear and
resize_area interpolate, so those keep their existing `assertClose` tolerances unchanged. resize_bicubic and crop_and_resize's coverage was already adequate for what this entry
changed (no code in either op changed) and is unchanged.

- *Unnormalize* (`sdGridSampleUnnormalize`): grid_sample's own `[-1, 1] -> continuous source coordinate` formula,
  align_corners-branched exactly as the op already defines it (`(coord+1)*(extent-1)/2` aligned, `((coord+1)*extent-1)/2`
  otherwise, extent 1 pins to 0 when aligned).
- *Padding resolution* (`sdResolvePaddedIndex`), applied to each INTEGER tap AFTER floor (never to the continuous
  coordinate before it -- the weights below are computed from the unresolved continuous value, matching every
  existing bilinear branch's structure): zeros reports "skip this tap" (the caller contributes 0) instead of
  clamping; border clamps to `[0, extent-1]`; reflection reflects with the align_corners-sensitive period grid_sample
  defines -- `2*(extent-1)` (about the outermost sample centers) when aligned, `2*extent` (about the outermost
  half-pixel edges) otherwise -- by plain modulo arithmetic, so a coordinate any number of extents out of range
  still resolves in one call (no repeated single-bounce reflection, which the previous CUDA kernel never implemented
  at all: paddingMode 2 fell through to an unresolved, unclamped, out-of-bounds device read).
- *Weighted taps*: `sdGridSampleBilinear2D`/`sdGridSampleTrilinear3D` take a per-axis floor and fractional weight,
  build every corner of the 2x2 (2D) or 2x2x2 (3D) hypercube, resolve each corner's indices independently, and sum
  only the corners where every axis resolved (a zeros-dropped corner contributes nothing, matching the existing
  bilinear convention). `sdGridSampleNearest2D`/`3D` round (ties away from zero, matching the existing branches'
  `std::round`/`roundf`) then resolve the one tap. `sdGridSampleBicubic2D` is the 4x4, 16-tap neighborhood with
  `sdKeysCubicWeight` -- the same Keys (1981) cubic convolution kernel `image_resize.h`'s `KeysCubicKernelFunc`
  implements, called analytically (never through resize_bicubic's coefficient TABLE, which assumes one fixed scale
  per axis and does not hold for grid_sample's per-element, non-uniform sampling position) with the same -0.5
  coefficient. Bicubic has no 3D form in grid_sample's own mode vocabulary (mode 2 is 2D-only), so a 5-D
  (3-D spatial) call takes the trilinear path regardless of `mode`.

**Bugs this closes in `helpers/cpu/affine_grid.cpp` and `helpers/cuda/affine_grid.cu`'s `gridSample`** (both pre-existing,
not introduced by this change):
- *3D was unimplemented.* `gridSample()`'s `else` branch was the comment "3D case would be similar but with
  additional depth dimension" -- a rank-5 call silently left `output` untouched. Both backends now have a real
  `gridSample3D_`/`gridSample3DKernel` (grid `[N, Do, Ho, Wo, 3]`, gx/gy/gz order matching `affine_grid`'s own 3D
  output layout) through the shared trilinear/nearest primitives.
- *Bicubic (mode 2) was unimplemented.* Neither backend's per-channel dispatch had a `mode == 2` arm, so bicubic
  requests silently returned 0 for every element. Both now route through `sdGridSampleBicubic2D`.
- *CUDA reflection padding (paddingMode 2) was an out-of-bounds read.* `gridSample2DKernel`'s inline `getVal`-equivalent
  lambda only branched on `paddingMode == 0` (zeros) and `== 1` (border); for `== 2` it fell through to an unresolved
  `px`/`py` and read `input[...]` outside `[0, inW) x [0, inH)` whenever the sampled coordinate was out of range --
  a real device-memory OOB read, not merely a wrong answer. The CPU backend already reflected correctly (single
  bounce only, no align_corners variant); both backends now share the same, align_corners-aware, repeated-bounce
  `sdResolvePaddedIndex`.

### Shared per-axis output-coordinate expression leaf, and the data-dependent gather leaf it unblocked
(implemented, 2026-10-31, spatial-gather-worker)

affine_grid and grid_sample are DATA_MOVEMENT rows (`SpatialTransformerKind`, ADR-0159 §3u) that state no row
`KernelSpec::body` and never reach `describeMap` (`row->spatialTransformOp != NONE` resolves `d.kind` to
`RowProgramKind::SPATIAL_TRANSFORM` in `RowDispatchSelect.cpp` before the category switch that would otherwise
route a bodied row there). Only cuDNN's `cudnn.spatial_transform` rows (`CudnnSpatialTransformPrimitive`,
align_corners=1/bilinear/zero-padding/2D only, via `DelegationBackend.h`) ran them off native, and still do --
unaffected by this entry, since it reads the exact same `d.spatialTransformer` contract through its own,
separate consumer. The two blockers this ADR previously left open (an affine_grid-shaped constant-offset read
on a non-output-corresponding axis; a grid_sample-shaped genuine data-dependent gather) are now both closed by
one new leaf, `ExprOp::INPUT_GATHER` (`KernelExpr.h`, appended after `OUTPUT_COORD`): reads input `inputOrdinal`
at the coordinates `axisCoords` gives, one child expression per axis of that input's own real rank (the aux-table
idiom `BOUNDED_LOOP` already uses for its loop body, `ExprGraph::gatherInfo`/`ExprGather`, since the leaf's real
arity is unbounded and does not fit `ExprNode`'s a/b/c children). An axis coordinate is an ordinary node of the
same graph -- `OUTPUT_COORD` for a pass-through axis, `CONST_F` for a compile-time-constant axis (affine_grid's
theta row/col), or an arbitrary data-dependent subtree for a true gather axis (grid_sample's sampled position) --
so the same leaf covers both previously-blocked shapes with no second primitive. Out-of-range behaviour is never
a silent clamp inside the leaf itself: the row's own padding-mode math (zeros/border/reflection, mirroring
`SpatialSamplingPrimitives.h`'s `sdResolvePaddedIndex`) must resolve a safe, in-range coordinate (and, for zeros,
a separate zero-mask `SELECT` on the blended result) before the leaf ever reads it.

Classified exactly like `OUTPUT_COORD` on every lane it reaches, reusing each lane's own pre-existing
computed-coordinate tensor read rather than adding a second addressing mechanism: `.map()` on CPU-MLIR
(`CpuKernelExprMetadata.h`, `CpuKernelExprLane.cpp`'s `kexprInputGather`, delegating to the lane's own
`loadTensor`/`stridedElementOffset`, already shared with its WIDEN/NARROW tensor-level statements), Vulkan
(`VulkanLaneMetadata.h`, `SpirvExprLane.h`'s `kexprInputGather` and new `loadTensor`, `SpirvSimtLane::beginKernel`
binding the inner lane's memref/operand state the same way it binds `outputShape`), Triton
(`TritonKernelExprLane.cpp`, delegating to the lane's own `loadTensor`), NVRTC and PTX (`NvrtcKernelExprLane.h` /
`PtxKernelExprLane.h`, same delegation, `Index == Value == std::string` so no conversion). `.map()` on StableHLO/TPU, OpenVINO, and MLX too, as of 2026-10-31 (see the dated subsection below): all three
are whole-tensor/whole-space lanes whose existing flat-gather primitive (`stablehlo.gather`, `ov::op::v8::Gather`,
`mx::take`) already reads one flattened operand at a computed flat position -- the same "flatten + row-major
stride-fold + single flat gather" idiom each lane already used for its own `stableHloTake`/`tokenTake`, reused
verbatim rather than adding a second addressing mechanism. `.supply()` -- native fallback, not a decline of the
whole segment -- remains only on oneDNN Graph (confirmed, not assumed: no "gather" token anywhere in the
vendored 3.8.1 `graph/interface/` sources; unlike `OUTPUT_COORD`, which this same lane now maps, recorded
above -- the two leaves no longer share one classification on this one lane). ACL and
NNAPI now `.map()` it too: both already build a flat index read for `TensorOp::TAKE` (ACL's `tokenTake` over
`arm_compute::NEGather`; NNAPI's `tokenTake` over `ANEURALNETWORKS_EMBEDDING_LOOKUP`, since Tensor G3 compiles
`ANEURALNETWORKS_GATHER` for no operand type), and `INPUT_GATHER`'s per-axis coordinate children are exactly the
operand that idiom's flat index needs, once folded row-major with each lane's own INT32 MUL/ADD (ACL's
`NEPixelWiseMultiplication`/`NEArithmeticAddition`; NNAPI's `ANEURALNETWORKS_MUL`/`ADD`) after casting each
coordinate to an exact INT32 value (ACL's `aclCastConvert`; NNAPI's `ANEURALNETWORKS_CAST`) -- the same
`kexprGather` statement on both lanes, reusing `tokenTake`'s flatten/reshape-then-gather idiom rather than a
second indexing algorithm. The reference lane stays unaffected by the same `isPhaseOneKind()` exclusion that
already excludes `SPATIAL_TRANSFORM`.

`SpatialTransformStageHooks.h` is the new `FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>` family (registered in
`FamilyStageHooks.h`): the first (and, before this, only missing) hooks for this program kind, so
`admitFamilyStage`/`emitFamilyStage` no longer fall through to the default `missingCentralProgramReason`
rejection on a lane that can map `OUTPUT_COORD`/`INPUT_GATHER`. It builds one `ExprGraph` per call -- never a
single static `KernelSpec::body`, since `IArgParamSpec`'s own contract is that an IArg (alignCorners, mode,
paddingMode) is never runtime-bound into a body -- from `d.spatialTransformer`'s already-resolved rank/mode/
paddingMode/alignCorners, as a direct, one-to-one translation of `SpatialSamplingPrimitives.h`'s
`sdGridSampleUnnormalize`/`sdResolvePaddedIndex`/`sdKeysCubicWeight`/weighted-tap gathers (grid_sample, every
mode x padding mode x align_corners, 2D and 3D, mode 2 falling back to the trilinear path at rank 3 exactly as
`gridSample3D_` does) and of `affine_grid.cpp`'s own pixel-to-normalized-coordinate formula and theta contraction
(affine_grid; this op never calls `SpatialSamplingPrimitives.h` at all, so its graph has no masked tap -- theta
is read at a batch axis plus a fixed, always-in-range (row, col) pair). `admitSpatialTransform` declines (falling
back to native/cuDNN, never silently applying the wrong formula) whenever the target lane's own `OUTPUT_COORD`/
`INPUT_GATHER`/arithmetic admission rejects the built graph -- this means only the oneDNN Graph
lane, for `INPUT_GATHER`'s still-`.supply()`-only status (OpenVINO/MLX/StableHLO/ACL/NNAPI all map it, recorded
above; `OUTPUT_COORD` is mapped on every real lane too, including ACL/NNAPI/OpenVINO/oneDNN Graph itself,
recorded below, so it is no longer a separate decline reason for any of them); and any lane or device that
cannot compute in the call's resolved storage type for some other, unrelated reason.

What follows below (the per-axis output-coordinate leaf's own classification record) is kept for the historical
detail; the two "still-open blockers" paragraphs at the end of that record are superseded by the paragraphs above
and the "Both remain real, named, still-open blockers" / "designing the two missing primitives... is real,
cross-cutting compiler work" conclusion no longer describes the current state -- both are designed and landed.

What is now landed is the leaf every one of those rows would need regardless of the two blockers: a new zero-arity
`ExprOp::OUTPUT_COORD` (`KernelExpr.h`, appended after `EXP_SCALED`, `ExprNode::index` reused as the 0-based
output-axis ordinal, the same way `POSITION_WORD` reuses `index` for its word selector) -- the destination element's
own coordinate along one output axis, `(flatIndex / stride[axis]) % extent[axis]` under the row's own output shape.
Unlike `POSITION_WORD`/`MUL_HI` (integral-only), `OUTPUT_COORD` is a genuine non-negative count and carries both
meanings: the integer value under an integral row, `UIToFP` (or the lane's equivalent)-converted under a float row.
`kExprOpCount` (`KernelExprEmitter.h`) is `ExprOp::OUTPUT_COORD + 1`; every table/array/loop sized off it
(`SimtTokens.h`, `RowDispatchTemplates.h`, `KernelSpecConsistency.cpp`'s three `std::array<int, kExprOpCount>`
members, the libm/composition registration loops in `PtxLibmModule.cu`, `PtxKernelExprLane.h`,
`NvrtcKernelExprLane.h`, `TritonKernelExprLane.cpp`, `CpuKernelExprLane.cpp`) reads the constant rather than a
hardcoded size, so it needed no separate edit.

An axis may also be counted from the end: a negative `index` names axis `rank + index` of the output (`-1` is the
last axis whatever the rank, the numpy convention `KernelSpec::offsetReadAxis` already uses), so a row that reads
the sample axis states it once for every rank (`pre_emphasis` reads `outputCoord(-1)`). `exprOutputCoordAxis`
(`KernelExpr.h`) is the one place the encoding is resolved, each lane applying it to the shape it already reads for
an absolute axis: `kspecReadAxisCoordinate` for CPU-MLIR, Vulkan and Level Zero, `stageOutputShape` for Triton, the
module's output 0 shape for NVRTC and PTX, and the lane's own whole-space shape for ACL, NNAPI, OpenVINO, MLX
(`MlxKernelExprLane.cpp` and the `MlxKernelRegion.cpp` printed kernel), StableHLO and the reference lane. An axis
outside the call's output rank is declined centrally by `alignKernelExprOperands` with a named reason, and native
runs the call, so no lane resolves an axis it cannot hold. No `ExprOp` ordinal is added.

The extent of an output axis is the leaf beside it. `ExprOp::OUTPUT_EXTENT` (`KernelExpr.h`, appended after
`SQRT_SEED`; `kExprOpCount` is `ExprOp::OUTPUT_EXTENT + 1`) is the element count of output axis `index` of output 0,
in the same axis encoding, resolved by the same `exprOutputCoordAxis` against the shape each lane already applies it
to for `OUTPUT_COORD`, so a lane's extent is its own `OUTPUT_COORD`'s `shape[axis]`. It has both meanings (the integer
under an integral row, an int-to-float conversion under a float row) and is lane-bound. Each lane states it beside its
`OUTPUT_COORD`: CPU-MLIR, Vulkan and Level Zero one index constant of the frozen output shape
(`kspecOutputAxisExtent`, `KernelExprMlirEmitter.h`), Triton the same constant splatted like a coordinate, NVRTC and
PTX the module's frozen output shape as a literal, ACL and NNAPI a host-filled constant over the whole-space output
shape, OpenVINO a broadcast constant, MLX `mx::full` and, in the printed ordered-region kernel, the extent among the
launch dimensions, StableHLO a `stablehlo.constant` and the reference lane the shape's own extent; oneDNN Graph
declines it with `OUTPUT_COORD`, the position it bounds, for the same reason (no operand it builds is index-typed).
`crelu` and `crelu_bp` are the rows that need it, for the half test and the second half's position; why they are
still not rows is recorded in `KernelSpecRowsM2.cpp`.

Every real lane classifies it (`seal()`'s exhaustiveness rule): `.map()` -- a genuine compiled primitive -- on
CPU-MLIR (`CpuKernelExprMetadata.h`'s `MAP(OUTPUT_COORD, kexprOutputCoord, nullptr)`, body in
`CpuKernelExprLane.cpp`, via the shared `kspecReadAxisCoordinate` in `KernelExprMlirEmitter.h`), Vulkan
(`VulkanLaneMetadata.h`'s `MAP(OUTPUT_COORD, kexprOutputCoord)`, body in `SpirvExprLane.h`, same shared helper;
`SpirvSimtLane<Flavor>::beginKernel` binds the output shape the helper reads), Triton (`TritonKernelExprLane.cpp`,
via `foldPosition` over a splatted index), NVRTC and PTX (`NvrtcKernelExprLane.h` / `PtxKernelExprLane.h`: both
derive the coordinate from `argumentStride()`'s existing runtime stride-text mechanism -- `stride[axis]` is the
divisor and, for axis>0, `stride[axis-1]/stride[axis]` is the extent -- the same runtime shape access their other
index-dependent ops already use, not a new mechanism), and MLX (`MlxKernelExprLane.cpp`, `arange`/`reshape`/
`broadcast_to` over `lane.outputExtent`, consistent with its `wholeSpace` execution model). Every remaining real
lane maps it too, so no lane still treats `OUTPUT_COORD` as a native-fallback `.supply()`: ACL
(`AclLaneMetadata.h`'s shared `SD_ACL_EXPR_TRANSLATIONS` list, `MAP(OUTPUT_COORD, kexprOutputCoord)`, body in
`AclKernelExprLane.cpp`) and NNAPI (`NnapiLaneMetadata.h`'s `SD_NNAPI_EXPR_TRANSLATIONS`, body in
`NnapiKernelExprLane.cpp`) both host-fill an S32/F32 (ACL) or TENSOR_INT32/TENSOR_FLOAT32 (NNAPI) constant over
the lane's own whole-space output shape, the identical dtype branch each lane's own `tokenIota` already uses for
its single-axis IOTA constant, just spanning the full output volume instead of one axis -- the ACL/NNAPI
checkable-only metadata projections expand the identical shared list, so they classify `OUTPUT_COORD` as mapped
too with no separate edit. OpenVINO (`OpenVinoKernelExprLane.cpp`'s `kexprOutputCoord`) needed a new `lane.shape`
field (bound in `beginKernel` via `stageOutputShape`, the same call ACL/NNAPI's lanes already make) since this
lane had no stored output shape at all before; POSITION_WORD's `ov::op::v4::Range` INT32_MAX-saturation problem
(`DspOpenVinoIntegerPrecisionTest`) does not apply to a per-axis coordinate (bounded by one axis's own extent, not
the full flat index), so it builds an extent-sized `ov::op::v0::Constant` (the same technique its own `tokenIota`
already uses) reshaped and `ov::op::v3::Broadcast`-expanded to the full output shape, with no runtime `Range` at
all. oneDNN Graph (`OneDnnGraphKernelExprLane.cpp`'s `kexprOutputCoord`) also needed that same new `lane.shape`
field; its own `GenIndex` op looks like the obvious primitive (already used for SDPA's implicit causal mask's
row/col indices) but is a verified dead end for this leaf -- `compute` is always FLOAT32 on this lane and nothing
in oneDNN Graph's op set converts `GenIndex`'s fixed `s32` output to float (`TypeCast`/`Add`/`Subtract`/`Multiply`
all constrain both operand and result types to f32/bf16/f16, confirmed directly against the vendored
`op_def.hpp`), so this lane host-fills a FLOAT32 `requestArrayConstant` instead, the same host-side fallback its
own causal-mask code already uses when `GenIndex` cannot reach a needed value. `.map()` on StableHLO/TPU too, as
of 2026-10-31 (`StableHloKernelExprEmitter.cpp`'s `emitOutputCoord`): this lane is `wholeSpace` (every ExprGraph
value already has the row's full output shape, `lane.computeType`), so the coordinate is a direct
`stablehlo.iota dim = <axis> : computeType` -- the same instruction `stableHloPositions`/`stableHloBelow`/
`stableHloChunk` already use one level up (the TensorLaneTable), with no broadcast/add afterward because
`OUTPUT_COORD` wants the raw per-axis count, not an affine combination across axes; iota's result element type
already matches `computeType`, so an integral row gets the integer count and a float row gets it converted, with
no separate conversion statement. Hexagon, Level Zero and Metal re-register the CPU-MLIR
lane's table verbatim (`reRegisterLaneTablesAs[Declining]`) and inherit the CPU-MLIR classification with no
separate edit. The reference lane (`graph/reference/*`) is unaffected: it is gated by `isPhaseOneKind()`, a
different, narrower exhaustiveness contract that excludes `SPATIAL_TRANSFORM` outright, so it never has to classify
`OUTPUT_COORD` at all.

`OUTPUT_COORD` being classified everywhere does not by itself admit affine_grid or grid_sample as elementwise rows
over it -- that is still gated on two separate, unchanged blockers:

- affine_grid additionally needs to read `theta` at an output axis plus a compile-time constant offset on an axis
  with no output correspondence; nothing in `KernelExpr.h` provides that today (`INPUT_SHIFTED` is restricted to a
  compile-time-constant modular offset on the last axis only -- `KernelExpr.h`'s own "v1 restriction" comment, line
  274-281 -- not this shape).
- grid_sample additionally needs a genuine data-dependent gather (reading `input` at a value computed from `grid`,
  not from the output position alone); nothing in `KernelExpr.h` provides a runtime-indexed read either.

Both blockers are closed as of 2026-10-31 (see the "Shared per-axis output-coordinate expression leaf, and the
data-dependent gather leaf it unblocked" entry above): `ExprOp::INPUT_GATHER` plus `SpatialTransformStageHooks.h`'s
`FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>` hooks give CPU-MLIR, Vulkan, Triton, NVRTC and PTX a real,
per-call-built `ExprGraph` body for both ops, every grid_sample mode x padding mode x align_corners combination
and both ranks. `KernelSpecOpTable.cpp`'s rows still register no `KernelSpec::body` and no `requiredOutputRank`/
`requiredIArgs` -- the family hooks read `d.spatialTransformer` directly and build the graph in plain C++, the
same pattern `ShapeConstantStageHooks.h`'s ROTATION/POSITION_BIAS hooks already use, so one static per-row body
was never the right shape for an op whose structure is iArg- and rank-polymorphic. `platform/cudnn/spatial_transformer.cu`
remains the only registered `spatialTransformRegionMapping` (CUDA+cuDNN; no oneDNN/ACL/OpenVINO equivalent
exists) and is untouched by this change -- it reads the same `d.spatialTransformer` contract through
`DelegationBackend.h`, a separate consumer this family's hooks never interact with. OpenVINO, MLX, StableHLO/TPU,
ACL and NNAPI can all compile a real `ExprGraph` body for both ops too -- every leaf each one needs,
`INPUT_GATHER` and `OUTPUT_COORD` alike, is now mapped on all five (recorded above). oneDNN Graph alone
still runs affine_grid/grid_sample off the native `helpers/cpu`/`helpers/cuda` reference path this ADR's
grid_sample fixes landed in, for the one evidenced reason that remains there: `INPUT_GATHER` stays
`.supply()`-only (its vendored `op_def.hpp` has no gather op at all, recorded above).

Two corrections found by re-deriving `admitSpatialTransform`/`spatialTransformTypes` against their own stated
precedent, both fixed the same day: first, `ExprLaneTable::suppliesType` is an *exclusion* declaration
(`RowDispatchTemplates.h`'s `nativeSupplyOf`, `EagerDispatch.cpp`'s `admittedProbeType` -- `suppliesType(t) ==
true` means the lane answers `t` from its native kernel, never its own `ExprGraph` interpreter), so the original
admission check (`if (!suppliesType(storage)) decline`) had the polarity backwards; it now declines when
`suppliesType(storage)` is true. Second, `spatialTransformTypes` deliberately binds `compute == storage`
unconditionally rather than following ROTATION/POSITION_BIAS's own `rebind(..., DataType::FLOAT32, ...)`
precedent (`ShapeConstantStageHooks.h`): that precedent depends on `TensorOp::TAKE`'s explicit dtype-narrow step
bridging a gathered value's storage width to the graph's compute width by hand, and `ExprOp::INPUT_GATHER` has no
equivalent -- `KernelExpr.h` exposes no in-graph widen/narrow/cast at all, and every lane's `kexprInputGather`
(e.g. `CpuKernelExprLane.cpp`) returns its tensor's raw storage-width value straight from `loadTensor`, unconverted.
Binding `compute` to the cross-backend `nativeFloatCompute(storage)` rule (FLOAT32 unless storage is DOUBLE) while
`INPUT_GATHER` keeps reading raw storage would feed e.g. an f16 load into f32 arithmetic with nothing to close the
gap. `compute == storage` is the forced, self-consistent choice given that constraint: `OUTPUT_COORD` already
converts to `compute`, so when `compute == storage` every leaf this family uses agrees on one type. The real
consequence is that HALF/BFLOAT16 storage computes directly in HALF/BFLOAT16 arithmetic here (IEEE-754-legal, just
lower precision than the usual round-through-FLOAT32-once convention) rather than declining or crashing. Parity
coverage: `SpatialTransformKernelExprParityTest` (`platform-tests`) runs affine_grid and grid_sample through a
SameDiff/DSP-compiled plan against the native eager op, every `GridSample.Mode` x `PaddingMode` x align_corners,
both ranks, FLOAT and HALF, asserting via `DspDebugger#findOpLowering` (`wasCompiled`, not `isNativeHandled`) that
a compiled lane -- not a silent native fallback -- produced every case.

### INPUT_GATHER on StableHLO/OpenVINO/MLX, the three shared rewrite passes, and affine_grid's dtype
(implemented, 2026-10-31, spatial-gather-3-worker)

StableHLO/TPU (`StableHloKernelExprEmitter.cpp`'s new `emitInputGather`), OpenVINO (`OpenVinoKernelExprLane.cpp`'s
new `kexprInputGather`), and MLX (`MlxKernelExprLane.cpp`'s new `kexprInputGather`) now `.map()` `INPUT_GATHER`
instead of `.reject()`/`.reject()`/`.supply()` respectively. All three are whole-tensor lanes (every `Value` holds
the full output-shaped tensor, not a per-element scalar), so none can index a runtime position the way CPU-MLIR's
per-element `loadTensor` does; each instead reuses its own pre-existing flat-gather idiom (the same one
`stableHloTake`/`tokenTake`/`tokenTake` already use for a different leaf): flatten the gathered operand to rank 1,
fold `ExprStatementArgs::gatherCoords` (one already-emitted value per real axis, framework-populated from
`ExprGather::axisValues`) into a single row-major flat index via per-axis stride multiply-and-add, then one flat
gather (`stablehlo.gather` with `collapsed_slice_dims=[0], start_index_map=[0], slice_sizes=[1]`;
`ov::op::v8::Gather(flat, index, axis=0)`; `mx::take(flat, index)`). No new primitive, no duplicated math --
`kernelspec_single_source_audit.py check` shows 0 growth. oneDNN Graph's `.supply()` keeps its comment but now
cites the concrete negative evidence (no "gather" token anywhere in vendored 3.8.1 `graph/interface/`); the
ACL/NNAPI checkable-only metadata (`AclLaneMetadata.h`/`NnapiLaneMetadata.h`) gets the same treatment -- ACL's
`NEGather` is real (`AclKernelExprLane.cpp`'s own `tokenTake` already calls it) so its gap is a scope/ownership
choice the shared metadata list cannot itself resolve, while NNAPI's gap is the hardware limit already on record
in `NnapiKernelExprLane.cpp` (Tensor G3 "compiles ANEURALNETWORKS_GATHER for no operand type").

The three shared graph-rewrite passes that walk every `ExprNode` by `op` and previously fell through to a generic
arity-indexed path for any op they did not special-case now give `INPUT_GATHER` an explicit case, each rewriting
its `axisCoords` children the same way it already rewrites any other operand, and remapping the gathered input's
ordinal the same way each pass already treats a plain `ExprOp::INPUT`: `RowDispatchSelect.cpp`'s
`resolveInputShifted` and `KernelExprMath.cpp`'s `composeExprGraph` both leave the ordinal unchanged (matching
plain `INPUT` in those same functions) and rebuild `axisCoords` from the already-remapped/already-composed child
nodes via `ExprGraph::gatherInfo`. `KernelSpecFusedMembers.cpp`'s fused-member inliner is architecturally
different: a `fused_elementwise_chain` member's `inputs` are already-resolved `Expr` values bound through
`FusedOperandRole` (`CHAIN_VALUE`/`SECONDARY`/`CLIP_MIN`/`CLIP_MAX`/`FIXED` -- confirmed exhaustive, `KernelSpec.h`),
none of which is a raw dispatch-kernel tensor ordinal, so there is no sound source for the `int32_t inputOrdinal`
`ExprGraph::inputGather()` requires; the inliner now explicitly declines a fused member body that reaches
`INPUT_GATHER` with a specific reason, rather than mis-describing the failure through the old generic
arity-mismatch message. No current production `KernelSpec` row combines `INPUT_GATHER` with either row-dispatch
shifting or `fused_elementwise_chain` membership -- every `inputGather()` call site is in
`SpatialTransformStageHooks.h` (affine_grid/grid_sample), a `RowProgramKind::SPATIAL_TRANSFORM` family that is
neither -- so `RowDispatchSelect.cpp`'s and the fused inliner's new cases are verified by source inspection and
`check_syntax.py`, not a live reproducer; a synthetic row built solely to exercise an otherwise-unreachable
defensive path was judged out of scope. `KernelExprMath.cpp`'s `composeExprGraph` case, in contrast, has a real
reproducer today: grid_sample's clamp/border padding mode builds a `MIN`/`MAX` clamp
(`SpatialSamplingPrimitives.h`'s `sdResolvePaddedIndex`, via `min(max(idx, 0), extent-1)`) in the same `ExprGraph`
as its `INPUT_GATHER` sample reads, which is exactly the condition (`KernelExprEmitter.h`'s reachable-`MIN`/`MAX`
check) that triggers `composeExprGraph`'s second pass over the whole graph; `SpatialTransformKernelExprParityTest`
already sweeps every `GridSample.PaddingMode`, so this path runs on every such test invocation, not only in theory.

affine_grid's output dtype previously hardcoded FLOAT32 regardless of `theta`'s own dtype, in both the shape
function (`affine_grid.cpp`'s `DECLARE_SHAPE_FN`) and `AffineGrid.calculateOutputDataTypes` (Java) -- the bug the
HALF parity cases were removed to work around rather than fixed, per the prior entry. Both now follow `theta`'s
dtype instead, matching `grid_sample`'s own already-correct pattern exactly: the shape function builds its
`ConstantShapeHelper` call with `ArrayOptions::dataType(thetaShape)` in place of the literal `DataType::FLOAT32`,
and `calculateOutputDataTypes` returns `inputDataTypes.get(0)` in place of the literal `DataType.FLOAT`. This is
the PyTorch/ONNX `affine_grid` contract (output shares theta's floating dtype) and makes theta and the produced
grid agree by construction for every float dtype, not only FLOAT32. `KernelSpecOpTable.cpp`'s `affine_grid` row
registration is widened from `.dtypes(KDT_F32)` to `.dtypes(KDT_FLOAT_TYPES)` to match, and its stale comment
claiming "its shape function always yields FLOAT32" is corrected. The HALF `affine_grid` 2D/3D parity cases
(`SpatialTransformKernelExprParityTest`, removed in the entry above to sidestep the dtype bug) are restored to the same
`{FLOAT, HALF}` sweep `grid_sample`'s own cases already used, with no cast needed now that output dtype equals
theta's dtype unconditionally.

No new StableHLO/OpenVINO lane-forcing test was added: `KernelSpecLaneRowParityTest` (ADR-0141) is the project's
one catalog-driven `(lane, row, dtype)` harness, sourced at test-collection time from the live
`Nd4j.getNativeOps().kernelSpecCatalogReport()` `COVERAGE` lines and iterating every `LaneUnderTest.values()`
(including `TPU` and `OPENVINO`, each gated by its own `available()` check -- `ExecutionerType.TPU` for TPU,
`HAVE_OPENVINO`-style build-info for OpenVINO) with no row/category allowlist; it already forces each available
lane via `selectForPlan` and checks real numerical correctness per row. The moment the native build reports `EMIT`
instead of `REJECT`/`SUPPLY` for `affine_grid`/`grid_sample` under the `stablehlo`/`openvino` engines, this harness
exercises them automatically -- adding a second, hand-rolled lane-forcing test for the same two rows would
duplicate exactly the mechanism ADR-0141 introduced to retire that pattern (its own doc comment: "Unlike ...
hand-written LaneOp catalog authored against two lanes"). `SpatialTransformKernelExprParityTest`'s restored HALF
cases carry the dtype-fix-specific coverage this generic harness does not: a direct SameDiff/DSP parity run per
dtype, asserted through `DspDebugger#findOpLowering` rather than the coverage report.

### INPUT_GATHER coordinates are converted to a signed 64-bit position on NVRTC and PTX (2026-11-14)

**Problem.** An `INPUT_GATHER` coordinate child is an ordinary compute-typed value. Under a float body it is a
float, and under INT32 compute it is a 32-bit integer. The lane's `loadTensor` composes the element offset from the
coordinates in `Index` arithmetic, which assumes a signed 64-bit operand. Each lane had to convert the coordinates
before that offset arithmetic:
- Triton converts each coordinate with `FPToSI` (`kexprInputGather`).
- CPU-MLIR converts each coordinate through `asIndex`.
- **NVRTC** passed the coordinate text straight into the offset expression. Its base `indexValue` materializes a
  `long long` only when an index expression grows past 160 characters, so a short float coordinate reached the
  offset as `float * stride` arithmetic.
- **PTX** passed the coordinate register, which held whatever storage type the coordinate was computed in, into
  64-bit address arithmetic.

**Decision.** Both lanes convert every gather coordinate to a signed 64-bit position before `loadTensor`, which is
the same rule Triton and CPU-MLIR apply:
- `NvrtcKernelExprLane.h`'s `nvInputGather` materializes each coordinate as `long long` with a C conversion, which
  truncates toward zero like `FPToSI`, and records it as INT64 in the module's value types.
- `PtxKernelExprLane.h`'s `ptxInputGather` passes an already-64-bit integer coordinate through. Any other coordinate
  is converted with `ptxCastStorage(..., INT64)`, an immediate is materialized first, and the result register's
  storage type is recorded. A coordinate type with no INT64 conversion throws, naming the type and the cast's
  reason; it is never silently reinterpreted.

`ptxInputGather` now follows `ptxOperandAs` in the file, so it calls helpers that are already defined and needs no
forward declaration.

**Tests.** `KernelSpecDataMovementCoverageTest`'s gathered-read cases run on every lane that maps `INPUT_GATHER`.
oneDNN Graph is left out because it supplies `INPUT_GATHER` instead of mapping it. These are queued with the
2026-11-14 CUDA build and are not yet a passing record.

### 2026-11-14: image_resize follows its own contract in the central window program

The 2026-11-14 CUDA run of `KernelSpecDataMovementCoverageTest` failed `image_resize` on Triton, NVRTC and PTX
for every float type: the compiled lanes copied the input, native returned NaN in 45 of 48 elements. Native is
right. `image_resize` bilinear is not `resize_bilinear`: `resizeFunctor` sends it through `image_resize_v2`'s
separable span gather (`computeSpans`, then `gatherRows` and `gatherColumns`). That gather has no same-shape copy.
It reads `realSpan = min(start + spanSize, inSize) - start` taps, zero-weight padding included, so one non-finite
pixel turns its whole row and column neighbourhood into NaN (0 times Inf). Its accumulators start at +0.0, so -0.0
becomes +0.0. The central program had mapped `image_resize` method 0 to `resize_bilinear`'s four-tap lerp,
same-shape copy included. It had also decoded `image_resize`'s arguments as `resize_images`':
- bArgs 0 and 1 were read as alignCorners and halfPixelCenters, but for `image_resize` they are preserveAspectRatio
  and antialias.
- The coordinate mode, nearest mode, exclude_outside and coefficient were never read.

Fix, in the one central program, so every lane follows it:
- `KernelSpec::resizeArgConvention` names the argument contract of a row with a per-call method: `RESIZE_IMAGES`
  (the default) or `IMAGE_RESIZE` (the `image_resize` row).
- `WindowInvocation.h`'s `describeImageResize` decodes `image_resize.cpp`'s arguments exactly:
  - antialias is `bArgs[1]`; exclude_outside is `bArgs[2]`, default true.
  - The coefficient is `tArgs[0]`, default `KEYS_CUBIC_COEF`.
  - The coordinate mode is `iArgs[1]`, default `HALF_PIXEL`, or `HALF_PIXEL_NN` for nearest.
  - The nearest mode is `iArgs[2]`, read only for nearest with exactly three iArgs.

  It rejects exactly the combinations the op's `REQUIRE_TRUE`s reject, and routes methods as `resizeFunctor` does:
  - bilinear: SPAN with the triangle kernel;
  - nearest: `resizeNearestAxisIndex` under the op's own mode;
  - bicubic: SPAN with Keys-cubic when antialiased, otherwise the table bicubic under the op's own coordinate mode,
    exclusion and coefficient;
  - area: unchanged;
  - Gaussian, Lanczos3/5 and Mitchell: SPAN.
- `ResizeTemplates.h`'s `emitSpanStage` reproduces the span gather per output element:
  - Every extent-only quantity in `computeSpans` (scale, inverse scale and translation, kernel scale, span size,
    normalisation threshold) is a describe-time constant, computed in the work type C as the host computes it.
  - The sample point, span bounds, kernel weights, their sum and the 1/sum normalisation are the same separately
    rounded C operations, evaluated per element.
  - The gather walks the native `realSpan` taps: rows inside, columns outside, each pass seeded with +0.0, and one
    final store rounding.
- Triangle, Keys-cubic and Mitchell weights are exact arithmetic. Lanczos and Gaussian weights are host `sin`/`exp`
  values, which no device program reproduces bit for bit, so `ResizeProgram::rejection()` declines them by name.

`resize_images`, `resize_bilinear`, `resize_nearest_neighbor` and `resize_bicubic` are unchanged:
`ResizeProgram::coordinateMode()`, `excludeOutside()` and `cubicCoef()` derive their values from
halfPixelCenters, as before.

Every resize row sampled a 4x4 image into a 4x4 output, which is a copy. That is how the mismodel above passed every
lane's coverage case. The five resize rows (`resize_bilinear`, `resize_nearest_neighbor`, `resize_bicubic`,
`resize_images`, `image_resize`) now sample 4x4 to 6x5: scales 1.5 and 1.25, different on each axis, so a lane's
interpolation, tap bounds and axis order all show in its coverage case.

`KernelSpecDataMovementCoverageTest#imageResizeCentralProgramMatchesNative` checks every call `image_resize.cpp`
accepts:
- nearest with and without mode iArgs, under every coordinate and nearest mode;
- plain bicubic under every coordinate mode, with exclude_outside on and off, at the default and a -0.75
  coefficient;
- antialiased bicubic;
- every other method with and without antialias.

Each call runs at an up-scale, a down-scale and a mixed non-integer scale, for FLOAT, DOUBLE, HALF and INT32 images.
The floating images carry +Inf and -Inf pixels. Native (helpers off) is compared bit for bit with the reference lane
running the central program. The Gaussian and Lanczos calls must decline with the libm reason; any other decline
fails.

### 2026-11-15: the reference harness takes a declared presentation decline as no second implementation

On the CPU backend every `imageResizeCentralProgramMatchesNative` invocation failed before a lane compared a value.
The central program was not at fault; the reference harness (`graph/reference/ReferenceLaneHarness.cpp`) was, three
ways:
- `evaluateOnReferenceLane` ran `RefWholeLane` first and returned its decline, so `RefStreamedLane` never ran. The
  program table declares the WHOLE presentation declining the `WINDOW` program: a whole-tensor lane reaches pooling and
  resize only through its API mappings, and nothing lifts it. The rule: a lane whose admission declined, and for which
  `programAnswer` states `PRESENTATION_DECLINES`, holds no implementation of the program. That is the table's
  statement, not a failed evaluation. The lane that presents the program is the oracle alone, and the whole-versus-
  streamed `MODE_DIVERGENCE` check runs only when both present it. Every other decline still returns
  `REFERENCE_DECLINES:<reason>`: a presenting lane's own admission, a type, a device or lane prerequisite, a decline
  every lane shares. The table states the presentation once per kind, so every other kind it declares declining WHOLE
  (among them `ATTENTION`, `ATTENTION_BP`, `ORDER`, `TOKEN_FILTER`, `TOKEN_SAMPLER`, `EINSUM`) follows the rule with
  no arm of its own. `SCAN` and `DENSE_RECURRENCE` lift that decline by a lane trait (a native scan region, a
  tensorized carried region); the harness asks with no lane condition held, which is exact because neither reference
  lane declares either trait.
- The oracle is libnd4j's own kernel: native runs under `BlasHelper::ThreadDelegationOff`. `runLane` now holds that
  scope across admission and emission, and `platformHelperRejection` reads the one helper gate, `env_helpersAllowed()`
  (helpers allowed and no `ThreadDelegationOff` on the thread), not `Environment::helpersAllowed()`. A registered
  platform helper (on the CPU backend, an `ENGINE_MLIR` helper that `mlirUtils.cpp` registers for a row its lane
  admits) no longer declines a reference lane for a call native runs without it.
- Gaussian and Lanczos decline at describe time (`ResizeProgram::rejection`), and `dispatchSlot` demotes that dispatch
  to `NATIVE` with the family at the front of its reason. The harness answered `NO_PROGRAM` and dropped the libm
  reason. `NO_PROGRAM` now names only a row with no program, or no row; a call the row's describer declined answers
  `REFERENCE_DECLINES:` and the dispatcher's reason.

No assertion of `KernelSpecDataMovementCoverageTest` changed. Not built or run yet: queued with the next CPU build.

## Consequences

- `image_resize_v2.cu` (the antialiasing spans path) is unchanged.
- A script that set the `GRID_SIZE_` or `BLOCK_SIZE_IMAGE_RESIZE_NEIGHBOR` overrides gets the other
  dimension.
- Tests: `ImageResizeParityTest` (both backends): the goldens of the native tests, batches up to 2049 against
  outputs of one to eight pixels, every coordinate and nearest mode, every layout of input and output, all
  types, 3D images, 1025 images, 300 output columns, 100 channels, heavy shrinks, a DOUBLE bicubic output,
  1500 boxes and 1030 images for the crop. Exact cancellation discriminators separate ordered arithmetic from
  contracted arithmetic: crop `[-1024,.125]` at `8191/8192` must produce zero in FLOAT rather than `-2^-16`;
  bicubic `[0,-(1+2^-23),1+2^-23,0]` at source `1.5` must produce zero rather than `3*2^-28`. A 3-to-2048
  column bicubic resize samples the table at exact halves and separates ties-to-even from halves away from
  zero; the bicubic output type of every image type is checked against the Java op's inference. The area resize is
compared bit for bit with a separately rounded float reference, on cases where a multiply-add model of the same loop
differs. Mixed FLOAT/DOUBLE
  crop cases additionally verify the chosen computation type. Invalid-rank/dtype/method/size and NaN/Inf tests
  cover shape inference and execution boundaries. FLOAT nearest cases that the oneDNN helper admits (every mode,
  rank 3 and 4, views in and out, a large batch) and cases it does not admit are compared with the reference
  index on a oneDNN build. These additions require the parent-owned CPU/CUDA build and
  test gate; source review alone does not establish the original randomized CUDA mismatches' exact operands.
