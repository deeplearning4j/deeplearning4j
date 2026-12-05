# ADR 0162: Shared stage geometry

## Status

Proposed (2026-11-05). Phase 0 (the shared contract) and Phase 4 (NVRTC/PTX launch) landed in
source as part of this change; phases 1, 2, 3 and 5 are follow-up, owned by other work in
flight on the same files.

Extends ADR-0141 (One Meta Emitter), ADR-0161 (Row type signatures and value-typed template IR)
§4, and ADR-0160 (Level Zero SPIR-V Kernel-Flavor Producer).

## Context

A RowDispatch stage (`kernelspec::KernelStage`, `KernelTemplates.h:2134-2158`) states `rows` and
`lanes` once, lane-agnostically: "`rows` slices, each folded by one ordered row of `lanes`
invocations, or (lanes 0) `rows` positions." Turning that into an actual launch -- a grid size, a
block/workgroup size, and (for a tiled program such as a GEMM) which tile a given program starts
at -- is supposed to be the SAME computation for every lane, parameterized only by that lane's own
declared physical limits (`kernelspec::ScheduleLimits`, `StageSchedule.h:77-83`:
`maxGroupCountX`, `maxWorkgroupSize`, `preferredWorkgroupSize`, `positionsPerProgram`). In
practice three different things happen today:

1. **Vulkan and Level Zero are already compliant.** `SpirvSimtLane.h:335` calls
   `stageSchedule(stage.rows, stage.lanes, spirvDeviceScheduleLimits(device_))` and reads
   `schedule.gridX`/`schedule.blockSize`/`schedule.gridStrides()` straight back; `VulkanRowSchedule.h`
   is a one-line forward to the same function; `LevelZeroReplayHandle.cpp:620-643` builds its own
   `ScheduleLimits` from a queried `DeviceProfile` and calls the identical `stageSchedule`. Neither
   lane pre-computes its own tile or block size.

2. **Triton computes its own program geometry instead of reading it back out of the shared
   schedule.** `TritonKernelExprLane.cpp:2490-2491`:
   ```cpp
   tile = stage.lanes > 0 ? nextPow2AtLeastOne(stage.lanes) : kPositionsPerProgram;
   numWarps = stage.lanes > 0 ? clampPow2(static_cast<int>(tile / 32), 1, 8) : 4;
   ```
   `kPositionsPerProgram` (`:117`, `= 1024`) is a lane-local constant, not
   `ScheduleLimits::positionsPerProgram`'s declared default, even though the doc comment on that
   field already says it should be. `insideGridStrideLoop = rowGroups > gridX` (`:2536`) duplicates
   `StageSchedule::gridStrides()` instead of calling it. Several token emitters then build their
   MLIR value's shape from this locally-computed `tile` / the ambient `lane.index` instead of from
   the stage's own declared presentation: `uniformSplatShape` (`:1346-1382`) overrides a FILL's
   requested shape with `lane.index`'s shape; `tokenOffset` (`:2036`) folds its OFFSET result
   against `lane.index` rather than the caller's requested `args.shape`; `tokenTensor({tile}, ...)`
   is called directly with the local `tile` at four sites (`:2555`, `:2557`, `:2648`, `:2651`). This
   is the root of the `[1024] vs [3,9]` class of shape-mismatch throw in `unifyShapes`
   (`:431-449`): two different things both claim to be "the" program geometry, and they
   occasionally disagree.

3. **NVRTC/PTX's launch does not go through `kernelspec::StageSchedule` at all.** It borrows the
   unrelated native-op launch registry instead (`execution/cuda/LaunchDims.h`'s
   `GRID_SIZE_JIT_ELEMENTWISE` / `BLOCK_SIZE_JIT_ELEMENTWISE`, AGENTS.md's `getLaunchDims`
   convention for hand-tuned CUDA kernels), via two separate `getGridStrideLaunchDims` branches in
   `JitGraphBackendCommon.cu`'s `jitExecuteSegment` (pre-this-change, `:1254-1273`). That registry
   is global and environment-tunable, not device-profile-aware: it does not read the executing
   device's real `maxThreadsPerBlock` / grid-dim-x ceiling at all, unlike Vulkan/Level Zero's
   `ScheduleLimits`.

4. **`ConvolutionGemmTemplates.h` already computes a GEMM's tile presentation once,
   lane-agnostically** (`ConvolutionGemmTiling` / `convolutionGemmTilingOf`, `:154-164`), from the
   schedule and the op's own output shape -- but the OFFSET statement that reads it still branches
   on `wholeSpace` to pick its basis (`:405-409`):
   ```cpp
   index.emitter().offset(wholeSpace ? tiling.shapeM : shape, digitScales(tiling.shapeM), 0), {tiling.m}
   ```
   MLX (`wholeSpace`, no per-program geometry at all) needs the whole-array shape; a TILES lane
   (Triton) needs the stage's own presented tile. Both bases are legitimate, but nothing says which
   one a lane's OFFSET statement should actually read without this local ternary -- exactly the gap
   this ADR closes.

`ScheduleLimits` already carries every per-lane physical fact a schedule needs. What is missing is
one function that turns `(rows, lanes, limits, an optional template-declared tile)` into a complete
program geometry -- including, critically, where a given program's grid-stride walk over a tiled
axis actually starts, so that a tiled stage spanning several programs never has every program
recompute tile 0.

## Decision

### 1. `StageGeometry`

`StageSchedule.h` (not `KernelTemplates.h` -- see the "Why not `KernelStage`" note below) gains:

```cpp
struct StageGeometry {
  std::vector<LongType> presentedShape;  // {blockSize} for a plain stage; a template's own
                                          // tile (a GEMM's {m, n, tile}) when declared
  int64_t blockSize = 1;      // == StageSchedule::blockSize
  int64_t rowsPerGroup = 1;   // == StageSchedule::rowsPerGroup
  int64_t rowGroups = 1;      // == StageSchedule::rowGroups
  int64_t gridX = 1;          // == StageSchedule::gridX
  int preferredFoldWidth = 1; // == StageSchedule::lanesPerRow; numWarps etc. derive from this
  bool wholeSpace = false;    // not derived; a wholeSpace caller sets it itself

  bool gridStrides() const { return rowGroups > gridX; }
  int64_t presentedElements() const;              // product of presentedShape
  int64_t origin(int64_t groupIndex) const;        // groupIndex * presentedElements()
};

inline StageGeometry stageGeometry(int64_t rows, int64_t lanes, const ScheduleLimits& limits,
                                   const std::vector<LongType>& templateTile = {});
```

`stageGeometry()` wraps `stageSchedule()` -- every numeric field is copied from, or derived from,
its result; none of its arithmetic is duplicated. `templateTile`, when supplied, becomes
`presentedShape` directly (a template such as `ConvolutionGemmTiling` already computed it
lane-agnostically); empty yields `presentedShape = {blockSize}`, the plain
positions-per-program / fold-width case every lane already gets for free today.

**The origin rule.** `StageGeometry::origin(groupIndex)` returns `groupIndex *
presentedElements()`: program `groupIndex`'s first logical position/tile index along the tiled
axis, as a flat element offset. `groupIndex` is a program's own id when `!gridStrides()`; inside a
grid-stride loop it is that loop's own induction variable (`programId`, `programId + gridX`,
`programId + 2*gridX`, ...), so the one formula is every program's origin at every grid-stride
step. Worked example -- a GEMM stage of 3 tiles (`rows=3`, one tile per row, `lanes=1`) on a lane
whose `ScheduleLimits` caps `maxGroupCountX` at 2, with one `{64, 64}` tile declared
(`presentedElements() == 4096`):

- `stageSchedule(3, 1, limits)` → `rowGroups=3`, `gridX=2`, `gridStrides()` true (`3 > 2`): 2
  programs must grid-stride 3 tile-groups.
- program 0 walks `groupIndex` 0, then `0 + 1*gridX = 2` (`0 + 2*gridX = 4 >= rowGroups` stops the
  loop): origins `0*4096 = 0` and `2*4096 = 8192` -- tiles 0 and 2.
- program 1 walks `groupIndex` 1 only (`1 + gridX = 3 >= rowGroups`): origin `1*4096 = 4096` --
  tile 1.

Both programs cover every tile exactly once; program 1's only tile is tile 1, never tile 0 -- the
bug this rule exists to prevent (two programs both starting their grid-stride walk at `groupIndex`
0 would both recompute tile 0 and never reach tile 2).

**Why not `KernelStage`, and not a `(const KernelStage&, ...)` signature.** `KernelStage` is
declared in `KernelTemplates.h`, a large, frequently-changing aggregator; `StageSchedule.h` is
deliberately dependency-free ("Pure C++: no Vulkan, MLIR or Triton dependency", its own header
comment) so that every TU including it is not forced to recompile on an unrelated
`KernelTemplates.h` change. `stageGeometry()` therefore takes plain `rows`/`lanes`, exactly
mirroring `stageSchedule()` itself and every existing caller of it (`SpirvSimtLane.h:335`'s
`stageSchedule(stage.rows, stage.lanes, limits)`, `LevelZeroReplayHandle.cpp:643`'s identical
call) -- no caller in this codebase passes a `KernelStage` object to one of these functions today.

**`KernelStage` still gains a field.** `KernelTemplates.h`'s `KernelStage` (`:2134-2158`) gains
`std::vector<LongType> presentedTile`, appended *after* `space` (not inserted earlier): several
call sites (`KvCacheStageHooks.h:91,95,99-102`, `PagedKvAppendStageHooks.h:23-24`,
`TadSlotMoveStageHooks.h:150-158`) already construct `KernelStage` with 6 positional initializers
ending at `space`, so a field inserted before it would silently shift those values onto the wrong
member. `presentedTile` is the lane-agnostic half of the contract -- the template's own declared
tile for this stage -- that a future phase (ConvolutionGemmTemplates.h) threads into
`stageGeometry()`'s `templateTile` parameter; it is a dead, always-empty field until that phase
lands.

### 2. Lanes declare limits; they never compute geometry

`ScheduleLimits` stays the complete set of per-lane physical facts. A lane-chosen value that looks
like a geometry decision is only ever a *default* for one of these fields -- e.g. Triton's 1024
positions/program becomes `ScheduleLimits::positionsPerProgram`'s declared default (already true
per `StageSchedule.h:75`'s doc comment; Phase 2 stops reading `kPositionsPerProgram` directly in
`beginKernel` once it is wired). Warp/fold-width counts derive from
`StageGeometry::preferredFoldWidth`, never recomputed from `stage.lanes` by the lane itself.

## Phases

0. **Additive (landed).** `StageGeometry` + `stageGeometry()` in `StageSchedule.h`;
   `KernelStage::presentedTile` in `KernelTemplates.h`. No call site consumes either yet.
1. Vulkan (`SpirvSimtLane.h`) and Level Zero (`LevelZeroReplayHandle.cpp`) swap their
   already-correct `schedule.blockSize`/`gridX` reads for the equivalent `StageGeometry` fields
   (near no-op; proves the plumbing on the two lanes that were already compliant).
2. Triton (geometry landed in source). `TritonKernelExprLane.cpp` no longer keeps `tile`,
   `gridX`, `rowGroups` or `kPositionsPerProgram`. It declares only `tritonScheduleLimits()`
   (INT32_MAX programs, a 1024-position program over 128 invocations, at most 256 invocations)
   and reads one `StageGeometry` from `stageGeometry(stage.rows, stage.lanes,
   tritonScheduleLimits(), stage.presentedTile)`:
   - `geometry.gridStrides()` opens the grid-stride loop;
   - `geometry.presentedShape`/`origin` build the positions range;
   - `geometry.preferredFoldWidth` is the fold spread of a `positions()` sweep;
   - `geometry.launchedPositions()` feeds the index-width rule;
   - `geometry.invocations / 32` is the warp count.

   `StageGeometry` gained two fields for this:
   - `invocations`: the hardware invocations per program. A fixed-tile positions program runs
     `preferredWorkgroupSize` of them; a program never runs more than `maxWorkgroupSize`.
   - `launchedPositions()`: `rowGroups * presentedElements()`.

   Every launch number is unchanged (fold stages `clampPow2(lanes/32,1,8)` warps, positions
   stages 4 warps) except the index-width count. A positions stage used to count `rows * 1024`
   launched positions; it now counts the positions it actually launches. A presented tile of rank
   greater than 1 is declined by name until Phase 3 gives Triton a multi-axis range.
   `tokenOffset`/`uniformSplatShape` still read the ambient `lane.index`; that is Phase 3's
   presentation work, below.
3. `ConvolutionGemmTemplates.h`: feed `ConvolutionGemmTiling`'s `{m, n, tile}` through
   `KernelStage::presentedTile` / `stageGeometry()`'s `templateTile`; delete the `wholeSpace`
   ternary at `:405-409` now that `shape` is always `StageGeometry::presentedShape` (whole-array
   for a `wholeSpace` lane, the stage's tile for everyone else). This is the actual bug-fix step for
   the GEMM/Triton shape mismatches named in the Context section.

   Finding (2026-11-05): feeding a tile through `presentedTile` is not enough by itself, for three
   reasons.
   - **OFFSET decodes; it does not enumerate.** OFFSET decodes the program's current index over
     `(space, scales)` (`kernelExprPosition`). A whole-space lane's index enumerates the space it
     is asked about. A positional lane's index is its own presented positions. So
     `offset(shapeM, …)` and `offset(shape, …)` differ for any lane whose program does not present
     exactly `shapeM`.
   - **The template needs enumerated samples.** The template wants the M-only and N-only samples
     enumerated (`{m}` / `{n}`). The lane-agnostic form is POSITIONS over `{m}` / `{n}` (every
     admitted lane has it), followed by the `kernelExprPosition` decode over `shapeM` / `shapeN`
     as an index-region map. It is not OFFSET.
   - **Triton needs power-of-two tiles.** A Triton range and every Triton tensor axis must be a
     power of two, so a whole `{m, n}` output tile with a non-power-of-two extent (the `[3, 9]`
     case) has no Triton presentation. The tile has two parts:
     - the template declares the logical `{m, n}` tile;
     - the lane's declared physical constraint (power-of-two tile axes, a new `ScheduleLimits`
       fact) rounds each axis up.

     A per-tile mask (`BELOW` over the logical extents) then keeps the tail out of the gather and
     the store. The origin rule then walks the `ceil(m/BM) * ceil(n/BN)` tiles instead of one
     whole-output program.

   Phase 3 is therefore four changes:
   - a `ScheduleLimits::powerOfTwoTileAxes` fact;
   - a `stageGeometry()` tile rule for `lanes == 0`: `positionsPerProgram` becomes the presented
     tile's element count;
   - a multi-axis Triton range;
   - the POSITIONS-based M/N samples with a tail mask.

   **Phase 3a (in source, 2026-11-05): one presentation of every token.** Before any tiled
   presentation, the decision "what does a token's declared shape mean for what this program
   holds" moved out of the lanes. Triton made it in five places (`uniformSplatShape`, FILL,
   BROADCAST, RESHAPE/CHUNK's `positionalOneElement`, `rowRegion`) and skipped it in POSITIONS
   and BELOW. That gap is the 31 conv EMISSION_DEFECTs: a positional program's `[1024]` block
   met literal `[3,9]` tiles.
   - `KernelTemplates.h`: `ProgramPresentation` (`WHOLE` / `POSITIONS` with its position
     count / `ROW` with its cooperating invocations, plus `leaderRegion`) and
     `heldPerPosition()`, the one rule. A one-element token, a token with one element per
     presented position (the template states the space in any shape: `{64}` over a `[1,1,8,8]`
     output), and every token of a leader region are held one value per position. Any other
     token is a tile of its declared shape. `publishesRowValue()` names the other ROW fact: a
     BROADCAST of the row's one value to its `lanes` invocations. A lane whose program shares
     one value across the row moves no data for it. `Emitter::apply`, the single token choke
     point, resolves `TensorTokenArgs::perPosition` and `publish`.
   - `RowDispatch.h`: `programPresentation()` builds it from the lane's `wholeSpace` trait,
     `stage.lanes` and `stage.rows`. The two places that open
     a compiled stage (`emitDispatchStage`, `emitDispatchRangeStage`) bind it with
     `ProgramPresentationScope` (the `AdmissionDeviceScope` pattern). `DispatchIO::positions`
     and `DispatchIO::leader` refine it (`sweepPresentation`, `leaderPresentation`).
   - `presentedSamples()` states how many samples of a sub-space a program holds and the space
     OFFSET decodes them over. The conv GEMM template reads it instead of its `wholeSpace`
     ternary: a positional program holds its own position's one M and one N sample.
   - `contractGeometryOf()` names the presentation's operand geometry, and
     `contractExpandsFor(..., geometry)` is the one EMIT/EXPAND rule. `dispatchExpandsPositionContract`
     and the two AttentionBp `!emitsPositionContract()` copies are gone; MATMUL, the carried
     einsum part, attention backward and conv all ask the same rule.
   - Triton only materializes `perPosition` (`presentedShape`, `atPresentedShape`); its
     `rowRegion` and ambient-shape rules are deleted.

   Still lane-local (next batch, same rule): CPU MLIR's per-token `numelOf(shape)` FILL /
   BROADCAST / RESHAPE / CHUNK / BELOW decisions, and the shared SIMT `simtPositions` `width==1`
   branch. Each moves onto `TensorTokenArgs::perPosition`.

   **Template side of the rule: random_shuffle's stages.** `heldPerPosition` decides from the
   declared shape alone, so a template that declares a value in a space other than the one its
   stage presents hands a tensor-shaped lane a literal tile beside the position index. The
   streamed random_shuffle program (ADR 0126) presents one position per row (IOTA), per unit of
   a level (CHUNK / MERGE / TAIL) or per element (SNAPSHOT / GATHER). The CHUNK stage of the
   census probe's `[2, 3]` output presents one position, its one unit; declared in the output's
   `[2, 3]`, its state words and index arithmetic are literal tiles, and Triton refuses the
   first `mul` (`index operands of incompatible shapes: [64] vs [2,3]`). Every SIMT lane accepts
   the same declaration, because it keeps a declared shape as bookkeeping on per-invocation
   scalars. The space is stated once: `randomPermutationStageSpace` (`RandomStageHooks.h`) is
   `[positions]` for the stages over rows or units and the output's shape for the stages over
   elements, the space `familyStages` gives the stage as `KernelStage::space`, and
   `Walk::permutationStage` declares every value of the stage in it. The plan-level self-check
   (`kernelSpecProgramPlanSelfCheckReport`, `PERMUTATION_STAGE_SPACES`) holds `heldPerPosition`
   over that space for every stage of several output shapes with no lane and no device
   (`PermutationStageSpaceSelfCheckTest`); the lane-level proofs are `KernelSpecLaneRowParityTest`
   (`-Dtest.cases.match="^TRITON/random_shuffle/"`) and the random_shuffle cases of
   `RandomFamilyRawBitParityTest` at all 13 dtypes.

   **Phase 3b (in source, 2026-11-05): the TILE presentation.** Each fact is stated once:
   - *Template fact.* `KernelStage::tiledSpace` is the `[outer, inner]` space a stage's
     positions form. A position's flat index is `outer * inner extent + inner`. The groups==1 conv
     GEMM declares `[M, N]` (CHANNEL_LAST) or `[N, M]` (CHANNEL_FIRST_TRANSPOSED)
     (`convolutionGemmTiledSpace`, set by conv stage planning). It replaces the never-set
     `presentedTile`.
   - *Lane fact.* `ScheduleLimits::minTileAxis` is the matrix unit's smallest block axis (Triton:
     16, tt.dot). A lane that presents tiles declares `static scheduleLimits()`, the same limits
     its kernel opening plans against, and `tileOffsets(axis)`. `LaneTileOffsets` detects both.
     No other lane changes.
   - *One tile rule.* `stageTileOf` makes each axis the smallest power of two covering its extent,
     at least `minTileAxis`. While the tile holds more than `positionsPerProgram` elements, the
     larger axis halves. `stageGeometry` then counts `ceil(S0/B0) * ceil(S1/B1)` tiles as row
     groups, inner axis fastest (`tileOrigin`, `tileStride`).
   - *Presentation.* `programPresentation` (now over the `KernelLane`) presents `TILE` when that
     geometry tiles. `heldPerPosition` treats TILE like POSITIONS: one value per presented
     position, held at the program's `[B0, B1]` positions. `contractGeometryOf(TILE)` is `TILES`.
     `tileBodyPresentation` holds the template's matrix tiles literally inside the contraction
     (what a WHOLE program holds), so a tile-local shape can never be mistaken for the position
     space.
   - *Samples.* For TILE, `presentedSamples` names the tiled axis a sample spans. The conv
     template reads that axis' clamped coordinates times its flat stride through `tileOffsets`.
     That is the same dense offset, with the other digit zeroed, that OFFSET decodes for a single
     position.
   - *Triton.* It only materializes the geometry: per-axis `make_range` plus the tile origin, a
     `[B0, B1]` flat index, and the `inside0 & inside1` tail mask.
   - *Region mask under literal tiles.* That tail mask is the program's presented lanes.
     `presentedLanesMaskAccesses` is the one rule for whether it bounds an access: not where the
     presentation is WHOLE, as inside the contraction body. A lane's own PER_LANE WHEN predicate
     still pairs. Triton's access path only applies the answer. Earlier, it paired any access
     whose shape equalled the mask's. An `[M, K]` operand tile with K == the N tile extent (conv3d
     VALID/no-bias: `[32, 16]` against `[32, 16]`) then lost every K column past N
     (1686 → 21.23).
   - *K-tile floor.* `LaneTableTraits::minContractTile` is the smallest K tile the lane's EMITted
     CONTRACT folds correctly. `contractOrderFor` raises a smaller tile to it, and the tail round
     zeroes the positions past K in both tiles. Triton declares the same `kTritonMinDotAxis`
     (16) it gives `minTileAxis`. A K=8 f16/bf16 tt.dot lowered to `m16n8k16` with the operand
     registers repeated (`{a0,a1,a0,a1}`, `{b0,b0}`), so every product was counted twice: an
     exact 2× on every conv2d VALID/no-bias output. The instruction's K is in bytes as well as
     elements: `m16n8k16` for 16-bit operands, `m16n8k32` for 8-bit ones.
     `LaneTableTraits::minContractTileBytes` declares that byte floor. `contractOrderFor` doubles
     the tile until it covers that many bytes of the narrowest operand in the requested tuples.
     Triton declares 32 (`kTritonMinDotKBytes`), so an INT8 × INT8 tile is K ≥ 32. The 16-bit
     and wider tiles stay as they were.

   EMIT still follows the one `contractExpandsFor` rule. On sm_89 the matrix-unit types are
   HALF/INT8/BF16/FLOAT8. Whether a covered type outside that list must EXPAND is a lane fact,
   `LaneTableTraits::contractEmitsOutsideMatrixUnit`. When it is false (the default), the
   lane's EMITted CONTRACT is the matrix unit itself (Vulkan's cooperative matrix), so such a
   type EXPANDs (mul + sum over `[m, n, tile]`). When it is true, the lane's compiler lowers
   that product off the matrix unit at the admitted reading's precision, and
   `TensorLaneTable::covers` alone decides. Triton declares it true:
   - **FLOAT32:** tt.dot reads IEEE unless the row permits TF32, and lowers to an FMA dot.
   - **DOUBLE:** Triton covers it with its own exact tuples, f64 tiles into an f64
     accumulator. No DOUBLE operand is accumulated in f32.
   - **INT8:** one exact tuple, INT8 × INT8 → INT32. The i32-held tiles truncate to i8 exactly,
     and the dot accumulates in i32.

   So FLOAT32 and DOUBLE conv and GEMM tiles EMIT on Triton as well.

   **Plain MATMUL tiles (2026-11-22).** Until this date the sentence above held for the conv GEMM
   only. A plain MATMUL stage declared no `tiledSpace`, and the streamed MATMUL admission and
   emission asked `dispatchExpandsContract` over a hardcoded `POSITION_VECTORS`. Triton's CONTRACT
   statement takes `TILES` (the `TensorLaneTable` default), so `emitsContract` was false and every
   plain matmul on Triton (GPU and CPU) EXPANDed into the central ascending FMA K-loop. That is the
   same program NVRTC and PTX expand, which is why `ContractionUlpMeasurementTest` showed
   bit-identical nvrtc/ptx/triton figures (the emitted-primitives witness had no CONTRACT). The
   census meanwhile labelled Triton TARGET from its CONTRACT mode alone. Now:
   - *Template fact.* `matmulTiledSpace` (RowDispatchStages.cpp) declares `[batch * M, N]` for a
     plain contraction: no left prologue, pass, parameter, staged part or staged output. A tile's
     rows may then span batches, which only a right operand shared by every batch allows. When a
     right operand is read per batch (a BATCH axis of extent > 1), the space is the *blocked*
     `[batch, M, N]` instead. Position `b*M*N + m*N + n` is the same flat index either way. Any
     other matmul keeps its positions stage unchanged.
   - *Blocked tiled space.* `StageGeometry::tiledSpace` may name three axes, `[blocks, outer,
     inner]`: `blocks` independent `[outer, inner]` spaces laid end to end. `stageTileOf` sizes
     the tile from the last two axes, and the tiles repeat per block (`tiles` is per block;
     `tileBlocks`, `tilesPerBlock`, `tileBlock`, `blockStride`). Blocks walk slowest, so no tile
     straddles two blocks. The Triton lane folds the program's block base
     (`block * blockStride()`) into `tileOffsets(0)` and `io.row()`. A two-axis body therefore reads
     the same flat positions unchanged. `tileOffsets(2)` is that base alone as a `[1]` vector, and
     it exists only for a blocked space. Before this, the batched family
     (`[4,32,256] x [4,256,32]`) stayed on the scalar FMA K-loop while the census said TARGET.
   - *One geometry.* `matmulStreamedContractOrder(tables, d, stage)` reads
     `contractGeometryOf(programPresentation(tables, stage))`. Admission, emission and both
     `KernelPrimitiveConformance` per-call providers ask it, so no site states a geometry.
   - *Emission.* Under TILE the streamed MATMUL branch binds the left/right streams to tile
     gathers. A round's CHUNK hands its `[tileK]` K positions. The loader lays them and the tile's
     `tileOffsets(0)` (`(b*M+m)*N`) or `tileOffsets(1)` (`n`) over the `[B0, tileK]` / `[B1, tileK]`
     tile in the INT64 index region (RESHAPE, BROADCAST through `LaneIndexBridge`). A per-batch
     right operand also lays `tileOffsets(2)` over its tile and reads batch `base / (M*N)`; a
     shared one reads batch 0. The loader then reads through the operand's own `MatmulDim` map,
     exactly as a per-position read does.
     `emitStreamedContract` runs under `tileBodyPresentation`. EMIT gives one `tt.dot` per K
     tile; EXPAND gives the same template's literal-tile mul + reduce, as conv's expanded GEMM
     does. The `[B0, B1]` product is stored at the per-position output coordinates of `io.row()`.
     The MATMUL POSITION token set already names every token used, so the program-primitive table
     is unchanged.
   - *Census.* `ENGINE_CONTRACTION_ORDER` is TARGET only when a plain matmul reaches the lane's
     CONTRACT statement: `RegisteredLaneTables::matmulContractEmitted`, i.e. the EMIT statement
     takes the geometry such a matmul presents (whole → TILES, a lane with `LaneTileOffsets` →
     TILES, else POSITION_VECTORS). A TRANSLATED statement the lane's matmul never reaches is
     FRAMEWORK. A call that still EXPANDs on a TARGET lane (an uncovered tuple, SERIAL_FMA, or a
     matmul with a prologue, pass, parameter or staged scratch) is held to the envelope, which
     bounds every order. The unsafe
     direction, a FRAMEWORK label on a call that emits the target's dot, cannot arise.

   The accumulator half of the rule is tuple-driven. A caller passes the tuples admission will
   request: `laneContractSignature` for a whole-space lane, `dispatchContractSignature` for a
   streamed one, `convolutionGemmContractSignature` for the conv GEMM, and the step tuple for
   attention backward. If the lane lists no satisfying tuple, the contraction EXPANDs instead
   of declining. Covering an operand type no longer implies every accumulator: an INT8 × INT8
   row accumulated in INT64, or INT8 against FLOAT32, still EXPANDs on Triton. A caller that
   passes no tuple falls back to `covers(compute)`.

   The conv GEMM reads its input in its *presented* type, `convolutionGemmInputType`. A u8
   input's zero-point shift (x − 128, before the product, padded taps included) leaves every
   value an exact INT8, followed by the Σw correction. So u8 × i8 conv is the INT8 × INT8 →
   INT32 tuple, the same as a signed i8 conv. Admission, emission, and the EMIT-vs-EXPAND rule
   read this one tuple. Vulkan's cooperative-matrix CONTRACT lists only HALF/BF16/F32 tuples, so
   its integer conv GEMMs EXPAND through the central ordered program.
4. **NVRTC/PTX launch (landed).** `JitGraphBackendCommon.cu`'s `jitExecuteSegment` migrated off
   `getGridStrideLaunchDims("jit_elementwise", ...)` onto `kernelspec::stageGeometry`, with a
   `ScheduleLimits` built from the same CUDA `DeviceProfile` the compile path already resolves
   (`jitDeviceProfile`), mirroring `LevelZeroReplayHandle.cpp:620-643`. `jitDeviceProfile` itself now
   populates `DeviceProfile::maxGroupCountX` from `cudaDeviceProp::maxGridSize[0]` (previously left
   at its unqueried 0 default -- harmless while nothing read it, latent once something did: the
   `ScheduleLimits` convention clamps an unqueried `maxGroupCountX` to a floor of 1, which is correct
   for Vulkan/SPIR-V's "unknown" case but would have silently serialized every CUDA JIT launch onto
   one block). `jitExecuteSegment` also now re-validates `stage.lanes` against the resolved device via
   `kernelspec::stageLanesExceedDeviceLimit`, closing the "device-resolved bound ... left as
   follow-up" gap `StageLaunchSchedule.h`'s own doc comment named, at no extra device-query cost
   (it reuses `jitDeviceProfile`'s cache).
5. Cleanup: delete `kPositionsPerProgram` as a `beginKernel`-read local (it survives only as
   `ScheduleLimits::positionsPerProgram`'s default), confirm no remaining lane reads
   `lane.index.getType()` for shape purposes except genuine per-invocation addressing.

## Consequences

- One shared formula computes grid/block geometry and tile origin for every lane; a lane
  contributes only its declared physical limits (`ScheduleLimits`) and, for a tiled program, its
  own already-computed presentation shape.
- NVRTC/PTX launches now read the executing device's real `maxThreadsPerBlock` /
  grid-dim-x ceiling instead of a global, environment-tunable constant that was never
  device-specific. Launch numbers are unchanged wherever the device's real limits are at least as
  permissive as the old global defaults (every CUDA device this codebase targets, sm_50+) and
  strictly more correct where they are not.
- The `[1024] vs [3,9]`-class Triton shape mismatches (Phase 2/3) are fixed at their source --
  the ambient-vs-requested split -- rather than papered over in `unifyShapes`.
- Widening only: deriving geometry from `stageSchedule()` must not change a launch's grid/block
  numbers for any stage a lane already handles correctly today (Vulkan, Level Zero, and, after
  this change, NVRTC/PTX's positional and ordered-row stages all verified unchanged by
  construction -- see the Phase 4 landed note above). A lane whose numbers would change is a
  pre-existing device-blindness bug being fixed, not a behavior change to avoid.

## Tests

Each landed phase must pass `KernelSpecCatalogConsistencyTest` (no source-scan/registration-gate
regressions) at 0 issues before the next phase starts, per AGENTS.md's registration-gate
requirement. Phase-specific proving tests, per the landing table above:

| Phase | Proving test |
|---|---|
| 0 | `KernelSpecCatalogConsistencyTest` |
| 1 | `KernelSpecLaneRowParityTest` |
| 2 | `JitSimtGroupClosureParityTest`, full Triton regression matrix (AGENTS.md DSP gate) |
| 3 | `ConvGemmLaneParityTest` |
| 4 | `JitSimtGroupClosureParityTest` + NVRTC/PTX regression suites |
| 5 | `KernelSpecCatalogConsistencyTest` |

Not run as part of this change: this was source-editing work under an explicit no-build/no-test
constraint. The build, KernelSpec registration gate, and the tests above must all run before any
phase in this ADR is considered verified, per AGENTS.md.
