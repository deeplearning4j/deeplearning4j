/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// The launch geometry of one RowDispatch stage (kernelspec::KernelStage),
// shared by every lane that launches a grid of per-row or per-position
// invocations (Vulkan's vkCmdDispatch group count / MLIR gpu.launch grid,
// Triton's grid of programs, ...). Before this header, the SAME concept was
// implemented twice with different behavior:
//   - Vulkan (VulkanRowSchedule.h): packs blockSize/lanesPerRow/rowsPerGroup,
//     then CLAMPS gridX to the device's max group count and grid-strides the
//     rest (a workgroup-uniform loop over row groups).
//   - Triton (TritonKernelExprLane.cpp): tile = nextPow2(lanes) or
//     kPositionsPerProgram, gridX = rows or ceil(rows/tile), and REJECTS the
//     stage outright when gridX exceeds int32 max -- no grid-stride.
// plus nextPowerOfTwo was written a third time (ReduceBlock.cpp). This header
// is the one shared computation; `ScheduleLimits` carries every per-lane
// constant (device max group count, preferred workgroup size, Triton's fixed
// positions-per-program, scratch bytes per invocation) so the schedule itself
// stays lane-agnostic.
//
// Pure C++: no Vulkan, MLIR or Triton dependency, exactly like
// VulkanRowSchedule.h was before this header existed.
//
#ifndef LIBND4J_KERNELSPEC_STAGE_SCHEDULE_H
#define LIBND4J_KERNELSPEC_STAGE_SCHEDULE_H

#include <graph/kernelspec/DeviceProfile.h>

#include <cstdint>

namespace sd {
namespace kernelspec {

/** The smallest power of two >= value, clamped to 2^40 (never zero or negative). */
inline int64_t nextPowerOfTwo(int64_t value) {
  int64_t p = 1;
  while (p < value && p < (int64_t{1} << 40)) p <<= 1;
  return p;
}

/** True iff value is a power of two (value > 0 is required: 0 and negatives are not). */
inline bool isPowerOfTwo(int64_t value) { return value > 0 && (value & (value - 1)) == 0; }

/** ceil(a / b); 0 when b <= 0 (a degenerate caller's signal, never a crash). */
inline int64_t ceilDiv(int64_t a, int64_t b) { return b <= 0 ? 0 : (a + b - 1) / b; }

/**
 * Per-lane constants a schedule is computed against. None of these are
 * hardcoded in stageSchedule() itself -- each lane supplies its own, read
 * from its registered traits / device profile:
 *   - Vulkan: maxGroupCountX = the Vulkan 1.0 guaranteed
 *     maxComputeWorkGroupCount[0] (65535); maxWorkgroupSize = the device's
 *     maxComputeWorkGroupInvocations; preferredWorkgroupSize = 256 (the CUDA
 *     block size the row kernels also use); positionsPerProgram = 0 (unused;
 *     Vulkan packs positions into workgroups via preferredWorkgroupSize
 *     instead of a fixed per-program count); scratchBytesPerInvocation = 32.
 *   - Triton (TritonKernelExprLane.cpp's tritonDeviceScheduleLimits): maxGroupCountX
 *     = INT32_MAX (the grid-stride limit); positionsPerProgram = the fixed
 *     positions tile one program covers (the device's
 *     DeviceProfile::positionsPerProgram when set); preferredWorkgroupSize = the
 *     invocations sharing that tile; maxWorkgroupSize = the most invocations
 *     one program launches (StageGeometry::invocations); minTileAxis = the
 *     smallest tt.dot block axis, so a stage declaring a tiled space
 *     (KernelStage::tiledSpace) presents one 2-D tile per program.
 */
struct ScheduleLimits {
  int64_t maxGroupCountX = 1;
  int64_t maxWorkgroupSize = 0;        // 0: unknown / unconstrained
  int64_t preferredWorkgroupSize = 1;
  int64_t positionsPerProgram = 0;     // 0: lane packs positions itself (Vulkan); >0: fixed (Triton)
  int64_t scratchBytesPerInvocation = 0;
  // 0: a program never presents a 2-D tile (one invocation per position, or a
  // packed 1-D block). >0: a program presents an [outer, inner] tile of a
  // stage that declares a tiled space, each axis a power of two of at least
  // this extent (the lane's matrix unit's smallest block), the tile holding
  // at most positionsPerProgram elements (stageTileOf).
  int64_t minTileAxis = 0;
};

struct StageSchedule {
  int64_t blockSize = 1;     // invocations per workgroup/program (power of two)
  int64_t lanesPerRow = 1;   // invocations reducing one row (power of two)
  int64_t rowsPerGroup = 1;  // blockSize / lanesPerRow
  int64_t rowGroups = 1;     // ceil(rows / rowsPerGroup)
  int64_t gridX = 1;         // min(rowGroups, limits.maxGroupCountX)

  bool gridStrides() const { return rowGroups > gridX; }
};

/**
 * Plan rows x rowLength, folded into workgroups of exactly `blockSize`
 * invocations (a power of two). rows == 0 still yields a valid one-group
 * plan whose kernels skip every row; no caller ever dispatches an empty
 * stage, so this never returns a zero-sized grid.
 */
inline StageSchedule rowPackedSchedule(int64_t rows, int64_t rowLength, int64_t blockSize,
                                       const ScheduleLimits& limits) {
  StageSchedule s;
  if (blockSize < 1) blockSize = 1;
  s.blockSize = blockSize;
  const int64_t length = rowLength < 1 ? 1 : rowLength;
  const int64_t lanes = nextPowerOfTwo(length);
  s.lanesPerRow = lanes < blockSize ? lanes : blockSize;
  s.rowsPerGroup = blockSize / s.lanesPerRow;
  const int64_t rowCount = rows < 1 ? 1 : rows;
  s.rowGroups = ceilDiv(rowCount, s.rowsPerGroup);
  const int64_t maxGroups = limits.maxGroupCountX < 1 ? 1 : limits.maxGroupCountX;
  s.gridX = s.rowGroups < maxGroups ? s.rowGroups : maxGroups;
  return s;
}

/**
 * Fixed-lane-count schedule: one workgroup/program of exactly `lanes`
 * invocations per row, never rowPackedSchedule()'s packing of several short
 * rows into one workgroup. The shared templates' HALVES/BELOW/SELECT/
 * PRECEDES statements assume every invocation of a row is a distinct fold
 * participant addressed by its raw lane id, which packing (rowsPerGroup > 1)
 * would alias across rows; a short row loops its CHUNK/LOOP tokens over the
 * same `lanes` invocations, exactly as a long row does.
 */
inline StageSchedule orderedRowSchedule(int64_t rows, int64_t lanes, const ScheduleLimits& limits) {
  StageSchedule s;
  if (lanes < 1) lanes = 1;
  s.blockSize = lanes;
  s.lanesPerRow = lanes;
  s.rowsPerGroup = 1;
  const int64_t rowCount = rows < 1 ? 1 : rows;
  s.rowGroups = rowCount;
  const int64_t maxGroups = limits.maxGroupCountX < 1 ? 1 : limits.maxGroupCountX;
  s.gridX = s.rowGroups < maxGroups ? s.rowGroups : maxGroups;
  return s;
}

/**
 * The schedule of one RowDispatch stage of `rows` rows (KernelStage::rows):
 * `lanes` > 0 folds each row across exactly `lanes` invocations of its own
 * workgroup/program (orderedRowSchedule). `lanes` == 0 runs one invocation
 * per position:
 *   - limits.positionsPerProgram == 0 (Vulkan): positions pack into
 *     workgroups of limits.preferredWorkgroupSize, halved until it fits
 *     limits.maxWorkgroupSize (0 = unconstrained) -- rowPackedSchedule with a
 *     row length of 1.
 *   - limits.positionsPerProgram > 0 (Triton): every program covers exactly
 *     that many positions; `rows` here is the position count, so this is
 *     rowPackedSchedule(positions, 1, positionsPerProgram, limits) with
 *     rowsPerGroup collapsing to exactly positionsPerProgram (a program
 *     covers its fixed tile, never several short "rows" folded together).
 * Either way, gridX is clamped to limits.maxGroupCountX and gridStrides()
 * tells the caller whether its launched grid must walk rowGroups with a
 * workgroup/program-uniform grid-stride loop (both Vulkan and a migrated
 * Triton build this loop from this same schedule, never a lane-local
 * rejection of an over-wide grid).
 */
inline StageSchedule stageSchedule(int64_t rows, int64_t lanes, const ScheduleLimits& limits) {
  if (lanes > 0) return orderedRowSchedule(rows, lanes, limits);
  if (limits.positionsPerProgram > 0) return rowPackedSchedule(rows, 1, limits.positionsPerProgram, limits);
  int64_t block = limits.preferredWorkgroupSize < 1 ? 1 : limits.preferredWorkgroupSize;
  if (limits.maxWorkgroupSize > 0)
    while (block > 1 && block > limits.maxWorkgroupSize) block >>= 1;
  return rowPackedSchedule(rows, 1, block, limits);
}

/**
 * ADR-0162. The ONE per-program value shape and origin a block/tile lane
 * materializes for a RowDispatch stage (kernelspec::KernelStage), plus the
 * schedule facts (blockSize/rowsPerGroup/rowGroups/gridX) every lane
 * already reads off StageSchedule today. Built by stageGeometry() below,
 * which wraps stageSchedule() -- every numeric field here is copied
 * straight from its result or derived from it; none of stageSchedule()'s
 * arithmetic is recomputed.
 *
 * `wholeSpace` is lane-table data (TensorLaneTable::traits().wholeSpace,
 * KernelTemplates.h), not derivable from rows/lanes/limits alone: a caller
 * whose lane has no per-program SIMT geometry at all (MLX) sets it on the
 * returned value itself.
 */
struct StageGeometry {
  // The per-program materialized shape: {blockSize} for a plain positional
  // or ordered-row stage (Triton's kPositionsPerProgram default, Vulkan's
  // packed workgroup); the [outer, inner] tile of a tiled stage (tiled()).
  // Never empty.
  std::vector<LongType> presentedShape;
  int64_t blockSize = 1;     // == StageSchedule::blockSize
  int64_t rowsPerGroup = 1;  // == StageSchedule::rowsPerGroup
  int64_t rowGroups = 1;     // == StageSchedule::rowGroups
  int64_t gridX = 1;         // == StageSchedule::gridX
  // How many of one program's invocations fold together as ONE row
  // (StageSchedule::lanesPerRow). A lane derives its own cooperating-unit
  // count from this (e.g. a warp count of clampPow2(preferredFoldWidth /
  // 32, 1, 8)) instead of recomputing it from stage.lanes itself.
  int preferredFoldWidth = 1;
  // The hardware invocations one program/workgroup launches: one per fold
  // lane of an ordered row, one per packed position, or -- on a lane whose
  // program covers a fixed positionsPerProgram tile (Triton) --
  // limits.preferredWorkgroupSize invocations sharing that tile. Clamped to
  // limits.maxWorkgroupSize when the lane declares one. A lane converts this
  // to its own launch unit (Triton's warp count) instead of deriving one from
  // stage.lanes itself.
  int64_t invocations = 1;
  bool wholeSpace = false;
  // A tiled stage (tiled()): the space its positions form
  // (KernelStage::tiledSpace) and the tile count along each tiled axis.
  // tiledSpace is [outer, inner] (a position's flat index is outer * inner
  // extent + inner) or [blocks, outer, inner]: `blocks` independent
  // [outer, inner] spaces laid end to end (flat index block * outer * inner
  // + outer * inner extent + inner) whose tiles never straddle two blocks --
  // a batched GEMM whose right operand changes per batch is one. presentedShape
  // is then the per-program [outer, inner] tile, and row group g covers block
  // tileBlock(g)'s tile at tileOrigin(g, 0) x tileOrigin(g, 1); a tile lane
  // past the block's extent along either axis holds no position (its own
  // tail mask).
  std::vector<LongType> tiledSpace;
  std::vector<LongType> tiles;  // per block: [outer tiles, inner tiles]

  bool tiled() const { return tiles.size() == 2; }

  // The blocks of a tiled space (1 for a two-axis space).
  int64_t tileBlocks() const { return tiledSpace.size() == 3 ? tiledSpace[0] : 1; }

  // The extent of tiled axis `axis` (0 = outer, 1 = inner) within one block.
  int64_t tileAxisExtent(size_t axis) const { return tiledSpace.at(tiledSpace.size() - 2 + axis); }

  // The tiles one block holds.
  int64_t tilesPerBlock() const { return tiles.at(0) * tiles.at(1); }

  // Whether a lane must grid-stride rowGroups with a program/workgroup-
  // uniform loop (== the underlying StageSchedule::gridStrides()).
  bool gridStrides() const { return rowGroups > gridX; }

  // The block row group `groupIndex`'s tile lies in.
  int64_t tileBlock(int64_t groupIndex) const { return groupIndex / tilesPerBlock(); }

  // The first coordinate along tiled axis `axis`, within its block, of row
  // group `groupIndex`'s tile: blocks walk slowest, the inner axis fastest.
  int64_t tileOrigin(int64_t groupIndex, size_t axis) const {
    const int64_t inner = tiles.at(1) < 1 ? 1 : tiles.at(1);
    const int64_t within = groupIndex % tilesPerBlock();
    const int64_t tile = axis == 0 ? within / inner : within % inner;
    return tile * presentedShape.at(axis);
  }

  // The flat-position stride of tiled axis `axis` (denseOffsetScales of
  // tiledSpace): a tile coordinate c along it contributes c * this.
  int64_t tileStride(size_t axis) const { return axis == 0 ? tileAxisExtent(1) : 1; }

  // The flat-position stride of one block: block b contributes b * this.
  int64_t blockStride() const { return tileAxisExtent(0) * tileAxisExtent(1); }

  // The element count of one program's presentedShape -- the tiled axis'
  // per-program extent the origin rule below multiplies by.
  int64_t presentedElements() const {
    int64_t n = 1;
    for (LongType dim : presentedShape) n *= dim;
    return n;
  }

  // Every position the stage's programs form across all row groups (the
  // origin rule's reach): the count a lane's index-width rule reads
  // (IndexWidth.h's dispatchKernelNeeds64BitIndex launchedPositions).
  int64_t launchedPositions() const { return rowGroups * presentedElements(); }

  // Program `groupIndex`'s first logical position/tile index along the
  // tiled axis, as a flat element offset. `groupIndex` is the program's own
  // id when !gridStrides() (one program, one group); inside a grid-stride
  // loop it is the loop's own induction variable (programId, programId +
  // gridX, programId + 2*gridX, ...), so this ONE formula is every
  // program's origin at every grid-stride step -- a tiled stage spanning
  // several programs never has every program recompute tile/position 0.
  // See stageGeometry()'s doc comment for a worked example.
  int64_t origin(int64_t groupIndex) const { return groupIndex * presentedElements(); }
};

/**
 * StageGeometry for a stage of `rows` rows / `lanes` lanes
 * (kernelspec::KernelStage::rows/lanes) on a lane whose declared physical
 * limits are `limits` (ScheduleLimits): the ONE shared geometry fact
 * computed from the template's own tiling (`templateTile`, empty for a
 * plain positional/ordered-row stage) crossed with the lane's declared
 * limits. Wraps stageSchedule(); never duplicates its arithmetic.
 *
 * Deliberately takes `rows`/`lanes` as plain values, not a `KernelStage`,
 * mirroring stageSchedule() itself and every existing caller of it
 * (SpirvSimtLane.h's `stageSchedule(stage.rows, stage.lanes, limits)`,
 * LevelZeroReplayHandle.cpp's identical call): KernelStage is declared in
 * KernelTemplates.h, which this header must not depend on (StageSchedule.h
 * stays pure C++ with no Vulkan/MLIR/Triton/KernelTemplates dependency, so
 * that every TU which includes it -- including this file's own callers
 * that do NOT otherwise need KernelTemplates.h's ~3000 lines -- is not
 * forced to recompile on every unrelated KernelTemplates.h change).
 *
 * `tiledSpace`, when it names two axes (or three, the first counting
 * independent blocks; StageGeometry::tiledSpace) and the lane's limits present tiles
 * (ScheduleLimits::minTileAxis > 0), makes `presentedShape` the per-program
 * [outer, inner] tile (stageTileOf) and the row groups the tiles of that
 * space (StageGeometry::tiled()). Otherwise (the default, or a lane that
 * presents no tile) `presentedShape = {blockSize}`, the plain positions-per-
 * program / fold-width presentation every lane gets from stageSchedule().
 *
 * Worked example of the origin rule -- the reason this function exists,
 * not just a renamed stageSchedule(): a GEMM stage of 3 tiles (rows=3, one
 * tile per row, lanes=1) on a lane whose ScheduleLimits caps maxGroupCountX
 * at 2, each program presenting one {64, 64} tile (presentedElements() == 4096):
 *   - stageSchedule(3, 1, limits) -> rowGroups=3, gridX=2, gridStrides()
 *     true (rowGroups > gridX): 2 programs must grid-stride 3 tile-groups.
 *   - program 0 walks groupIndex 0, then 0 + 1*gridX = 2 (its second
 *     grid-stride step; 0 + 2*gridX = 4 >= rowGroups stops the loop):
 *     origins 0*4096 = 0 and 2*4096 = 8192 -- tiles 0 and 2.
 *   - program 1 walks groupIndex 1 only (1 + gridX = 3 >= rowGroups):
 *     origin 1*4096 = 4096 -- tile 1.
 *   Both programs cover every tile exactly once; program 1's first (and
 *   only) tile is tile 1, never tile 0 -- the bug this rule exists to
 *   prevent (two programs both starting their grid-stride walk at
 *   groupIndex 0 would recompute tile 0 and never reach tile 2).
 */
/**
 * The per-program [outer, inner] tile of `tiledSpace` ([outer, inner] or
 * [blocks, outer, inner], StageGeometry::tiledSpace) on a lane whose limits
 * present tiles (ScheduleLimits::minTileAxis > 0); empty when the lane
 * presents none or the space is not two or three axes. Each axis is the
 * smallest power of two covering its extent within one block, at least
 * minTileAxis; while the tile holds more than positionsPerProgram elements
 * the larger axis above minTileAxis halves.
 */
inline std::vector<LongType> stageTileOf(const std::vector<LongType>& tiledSpace, const ScheduleLimits& limits) {
  if (limits.minTileAxis <= 0 || (tiledSpace.size() != 2 && tiledSpace.size() != 3)) return {};
  const size_t first = tiledSpace.size() - 2;
  const int64_t floor = nextPowerOfTwo(limits.minTileAxis);
  std::vector<LongType> tile(2);
  for (size_t a = 0; a < 2; ++a) {
    const LongType axisExtent = tiledSpace[first + a];
    const int64_t extent = nextPowerOfTwo(axisExtent < 1 ? 1 : axisExtent);
    tile[a] = extent < floor ? floor : extent;
  }
  if (limits.positionsPerProgram > 0) {
    while (tile[0] * tile[1] > limits.positionsPerProgram) {
      const size_t larger = tile[0] >= tile[1] ? 0 : 1;
      if (tile[larger] <= floor) break;
      tile[larger] /= 2;
    }
  }
  return tile;
}

inline StageGeometry stageGeometry(int64_t rows, int64_t lanes, const ScheduleLimits& limits,
                                   const std::vector<LongType>& tiledSpace = {}) {
  // A positions stage (lanes == 0) declaring a tiled space, on a lane whose
  // programs present tiles, covers one tile per program: rowGroups counts
  // tiles (inner axis fastest) and the tile's elements are its positions.
  const std::vector<LongType> tile = lanes <= 0 ? stageTileOf(tiledSpace, limits) : std::vector<LongType>{};
  ScheduleLimits tiled = limits;
  int64_t tileCount = 0;
  std::vector<LongType> tiles;
  if (!tile.empty()) {
    // A blocked space's tiles repeat per block and never straddle two.
    const size_t first = tiledSpace.size() - 2;
    const LongType blocks = first == 1 ? (tiledSpace[0] < 1 ? 1 : tiledSpace[0]) : 1;
    tiles = {ceilDiv(tiledSpace[first] < 1 ? 1 : tiledSpace[first], tile[0]),
             ceilDiv(tiledSpace[first + 1] < 1 ? 1 : tiledSpace[first + 1], tile[1])};
    tileCount = blocks * tiles[0] * tiles[1];
    tiled.positionsPerProgram = tile[0] * tile[1];
  }
  const StageSchedule schedule =
      tile.empty() ? stageSchedule(rows, lanes, tiled) : stageSchedule(tileCount * tiled.positionsPerProgram, 0, tiled);
  StageGeometry geometry;
  geometry.blockSize = schedule.blockSize;
  geometry.rowsPerGroup = schedule.rowsPerGroup;
  geometry.rowGroups = schedule.rowGroups;
  geometry.gridX = schedule.gridX;
  geometry.preferredFoldWidth = static_cast<int>(schedule.lanesPerRow);
  geometry.presentedShape = tile.empty() ? std::vector<LongType>{schedule.blockSize} : tile;
  if (!tile.empty()) {
    geometry.tiledSpace = tiledSpace;
    geometry.tiles = tiles;
  }
  int64_t invocations = schedule.blockSize;
  if (lanes <= 0 && tiled.positionsPerProgram > 0 && limits.preferredWorkgroupSize > 0 &&
      limits.preferredWorkgroupSize < invocations)
    invocations = limits.preferredWorkgroupSize;
  if (limits.maxWorkgroupSize > 0 && invocations > limits.maxWorkgroupSize) invocations = limits.maxWorkgroupSize;
  geometry.invocations = invocations;
  return geometry;
}

// The Vulkan 1.0 spec-guaranteed minimum for maxComputeWorkGroupCount[0]
// (every conformant device meets this; it is a spec floor, not itself a
// device query result). The fallback spirvDeviceScheduleLimits() below uses
// when a DeviceProfile's own maxGroupCountX reads 0 (not queried), so a
// real queried value -- Vulkan's own VkPhysicalDeviceLimits::
// maxComputeWorkGroupCount[0] (VulkanDeviceContext.cpp's vulkanDeviceProfile),
// or a future Level Zero ze_device_compute_properties_t::maxGroupCountX read
// -- always wins over this conservative default.
constexpr int64_t kSpirvPortableMaxGroupCount = 65535;
// The row kernels' preferred workgroup size (also the CUDA block size,
// TritonIRBuilder / softmax.cu) and the per-invocation scratch budget (up to
// four AccT slots of 8 bytes: variance/logsumexp/reduce3 state tuples in
// f64). Software tuning constants, not something any device query reports
// (no API exposes a "preferred" group size or a scratch-per-invocation
// ceiling directly -- DeviceProfile::sharedMemoryBytes bounds the stage's
// actual scratch allocation elsewhere, VulkanSegmentRecorder.cpp), so every
// SPIR-V SIMT flavor shares the identical values. The ONE definition: moved
// here from graph/vulkan/VulkanRowSchedule.h's
// kVulkanRowPreferredWorkgroupSize / kVulkanRowScratchBytesPerInvocation
// (ADR-0141/0154/0160 lane-sharing cleanup) -- that header now calls
// spirvDeviceScheduleLimits() below instead of keeping a second literal.
constexpr int64_t kSpirvRowPreferredWorkgroupSize = 256;
constexpr int64_t kSpirvRowScratchBytesPerInvocation = 32;

// The ScheduleLimits every SPIR-V SIMT lane -- Vulkan (SpirvFlavor::SHADER)
// and Level Zero (SpirvFlavor::KERNEL, ADR-0160) -- plans a stage's launch
// geometry against (SpirvSimtLane.h's beginKernel; VulkanSegmentRecorder.cpp
// / NativeDynamicShapePlan.cpp's replay-side dispatch). Built from `device`'s
// own queried facts where it reports them, falling back to the
// spec-guaranteed / software-tuning defaults above only when the device
// reports 0 (not queried): one builder for every flavor, so a future device
// query that fills in DeviceProfile::maxGroupCountX for a flavor that does
// not query it yet (Level Zero's own ze_device_compute_properties_t read)
// changes nothing at any call site -- it just starts returning the real
// queried ceiling instead of the fallback.
inline ScheduleLimits spirvDeviceScheduleLimits(const DeviceProfile& device) {
  ScheduleLimits limits;
  limits.maxGroupCountX = device.maxGroupCountX > 0 ? device.maxGroupCountX : kSpirvPortableMaxGroupCount;
  limits.maxWorkgroupSize = device.maxWorkgroupSize;
  limits.preferredWorkgroupSize = kSpirvRowPreferredWorkgroupSize;
  limits.positionsPerProgram = 0;
  limits.scratchBytesPerInvocation = kSpirvRowScratchBytesPerInvocation;
  return limits;
}

// Small fixed-row SPIR-V positions stages (lanes == 0, !dynamicRows): a fixed
// 256-thread workgroup leaves most SMs idle when rows is small (e.g. decoder
// GEMVs of N = 192, 576, 1536 launching gridX = 1, 3, 6). Shrinking the
// workgroup to a portable power-of-two size (32 / 64 / 128) keeps coalesced
// 32-lane memory accesses while scaling gridX 4-8x, with zero dependence on
// device subgroupSize so SPIR-V disk-cache/bundle keys stay device-portable.
// Stages with dynamicRows (!stage.rowExtents.empty(), ADR-0194) MUST keep a
// row-independent workgroup size so one compiled SPIR-V module stays valid for
// any runtime row count.
constexpr int64_t kSpirvSmallRowWorkgroupSize = 32;

inline StageSchedule spirvStageSchedule(int64_t rows, int64_t lanes, bool dynamicRows,
                                        const ScheduleLimits& baseLimits) {
  ScheduleLimits limits = baseLimits;
  if (lanes == 0 && !dynamicRows && limits.positionsPerProgram == 0 && rows > 0 &&
      limits.preferredWorkgroupSize > kSpirvSmallRowWorkgroupSize) {
    if (rows <= 4096)
      limits.preferredWorkgroupSize = kSpirvSmallRowWorkgroupSize;
    else if (rows <= 8192 && limits.preferredWorkgroupSize > 64)
      limits.preferredWorkgroupSize = 64;
    else if (rows <= 16384 && limits.preferredWorkgroupSize > 128)
      limits.preferredWorkgroupSize = 128;
  }
  return stageSchedule(rows, lanes, limits);
}

inline StageSchedule spirvStageSchedule(int64_t rows, int64_t lanes, bool dynamicRows,
                                        const DeviceProfile& device) {
  return spirvStageSchedule(rows, lanes, dynamicRows, spirvDeviceScheduleLimits(device));
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_STAGE_SCHEDULE_H
