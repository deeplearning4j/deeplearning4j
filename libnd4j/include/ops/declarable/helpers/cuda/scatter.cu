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
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <legacy/NativeOpExecutioner.h>
#include <math/WrappingArithmetic.h>
#include <math/templatemath.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <execution/KernelStatusRecord.h>
#include <ops/declarable/helpers/cuda/gather_index_cast.cuh>
#include <ops/declarable/helpers/scatter.h>
#include <ops/op_types.h>

#include <numeric>
#include <string>
#include <type_traits>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// Host count of out-of-range indices over host-actual indices: the predicate of the CPU helper
// (helpers/cpu/scatter.cpp checkIndices_). x - indices, z - input/output; axis -1 checks index
// component k against z dimension k. It reads the host buffer only, so it never waits on the device
// (INC-ca8e9e89a7d2: the former count kernel + PointersManager::synchronize + D2H was a sync per
// eager call and threw under capture). A device-resident index is checked by the scatter kernels
// instead, which record it (KERNEL_STATUS_SCATTER_INDEX / KERNEL_STATUS_SCATTER_ND_INDEX).
template <typename X>
static LongType checkIndicesOnHost(NDArray &indices, NDArray &output, const int axis) {
  const X *x = indices.bufferAsT<X>();
  const LongType *xShapeInfo = indices.shapeInfo();
  const LongType *zShapeInfo = output.shapeInfo();
  const LongType xRank = shape::rank(xShapeInfo);
  const LongType *xShape = shape::shapeOf(xShapeInfo);
  const LongType *xStride = shape::stride(xShapeInfo);
  const LongType xLen = indices.lengthOf();
  LongType numOfBadIndx = 0;
  LongType xCoords[SD_MAX_RANK];
  for (LongType linearIndex = 0; linearIndex < xLen; ++linearIndex) {
    INDEX2COORDS(linearIndex, xRank, xShape, xCoords);
    LongType xOffset;
    COORDS2INDEX(xRank, xStride, xCoords, xOffset);
    const LongType currentInd = static_cast<LongType>(x[xOffset]);
    const LongType limit = shape::sizeAt(zShapeInfo, axis == -1 ? xCoords[xRank - 1] : axis);
    if (currentInd < 0 || currentInd >= limit) ++numOfBadIndx;
  }
  return numOfBadIndx;
}

///////////////////////////////////////////////////////////////////
LongType checkIndices(LaunchContext *context, NDArray &indices, NDArray &output, const int axis) {
  (void)context;
  if (!indices.isActualOnHostSide() || indices.buffer() == nullptr) {
    THROW_EXCEPTION("checkIndices: the indices are not host-actual; a device-resident index is checked by the "
                    "scatter kernels, which record it in the device's kernel status record");
  }
  BUILD_SINGLE_SELECTOR(indices.dataType(), return checkIndicesOnHost, (indices, output, axis), SD_INTEGER_TYPES);
}

///////////////////////////////////////////////////////////////////
// Updates are read in the output's type (ADR 0128 "Types"; the CPU helpers cast the same way): the
// scatter kernels address y and z as one type. Updates of another type are converted on the op
// stream into a dense C-order temporary of the updates' shape, owned by `manager` (the capture bump
// workspace under CUDA-graph capture, otherwise the stream-ordered pool, released stream-ordered
// after the consuming launch): no host sync, and no NDArray temporary freed under the in-flight
// launch. The device shape info is a constant shape buffer.
//
// scatterUpdatesHostShapeInfo gives the host shape info the kernels' operand will have, so layouts
// can be derived before any device work; scatterResolveDeviceUpdates performs the conversion and
// requires NDArray::prepareSpecialUse on `updates` first.
static const LongType *scatterUpdatesHostShapeInfo(NDArray &updates, const DataType outputType) {
  if (updates.dataType() == outputType) return updates.shapeInfo();
  return ConstantShapeHelper::getInstance()
      .bufferForShapeInfo(outputType, 'c', static_cast<int>(updates.rankOf()),
                          const_cast<LongType *>(shape::shapeOf(updates.shapeInfo())))
      ->primary();
}

static void scatterResolveDeviceUpdates(LaunchContext *context, PointersManager &manager, NDArray &updates,
                                        const DataType outputType, const void *&yBuffer,
                                        const LongType *&yShapeInfo) {
  if (updates.dataType() == outputType) {
    yBuffer = updates.specialBuffer();
    yShapeInfo = updates.specialShapeInfo();
    return;
  }
  ConstantShapeBuffer *converted = ConstantShapeHelper::getInstance().bufferForShapeInfo(
      outputType, 'c', static_cast<int>(updates.rankOf()), const_cast<LongType *>(shape::shapeOf(updates.shapeInfo())));
  void *buffer =
      manager.allocateDevMem(static_cast<size_t>(updates.lengthOf()) * DataTypeUtils::sizeOfElement(outputType));
  // transform::Assign converts element-wise through each operand's own shape and strides, and its
  // launch check is the capture-aware non-blocking one.
  NativeOpExecutioner::execTransformAny(context, transform::Assign, nullptr, updates.shapeInfo(),
                                        updates.specialBuffer(), updates.specialShapeInfo(), nullptr,
                                        converted->primary(), buffer, converted->special(), nullptr, false);
  yBuffer = buffer;
  yShapeInfo = converted->special();
}

///////////////////////////////////////////////////////////////////
// scatterND — cross-backend deterministic contract (identical on CPU / CUDA / Vulkan; see the
// CPU helper for the full statement):
//   * index rows with any coordinate outside [0, z.dim(j)) are skipped;
//   * Add / Subtract: duplicate rows accumulate (every valid contribution applied), per target
//     acc = +0 folded in ascending row order in AccT (AggregateType<Y>), then
//     z = (Y)((AccT)seed + acc) — one rounding, bit-identical across backends;
//   * CopyPws: the highest linear row id u targeting a row wins (last-index-wins);
//   * `lock` has no semantic effect.
//
// CUDA realization (no atomics on the data, no host sync, all launches stream-ordered). Keys are
// key[u] = targetRow * U + u (skipped rows / padding = int64 max), padded to L = 2^ceil(log2 U):
//   single launch (L <= the device-derived block-local chunk, see scatterKeyChunk), every mode:
//               each block builds and bitonic-sorts the L keys in shared memory, then grid-strides
//               over U*S (sorted position, slice element): accumulate -> a group's first position
//               folds the group in row order in AccT and stores once; assign -> a group's last
//               position (its highest row id) copies its row;
//   accumulate, larger L: key pass -> bitonic sort with every distance below the chunk fused into
//               block-local launches (scatterSortKeysCuda) -> the same per-item fold.
//               Groups and slice elements are parallel; the per-group fold is the inherently
//               ordered chain of a non-associative row-order IEEE sum;
//   assign, larger L: pass 1 grid-strides over U rows and publishes winner[targetRow] = max(u + 1)
//               with a 64-bit atomicMax; pass 2 grid-strides over U*S and only the winning row
//               writes. Both passes are stream-ordered, so the result is independent of scheduling.
//
// Resolves index row `row`: base offsets of that row into y and z, plus the C-order linear id of
// the targeted z row (over z dims [0, D)). Returns false when any coordinate is out of bounds.
// With `status` (checkIndices) the first out-of-range coordinate is also recorded
// (KERNEL_STATUS_SCATTER_ND_INDEX: the coordinate and its output dimension; the first claim wins).
template <typename X>
SD_DEVICE SD_INLINE bool scatterNdResolveRow(const X *x, const LongType *xShapeInfo, const LongType *yShapeInfo,
                                             const LongType *zShapeInfo, const LongType row, LongType &yRowOffset,
                                             LongType &zRowOffset, LongType &targetRow, int32_t *status) {
  const LongType xRank = shape::rank(xShapeInfo);
  const LongType prefixRank = xRank - 1;
  const LongType *xShape = shape::shapeOf(xShapeInfo);
  const LongType *xStride = shape::stride(xShapeInfo);
  const LongType *yStride = shape::stride(yShapeInfo);
  const LongType *zShape = shape::shapeOf(zShapeInfo);
  const LongType *zStride = shape::stride(zShapeInfo);
  const LongType depth = xShape[prefixRank];

  LongType xCoords[SD_MAX_RANK];
  INDEX2COORDS(row, prefixRank, xShape, xCoords);
  COORDS2INDEX(prefixRank, yStride, xCoords, yRowOffset);
  zRowOffset = 0;
  targetRow = 0;
  for (LongType j = 0; j < depth; ++j) {
    xCoords[prefixRank] = j;
    LongType xOffset;
    COORDS2INDEX(xRank, xStride, xCoords, xOffset);
    const LongType target = static_cast<LongType>(x[xOffset]);
    if (target < 0 || target >= zShape[j]) {
      if (status != nullptr) recordKernelStatus(status, KERNEL_STATUS_SCATTER_ND_INDEX, target, zShape[j]);
      return false;
    }
    zRowOffset += target * zStride[j];
    targetRow = targetRow * zShape[j] + target;
  }
  return true;
}

// Offsets of slice element `element` (C-order over z dims [D, zRank)) inside a y row and a z row.
SD_DEVICE SD_INLINE void scatterNdResolveElement(const LongType *xShapeInfo, const LongType *yShapeInfo,
                                                 const LongType *zShapeInfo, const LongType element,
                                                 LongType &ySliceOffset, LongType &zSliceOffset) {
  const LongType prefixRank = shape::rank(xShapeInfo) - 1;
  const LongType depth = shape::shapeOf(xShapeInfo)[prefixRank];
  const LongType sliceRank = shape::rank(zShapeInfo) - depth;
  const LongType *zSliceShape = shape::shapeOf(zShapeInfo) + depth;
  LongType sliceCoords[SD_MAX_RANK];
  INDEX2COORDS(element, sliceRank, zSliceShape, sliceCoords);
  COORDS2INDEX(sliceRank, shape::stride(zShapeInfo) + depth, sliceCoords, zSliceOffset);
  COORDS2INDEX(sliceRank, shape::stride(yShapeInfo) + prefixRank, sliceCoords, ySliceOffset);
}

// Grouping key of a skipped (out-of-range) row and of the power-of-two padding: sorts last.
static constexpr LongType kScatterNdNoKey = 0x7fffffffffffffffLL;

// Grouping key of index row i: targetRow * U + i for a valid row, kScatterNdNoKey for a skipped
// row and for the padding [U, keyLen). Keys are unique, so sorting them groups the rows by target
// with ascending i inside each group.
template <typename X>
SD_DEVICE SD_INLINE LongType scatterNDRowKey(const X *x, const LongType *xShapeInfo, const LongType *yShapeInfo,
                                             const LongType *zShapeInfo, const LongType i, const LongType numRows,
                                             int32_t *status) {
  LongType yRowOffset, zRowOffset, targetRow;
  if (i < numRows &&
      scatterNdResolveRow<X>(x, xShapeInfo, yShapeInfo, zShapeInfo, i, yRowOffset, zRowOffset, targetRow, status))
    return targetRow * numRows + i;
  return kScatterNdNoKey;
}

// Add / Subtract pass 1 (large path): every key slot [0, keyLen).
template <typename X>
SD_KERNEL static void scatterNDKeyCuda(const void *vx, const LongType *xShapeInfo, const LongType *yShapeInfo,
                                       const LongType *zShapeInfo, LongType *keys, const LongType numRows,
                                       const LongType keyLen, int32_t *status) {
  const auto x = reinterpret_cast<const X *>(vx);
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < keyLen;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    keys[i] = scatterNDRowKey<X>(x, xShapeInfo, yShapeInfo, zShapeInfo, i, numRows, status);
  }
}

// ── Bitonic key sort (scatterND and scatter) ─────────────────────────────────────────────────
// The ascending bitonic network over keyLen (a power of two) keys: stage k = 2, 4, .., keyLen,
// distances j = k / 2, .., 1. Thread t of a step owns the pair (lo, lo + j), lo = t with a zero
// bit inserted at log2(j); the pair sorts ascending iff (lo & k) == 0. `base` is the global
// position of keys[0], so a block-local slice of the network makes exactly the global network's
// decisions. Every executed schedule below runs the same compare-exchanges in the same step
// order, so every path yields the same (unique-key, hence total) order.
SD_DEVICE SD_INLINE void scatterKeyCompareExchange(LongType *keys, const LongType base, const LongType t,
                                                   const LongType j, const LongType k) {
  const LongType lo = ((t & ~(j - 1)) << 1) | (t & (j - 1));
  const LongType hi = lo + j;
  const LongType a = keys[lo];
  const LongType b = keys[hi];
  const bool ascending = ((base + lo) & k) == 0;
  if ((a > b) == ascending) {
    keys[lo] = b;
    keys[hi] = a;
  }
}

// One global step (stage k, distance j) over keys in global memory. Large path only, and only
// for distances j >= the block-local chunk (smaller distances never leave a chunk).
SD_KERNEL static void scatterNDKeySortStepCuda(LongType *keys, const LongType pairs, const LongType j,
                                               const LongType k) {
  for (LongType t = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; t < pairs;
       t += static_cast<LongType>(gridDim.x) * blockDim.x) {
    scatterKeyCompareExchange(keys, 0, t, j, k);
  }
}

// Block-cooperative steps j = jStart, jStart / 2, .., 1 of stage k over the `len` keys of this
// block's shared-memory slice. Every thread of the block reaches every barrier.
SD_DEVICE static void scatterKeyLocalSteps(LongType *keys, const LongType len, const LongType base,
                                           const LongType k, const LongType jStart) {
  const LongType pairs = len >> 1;
  for (LongType j = jStart; j > 0; j >>= 1) {
    for (LongType t = threadIdx.x; t < pairs; t += blockDim.x) scatterKeyCompareExchange(keys, base, t, j, k);
    __syncthreads();
  }
}

// Large path, one launch: every stage k <= chunk, fused, on each chunk-aligned slice.
SD_KERNEL static void scatterKeySortChunksCuda(LongType *keys, const LongType keyLen, const LongType chunk) {
  extern __shared__ unsigned char shmem[];
  auto local = reinterpret_cast<LongType *>(shmem);
  for (LongType base = static_cast<LongType>(blockIdx.x) * chunk; base < keyLen;
       base += static_cast<LongType>(gridDim.x) * chunk) {
    for (LongType i = threadIdx.x; i < chunk; i += blockDim.x) local[i] = keys[base + i];
    __syncthreads();
    for (LongType k = 2; k <= chunk; k <<= 1) scatterKeyLocalSteps(local, chunk, base, k, k >> 1);
    for (LongType i = threadIdx.x; i < chunk; i += blockDim.x) keys[base + i] = local[i];
    __syncthreads();
  }
}

// Large path, one launch per stage k > chunk: that stage's distances j < chunk, fused.
SD_KERNEL static void scatterKeyMergeChunksCuda(LongType *keys, const LongType keyLen, const LongType chunk,
                                                const LongType k) {
  extern __shared__ unsigned char shmem[];
  auto local = reinterpret_cast<LongType *>(shmem);
  for (LongType base = static_cast<LongType>(blockIdx.x) * chunk; base < keyLen;
       base += static_cast<LongType>(gridDim.x) * chunk) {
    for (LongType i = threadIdx.x; i < chunk; i += blockDim.x) local[i] = keys[base + i];
    __syncthreads();
    scatterKeyLocalSteps(local, chunk, base, k, chunk >> 1);
    for (LongType i = threadIdx.x; i < chunk; i += blockDim.x) keys[base + i] = local[i];
    __syncthreads();
  }
}

// Block-local sort chunk, from the device's limits: the largest power of two C whose keys fit the
// per-block shared memory with C / 2 <= the per-block thread limit (one compare-exchange per
// thread per step). Rows that pad to <= C keys take the single-launch path; larger key arrays
// fuse every distance below C into block-local launches.
static LongType scatterKeyChunk(LaunchContext *context) {
  int maxThreads = 0;
  int maxShared = 0;
  const int device = context->getDeviceID();
  if (cudaDeviceGetAttribute(&maxThreads, cudaDevAttrMaxThreadsPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlock, device) != cudaSuccess) {
    THROW_EXCEPTION("scatter: cannot query the device's per-block thread and shared-memory limits");
  }
  const LongType byThreads = 2 * static_cast<LongType>(maxThreads);
  const LongType byShared = static_cast<LongType>(maxShared) / static_cast<LongType>(sizeof(LongType));
  const LongType bound = byThreads < byShared ? byThreads : byShared;
  if (bound < 2) THROW_EXCEPTION("scatter: the device's per-block limits cannot hold a two-key sort");
  LongType chunk = 2;
  while (chunk <= bound / 2) chunk <<= 1;
  return chunk;
}

// Sorts keys[0, keyLen) ascending, keyLen a power of two > chunk: one launch fuses every stage
// k <= chunk; each larger stage runs its distances j >= chunk as global passes and the rest as
// one fused block-local launch. Launches = 1 + sum over k > chunk of (log2(k / chunk) + 1),
// against log2(L)(log2(L)+1)/2 for one launch per step.
static void scatterSortKeysCuda(cudaStream_t *stream, const char *launchKey, LongType *keys, const LongType keyLen,
                                const LongType chunk) {
  const LongType chunks = keyLen / chunk;
  const LongType pairs = keyLen / 2;
  const dim3 passDims = getGridStrideLaunchDims(launchKey, pairs);
  const LongType gridCap = static_cast<LongType>(getLaunchDims(launchKey).x);
  const unsigned int blocks = static_cast<unsigned int>(chunks < gridCap ? chunks : gridCap);
  const unsigned int threads = static_cast<unsigned int>(chunk / 2);
  const size_t shared = static_cast<size_t>(chunk) * sizeof(LongType);
  scatterKeySortChunksCuda<<<blocks, threads, shared, *stream>>>(keys, keyLen, chunk);
  for (LongType k = chunk << 1; k <= keyLen; k <<= 1) {
    for (LongType j = k >> 1; j >= chunk; j >>= 1) {
      scatterNDKeySortStepCuda<<<passDims.x, passDims.y, passDims.z, *stream>>>(keys, pairs, j, k);
    }
    scatterKeyMergeChunksCuda<<<blocks, threads, shared, *stream>>>(keys, keyLen, chunk, k);
  }
}

// Add / Subtract fold of item (sorted position, slice element). Only the first position of each
// target group works: it folds the group's updates in ascending row order in AccT (float for
// half/bfloat16, Y otherwise), adds the fold to the seed held in z, and rounds ONCE. This is the
// CPU helper's exact arithmetic, so CPU / CUDA / Vulkan agree bit for bit. Groups and slice
// elements run in parallel; the fold inside a group is the only ordered chain (IEEE addition is
// not associative, so a row-order sum cannot be split without changing its bits).
template <typename Y>
SD_DEVICE SD_INLINE void scatterNDFoldAt(const bool subtract, const LongType *xShapeInfo, const Y *y,
                                         const LongType *yShapeInfo, Y *z, const LongType *zShapeInfo,
                                         const LongType *keys, const LongType numRows, const LongType sliceLen,
                                         const LongType item) {
  // AggregateType<Y> in its wrapping arithmetic: an integer fold wraps in the unsigned twin, never as a signed overflow.
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Y>::type>;
  const LongType pos = item / sliceLen;
  const LongType element = item - pos * sliceLen;
  const LongType key = keys[pos];
  if (key == kScatterNdNoKey) return;
  const LongType target = key / numRows;
  // Keys ascend and the no-key sentinel sorts last, so keys[pos - 1] is a real key.
  if (pos > 0 && keys[pos - 1] / numRows == target) return;

  const LongType prefixRank = shape::rank(xShapeInfo) - 1;
  const LongType *xShape = shape::shapeOf(xShapeInfo);
  const LongType depth = xShape[prefixRank];
  const LongType *yStride = shape::stride(yShapeInfo);
  LongType coords[SD_MAX_RANK];
  LongType zRowOffset;
  INDEX2COORDS(target, depth, shape::shapeOf(zShapeInfo), coords);
  COORDS2INDEX(depth, shape::stride(zShapeInfo), coords, zRowOffset);
  LongType ySliceOffset, zSliceOffset;
  scatterNdResolveElement(xShapeInfo, yShapeInfo, zShapeInfo, element, ySliceOffset, zSliceOffset);

  AccT acc = static_cast<AccT>(0);
  for (LongType q = pos; q < numRows; ++q) {
    const LongType k = keys[q];
    if (k == kScatterNdNoKey || k / numRows != target) break;
    LongType yRowOffset;
    INDEX2COORDS(k - target * numRows, prefixRank, xShape, coords);
    COORDS2INDEX(prefixRank, yStride, coords, yRowOffset);
    const AccT update = static_cast<AccT>(y[yRowOffset + ySliceOffset]);
    acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
  }
  Y &out = z[zRowOffset + zSliceOffset];
  out = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(out) + acc));
}

// CopyPws over sorted keys (single-launch path): the LAST position of each target group holds the
// group's highest row id, which is the one that wins.
template <typename Y>
SD_DEVICE SD_INLINE void scatterNDAssignSortedAt(const LongType *xShapeInfo, const Y *y, const LongType *yShapeInfo,
                                                 Y *z, const LongType *zShapeInfo, const LongType *keys,
                                                 const LongType numRows, const LongType sliceLen,
                                                 const LongType item) {
  const LongType pos = item / sliceLen;
  const LongType element = item - pos * sliceLen;
  const LongType key = keys[pos];
  if (key == kScatterNdNoKey) return;
  const LongType target = key / numRows;
  const LongType next = pos + 1 < numRows ? keys[pos + 1] : kScatterNdNoKey;
  if (next != kScatterNdNoKey && next / numRows == target) return;

  const LongType prefixRank = shape::rank(xShapeInfo) - 1;
  const LongType *xShape = shape::shapeOf(xShapeInfo);
  const LongType depth = xShape[prefixRank];
  LongType coords[SD_MAX_RANK];
  LongType zRowOffset, yRowOffset;
  INDEX2COORDS(target, depth, shape::shapeOf(zShapeInfo), coords);
  COORDS2INDEX(depth, shape::stride(zShapeInfo), coords, zRowOffset);
  INDEX2COORDS(key - target * numRows, prefixRank, xShape, coords);
  COORDS2INDEX(prefixRank, shape::stride(yShapeInfo), coords, yRowOffset);
  LongType ySliceOffset, zSliceOffset;
  scatterNdResolveElement(xShapeInfo, yShapeInfo, zShapeInfo, element, ySliceOffset, zSliceOffset);
  z[zRowOffset + zSliceOffset] = y[yRowOffset + ySliceOffset];
}

// Add / Subtract pass 3 (large path): one thread per (sorted position, slice element).
template <typename Y>
SD_KERNEL static void scatterNDSegmentReduceCuda(const bool subtract, const LongType *xShapeInfo, const void *vy,
                                                 const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo,
                                                 const LongType *keys, const LongType numRows,
                                                 const LongType sliceLen) {
  const auto y = reinterpret_cast<const Y *>(vy);
  auto z = reinterpret_cast<Y *>(vz);
  const LongType work = numRows * sliceLen;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < work;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    scatterNDFoldAt<Y>(subtract, xShapeInfo, y, yShapeInfo, z, zShapeInfo, keys, numRows, sliceLen, i);
  }
}

// Single-launch path (keyLen <= the block-local chunk), every mode: each block builds the U keys in
// shared memory, sorts them with the same network, then grid-strides over (sorted position, slice
// element) with the large path's exact per-item arithmetic. The redundant per-block key build and
// sort are keyLen * D index reads and log2(L)(log2(L)+1)/2 shared-memory steps, replacing that many
// launches plus the key/fold launches (and, for scatter_nd_update, the winner memset + 2 launches).
template <typename X, typename Y>
SD_KERNEL static void scatterNDFusedCuda(const int opCode, const void *vx, const LongType *xShapeInfo, const void *vy,
                                         const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo,
                                         const LongType numRows, const LongType keyLen, const LongType sliceLen,
                                         int32_t *status) {
  extern __shared__ unsigned char shmem[];
  auto keys = reinterpret_cast<LongType *>(shmem);
  const auto x = reinterpret_cast<const X *>(vx);
  const auto y = reinterpret_cast<const Y *>(vy);
  auto z = reinterpret_cast<Y *>(vz);
  for (LongType i = threadIdx.x; i < keyLen; i += blockDim.x) {
    keys[i] = scatterNDRowKey<X>(x, xShapeInfo, yShapeInfo, zShapeInfo, i, numRows, status);
  }
  __syncthreads();
  for (LongType k = 2; k <= keyLen; k <<= 1) scatterKeyLocalSteps(keys, keyLen, 0, k, k >> 1);
  const LongType work = numRows * sliceLen;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < work;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    if (opCode == pairwise::CopyPws) {
      scatterNDAssignSortedAt<Y>(xShapeInfo, y, yShapeInfo, z, zShapeInfo, keys, numRows, sliceLen, i);
    } else {
      scatterNDFoldAt<Y>(opCode == pairwise::Subtract, xShapeInfo, y, yShapeInfo, z, zShapeInfo, keys, numRows,
                         sliceLen, i);
    }
  }
}

// CopyPws pass 1: winner[targetRow] = max over valid rows u targeting it of (u + 1); 0 = untouched.
template <typename X>
SD_KERNEL static void scatterNDWinnerCuda(const void *vx, const LongType *xShapeInfo, const LongType *yShapeInfo,
                                          const LongType *zShapeInfo, unsigned long long *winner,
                                          const LongType numRows, int32_t *status) {
  const auto x = reinterpret_cast<const X *>(vx);
  for (LongType row = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; row < numRows;
       row += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType yRowOffset, zRowOffset, targetRow;
    if (!scatterNdResolveRow<X>(x, xShapeInfo, yShapeInfo, zShapeInfo, row, yRowOffset, zRowOffset, targetRow,
                                status))
      continue;
    atomicMax(&winner[targetRow], static_cast<unsigned long long>(row + 1));
  }
}

// CopyPws pass 2: only the winning row writes each slice element of its target row.
template <typename X, typename Y>
SD_KERNEL static void scatterNDAssignCuda(const void *vx, const LongType *xShapeInfo, const void *vy,
                                          const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo,
                                          const unsigned long long *winner, const LongType numRows,
                                          const LongType sliceLen) {
  const auto x = reinterpret_cast<const X *>(vx);
  const auto y = reinterpret_cast<const Y *>(vy);
  auto z = reinterpret_cast<Y *>(vz);
  const LongType work = numRows * sliceLen;

  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < work;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType row = i / sliceLen;
    const LongType element = i - row * sliceLen;
    LongType yRowOffset, zRowOffset, targetRow;
    // The winner pass already recorded an out-of-range row.
    if (!scatterNdResolveRow<X>(x, xShapeInfo, yShapeInfo, zShapeInfo, row, yRowOffset, zRowOffset, targetRow,
                                nullptr))
      continue;
    if (winner[targetRow] != static_cast<unsigned long long>(row + 1)) continue;
    LongType ySliceOffset, zSliceOffset;
    scatterNdResolveElement(xShapeInfo, yShapeInfo, zShapeInfo, element, ySliceOffset, zSliceOffset);
    z[zRowOffset + zSliceOffset] = y[yRowOffset + ySliceOffset];
  }
}

///////////////////////////////////////////////////////////////////
// Dispatches the single-launch fused path, the scatter_nd_update winner-table path, or the
// bitonic key-sort + segment-reduce path (see the contract comment above).
template <typename X, typename Y>
static void scatterNDCudaLauncher(cudaStream_t *stream, const int opCode, const void *vx,
                                  const LongType *xShapeInfo, const void *vy, const LongType *yShapeInfo, void *vz,
                                  const LongType *zShapeInfo, unsigned long long *winner, LongType *keys,
                                  const LongType keyLen, const bool fused, const LongType chunk,
                                  const LongType numRows, const LongType sliceLen, int32_t *status) {
  const LongType work = numRows * sliceLen;
  if (fused) {
    const dim3 dims = getGridStrideLaunchDims("scatter_nd", work);
    scatterNDFusedCuda<X, Y><<<dims.x, dims.y, static_cast<size_t>(keyLen) * sizeof(LongType), *stream>>>(
        opCode, vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo, numRows, keyLen, sliceLen, status);
  } else if (opCode == pairwise::CopyPws) {
    const dim3 rowDims = getGridStrideLaunchDims("scatter_nd", numRows);
    scatterNDWinnerCuda<X><<<rowDims.x, rowDims.y, rowDims.z, *stream>>>(vx, xShapeInfo, yShapeInfo, zShapeInfo,
                                                                         winner, numRows, status);
    const dim3 dims = getGridStrideLaunchDims("scatter_nd", work);
    scatterNDAssignCuda<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo,
                                                                   winner, numRows, sliceLen);
  } else {
    // Group rows by target (keys + bitonic sort, all stream-ordered), then the ordered AccT
    // segment fold. keyLen is numRows rounded up to a power of two.
    const dim3 keyDims = getGridStrideLaunchDims("scatter_nd", keyLen);
    scatterNDKeyCuda<X><<<keyDims.x, keyDims.y, keyDims.z, *stream>>>(vx, xShapeInfo, yShapeInfo, zShapeInfo, keys,
                                                                      numRows, keyLen, status);
    scatterSortKeysCuda(stream, "scatter_nd", keys, keyLen, chunk);
    const dim3 dims = getGridStrideLaunchDims("scatter_nd", work);
    scatterNDSegmentReduceCuda<Y><<<dims.x, dims.y, dims.z, *stream>>>(
        opCode == pairwise::Subtract, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo, keys, numRows, sliceLen);
  }
  // capture-aware sticky launch-error check (checkErrorCode would synchronize the stream)
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("scatterNDCuda failed");
  }
}

///////////////////////////////////////////////////////////////////
void scatterND(LaunchContext *context, pairwise::Ops op, NDArray &indices, NDArray &updates, NDArray &output,
               const bool lock, const bool checkIndices) {
  if (op != pairwise::Add && op != pairwise::Subtract && op != pairwise::CopyPws)
    THROW_EXCEPTION("scatterND: only Add (scatter_nd/scatter_nd_add), Subtract (scatter_nd_sub) and CopyPws "
                    "(scatter_nd_update) have a defined cross-backend contract");
  if (indices.rankOf() < 1) THROW_EXCEPTION("scatterND: indices must have rank >= 1");
  const LongType depth = indices.sizeAt(-1);
  if (depth > output.rankOf()) THROW_EXCEPTION("scatterND: indices.sizeAt(-1) must not exceed output rank");
  if (updates.rankOf() != indices.rankOf() - 1 + output.rankOf() - depth)
    THROW_EXCEPTION("scatterND: updates rank must equal indices.rank - 1 + output.rank - indices.sizeAt(-1)");
  if (output.isEmpty() || updates.isEmpty()) return;

  // Host-side extents (host shapeInfo; the kernels read the device shapeInfo).
  LongType numRows = 1;
  for (LongType d = 0; d < indices.rankOf() - 1; ++d) numRows *= indices.sizeAt(d);
  LongType sliceLen = 1;
  for (LongType d = depth; d < output.rankOf(); ++d) sliceLen *= output.sizeAt(d);
  LongType targetRows = 1;
  for (LongType d = 0; d < depth; ++d) targetRows *= output.sizeAt(d);
  if (numRows == 0 || sliceLen == 0) return;

  PointersManager manager(context, "scatterND");
  // checkIndices arms the kernels with the device's record whatever the indices' residency, so a
  // kernel captured over host-actual indices still records a device-written out-of-range coordinate
  // on a later replay. The record exists from the device's first LaunchContext::defaultContext(), so
  // this allocates nothing (and never under capture). Host-actual indices were checked by the
  // generic op over the same values: nothing to publish for them.
  int32_t *status = checkIndices ? kernelStatusDeviceWords(context) : nullptr;
  const bool indicesHostChecked = indices.isActualOnHostSide();
  // output is READ as well as written: Add/Sub seed from z (scatterNDFoldAt), CopyPws writes only the targeted
  // elements (scatterNDAssignSortedAt / the winner path), and an in-place call aliases z with ref. In the read list
  // so prepareSpecialUse syncs a host-newer copy before the kernels (INC-931a19d023c4).
  NDArray::prepareSpecialUse({&output}, {&updates, &indices, &output});

  // Indices: INT32/INT64 in place; any other integer dtype is widened on-stream into a dense INT64
  // temporary owned by `manager` (no sync, no host copy) — same path as gather / gather_bp.
  const void *xBuffer = nullptr;
  const LongType *xShapeInfo = nullptr;
  DataType xType = INT64;
  gatherResolveDeviceIndices(context, manager, &indices, xBuffer, xShapeInfo, xType, "scatterND");
  // Updates in output's type (scatterResolveDeviceUpdates), as the CPU helper reads them.
  const void *yBuffer = nullptr;
  const LongType *yShapeInfo = nullptr;
  scatterResolveDeviceUpdates(context, manager, updates, output.dataType(), yBuffer, yShapeInfo);

  cudaStream_t *stream = context->getCudaStream();
  LongType keyLen = 1;
  while (keyLen < numRows) keyLen <<= 1;
  // Grouping keys (targetRow * U + u) must stay below the no-key sentinel.
  const bool keysFit = targetRows <= (kScatterNdNoKey - 1) / numRows;
  // Single launch when the padded keys fit one block's shared-memory sort (device-derived bound);
  // scatter_nd_update past that bound keeps its key-free winner path.
  const LongType chunk = scatterKeyChunk(context);
  const bool fused = keyLen <= chunk && keysFit;
  unsigned long long *winner = nullptr;
  LongType *keys = nullptr;
  if (!fused && op == pairwise::CopyPws) {
    const size_t winnerBytes = static_cast<size_t>(targetRows) * sizeof(unsigned long long);
    winner = reinterpret_cast<unsigned long long *>(manager.allocateDevMem(winnerBytes));
    const cudaError_t memsetStatus = sd::memory::CudaMemoryPool::memsetAsync(winner, 0, winnerBytes, *stream);
    if (memsetStatus != cudaSuccess) {
      std::string error = "scatterND: zeroing the winner table failed: ";
      error += cudaGetErrorString(memsetStatus);
      THROW_EXCEPTION(error.c_str());
    }
  } else if (!fused) {
    if (!keysFit) THROW_EXCEPTION("scatterND: (output target rows) x (index rows) exceeds the int64 key range");
    // Every slot is written by scatterNDKeyCuda (no memset needed).
    keys = reinterpret_cast<LongType *>(manager.allocateDevMem(static_cast<size_t>(keyLen) * sizeof(LongType)));
  }

  BUILD_DOUBLE_SELECTOR(xType, output.dataType(), scatterNDCudaLauncher,
                        (stream, op, xBuffer, xShapeInfo, yBuffer, yShapeInfo, output.specialBuffer(),
                         output.specialShapeInfo(), winner, keys, keyLen, fused, chunk, numRows, sliceLen, status),
                        SD_INDEXING_TYPES, SD_NUMERIC_TYPES);
  NDArray::registerSpecialUse({&output}, {&updates, &indices});
  // No host wait: a recorded coordinate reaches the host mirror asynchronously. publishKernelStatus
  // skips itself under capture; a replay publishes at the plan exit.
  if (status != nullptr && !indicesHostChecked) publishKernelStatus(context, static_cast<void *>(stream));
  // `manager` releases the widened indices / converted updates / winner table / keys stream-ordered
  // after the launches.
}

///////////////////////////////////////////////////////////////////
// scatter (scatter_add / _sub / _mul / _div / _max / _min / _upd) — deterministic contract, identical
// to the CPU helper: row i (linear over the indices) applies `op` to the output slice its index
// names, and rows sharing an index apply in ascending i. Add / Subtract fold two or more rows
// sharing a destination in AccT and round to storage once (scatterApplyAt); a single row and every
// other op apply with one rounding per step in Y. `lock` carries no semantics; both settings run
// the same schedule. Updates of another type are read in output's type (scatterResolveDeviceUpdates).
//
// CUDA realization (no atomics, no host sync, all launches stream-ordered): key[i] = index * U + i
// (an index outside the output's first dimension and the power-of-two padding get the sentinel),
// the same bitonic key sort scatterND uses, then one thread per (sorted position, slice element)
// where only a group's first position works and applies the group's rows in row order. As in
// scatterND, keys that pad to <= the device-derived block-local chunk run as ONE launch (per-block
// shared-memory key build + sort + apply); larger key arrays fuse every sort distance below the
// chunk into block-local launches (scatterSortKeysCuda).
// Groups and slice elements are parallel; the per-group chain is the ordered sequence of IEEE
// steps, which cannot be reassociated without changing its bits.
//
// Element layout: the 1-D case (x, y, z all vectors or scalars) addresses y[i * yStride],
// x[xySameStride ? i * yStride : i * xStride] and z[x * zStride]. Otherwise, as the CPU helper's
// sub-array views: R = 1 when the output and updates ranks agree and the indices are a vector,
// else R = indices rank; row i is y's sub-array at C-order position i over y dims [0, R), its
// index is the indices' C-order element i, and y coordinates [row coords.., slice coords..] map
// to z coordinates [index, slice coords..].
struct ScatterLayout {
  bool is1D;
  bool xySameStride;
  LongType xStride1D, yStride1D, zStride1D;
  LongType rowRank;
  LongType numRows, sliceLen, targetRows;
};

// Integer Add / Subtract / Multiply / ReverseSubtract run in AggregateType<Y>'s wrapping arithmetic
// (math/WrappingArithmetic.h) and narrow to Y once, as the CPU helper's applyScatterUpdate: a signed sum, difference or
// product may overflow, and a 16-bit product promotes to int, where UINT16 * UINT16 overflows. Float and bool
// arithmetic is unchanged.
template <typename Y>
SD_DEVICE SD_INLINE void scatterApplyOp(const int opCode, Y &z, const Y y) {
  using Wrapping = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Y>::type>;
  constexpr bool wraps = std::is_integral<Y>::value && !std::is_same<Y, bool>::value;
  switch (opCode) {
    case pairwise::Add:
      if constexpr (wraps)
        z = static_cast<Y>(static_cast<Wrapping>(z) + static_cast<Wrapping>(y));
      else
        z += y;
      break;
    case pairwise::Subtract:
      if constexpr (wraps)
        z = static_cast<Y>(static_cast<Wrapping>(z) - static_cast<Wrapping>(y));
      else
        z -= y;
      break;
    case pairwise::Multiply:
      if constexpr (wraps)
        z = static_cast<Y>(static_cast<Wrapping>(z) * static_cast<Wrapping>(y));
      else
        z *= y;
      break;
    // A quotient goes through sd_quotient (integral x / 0 = 0, MIN / -1 = MIN), never a raw /.
    case pairwise::Divide:
      z = sd::math::sd_quotient<Y>(z, y);
      break;
    case pairwise::ReverseSubtract:
      if constexpr (wraps)
        z = static_cast<Y>(static_cast<Wrapping>(y) - static_cast<Wrapping>(z));
      else
        z = y - z;
      break;
    case pairwise::ReverseDivide:
      z = sd::math::sd_quotient<Y>(y, z);
      break;
    case pairwise::CopyPws:
      z = y;
      break;
    // sd_max / sd_min's exact forms (the CPU helper's MaxPairwise / MinPairwise), so a NaN on
    // either side resolves identically on every backend: a false comparison keeps y.
    case pairwise::MaxPairwise:
      z = z > y ? z : y;
      break;
    case pairwise::MinPairwise:
      z = z < y ? z : y;
      break;
    default:
      break;
  }
}

// Index value of row i (linear over the indices) and the y/z offsets of slice element `element`.
template <typename X>
SD_DEVICE SD_INLINE LongType scatterRowIndex(const X *x, const LongType *xShapeInfo, const ScatterLayout layout,
                                             const LongType i) {
  if (layout.is1D) {
    return static_cast<LongType>(x[layout.xySameStride ? i * layout.yStride1D : i * layout.xStride1D]);
  }
  LongType xCoords[SD_MAX_RANK];
  INDEX2COORDS(i, shape::rank(xShapeInfo), shape::shapeOf(xShapeInfo), xCoords);
  LongType xOffset;
  COORDS2INDEX(shape::rank(xShapeInfo), shape::stride(xShapeInfo), xCoords, xOffset);
  return static_cast<LongType>(x[xOffset]);
}

SD_DEVICE SD_INLINE void scatterElementOffsets(const LongType *xShapeInfo, const LongType *yShapeInfo,
                                               const LongType *zShapeInfo, const ScatterLayout layout,
                                               const LongType i, const LongType target, const LongType element,
                                               LongType &yOffset, LongType &zOffset) {
  if (layout.is1D) {
    yOffset = i * layout.yStride1D;
    zOffset = target * layout.zStride1D;
    return;
  }
  const LongType rowRank = layout.rowRank;
  const LongType yRank = shape::rank(yShapeInfo);
  const LongType zRank = shape::rank(zShapeInfo);
  const LongType sliceRank = yRank - rowRank;
  LongType yCoords[SD_MAX_RANK];
  LongType zCoords[SD_MAX_RANK];
  INDEX2COORDS(i, rowRank, shape::shapeOf(yShapeInfo), yCoords);
  if (sliceRank > 0) INDEX2COORDS(element, sliceRank, shape::shapeOf(yShapeInfo) + rowRank, yCoords + rowRank);
  zCoords[0] = target;
  for (LongType j = 0; j < sliceRank; ++j) zCoords[j + 1] = yCoords[rowRank + j];
  COORDS2INDEX(yRank, shape::stride(yShapeInfo), yCoords, yOffset);
  COORDS2INDEX(zRank, shape::stride(zShapeInfo), zCoords, zOffset);
}

// Key of row i: index * U + i for a row whose index is inside the output's first dimension (the
// 1-D case: the output length); the sentinel for any other row and for the padding [U, keyLen).
// With `status` (checkIndices) an out-of-range index is also recorded (KERNEL_STATUS_SCATTER_INDEX:
// the index and targetRows; the first claim wins).
template <typename X>
SD_DEVICE SD_INLINE LongType scatterRowKey(const X *x, const LongType *xShapeInfo, const ScatterLayout &layout,
                                           const LongType i, int32_t *status) {
  if (i < layout.numRows) {
    const LongType index = scatterRowIndex<X>(x, xShapeInfo, layout, i);
    if (index >= 0 && index < layout.targetRows) return index * layout.numRows + i;
    if (status != nullptr) recordKernelStatus(status, KERNEL_STATUS_SCATTER_INDEX, index, layout.targetRows);
  }
  return kScatterNdNoKey;
}

// Pass 1 (large path): every key slot [0, keyLen).
template <typename X>
SD_KERNEL static void scatterKeyCuda(const void *vx, const LongType *xShapeInfo, const ScatterLayout layout,
                                     LongType *keys, const LongType keyLen, int32_t *status) {
  const auto x = reinterpret_cast<const X *>(vx);
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < keyLen;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    keys[i] = scatterRowKey<X>(x, xShapeInfo, layout, i, status);
  }
}

// Item (sorted position, slice element): a group's first sorted position applies every row of the
// group in ascending row order. Add / Subtract with two or more rows fold them in
// AccT = AggregateType<Y> (float for half/bfloat16, Y otherwise) from +0 and round to storage ONCE:
// z = (Y)((AccT)z + acc), the CPU helper's and scatterND's accumulation contract (a HALF 2048 + 1 + 1
// gives 2050). A single row, and every other op, applies directly with one rounding per step in Y.
// Keys are sorted, so the group's rows occupy positions [pos, pos + n) and n > 1 iff the next
// position holds the same target; valid keys never pass position numRows - 1.
template <typename Y>
SD_DEVICE SD_INLINE void scatterApplyAt(const int opCode, const LongType *xShapeInfo, const Y *y,
                                        const LongType *yShapeInfo, Y *z, const LongType *zShapeInfo,
                                        const ScatterLayout &layout, const LongType *keys, const LongType item) {
  const LongType numRows = layout.numRows;
  const LongType sliceLen = layout.sliceLen;
  const LongType pos = item / sliceLen;
  const LongType element = item - pos * sliceLen;
  const LongType key = keys[pos];
  if (key == kScatterNdNoKey) return;
  const LongType target = key / numRows;
  if (pos > 0 && keys[pos - 1] / numRows == target) return;
  LongType yOffset, zOffset;
  scatterElementOffsets(xShapeInfo, yShapeInfo, zShapeInfo, layout, key - target * numRows, target, element,
                        yOffset, zOffset);
  const bool repeated =
      pos + 1 < numRows && keys[pos + 1] != kScatterNdNoKey && keys[pos + 1] / numRows == target;
  if (repeated && (opCode == pairwise::Add || opCode == pairwise::Subtract)) {
    using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Y>::type>;
    const bool subtract = opCode == pairwise::Subtract;
    AccT acc = static_cast<AccT>(0);
    for (LongType q = pos; q < numRows; ++q) {
      const LongType k = keys[q];
      if (k == kScatterNdNoKey || k / numRows != target) break;
      LongType rowYOffset, rowZOffset;
      scatterElementOffsets(xShapeInfo, yShapeInfo, zShapeInfo, layout, k - target * numRows, target, element,
                            rowYOffset, rowZOffset);
      const AccT update = static_cast<AccT>(y[rowYOffset]);
      acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
    }
    z[zOffset] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(z[zOffset]) + acc));
    return;
  }
  Y value = z[zOffset];
  for (LongType q = pos; q < numRows; ++q) {
    const LongType k = keys[q];
    if (k == kScatterNdNoKey || k / numRows != target) break;
    LongType rowYOffset, rowZOffset;
    scatterElementOffsets(xShapeInfo, yShapeInfo, zShapeInfo, layout, k - target * numRows, target, element,
                          rowYOffset, rowZOffset);
    scatterApplyOp<Y>(opCode, value, y[rowYOffset]);
  }
  z[zOffset] = value;
}

// Pass 3 (large path): one thread per (sorted position, slice element).
template <typename Y>
SD_KERNEL static void scatterApplyCuda(const int opCode, const LongType *xShapeInfo, const void *vy,
                                       const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo,
                                       const ScatterLayout layout, const LongType *keys) {
  const auto y = reinterpret_cast<const Y *>(vy);
  auto z = reinterpret_cast<Y *>(vz);
  const LongType work = layout.numRows * layout.sliceLen;
  for (LongType item = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; item < work;
       item += static_cast<LongType>(gridDim.x) * blockDim.x) {
    scatterApplyAt<Y>(opCode, xShapeInfo, y, yShapeInfo, z, zShapeInfo, layout, keys, item);
  }
}

// Single-launch path (keyLen <= the block-local chunk): each block builds and sorts the keys in
// shared memory with the same network, then applies the groups exactly as scatterApplyCuda does.
template <typename X, typename Y>
SD_KERNEL static void scatterFusedCuda(const int opCode, const void *vx, const LongType *xShapeInfo, const void *vy,
                                       const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo,
                                       const ScatterLayout layout, const LongType keyLen, int32_t *status) {
  extern __shared__ unsigned char shmem[];
  auto keys = reinterpret_cast<LongType *>(shmem);
  const auto x = reinterpret_cast<const X *>(vx);
  const auto y = reinterpret_cast<const Y *>(vy);
  auto z = reinterpret_cast<Y *>(vz);
  for (LongType i = threadIdx.x; i < keyLen; i += blockDim.x) {
    keys[i] = scatterRowKey<X>(x, xShapeInfo, layout, i, status);
  }
  __syncthreads();
  for (LongType k = 2; k <= keyLen; k <<= 1) scatterKeyLocalSteps(keys, keyLen, 0, k, k >> 1);
  const LongType work = layout.numRows * layout.sliceLen;
  for (LongType item = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; item < work;
       item += static_cast<LongType>(gridDim.x) * blockDim.x) {
    scatterApplyAt<Y>(opCode, xShapeInfo, y, yShapeInfo, z, zShapeInfo, layout, keys, item);
  }
}

template <typename X, typename Y>
static void scatterCudaLauncher(cudaStream_t *stream, const int opCode, const void *vx, const LongType *xShapeInfo,
                                const void *vy, const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo,
                                const ScatterLayout layout, LongType *keys, const LongType keyLen,
                                const LongType chunk, int32_t *status) {
  const dim3 dims = getGridStrideLaunchDims("scatter", layout.numRows * layout.sliceLen);
  if (keyLen <= chunk) {
    scatterFusedCuda<X, Y><<<dims.x, dims.y, static_cast<size_t>(keyLen) * sizeof(LongType), *stream>>>(
        opCode, vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo, layout, keyLen, status);
  } else {
    const dim3 keyDims = getGridStrideLaunchDims("scatter", keyLen);
    scatterKeyCuda<X><<<keyDims.x, keyDims.y, keyDims.z, *stream>>>(vx, xShapeInfo, layout, keys, keyLen, status);
    scatterSortKeysCuda(stream, "scatter", keys, keyLen, chunk);
    scatterApplyCuda<Y><<<dims.x, dims.y, dims.z, *stream>>>(opCode, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo,
                                                             layout, keys);
  }
  // capture-aware sticky launch-error check (checkErrorCode would synchronize the stream)
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("scatterCuda failed");
  }
}

void scatter(LaunchContext *context, pairwise::Ops op, NDArray &indices, NDArray &updates, NDArray &output,
             const bool lock, const bool checkIndices) {
  (void)lock;
  const LongType numRows = indices.lengthOf();
  if (numRows == 0 || updates.lengthOf() == 0 || output.lengthOf() == 0) return;
  if (!DataTypeUtils::isZ(indices.dataType()))
    THROW_EXCEPTION("scatter: indices must have an integer data type");

  // Host shapeInfo of the operands the kernels read (they read the matching device shapeInfo):
  // indices other than INT32/INT64 are widened into a dense C-order INT64 temporary
  // (gatherResolveDeviceIndices), updates of another type are converted into a dense C-order
  // temporary in output's type (scatterResolveDeviceUpdates).
  const bool widenIndices = indices.dataType() != INT32 && indices.dataType() != INT64;
  const LongType *xHostShapeInfo =
      widenIndices ? ConstantShapeHelper::getInstance()
                         .bufferForShapeInfo(INT64, 'c', static_cast<int>(indices.rankOf()),
                                             const_cast<LongType *>(shape::shapeOf(indices.shapeInfo())))
                         ->primary()
                   : indices.shapeInfo();
  const LongType *yHostShapeInfo = scatterUpdatesHostShapeInfo(updates, output.dataType());

  ScatterLayout layout;
  LongType xNonUnitDim = 0, yNonUnitDim = 0, zNonUnitDim = 0;
  // The CPU helper's split: only a rank-1 output is addressed element-wise (a [1, N] output takes
  // whole sub-arrays along dimension 0). The stride shortcut additionally needs vector x and y;
  // any other rank-1 case runs the general path, which walks x and y in C order.
  layout.is1D = output.rankOf() == 1 && shape::isCommonVector(output.shapeInfo(), zNonUnitDim) &&
                (shape::isCommonVector(yHostShapeInfo, yNonUnitDim) || shape::isScalar(yHostShapeInfo)) &&
                (shape::isCommonVector(xHostShapeInfo, xNonUnitDim) || shape::isScalar(xHostShapeInfo));
  layout.xStride1D = indices.rankOf() > 0 ? shape::stride(xHostShapeInfo)[xNonUnitDim] : 1;
  layout.yStride1D = updates.rankOf() > 0 ? shape::stride(yHostShapeInfo)[yNonUnitDim] : 1;
  layout.zStride1D = output.rankOf() > 0 ? output.strideAt(zNonUnitDim) : 1;
  layout.xySameStride = layout.is1D && layout.xStride1D == layout.yStride1D;
  layout.numRows = numRows;
  layout.rowRank = 1;
  if (layout.is1D) {
    layout.sliceLen = 1;
    layout.targetRows = output.lengthOf();
  } else {
    layout.rowRank =
        (output.rankOf() == updates.rankOf() && indices.isVector()) ? 1 : static_cast<LongType>(indices.rankOf());
    if (updates.rankOf() < layout.rowRank || output.rankOf() != updates.rankOf() - layout.rowRank + 1)
      THROW_EXCEPTION("scatter: output rank must be 1 + the updates rank past the index dimensions");
    LongType rowsInUpdates = 1;
    for (LongType d = 0; d < layout.rowRank; ++d) rowsInUpdates *= updates.sizeAt(d);
    if (rowsInUpdates != numRows)
      THROW_EXCEPTION("scatter: the updates' leading dimensions must hold one sub-array per index");
    layout.sliceLen = 1;
    for (LongType d = layout.rowRank; d < updates.rankOf(); ++d) layout.sliceLen *= updates.sizeAt(d);
    layout.targetRows = output.sizeAt(0);
  }
  if (layout.sliceLen == 0) return;
  // Grouping keys (index * U + i) must stay below the sentinel.
  if (layout.targetRows > (kScatterNdNoKey - 1) / numRows)
    THROW_EXCEPTION("scatter: (output rows) x (index rows) exceeds the int64 key range");

  PointersManager manager(context, "scatter");
  // checkIndices arms the kernels with the device's record whatever the indices' residency (see
  // scatterND). Host-actual indices were checked by the generic op over the same values: nothing to
  // publish for them.
  int32_t *status = checkIndices ? kernelStatusDeviceWords(context) : nullptr;
  const bool indicesHostChecked = indices.isActualOnHostSide();
  // output is READ as well as written: scatterApplyAt seeds every op from z and scatter_upd writes only the
  // targeted rows; an in-place call aliases z with ref. In the read list so a host-newer copy is synced first
  // (INC-931a19d023c4).
  NDArray::prepareSpecialUse({&output}, {&updates, &indices, &output});
  const void *xBuffer = nullptr;
  const LongType *xShapeInfo = nullptr;
  DataType xType = INT64;
  gatherResolveDeviceIndices(context, manager, &indices, xBuffer, xShapeInfo, xType, "scatter");
  const void *yBuffer = nullptr;
  const LongType *yShapeInfo = nullptr;
  scatterResolveDeviceUpdates(context, manager, updates, output.dataType(), yBuffer, yShapeInfo);
  LongType keyLen = 1;
  while (keyLen < numRows) keyLen <<= 1;
  // Single launch when the padded keys fit one block's shared-memory sort (device-derived bound);
  // otherwise every slot of the global key array is written by scatterKeyCuda (no memset needed).
  const LongType chunk = scatterKeyChunk(context);
  LongType *keys = nullptr;
  if (keyLen > chunk) {
    keys = reinterpret_cast<LongType *>(manager.allocateDevMem(static_cast<size_t>(keyLen) * sizeof(LongType)));
  }
  BUILD_DOUBLE_SELECTOR(xType, output.dataType(), scatterCudaLauncher,
                        (context->getCudaStream(), op, xBuffer, xShapeInfo, yBuffer, yShapeInfo,
                         output.specialBuffer(), output.specialShapeInfo(), layout, keys, keyLen, chunk, status),
                        SD_INDEXING_TYPES, SD_NUMERIC_TYPES);
  NDArray::registerSpecialUse({&output}, {&updates, &indices});
  // No host wait: a recorded index reaches the host mirror asynchronously. publishKernelStatus skips
  // itself under capture; a replay publishes at the plan exit.
  if (status != nullptr && !indicesHostChecked) {
    publishKernelStatus(context, static_cast<void *>(context->getCudaStream()));
  }
  // No host sync: the output is stream-ordered; `manager` releases the widened indices, converted
  // updates and keys stream-ordered after the launches.
}

///////////////////////////////////////////////////////////////////
template <typename X, typename Z>
SD_KERNEL SD_INLINE void scatterForLossCuda(const void* vx, const LongType* xShapeInfo, void* vy, const LongType* yShapeInfo,
                                  void* vz, const LongType* zShapeInfo) {
  // Cast input and output pointers
  const auto x = reinterpret_cast<const X*>(vx);
  auto y = reinterpret_cast<Z*>(vy);
  auto z = reinterpret_cast<Z*>(vz);

  // Shared memory for shape information and coordinates
  __shared__ LongType xLen;
  __shared__ LongType xRank;
  __shared__ const LongType* xShape;
  __shared__ const LongType* xStride;
  __shared__ const LongType* yStride;
  __shared__ const LongType* zStride;

  if (threadIdx.x == 0) {
    // Initialize shared memory variables
    xLen = shape::length(xShapeInfo);
    xRank = shape::rank(xShapeInfo);
    xShape = shape::shapeOf(xShapeInfo);
    xStride = shape::stride(xShapeInfo);
    yStride = shape::stride(yShapeInfo);
    zStride = zShapeInfo ? shape::stride(zShapeInfo) : nullptr;
  }
  __syncthreads();

  // Calculate global thread index
  const LongType xInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  // Return if the thread index exceeds the length of x
  if (xInd >= xLen) return;

  // Dynamically allocated shared memory for coordinates
  extern __shared__ unsigned char shmem[];
  auto coords = reinterpret_cast<LongType*>(shmem) + threadIdx.x * (xRank + 1);

  // Convert linear index to coordinates for x
  INDEX2COORDS(xInd, xRank, xShape, coords);

  // Calculate offset for x
  LongType xOffset;
  COORDS2INDEX(xRank, xStride, coords, xOffset);

  // Update the last coordinate with the value from x
  coords[xRank] = x[xOffset];

  // Calculate offset for y
  LongType yOffset;
  COORDS2INDEX(xRank + 1, yStride, coords, yOffset);

  if (z == nullptr) {
    // Gradient calculation
    y[yOffset] -= 1.f;
  } else {
    // Calculate offset for z
    LongType zOffset;
    COORDS2INDEX(xRank + 1, zStride, coords, zOffset);

    // Update z with the value from y
    z[zOffset] = y[yOffset];
  }
}

///////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void scatterForLossCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                       const cudaStream_t *stream, const void *vx, const LongType *xShapeInfo, void *vy,
                                       const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo) {
  scatterForLossCuda<X, Z>
      <<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo);
  // Capture-aware sticky launch-error check; checkErrorCode would synchronize the stream.
  sd::DebugHelper::checkGlobalErrorCode("scatterForLossCuda failed");
}
BUILD_DOUBLE_TEMPLATE(void scatterForLossCudaLauncher, (const int blocksPerGrid, const int threadsPerBlock, const int sharedMem, const cudaStream_t *stream, const void *vx, const LongType *xShapeInfo, void *vy, const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo), SD_INDEXING_TYPES, SD_FLOAT_TYPES);

///////////////////////////////////////////////////////////////////
void scatterForLoss(LaunchContext *context, NDArray&indices, NDArray &updates, NDArray &output,
                    const bool calcGrad) {
  // shapes of indices and output must be the same
  // shape of indices should be the same as updates shape with last dimension excluded, for example if updates is
  // {a,b,c} then indices should be {a,b}

  PointersManager manager(context, "scatterForLoss");

  dim3 launchDIms = scatterDims(indices.lengthOf(), updates.rankOf());
  if (calcGrad) {
    NDArray::prepareSpecialUse({&updates}, {&indices});
    BUILD_DOUBLE_SELECTOR(
        indices.dataType(), updates.dataType(), scatterForLossCudaLauncher,
        (launchDIms.x, launchDIms.y, launchDIms.z, context->getCudaStream(), indices.specialBuffer(),
         indices.specialShapeInfo(), updates.specialBuffer(), updates.specialShapeInfo(), nullptr, nullptr),
        SD_INDEXING_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({&updates}, {&indices});
  } else {
    NDArray::prepareSpecialUse({&output}, {&indices, &updates});
    BUILD_DOUBLE_SELECTOR(indices.dataType(), updates.dataType(), scatterForLossCudaLauncher,
                          (launchDIms.x, launchDIms.y, launchDIms.z, context->getCudaStream(), indices.specialBuffer(),
                           indices.specialShapeInfo(), updates.specialBuffer(), updates.specialShapeInfo(),
                           output.specialBuffer(), output.specialShapeInfo()),
                          SD_INDEXING_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({&output}, {&indices, &updates});
  }
  // No host sync: the result is stream-ordered and registerSpecialUse marks it device-current.
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
