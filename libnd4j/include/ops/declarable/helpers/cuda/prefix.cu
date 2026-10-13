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
// Device prefix scan (cumsum / cumprod).
//
// Contract (shared with helpers/cpu/prefix.cpp):
//  - op: scalar::Add (identity 0) or scalar::Multiply (identity 1); anything else is rejected
//    before launch.
//  - whole-array overload: ONE scan line over x's logical (C-order) element order; z is written
//    in its own logical order, so x and z may have different strides/orders.
//  - dims overload: one scan line per TAD of `dims` (x and z each through their own TAD pack);
//    an empty `dims` list scans the whole array.
//  - inclusive by default; `exclusive` writes the combination of all strictly earlier elements
//    (identity for the first); `reverse` scans from the last logical element to the first.
//  - accumulation in AccT = simdOps::AggregateType<T> (FLOAT for HALF/BFLOAT16, T otherwise:
//    integer types accumulate in themselves exactly like the CPU loop); one cast at the store.
//  - x may alias z (in-place): every tile is fully read into shared memory before any element
//    of that tile is written, and tiles/lines never overlap.
//
// Kernel structure: one block per scan line (grid-stride over lines). A line is processed in
// tiles of blockDim.x * itemsPerThread elements in scan order:
//   1. coalesced load of the tile (logical index -> each operand's own strides) into AccT shared
//      memory;
//   2. each thread inclusively scans its contiguous segment of itemsPerThread elements;
//   3. Kogge-Stone inclusive scan of the per-thread segment totals in shared memory;
//   4. each thread folds (running carry of earlier tiles) + (earlier threads' totals) into its
//      segment, producing inclusive or exclusive values;
//   5. coalesced store, cast to T.
// The carry across tiles is held in a register (identical in every thread), so a line of any
// length is scanned by one block in one launch. No host round trip, no synchronization; safe
// under CUDA graph capture.
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_cumsum) || NOT_EXCLUDED(OP_cumprod)

#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/prefix.h>
#include <ops/ops.h>

#include <string>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
template <typename AccT, bool Product>
SD_HOST_DEVICE SD_INLINE AccT prefixIdentity() {
  return Product ? static_cast<AccT>(1) : static_cast<AccT>(0);
}

template <typename AccT, bool Product>
SD_DEVICE SD_INLINE AccT prefixCombine(AccT earlier, AccT later) {
  if constexpr (Product) {
    return simdOps::Multiply<AccT, AccT, AccT>::op(earlier, later);
  } else {
    return simdOps::Add<AccT, AccT, AccT>::op(earlier, later);
  }
}

// Offset (relative to the line's base) of logical element `logicalIndex` of a line with the given
// rank/shape/strides.
SD_DEVICE SD_INLINE LongType prefixLineOffset(const LongType logicalIndex, const int lineRank,
                                              const LongType* lineShape, const LongType* lineStride) {
  LongType coords[SD_MAX_RANK];
  LongType offset = 0;
  INDEX2COORDS(logicalIndex, lineRank, lineShape, coords);
  COORDS2INDEX(lineRank, lineStride, coords, offset);
  return offset;
}

///////////////////////////////////////////////////////////////////
// x/z are potentially aliased (in-place cumsum/cumprod): no __restrict__.
template <typename T, bool Product>
SD_KERNEL void prefixScanKernel(const void* vx, const LongType* xLineShapeInfo, const LongType* xLineOffsets,
                                void* vz, const LongType* zLineShapeInfo, const LongType* zLineOffsets,
                                const LongType numLines, const LongType lineLength, const LongType itemsPerThread,
                                const bool exclusive, const bool reverse) {
  using AccT = typename simdOps::AggregateType<T>::type;

  extern __shared__ unsigned char prefixScanShared[];
  const LongType threads = static_cast<LongType>(blockDim.x);
  const LongType tid = static_cast<LongType>(threadIdx.x);
  const LongType tileSize = threads * itemsPerThread;
  AccT* tile = reinterpret_cast<AccT*>(prefixScanShared);
  AccT* totals = tile + tileSize;

  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);

  const int xRank = static_cast<int>(shape::rank(xLineShapeInfo));
  const LongType* xShape = shape::shapeOf(xLineShapeInfo);
  const LongType* xStride = shape::stride(xLineShapeInfo);
  const int zRank = static_cast<int>(shape::rank(zLineShapeInfo));
  const LongType* zShape = shape::shapeOf(zLineShapeInfo);
  const LongType* zStride = shape::stride(zLineShapeInfo);

  const AccT identity = prefixIdentity<AccT, Product>();
  const LongType segment = tid * itemsPerThread;

  for (LongType line = static_cast<LongType>(blockIdx.x); line < numLines; line += static_cast<LongType>(gridDim.x)) {
    const T* xLine = x + (xLineOffsets != nullptr ? xLineOffsets[line] : 0);
    T* zLine = z + (zLineOffsets != nullptr ? zLineOffsets[line] : 0);

    // Combination of every element of the earlier tiles of this line (same value in all threads).
    AccT carry = identity;

    for (LongType tileStart = 0; tileStart < lineLength; tileStart += tileSize) {
      // 1. Load the whole tile (scan order) before anything of it is written: in-place safe.
      for (LongType k = 0; k < itemsPerThread; k++) {
        const LongType slot = k * threads + tid;
        const LongType scanPos = tileStart + slot;
        AccT value = identity;
        if (scanPos < lineLength) {
          const LongType logicalIndex = reverse ? lineLength - 1 - scanPos : scanPos;
          value = static_cast<AccT>(xLine[prefixLineOffset(logicalIndex, xRank, xShape, xStride)]);
        }
        tile[slot] = value;
      }
      __syncthreads();

      // 2. Inclusive scan of this thread's contiguous segment.
      AccT running = identity;
      for (LongType k = 0; k < itemsPerThread; k++) {
        running = prefixCombine<AccT, Product>(running, tile[segment + k]);
        tile[segment + k] = running;
      }
      totals[tid] = running;
      __syncthreads();

      // 3. Inclusive Kogge-Stone scan of the segment totals (uniform barrier control flow).
      for (LongType distance = 1; distance < threads; distance <<= 1) {
        const bool active = tid >= distance;
        AccT earlier = identity;
        if (active) earlier = totals[tid - distance];
        __syncthreads();
        if (active) totals[tid] = prefixCombine<AccT, Product>(earlier, totals[tid]);
        __syncthreads();
      }

      // 4. Fold the carry and the earlier segments into this segment.
      const AccT base = prefixCombine<AccT, Product>(carry, tid > 0 ? totals[tid - 1] : identity);
      const AccT tileTotal = totals[threads - 1];
      AccT previous = base;
      for (LongType k = 0; k < itemsPerThread; k++) {
        const AccT inclusive = prefixCombine<AccT, Product>(base, tile[segment + k]);
        tile[segment + k] = exclusive ? previous : inclusive;
        previous = inclusive;
      }
      carry = prefixCombine<AccT, Product>(carry, tileTotal);
      __syncthreads();

      // 5. Store. Each thread only reads its own column slots here and only writes those same
      //    slots in the next tile's load, and the next segment/totals writes sit behind that
      //    load's barrier, so no trailing barrier is needed.
      for (LongType k = 0; k < itemsPerThread; k++) {
        const LongType slot = k * threads + tid;
        const LongType scanPos = tileStart + slot;
        if (scanPos < lineLength) {
          const LongType logicalIndex = reverse ? lineLength - 1 - scanPos : scanPos;
          zLine[prefixLineOffset(logicalIndex, zRank, zShape, zStride)] = static_cast<T>(tile[slot]);
        }
      }
    }
  }
}

///////////////////////////////////////////////////////////////////
struct PrefixScanLaunch {
  unsigned int blocks;
  unsigned int threads;
  LongType itemsPerThread;
  size_t sharedBytes;
};

// Launch geometry from the "prefix_scan" launch dims (see LaunchDims.h), validated against the
// device that owns the context.
static PrefixScanLaunch prefixScanLaunch(LaunchContext* context, const LongType numLines, const LongType lineLength,
                                         const size_t accBytes) {
  const dim3 dims = getLaunchDims("prefix_scan");
  const int device = context->getDeviceID();
  int maxThreads = 0;
  int maxShared = 0;
  int warp = 0;
  int maxGridX = 0;
  if (cudaDeviceGetAttribute(&maxThreads, cudaDevAttrMaxThreadsPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxGridX, cudaDevAttrMaxGridDimX, device) != cudaSuccess) {
    std::string msg = "prefix (cumsum/cumprod): cannot query the launch limits of device " + std::to_string(device);
    THROW_EXCEPTION(msg.c_str());
  }
  if (dims.x == 0 || dims.y == 0 || warp <= 0 || dims.y > static_cast<unsigned int>(maxThreads)) {
    std::string msg = "prefix (cumsum/cumprod): invalid prefix_scan launch dims grid=" + std::to_string(dims.x) +
                      " block=" + std::to_string(dims.y) + " (device max threads per block " +
                      std::to_string(maxThreads) + ")";
    THROW_EXCEPTION(msg.c_str());
  }

  LongType threads = static_cast<LongType>(dims.y);
  LongType itemsPerThread = static_cast<LongType>(dims.z) / (threads * static_cast<LongType>(accBytes)) - 1;
  if (itemsPerThread < 1) itemsPerThread = 1;
  // An odd segment length keeps the per-thread segment scans bank-conflict free for 4-byte AccT.
  if (itemsPerThread > 1 && itemsPerThread % 2 == 0) --itemsPerThread;

  // Short lines: only as many whole warps as one tile needs...
  const LongType neededThreads = (lineLength + itemsPerThread - 1) / itemsPerThread;
  const LongType neededWarpThreads = ((neededThreads + warp - 1) / warp) * warp;
  if (neededWarpThreads < threads) threads = neededWarpThreads;
  // ...and no more items per thread than the line fills, so every thread carries data.
  const LongType filledPerThread = (lineLength + threads - 1) / threads;
  if (filledPerThread < itemsPerThread) itemsPerThread = filledPerThread;

  const size_t sharedBytes = static_cast<size_t>(itemsPerThread + 1) * static_cast<size_t>(threads) * accBytes;
  if (sharedBytes > static_cast<size_t>(maxShared)) {
    std::string msg = "prefix (cumsum/cumprod): prefix_scan shared-memory budget " + std::to_string(dims.z) +
                      " needs " + std::to_string(sharedBytes) + " bytes per block, device " + std::to_string(device) +
                      " allows " + std::to_string(maxShared);
    THROW_EXCEPTION(msg.c_str());
  }

  LongType blocks = numLines;
  if (blocks > static_cast<LongType>(dims.x)) blocks = static_cast<LongType>(dims.x);
  if (blocks > static_cast<LongType>(maxGridX)) blocks = static_cast<LongType>(maxGridX);

  PrefixScanLaunch launch;
  launch.blocks = static_cast<unsigned int>(blocks);
  launch.threads = static_cast<unsigned int>(threads);
  launch.itemsPerThread = itemsPerThread;
  launch.sharedBytes = sharedBytes;
  return launch;
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void prefixScan_(LaunchContext* context, scalar::Ops op, const void* vx, const LongType* xLineShapeInfo,
                        const LongType* xLineOffsets, void* vz, const LongType* zLineShapeInfo,
                        const LongType* zLineOffsets, LongType numLines, LongType lineLength, bool exclusive,
                        bool reverse) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const PrefixScanLaunch launch = prefixScanLaunch(context, numLines, lineLength, sizeof(AccT));
  auto stream = context->getCudaStream();

  if (op == scalar::Multiply) {
    prefixScanKernel<T, true><<<launch.blocks, launch.threads, launch.sharedBytes, *stream>>>(
        vx, xLineShapeInfo, xLineOffsets, vz, zLineShapeInfo, zLineOffsets, numLines, lineLength,
        launch.itemsPerThread, exclusive, reverse);
  } else {
    prefixScanKernel<T, false><<<launch.blocks, launch.threads, launch.sharedBytes, *stream>>>(
        vx, xLineShapeInfo, xLineOffsets, vz, zLineShapeInfo, zLineOffsets, numLines, lineLength,
        launch.itemsPerThread, exclusive, reverse);
  }
  sd::DebugHelper::checkErrorCode(stream, "prefixScanKernel failed");
}

BUILD_SINGLE_TEMPLATE(void prefixScan_,
                      (LaunchContext * context, scalar::Ops op, const void* vx, const LongType* xLineShapeInfo,
                       const LongType* xLineOffsets, void* vz, const LongType* zLineShapeInfo,
                       const LongType* zLineOffsets, LongType numLines, LongType lineLength, bool exclusive,
                       bool reverse),
                      SD_COMMON_TYPES);

///////////////////////////////////////////////////////////////////
static void prefixValidate(scalar::Ops op, NDArray* x, NDArray* z) {
  if (op != scalar::Add && op != scalar::Multiply)
    THROW_EXCEPTION("prefix (cumsum/cumprod): only scalar::Add and scalar::Multiply scans are supported");
  if (x->dataType() != z->dataType())
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output data types must be equal");
  if (x->lengthOf() != z->lengthOf())
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output lengths must be equal");
}

void prefix(LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  prefixValidate(op, x, z);
  const LongType length = x->lengthOf();
  if (length == 0) return;

  NDArray::prepareSpecialUse({z}, {x});
  const LongType* xShapeInfo = x->specialShapeInfo();
  const LongType* zShapeInfo = z->specialShapeInfo();
  const LongType numLines = 1;
  BUILD_SINGLE_SELECTOR(x->dataType(), prefixScan_,
                        (context, op, x->specialBuffer(), xShapeInfo, nullptr, z->specialBuffer(), zShapeInfo, nullptr,
                         numLines, length, exclusive, reverse),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({z}, {x});
}

void prefix(LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, const std::vector<LongType>& dims,
            bool exclusive, bool reverse) {
  // No dimensions (or a scalar input): one line over the whole array, as the whole-array overload.
  if (dims.empty() || x->rankOf() == 0) {
    prefix(context, op, x, z, exclusive, reverse);
    return;
  }
  prefixValidate(op, x, z);
  if (x->lengthOf() == 0) return;

  std::vector<LongType> xDims(dims);
  std::vector<LongType> zDims(dims);
  auto xPack = ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), xDims.data(),
                                                                 static_cast<LongType>(xDims.size()));
  auto zPack = ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(), zDims.data(),
                                                                 static_cast<LongType>(zDims.size()));
  const LongType numLines = xPack->numberOfTads();
  const LongType lineLength = shape::length(xPack->primaryShapeInfo());
  if (zPack->numberOfTads() != numLines || shape::length(zPack->primaryShapeInfo()) != lineLength)
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output TADs along the scan dimensions differ");
  if (numLines == 0 || lineLength == 0) return;

  NDArray::prepareSpecialUse({z}, {x});
  const LongType* xLineShapeInfo = xPack->specialShapeInfo();
  const LongType* xLineOffsets = xPack->specialOffsets();
  const LongType* zLineShapeInfo = zPack->specialShapeInfo();
  const LongType* zLineOffsets = zPack->specialOffsets();
  BUILD_SINGLE_SELECTOR(x->dataType(), prefixScan_,
                        (context, op, x->specialBuffer(), xLineShapeInfo, xLineOffsets, z->specialBuffer(),
                         zLineShapeInfo, zLineOffsets, numLines, lineLength, exclusive, reverse),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({z}, {x});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
