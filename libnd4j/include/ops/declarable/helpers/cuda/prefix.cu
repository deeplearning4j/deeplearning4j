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
//  - input X and output Z independent: accumulation in AccT = AggregateType<Z>'s wrapping arithmetic (FLOAT
//    for HALF/BFLOAT16; an integer type in the unsigned twin of its aggregate type, math/WrappingArithmetic.h,
//    so an overflowing step wraps modulo 2^w instead of overflowing a signed type), exactly like the CPU loop;
//    each X element enters it through native's conversion (sd_cast: a float into an integer saturates,
//    NaN -> 0); one cast at the store.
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
//   5. coalesced store, cast to Z.
// The carry across tiles is held in a register (identical in every thread), so a line of any
// length is scanned by one block in one launch. No host round trip, no synchronization; safe
// under CUDA graph capture.
//
#include <system/op_boilerplate.h>
// barnes_symmetrized builds its CSR row offsets with this scan (helpers/cuda/BarnesHutTsne.cu).
#if NOT_EXCLUDED(OP_cumsum) || NOT_EXCLUDED(OP_cumprod) || NOT_EXCLUDED(OP_barnes_symmetrized)

#include <graph/kernelspec/ScanBlock.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/prefix.h>
#include <ops/ops.h>
#include <types/saturating_cast.h>

#include <memory>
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
// rank/shape/strides. Stack-free reverse-dim decomposition avoids a 256B local-memory frame.
SD_DEVICE SD_INLINE LongType prefixLineOffset(const LongType logicalIndex, const int lineRank,
                                              const LongType* lineShape, const LongType* lineStride) {
  if (lineRank == 1) return logicalIndex * lineStride[0];
  LongType rem = logicalIndex;
  LongType offset = 0;
  for (int d = lineRank - 1; d >= 0; --d) {
    const LongType dim = lineShape[d];
    if (dim > 1) {
      const LongType coord = rem % dim;
      rem /= dim;
      offset += coord * lineStride[d];
    }
  }
  return offset;
}

///////////////////////////////////////////////////////////////////
// x/z are potentially aliased (in-place cumsum/cumprod): no __restrict__.
template <typename X, typename Z, bool Product>
SD_KERNEL void prefixScanKernel(const void* vx, const LongType* xLineShapeInfo, const LongType* xLineOffsets,
                                void* vz, const LongType* zLineShapeInfo, const LongType* zLineOffsets,
                                const LongType numLines, const LongType lineLength, const LongType itemsPerThread,
                                const bool exclusive, const bool reverse) {
  using AggT = typename simdOps::AggregateType<Z>::type;
  using AccT = sd::WrappingArithmeticOf<AggT>;

  extern __shared__ unsigned char prefixScanShared[];
  const LongType threads = static_cast<LongType>(blockDim.x);
  const LongType tid = static_cast<LongType>(threadIdx.x);
  const LongType tileSize = threads * itemsPerThread;
  AccT* tile = reinterpret_cast<AccT*>(prefixScanShared);
  AccT* totals = tile + tileSize;

  const auto x = reinterpret_cast<const X*>(vx);
  auto z = reinterpret_cast<Z*>(vz);

  const int xRank = static_cast<int>(shape::rank(xLineShapeInfo));
  const LongType* xShape = shape::shapeOf(xLineShapeInfo);
  const LongType* xStride = shape::stride(xLineShapeInfo);
  const int zRank = static_cast<int>(shape::rank(zLineShapeInfo));
  const LongType* zShape = shape::shapeOf(zLineShapeInfo);
  const LongType* zStride = shape::stride(zLineShapeInfo);

  const AccT identity = prefixIdentity<AccT, Product>();
  const LongType segment = tid * itemsPerThread;

  for (LongType line = static_cast<LongType>(blockIdx.x); line < numLines; line += static_cast<LongType>(gridDim.x)) {
    const X* xLine = x + (xLineOffsets != nullptr ? xLineOffsets[line] : 0);
    Z* zLine = z + (zLineOffsets != nullptr ? zLineOffsets[line] : 0);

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
          value = static_cast<AccT>(
              sd::sd_cast<X, AggT>(xLine[prefixLineOffset(logicalIndex, xRank, xShape, xStride)]));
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
          zLine[prefixLineOffset(logicalIndex, zRank, zShape, zStride)] = static_cast<Z>(tile[slot]);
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

// Launch geometry: the base from the "prefix_scan" launch dims (see LaunchDims.h), derived by
// kernelspec::deriveScanBlock -- the one derivation every SCAN lane folds in (INC-b74c4b64e8f9) --
// at the declared granularity (never the device warp: the fold association is part of the op's
// contract), then validated against the device that owns the context.
static PrefixScanLaunch prefixScanLaunch(LaunchContext* context, const LongType numLines, const LongType lineLength,
                                         const size_t accBytes) {
  const dim3 dims = getLaunchDims("prefix_scan");
  const int device = context->getDeviceID();
  int maxThreads = 0;
  int maxShared = 0;
  int maxGridX = 0;
  if (cudaDeviceGetAttribute(&maxThreads, cudaDevAttrMaxThreadsPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxGridX, cudaDevAttrMaxGridDimX, device) != cudaSuccess) {
    std::string msg = "prefix (cumsum/cumprod): cannot query the launch limits of device " + std::to_string(device);
    THROW_EXCEPTION(msg.c_str());
  }

  kernelspec::ScanLaunchBase base;
  base.threads = static_cast<LongType>(dims.y);
  base.maxGridBlocks = static_cast<LongType>(dims.x);
  base.sharedBytesBudget = static_cast<LongType>(dims.z);
  base.granularity = kernelspec::kScanGranularity;
  const kernelspec::ScanBlock block = kernelspec::deriveScanBlock(base, numLines, lineLength, accBytes);

  if (block.threads > static_cast<unsigned int>(maxThreads)) {
    std::string msg = "prefix (cumsum/cumprod): prefix_scan block of " + std::to_string(block.threads) +
                      " threads exceeds device " + std::to_string(device) + "'s max threads per block " +
                      std::to_string(maxThreads);
    THROW_EXCEPTION(msg.c_str());
  }
  const size_t sharedBytes =
      static_cast<size_t>(block.itemsPerThread + 1) * static_cast<size_t>(block.threads) * accBytes;
  if (sharedBytes > static_cast<size_t>(maxShared)) {
    std::string msg = "prefix (cumsum/cumprod): prefix_scan shared-memory budget " + std::to_string(dims.z) +
                      " needs " + std::to_string(sharedBytes) + " bytes per block, device " + std::to_string(device) +
                      " allows " + std::to_string(maxShared);
    THROW_EXCEPTION(msg.c_str());
  }
  LongType blocks = static_cast<LongType>(block.blocks);
  if (blocks > static_cast<LongType>(maxGridX)) blocks = static_cast<LongType>(maxGridX);

  PrefixScanLaunch launch;
  launch.blocks = static_cast<unsigned int>(blocks);
  launch.threads = block.threads;
  launch.itemsPerThread = block.itemsPerThread;
  launch.sharedBytes = sharedBytes;
  return launch;
}

///////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void prefixScan_(LaunchContext* context, scalar::Ops op, const void* vx, const LongType* xLineShapeInfo,
                        const LongType* xLineOffsets, void* vz, const LongType* zLineShapeInfo,
                        const LongType* zLineOffsets, LongType numLines, LongType lineLength, bool exclusive,
                        bool reverse) {
  // The kernel's shared tile holds the OUTPUT's accumulator (AggregateType<Z>).
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Z>::type>;
  const PrefixScanLaunch launch = prefixScanLaunch(context, numLines, lineLength, sizeof(AccT));
  auto stream = context->getCudaStream();

  if (op == scalar::Multiply) {
    prefixScanKernel<X, Z, true><<<launch.blocks, launch.threads, launch.sharedBytes, *stream>>>(
        vx, xLineShapeInfo, xLineOffsets, vz, zLineShapeInfo, zLineOffsets, numLines, lineLength,
        launch.itemsPerThread, exclusive, reverse);
  } else {
    prefixScanKernel<X, Z, false><<<launch.blocks, launch.threads, launch.sharedBytes, *stream>>>(
        vx, xLineShapeInfo, xLineOffsets, vz, zLineShapeInfo, zLineOffsets, numLines, lineLength,
        launch.itemsPerThread, exclusive, reverse);
  }
  sd::DebugHelper::checkErrorCode(stream, "prefixScanKernel failed");
}

///////////////////////////////////////////////////////////////////
// The input and output types are independent: the kernel converts each input element into the output's accumulator.
static void prefixValidate(scalar::Ops op, NDArray* x, NDArray* z) {
  if (op != scalar::Add && op != scalar::Multiply)
    THROW_EXCEPTION("prefix (cumsum/cumprod): only scalar::Add and scalar::Multiply scans are supported");
  if (x->lengthOf() != z->lengthOf())
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output lengths must be equal");
}

template <typename Z>
static void prefixDispatchWhole_(LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, bool exclusive,
                                 bool reverse) {
  using AggT = typename simdOps::AggregateType<Z>::type;
  const LongType length = x->lengthOf();
  if (x->dataType() == z->dataType()) {
    NDArray::prepareSpecialUse({z}, {x});
    prefixScan_<Z, Z>(context, op, x->specialBuffer(), x->specialShapeInfo(), nullptr, z->specialBuffer(),
                      z->specialShapeInfo(), nullptr, 1, length, exclusive, reverse);
    NDArray::registerSpecialUse({z}, {x});
    return;
  }
  const DataType aggType = DataTypeUtils::fromT<AggT>();
  std::unique_ptr<NDArray> castX;
  NDArray* src = x;
  if (x->dataType() != aggType) {
    castX.reset(x->cast(aggType));
    src = castX.get();
  }
  NDArray::prepareSpecialUse({z}, {src});
  prefixScan_<AggT, Z>(context, op, src->specialBuffer(), src->specialShapeInfo(), nullptr, z->specialBuffer(),
                       z->specialShapeInfo(), nullptr, 1, length, exclusive, reverse);
  NDArray::registerSpecialUse({z}, {src});
}

template <typename Z>
static void prefixDispatchDims_(LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z,
                                const std::vector<LongType>& dims, bool exclusive, bool reverse) {
  using AggT = typename simdOps::AggregateType<Z>::type;
  const bool sameType = (x->dataType() == z->dataType());
  const DataType aggType = DataTypeUtils::fromT<AggT>();
  std::unique_ptr<NDArray> castX;
  NDArray* src = x;
  if (!sameType && x->dataType() != aggType) {
    castX.reset(x->cast(aggType));
    src = castX.get();
  }

  std::vector<LongType> xDims(dims);
  std::vector<LongType> zDims(dims);
  auto xPack = ConstantTadHelper::getInstance().tadForDimensions(src->shapeInfo(), xDims.data(),
                                                                 static_cast<LongType>(xDims.size()));
  auto zPack = ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(), zDims.data(),
                                                                 static_cast<LongType>(zDims.size()));
  const LongType numLines = xPack->numberOfTads();
  const LongType lineLength = shape::length(xPack->primaryShapeInfo());
  if (zPack->numberOfTads() != numLines || shape::length(zPack->primaryShapeInfo()) != lineLength)
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output TADs along the scan dimensions differ");
  if (numLines == 0 || lineLength == 0) return;

  NDArray::prepareSpecialUse({z}, {src});
  const LongType* xLineShapeInfo = xPack->specialShapeInfo();
  const LongType* xLineOffsets = xPack->specialOffsets();
  const LongType* zLineShapeInfo = zPack->specialShapeInfo();
  const LongType* zLineOffsets = zPack->specialOffsets();
  if (sameType) {
    prefixScan_<Z, Z>(context, op, src->specialBuffer(), xLineShapeInfo, xLineOffsets, z->specialBuffer(),
                      zLineShapeInfo, zLineOffsets, numLines, lineLength, exclusive, reverse);
  } else {
    prefixScan_<AggT, Z>(context, op, src->specialBuffer(), xLineShapeInfo, xLineOffsets, z->specialBuffer(),
                         zLineShapeInfo, zLineOffsets, numLines, lineLength, exclusive, reverse);
  }
  NDArray::registerSpecialUse({z}, {src});
}

void prefix(LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  prefixValidate(op, x, z);
  const LongType length = x->lengthOf();
  if (length == 0) return;
  BUILD_SINGLE_SELECTOR(z->dataType(), prefixDispatchWhole_, (context, op, x, z, exclusive, reverse), SD_COMMON_TYPES);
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
  BUILD_SINGLE_SELECTOR(z->dataType(), prefixDispatchDims_, (context, op, x, z, dims, exclusive, reverse),
                        SD_COMMON_TYPES);
}

///////////////////////////////////////////////////////////////////
// cumprod_bp's gradient (prefix.h: cumprodBpScan). One THREAD per scan line (grid-stride over
// lines): S[k] = g'[k] + x[next]*S[next] has a genuine step-to-step dependency, so unlike
// prefixScanKernel above there is no per-line work to split across cooperating threads.
template <typename T>
SD_KERNEL void cumprodBpScanKernel(const void* vx, const LongType* xLineShapeInfo, const LongType* xLineOffsets,
                                   const void* vg, const LongType* gLineShapeInfo, const LongType* gLineOffsets,
                                   void* vz, const LongType* zLineShapeInfo, const LongType* zLineOffsets,
                                   const LongType numLines, const LongType lineLength, const bool exclusive,
                                   const bool reverse) {
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
  const auto x = reinterpret_cast<const T*>(vx);
  const auto g = reinterpret_cast<const T*>(vg);
  auto z = reinterpret_cast<T*>(vz);

  const int xRank = static_cast<int>(shape::rank(xLineShapeInfo));
  const LongType* xShape = shape::shapeOf(xLineShapeInfo);
  const LongType* xStride = shape::stride(xLineShapeInfo);
  const int gRank = static_cast<int>(shape::rank(gLineShapeInfo));
  const LongType* gShape = shape::shapeOf(gLineShapeInfo);
  const LongType* gStride = shape::stride(gLineShapeInfo);
  const int zRank = static_cast<int>(shape::rank(zLineShapeInfo));
  const LongType* zShape = shape::shapeOf(zLineShapeInfo);
  const LongType* zStride = shape::stride(zLineShapeInfo);

  // Walking scan order backward (S[k] needs S[next]) means walking raw indices in the
  // OPPOSITE direction of `reverse` -- same reasoning as the CPU loop (helpers/cpu/prefix.cpp).
  const LongType step = reverse ? 1 : -1;
  const LongType start = reverse ? 0 : lineLength - 1;
  const LongType stop = reverse ? lineLength : -1;

  for (LongType line = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; line < numLines;
       line += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const T* xLine = x + (xLineOffsets != nullptr ? xLineOffsets[line] : 0);
    const T* gLine = g + (gLineOffsets != nullptr ? gLineOffsets[line] : 0);
    T* zLine = z + (zLineOffsets != nullptr ? zLineOffsets[line] : 0);

    AccT sNext = static_cast<AccT>(0);
    bool haveNext = false;

    for (LongType e = start; e != stop; e += step) {
      // haveNext (from the previous iteration) is exactly "nextE is a valid index" -- same
      // reasoning as the CPU loop.
      const LongType nextE = e - step;
      AccT gPrime;
      if (!exclusive) {
        gPrime = static_cast<AccT>(gLine[prefixLineOffset(e, gRank, gShape, gStride)]);
      } else {
        gPrime = haveNext ? static_cast<AccT>(gLine[prefixLineOffset(nextE, gRank, gShape, gStride)])
                          : static_cast<AccT>(0);
      }

      AccT sHere = gPrime;
      if (haveNext) {
        const AccT xNext = static_cast<AccT>(xLine[prefixLineOffset(nextE, xRank, xShape, xStride)]);
        sHere = prefixCombine<AccT, false>(gPrime, prefixCombine<AccT, true>(xNext, sNext));
      }

      zLine[prefixLineOffset(e, zRank, zShape, zStride)] = static_cast<T>(sHere);
      sNext = sHere;
      haveNext = true;
    }
  }
}

template <typename T>
static void cumprodBpScan_(LaunchContext* context, const void* vx, const LongType* xLineShapeInfo,
                           const LongType* xLineOffsets, const void* vg, const LongType* gLineShapeInfo,
                           const LongType* gLineOffsets, void* vz, const LongType* zLineShapeInfo,
                           const LongType* zLineOffsets, LongType numLines, LongType lineLength, bool exclusive,
                           bool reverse) {
  const dim3 dims = getLaunchDims("cumprod_bp_scan");
  auto stream = context->getCudaStream();
  unsigned int blocks = static_cast<unsigned int>(numLines);
  if (blocks > dims.x) blocks = dims.x;
  if (blocks < 1) blocks = 1;
  cumprodBpScanKernel<T><<<blocks, dims.y, 0, *stream>>>(vx, xLineShapeInfo, xLineOffsets, vg, gLineShapeInfo,
                                                         gLineOffsets, vz, zLineShapeInfo, zLineOffsets, numLines,
                                                         lineLength, exclusive, reverse);
  sd::DebugHelper::checkErrorCode(stream, "cumprodBpScanKernel failed");
}

BUILD_SINGLE_TEMPLATE(void cumprodBpScan_,
                      (LaunchContext * context, const void* vx, const LongType* xLineShapeInfo,
                       const LongType* xLineOffsets, const void* vg, const LongType* gLineShapeInfo,
                       const LongType* gLineOffsets, void* vz, const LongType* zLineShapeInfo,
                       const LongType* zLineOffsets, LongType numLines, LongType lineLength, bool exclusive,
                       bool reverse),
                      SD_COMMON_TYPES);

///////////////////////////////////////////////////////////////////
static void cumprodBpScanValidate(NDArray* x, NDArray* g, NDArray* z) {
  if (x->dataType() != z->dataType() || g->dataType() != z->dataType())
    THROW_EXCEPTION("cumprodBpScan: x, gradOut and output must share one storage dtype");
  if (x->lengthOf() != z->lengthOf() || g->lengthOf() != z->lengthOf())
    THROW_EXCEPTION("cumprodBpScan: x, gradOut and output must have equal lengths");
}

void cumprodBpScan(LaunchContext* context, NDArray* x, NDArray* g, NDArray* z, bool exclusive, bool reverse) {
  cumprodBpScanValidate(x, g, z);
  const LongType length = x->lengthOf();
  if (length == 0) return;

  NDArray::prepareSpecialUse({z}, {x, g});
  const LongType* xShapeInfo = x->specialShapeInfo();
  const LongType* gShapeInfo = g->specialShapeInfo();
  const LongType* zShapeInfo = z->specialShapeInfo();
  const LongType numLines = 1;
  BUILD_SINGLE_SELECTOR(x->dataType(), cumprodBpScan_,
                        (context, x->specialBuffer(), xShapeInfo, nullptr, g->specialBuffer(), gShapeInfo, nullptr,
                         z->specialBuffer(), zShapeInfo, nullptr, numLines, length, exclusive, reverse),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({z}, {x, g});
}

void cumprodBpScan(LaunchContext* context, NDArray* x, NDArray* g, NDArray* z, const std::vector<LongType>& dims,
                   bool exclusive, bool reverse) {
  if (dims.empty() || x->rankOf() == 0) {
    cumprodBpScan(context, x, g, z, exclusive, reverse);
    return;
  }
  cumprodBpScanValidate(x, g, z);
  if (x->lengthOf() == 0) return;

  std::vector<LongType> xDims(dims);
  std::vector<LongType> gDims(dims);
  std::vector<LongType> zDims(dims);
  auto xPack = ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), xDims.data(),
                                                                 static_cast<LongType>(xDims.size()));
  auto gPack = ConstantTadHelper::getInstance().tadForDimensions(g->shapeInfo(), gDims.data(),
                                                                 static_cast<LongType>(gDims.size()));
  auto zPack = ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(), zDims.data(),
                                                                 static_cast<LongType>(zDims.size()));
  const LongType numLines = xPack->numberOfTads();
  const LongType lineLength = shape::length(xPack->primaryShapeInfo());
  if (gPack->numberOfTads() != numLines || shape::length(gPack->primaryShapeInfo()) != lineLength)
    THROW_EXCEPTION("cumprodBpScan: x and gradOut TADs along the scan dimensions differ");
  if (zPack->numberOfTads() != numLines || shape::length(zPack->primaryShapeInfo()) != lineLength)
    THROW_EXCEPTION("cumprodBpScan: x and output TADs along the scan dimensions differ");
  if (numLines == 0 || lineLength == 0) return;

  NDArray::prepareSpecialUse({z}, {x, g});
  const LongType* xLineShapeInfo = xPack->specialShapeInfo();
  const LongType* xLineOffsets = xPack->specialOffsets();
  const LongType* gLineShapeInfo = gPack->specialShapeInfo();
  const LongType* gLineOffsets = gPack->specialOffsets();
  const LongType* zLineShapeInfo = zPack->specialShapeInfo();
  const LongType* zLineOffsets = zPack->specialOffsets();
  BUILD_SINGLE_SELECTOR(x->dataType(), cumprodBpScan_,
                        (context, x->specialBuffer(), xLineShapeInfo, xLineOffsets, g->specialBuffer(),
                         gLineShapeInfo, gLineOffsets, z->specialBuffer(), zLineShapeInfo, zLineOffsets, numLines,
                         lineLength, exclusive, reverse),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({z}, {x, g});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
