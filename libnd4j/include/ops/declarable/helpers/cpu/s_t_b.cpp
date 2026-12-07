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
// @author Yurii Shyrma (iuriish@yahoo.com)
// @author raver119@gmail.com
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/s_t_b.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#if NOT_EXCLUDED(OP_space_to_batch)
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {

inline bool stbDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void stbRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 65536) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void batchToSpace_(NDArray& input, NDArray& output, const sd::LongType cropBottom,
                          const sd::LongType cropTop, const sd::LongType cropLeft, const sd::LongType cropRight) {
  const sd::LongType zLen = output.lengthOf();
  if (zLen == 0) return;

  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();

  const sd::LongType* xShapeInfo = input.shapeInfo();
  const sd::LongType* zShapeInfo = output.shapeInfo();

  const sd::LongType bS = xShapeInfo[1];
  const sd::LongType iH = xShapeInfo[2];
  const sd::LongType iW = xShapeInfo[3];
  const sd::LongType iC = xShapeInfo[4];
  const sd::LongType oH = iH - cropTop - cropBottom;
  const sd::LongType oW = iW - cropRight - cropLeft;
  const size_t totalBytes = static_cast<size_t>(zLen) * sizeof(T) * 2;

  if (oH <= 0 || oW <= 0) return;

  if (stbDenseC_(xShapeInfo) && stbDenseC_(zShapeInfo)) {
    const sd::LongType xStr0 = xShapeInfo[5], xStr1 = xShapeInfo[6], xStr2 = xShapeInfo[7];
    const sd::LongType zStr0 = zShapeInfo[5], zStr1 = zShapeInfo[6];
    const size_t rowBytes = static_cast<size_t>(oW * iC) * sizeof(T);
    const sd::LongType totalRows = bS * oH;
    stbRunSpinOrParallel_(totalRows, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType bh = start; bh < stop; ++bh) {
        const sd::LongType b = bh / oH;
        const sd::LongType oh = bh % oH;
        const T* srcRow = x + b * xStr0 + (oh + cropBottom) * xStr1 + cropLeft * xStr2;
        T* dstRow = z + b * zStr0 + oh * zStr1;
        std::memcpy(dstRow, srcRow, rowBytes);
      }
    });
    return;
  }

  const sd::LongType xStr0 = xShapeInfo[5], xStr1 = xShapeInfo[6], xStr2 = xShapeInfo[7], xStr3 = xShapeInfo[8];
  const sd::LongType zStr0 = zShapeInfo[5], zStr1 = zShapeInfo[6], zStr2 = zShapeInfo[7], zStr3 = zShapeInfo[8];
  const sd::LongType totalRows = bS * oH;
  stbRunSpinOrParallel_(totalRows, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType bh = start; bh < stop; ++bh) {
      const sd::LongType b = bh / oH;
      const sd::LongType oh = bh % oH;
      const sd::LongType h = oh + cropBottom;
      const sd::LongType xBase = b * xStr0 + h * xStr1;
      const sd::LongType zBase = b * zStr0 + oh * zStr1;
      for (sd::LongType ow = 0; ow < oW; ++ow) {
        const sd::LongType w = ow + cropLeft;
        const sd::LongType xW = xBase + w * xStr2;
        const sd::LongType zW = zBase + ow * zStr2;
        for (sd::LongType c = 0; c < iC; ++c) {
          z[zW + c * zStr3] = x[xW + c * xStr3];
        }
      }
    }
  });
}

BUILD_SINGLE_TEMPLATE( void batchToSpace_,
                      (NDArray& input, NDArray& output, const sd::LongType cropBottom, const sd::LongType cropTop,
                       const sd::LongType cropLeft, const sd::LongType cropRight),
                      SD_COMMON_TYPES);

//////////////////////////////////////////////////////////////////////////
void batchToSpace(sd::LaunchContext* context, NDArray input, NDArray& output, const sd::LongType cropBottom,
                  const sd::LongType cropTop, const sd::LongType cropLeft, const sd::LongType cropRight,
                  const sd::LongType blockSize) {
  // [bS*blockSize*blockSize, H/blockSize, W/blockSize, iC] is rearranged/permuted to [bS, oH, oW, iC]
  // oH = H - cropTop  - cropBottom
  // oW = W - cropLeft - cropRight

  std::vector<sd::LongType> shape =  {blockSize, blockSize, output.sizeAt(0), input.sizeAt(1), input.sizeAt(2), input.sizeAt(3)};
  NDArray *inputRearranged0 = input.reshape('c', shape);
  inputRearranged0->permutei({2, 3, 0, 4, 1, 5}, false, false);

  if (input.lengthOf() == output.lengthOf())
    output.assign(inputRearranged0);
  else {
    std::vector<sd::LongType> temp = {output.sizeAt(0), input.sizeAt(1) * blockSize, input.sizeAt(2) * blockSize, input.sizeAt(3)};
    NDArray *inputRearranged1 = inputRearranged0->reshape('c', temp);
    BUILD_SINGLE_SELECTOR(input.dataType(), batchToSpace_,
                          (*inputRearranged1, output, cropBottom, cropTop, cropLeft, cropRight), SD_COMMON_TYPES);
    delete inputRearranged1;
  }
  delete inputRearranged0;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void batchToSpaceND_(NDArray* input, NDArray* crop, NDArray* output,
                            const LongType numOfSpatialDims) {
  const sd::LongType zLen = output->lengthOf();
  if (zLen == 0) return;

  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  const sd::LongType rank = input->rankOf();
  const sd::LongType* xShapeInfo = input->shapeInfo();
  const sd::LongType* zShapeInfo = output->shapeInfo();
  const sd::LongType* zShape = shape::shapeOf(zShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType* zStride = shape::stride(zShapeInfo);

  // Hoist crop metadata ONCE outside the parallel loop (previously called crop->e<>() per element!).
  sd::LongType cropLeft[SD_MAX_RANK] = {};
  for (sd::LongType j = 1; j <= numOfSpatialDims; ++j) {
    cropLeft[j] = crop->e<sd::LongType>(j - 1, 0);
  }
  const size_t totalBytes = static_cast<size_t>(zLen) * sizeof(T) * 2;

  // Dense C-order row-wise memcpy fast path over the trailing contiguous block after spatial dims
  // (or over the last dimension when numOfSpatialDims == rank - 1).
  if (rank >= 2 && stbDenseC_(xShapeInfo) && stbDenseC_(zShapeInfo)) {
    const int outerRank = static_cast<int>(numOfSpatialDims + 1 < rank ? numOfSpatialDims + 1 : rank - 1);
    sd::LongType innerLen = 1;
    for (int d = outerRank; d < rank; ++d) innerLen *= zShape[d];
    const sd::LongType numBlocks = zLen / innerLen;
    const size_t blockBytes = static_cast<size_t>(innerLen) * sizeof(T);
    const sd::LongType lastCrop = (outerRank == rank - 1 && numOfSpatialDims >= rank - 1) ? cropLeft[rank - 1] : 0;
    const sd::LongType lastCropOffset = lastCrop * xStride[rank - 1];

    stbRunSpinOrParallel_(numBlocks, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      sd::LongType coords[SD_MAX_RANK];
      for (sd::LongType blk = start; blk < stop; ++blk) {
        INDEX2COORDS(blk, outerRank, zShape, coords);
        for (int j = 1; j <= numOfSpatialDims && j < outerRank; ++j) {
          coords[j] += cropLeft[j];
        }
        sd::LongType xBase = 0;
        COORDS2INDEX(outerRank, xStride, coords, xBase);
        std::memcpy(z + blk * innerLen, x + xBase + lastCropOffset, blockBytes);
      }
    });
    return;
  }

  stbRunSpinOrParallel_(zLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    sd::LongType zCoords[SD_MAX_RANK], xCoords[SD_MAX_RANK];
    for (sd::LongType i = start; i < stop; i++) {
      INDEX2COORDS(i, rank, zShape, zCoords);
      std::memcpy(xCoords, zCoords, static_cast<size_t>(rank) * sizeof(sd::LongType));
      for (sd::LongType j = 1; j <= numOfSpatialDims; ++j) {
        xCoords[j] += cropLeft[j];
      }
      sd::LongType zOffset, xOffset;
      COORDS2INDEX(rank, zStride, zCoords, zOffset);
      COORDS2INDEX(rank, xStride, xCoords, xOffset);
      z[zOffset] = x[xOffset];
    }
  });
}

BUILD_SINGLE_TEMPLATE( void batchToSpaceND_,
                      (NDArray* input, NDArray* crop, NDArray* output, const sd::LongType numOfSpatialDims),
                      SD_COMMON_TYPES);

//////////////////////////////////////////////////////////////////////////
void batchToSpaceND(sd::LaunchContext* context, NDArray& input, NDArray& blockShape, NDArray& crop,
                    NDArray& output){
  // 4D example, numOfSpatialDims = 2 - two spatial dimensions
  // [bS*blockShape[0]*blockShape[1], iH, iW, iC] is rearranged/permuted to [bS, iH*blockShape[0] - cropTop  -
  // cropBottom, iW*blockShape[1] - cropLeft - cropRight, iC]

  const sd::LongType rank = input.rankOf();
  const sd::LongType numOfSpatialDims = blockShape.sizeAt(0);

  //*** construct reshaping std::vector for first reshape of input array ***//

  std::vector<sd::LongType> temp(numOfSpatialDims + rank);

  sd::LongType i;
  for (i = 0; i < numOfSpatialDims; ++i) temp[i] = blockShape.e<sd::LongType>(i);
  temp[i++] = output.sizeAt(0);
  for (sd::LongType j = 1; j < rank; ++i, ++j) temp[i] = input.sizeAt(j);

  NDArray *inputRearranged0 = input.reshape('c', temp);

  //*** construct permuting std::vector for permutation of input array ***//

  temp[0] = numOfSpatialDims;

  for (i = 1; i <= numOfSpatialDims; ++i) {
    temp[2 * i - 1] = numOfSpatialDims + i;
    temp[2 * i] = i - 1;
  }
  for (i = 2 * numOfSpatialDims + 1; i < static_cast<sd::LongType>(temp.size()); ++i) temp[i] = i;

  inputRearranged0->permutei(temp, false, false);

  if (input.lengthOf() == output.lengthOf()) {
    output.assign(inputRearranged0);
  } else {
    //*** construct reshaping std::vector for second reshape of input array ***//

    temp.resize(rank);

    temp[0] = output.sizeAt(0);

    for (i = 1; i < rank; ++i)
      temp[i] = (i <= numOfSpatialDims) ? input.sizeAt(i) * blockShape.e<sd::LongType>(i - 1) : input.sizeAt(i);

    NDArray *inputRearranged1 = inputRearranged0->reshape('c', temp);

    BUILD_SINGLE_SELECTOR(input.dataType(), batchToSpaceND_, (inputRearranged1, &crop, &output, numOfSpatialDims),
                          SD_COMMON_TYPES);
    delete inputRearranged1;
  }
  delete inputRearranged0;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void spaceToBatch_(NDArray& input, NDArray& output, const sd::LongType padBottom,
                          const sd::LongType padTop, const sd::LongType padLeft, const sd::LongType padRight) {
  const sd::LongType zLen = output.lengthOf();
  if (zLen == 0) return;

  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();

  const sd::LongType* xShapeInfo = input.shapeInfo();
  const sd::LongType* zShapeInfo = output.shapeInfo();

  const sd::LongType bS = zShapeInfo[1];
  const sd::LongType oH = zShapeInfo[2];
  const sd::LongType oW = zShapeInfo[3];
  const sd::LongType iC = zShapeInfo[4];
  const size_t totalBytes = static_cast<size_t>(zLen) * sizeof(T) * 2;
  const T zero = static_cast<T>(0);

  if (stbDenseC_(xShapeInfo) && stbDenseC_(zShapeInfo)) {
    const sd::LongType xStr0 = xShapeInfo[5], xStr1 = xShapeInfo[6];
    const sd::LongType zStr0 = zShapeInfo[5], zStr1 = zShapeInfo[6];
    const sd::LongType hEnd = oH - padTop;
    const sd::LongType wStart = std::max<sd::LongType>(0, padLeft);
    const sd::LongType wEnd = std::min<sd::LongType>(oW, oW - padRight);
    const sd::LongType midCols = wEnd > wStart ? (wEnd - wStart) : 0;
    const size_t midBytes = static_cast<size_t>(midCols * iC) * sizeof(T);
    const sd::LongType totalRows = bS * oH;

    stbRunSpinOrParallel_(totalRows, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType bh = start; bh < stop; ++bh) {
        const sd::LongType b = bh / oH;
        const sd::LongType h = bh % oH;
        T* zRow = z + b * zStr0 + h * zStr1;
        if (h < padBottom || h >= hEnd || midCols <= 0) {
          std::fill_n(zRow, oW * iC, zero);
        } else {
          if (wStart > 0) std::fill_n(zRow, wStart * iC, zero);
          const T* xRow = x + b * xStr0 + (h - padBottom) * xStr1 + (wStart - padLeft) * iC;
          std::memcpy(zRow + wStart * iC, xRow, midBytes);
          if (wEnd < oW) std::fill_n(zRow + wEnd * iC, (oW - wEnd) * iC, zero);
        }
      }
    });
    return;
  }

  const sd::LongType xStr0 = xShapeInfo[5], xStr1 = xShapeInfo[6], xStr2 = xShapeInfo[7], xStr3 = xShapeInfo[8];
  const sd::LongType zStr0 = zShapeInfo[5], zStr1 = zShapeInfo[6], zStr2 = zShapeInfo[7], zStr3 = zShapeInfo[8];
  const sd::LongType hEnd = oH - padTop;
  const sd::LongType wEnd = oW - padRight;
  const sd::LongType totalRows = bS * oH;
  stbRunSpinOrParallel_(totalRows, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType bh = start; bh < stop; ++bh) {
      const sd::LongType b = bh / oH;
      const sd::LongType h = bh % oH;
      const bool inH = (h >= padBottom && h < hEnd);
      const sd::LongType zBase = b * zStr0 + h * zStr1;
      const sd::LongType xBase = inH ? (b * xStr0 + (h - padBottom) * xStr1) : 0;
      for (sd::LongType w = 0; w < oW; ++w) {
        const sd::LongType zW = zBase + w * zStr2;
        if (inH && w >= padLeft && w < wEnd) {
          const sd::LongType xW = xBase + (w - padLeft) * xStr2;
          for (sd::LongType c = 0; c < iC; ++c) z[zW + c * zStr3] = x[xW + c * xStr3];
        } else {
          for (sd::LongType c = 0; c < iC; ++c) z[zW + c * zStr3] = zero;
        }
      }
    }
  });
}

BUILD_SINGLE_TEMPLATE( void spaceToBatch_,
                      (NDArray& input, NDArray& output, const sd::LongType padBottom, const sd::LongType padTop,
                       const sd::LongType padLeft, const sd::LongType padRight),
                      SD_COMMON_TYPES);

//////////////////////////////////////////////////////////////////////////
void spaceToBatch(sd::LaunchContext* context, NDArray& input, NDArray& output, const sd::LongType padBottom,
                  const sd::LongType padTop, const sd::LongType padLeft, const sd::LongType padRight,
                  const sd::LongType blockSize) {
  // [bS, iH, iW, iC] is rearranged/permuted to [bS*blockSize*blockSize, (iH + padBottom + padTop)/blockSize, (iW +
  // padLeft + padRight)/blockSize, iC]

  std::vector<sd::LongType> shape1 = {blockSize, blockSize, input.sizeAt(0), output.sizeAt(1), output.sizeAt(2), output.sizeAt(3)};
  NDArray *outputRearranged0 = output.reshape('c', shape1,
      false);
  outputRearranged0->permutei({2, 3, 0, 4, 1, 5}, false, false);

  if (input.lengthOf() == output.lengthOf()) {
    outputRearranged0->assign(&input);
  } else {
    std::vector<sd::LongType> shape2 = {input.sizeAt(0), output.sizeAt(1) * blockSize, output.sizeAt(2) * blockSize, output.sizeAt(3)};
    NDArray *outputRearranged1 = outputRearranged0->reshape('c', shape2, false);
    BUILD_SINGLE_SELECTOR(input.dataType(), spaceToBatch_,
                          (input, *outputRearranged1, padBottom, padTop, padLeft, padRight), SD_COMMON_TYPES);

    if (output.buffer() != outputRearranged1->buffer()) outputRearranged0->assign(outputRearranged1);
    delete outputRearranged1;
  }
  delete outputRearranged0;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void spaceToBatchND_(NDArray& input, NDArray& padding, NDArray& output,
                            const LongType numOfSpatialDims) {
  const sd::LongType zLen = output.lengthOf();
  if (zLen == 0) return;

  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();

  const int rank = input.rankOf();
  const sd::LongType* xShapeInfo = input.shapeInfo();
  const sd::LongType* zShapeInfo = output.shapeInfo();
  const sd::LongType* zShape = shape::shapeOf(zShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType* zStride = shape::stride(zShapeInfo);

  // Hoist padding metadata ONCE outside the parallel loop (previously called padding.e<>() per element!).
  sd::LongType padLeft[SD_MAX_RANK] = {};
  sd::LongType padEnd[SD_MAX_RANK] = {};
  for (sd::LongType j = 1; j <= numOfSpatialDims; ++j) {
    padLeft[j] = padding.e<sd::LongType>(j - 1, 0);
    padEnd[j] = zShape[j] - padding.e<sd::LongType>(j - 1, 1);
  }
  const size_t totalBytes = static_cast<size_t>(zLen) * sizeof(T) * 2;
  const T zero = static_cast<T>(0);

  // Dense C-order block fast path over trailing contiguous non-spatial dims (or last dim).
  if (rank >= 2 && stbDenseC_(xShapeInfo) && stbDenseC_(zShapeInfo)) {
    const int outerRank = static_cast<int>(numOfSpatialDims + 1 < rank ? numOfSpatialDims + 1 : rank - 1);
    sd::LongType innerLen = 1;
    for (int d = outerRank; d < rank; ++d) innerLen *= zShape[d];
    const sd::LongType numBlocks = zLen / innerLen;

    if (numOfSpatialDims + 1 < rank) {
      // Every spatial axis is inside outerRank; the entire innerLen tail is either copied or zero-filled.
      const size_t blockBytes = static_cast<size_t>(innerLen) * sizeof(T);
      stbRunSpinOrParallel_(numBlocks, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        sd::LongType coords[SD_MAX_RANK];
        for (sd::LongType blk = start; blk < stop; ++blk) {
          INDEX2COORDS(blk, outerRank, zShape, coords);
          bool within = true;
          for (int j = 1; j <= numOfSpatialDims; ++j) {
            if (coords[j] < padLeft[j] || coords[j] >= padEnd[j]) {
              within = false;
              break;
            }
            coords[j] -= padLeft[j];
          }
          T* dst = z + blk * innerLen;
          if (within) {
            sd::LongType xBase = 0;
            COORDS2INDEX(outerRank, xStride, coords, xBase);
            std::memcpy(dst, x + xBase, blockBytes);
          } else {
            std::fill_n(dst, innerLen, zero);
          }
        }
      });
      return;
    } else {
      // numOfSpatialDims == rank - 1: last axis is also spatial, split each row into [leftZero, midCopy, rightZero].
      const sd::LongType lastDim = rank - 1;
      const sd::LongType lastLeft = padLeft[lastDim];
      const sd::LongType lastEnd = padEnd[lastDim];
      const sd::LongType midStart = std::max<sd::LongType>(0, lastLeft);
      const sd::LongType midEnd = std::min<sd::LongType>(innerLen, lastEnd);
      const sd::LongType midLen = midEnd > midStart ? (midEnd - midStart) : 0;
      const size_t midBytes = static_cast<size_t>(midLen) * sizeof(T);
      const sd::LongType xMidOff = (midStart - lastLeft);

      stbRunSpinOrParallel_(numBlocks, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        sd::LongType coords[SD_MAX_RANK];
        for (sd::LongType blk = start; blk < stop; ++blk) {
          INDEX2COORDS(blk, outerRank, zShape, coords);
          bool within = (midLen > 0);
          for (int j = 1; j < outerRank && within; ++j) {
            if (coords[j] < padLeft[j] || coords[j] >= padEnd[j]) {
              within = false;
              break;
            }
            coords[j] -= padLeft[j];
          }
          T* dst = z + blk * innerLen;
          if (!within) {
            std::fill_n(dst, innerLen, zero);
          } else {
            sd::LongType xBase = 0;
            COORDS2INDEX(outerRank, xStride, coords, xBase);
            if (midStart > 0) std::fill_n(dst, midStart, zero);
            std::memcpy(dst + midStart, x + xBase + xMidOff, midBytes);
            if (midEnd < innerLen) std::fill_n(dst + midEnd, innerLen - midEnd, zero);
          }
        }
      });
      return;
    }
  }

  stbRunSpinOrParallel_(zLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    sd::LongType zCoords[SD_MAX_RANK], xCoords[SD_MAX_RANK];
    for (sd::LongType i = start; i < stop; i++) {
      INDEX2COORDS(i, rank, zShape, zCoords);
      sd::LongType zOffset;
      COORDS2INDEX(rank, zStride, zCoords, zOffset);
      std::memcpy(xCoords, zCoords, static_cast<size_t>(rank) * sizeof(LongType));

      bool within = true;
      for (sd::LongType j = 1; j <= numOfSpatialDims; ++j) {
        if (zCoords[j] < padLeft[j] || zCoords[j] >= padEnd[j]) {
          within = false;
          break;
        }
        xCoords[j] = zCoords[j] - padLeft[j];
      }

      if (within) {
        sd::LongType xOffset;
        COORDS2INDEX(rank, xStride, xCoords, xOffset);
        z[zOffset] = x[xOffset];
      } else {
        z[zOffset] = zero;
      }
    }
  });
}

BUILD_SINGLE_TEMPLATE( void spaceToBatchND_,
                      (NDArray& input, NDArray& padding, NDArray& output,
                       const sd::LongType numOfSpatialDims),
                      SD_COMMON_TYPES);

//////////////////////////////////////////////////////////////////////////
void spaceToBatchND(sd::LaunchContext* context, NDArray& input, NDArray& blockShape, NDArray& padding,
                    NDArray& output) {
  // 4D example with two spatial dimensions
  // [bS, iH, iW, iC] is rearranged/permuted to [bS*blockShape[0]*blockShape[1], (iH + padBottom +
  // padTop)/blockShape[0], (iW + padLeft + padRight)/blockShape[1], iC]

  const sd::LongType rank = input.rankOf();

  const sd::LongType numOfSpatialDims = blockShape.sizeAt(0);

  //*** construct reshaping std::vector for first reshape of output array ***//
  std::vector<sd::LongType> temp(numOfSpatialDims + rank);

  int i;
  for (i = 0; i < numOfSpatialDims; ++i) temp[i] = blockShape.e<sd::LongType>(i);
  temp[i++] = input.sizeAt(0);
  for (int j = 1; j < rank; ++i, ++j) temp[i] = output.sizeAt(j);

  NDArray *outputRearranged0 = output.reshape('c', temp, false);

  //*** construct permuting std::vector for permutation of output array ***//

  temp[0] = numOfSpatialDims;

  for (i = 1; i <= numOfSpatialDims; ++i) {
    temp[2 * i - 1] = numOfSpatialDims + i;
    temp[2 * i] = i - 1;
  }
  for (i = 2 * numOfSpatialDims + 1; i < static_cast<int>(temp.size()); ++i) temp[i] = i;

  outputRearranged0->permutei(temp, false, false);

  // ****** //

  if (input.lengthOf() == output.lengthOf()) {
    outputRearranged0->assign(&input);
  } else {
    //*** construct reshaping std::vector for second reshape of output array ***//
    temp.resize(rank);

    temp[0] = input.sizeAt(0);

    for (i = 1; i < rank; ++i)
      temp[i] = (i <= numOfSpatialDims) ? output.sizeAt(i) * blockShape.e<sd::LongType>(i - 1) : output.sizeAt(i);

    NDArray *outputRearranged1 = outputRearranged0->reshape('c', temp, false);

    BUILD_SINGLE_SELECTOR(input.dataType(), spaceToBatchND_, (input, padding, *outputRearranged1, numOfSpatialDims),
                          SD_COMMON_TYPES);

    if (output.buffer() != outputRearranged1->buffer()) outputRearranged0->assign(outputRearranged1);
    delete outputRearranged1;
  }
  delete outputRearranged0;
}


}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif