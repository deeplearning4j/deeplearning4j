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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <helpers/Loops.h>
#include <helpers/LoopsCoordsHelper.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <thread>
#include <type_traits>
#if NOT_EXCLUDED(OP_pad)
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

inline bool padDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void padRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 65536) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
#if defined(__aarch64__)
  // Small <=4-core ARM64 clusters (e.g. Raspberry Pi 4B Cortex-A72) saturate DRAM write bandwidth
  // on pure copy/pad workloads at 2 threads; 4 threads thrash the shared 1 MB L2 (1.77x slower).
  static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
  const int physMax = std::min(kSmallArmCluster ? 2 : 16, envMax);
#else
  const int physMax = std::min(16, envMax);
#endif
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

template <typename T, size_t constRank>
static void copy_core_rank(const T* x, T* coreZ, const sd::LongType* xShapes, const sd::LongType* xStrides,
                           const sd::LongType* zStrides, sd::LongType start, sd::LongType stop) {
  static_assert(constRank > 1, "implement rank 1 directly");
  const sd::LongType loop_count = stop - start;
  sd::ZipCoordsState<constRank - 1> cst;
  sd::zip_size_t offset = sd::init_coords<constRank - 1>(cst, start, xShapes, xStrides, zStrides);
  auto lastStrideX = xStrides[constRank - 1];
  auto lastStrideZ = zStrides[constRank - 1];
  auto inputLastSize = xShapes[constRank - 1];
  if (lastStrideZ == 1 && lastStrideX == 1) {
    const size_t rowBytes = static_cast<size_t>(inputLastSize) * sizeof(T);
    for (sd::LongType k = 0; k < loop_count; k++) {
      std::memcpy(&(coreZ[offset.second]), &(x[offset.first]), rowBytes);
      offset = sd::inc_coords<constRank - 1>(cst, offset);
    }
  } else {
    for (sd::LongType k = 0; k < loop_count; k++) {
      auto xPtr = &(x[offset.first]);
      auto zPtr = &(coreZ[offset.second]);
      for (sd::LongType i = 0; i < inputLastSize; i++) {
        zPtr[i * lastStrideZ] = xPtr[i * lastStrideX];
      }
      offset = sd::inc_coords<constRank - 1>(cst, offset);
    }
  }
}

template <typename T>
void copy_core_generic(int rank, const T* x, T* coreZ, const sd::LongType* xShapes, const sd::LongType* xStrides,
                       const sd::LongType* zStrides, sd::LongType start, sd::LongType stop) {
  auto lastStrideX = xStrides[rank - 1];
  auto lastStrideZ = zStrides[rank - 1];
  auto inputLastSize = xShapes[rank - 1];
  sd::LongType coords[SD_MAX_RANK] = {};
  sd::LongType* ptrCoords = (sd::LongType*)&coords;

  zip_size_t offset = {};
  if (rank > 1) {
    INDEX2COORDS(start, rank - 1, xShapes, ptrCoords);
    COORDS2INDEX(rank - 1, xStrides, ptrCoords, offset.first);
    COORDS2INDEX(rank - 1, zStrides, ptrCoords, offset.second);
  }
  if (lastStrideZ == 1 && lastStrideX == 1) {
    const size_t rowBytes = static_cast<size_t>(inputLastSize) * sizeof(T);
    for (sd::LongType k = 0; k < stop - start; k++) {
      std::memcpy(&(coreZ[offset.second]), &(x[offset.first]), rowBytes);
      offset = inc_coords(xShapes, xStrides, zStrides, ptrCoords, offset, rank - 1);
    }
  } else {
    for (sd::LongType k = 0; k < stop - start; k++) {
      auto xPtr = &(x[offset.first]);
      auto zPtr = &(coreZ[offset.second]);
      for (sd::LongType i = 0; i < inputLastSize; i++) {
        zPtr[i * lastStrideZ] = xPtr[i * lastStrideX];
      }
      offset = inc_coords(xShapes, xStrides, zStrides, ptrCoords, offset, rank - 1);
    }
  }
}
//////////////////////////////////////////////////////////////////////////
template <typename T>
void pad_(const int mode, NDArray& input, NDArray& paddings, NDArray& output, NDArray& padValue) {
  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();

  const sd::LongType* xShape = input.shapeOf();
  const sd::LongType* zShape = output.shapeOf();

  const int rank = input.rankOf();  // both input and output have the same rank
  const int rankMinusOne = rank - 1;
  const auto zLen = output.lengthOf();
  if (zLen == 0) return;
  const size_t zTotalBytes = static_cast<size_t>(zLen) * sizeof(T) * 2;

  if (mode == 0) {  // CONSTANT case

    T padVal = padValue.e<T>(0);

    auto xShapes = input.shapeOf();
    auto xStrides = input.stridesOf();
    auto zStrides = output.stridesOf();
    sd::LongType paddingOffsetCoords[SD_MAX_RANK] = {};
    sd::LongType* ptrPaddingCoords = (sd::LongType*)&paddingOffsetCoords;
    bool all_paddings_zero = true;
    int numPaddedAxes = 0;
    int singlePadAxis = -1;
    sd::LongType singleP0 = 0;
    sd::LongType singleP1 = 0;
    for (int j = 0; j < rank; j++) {
      auto p0 = paddings.e<sd::LongType>(j, 0);
      auto p1 = paddings.e<sd::LongType>(j, 1);
      paddingOffsetCoords[j] = p0;

      if (p0 != 0 || p1 != 0) {
        all_paddings_zero = false;
        ++numPaddedAxes;
        singlePadAxis = j;
        singleP0 = p0;
        singleP1 = p1;
      }
    }

    // Zero-padding dense C-order fast path: pure contiguous copy.
    if (all_paddings_zero && padDenseC_(input.shapeInfo()) && padDenseC_(output.shapeInfo())) {
      const sd::LongType inLen = input.lengthOf();
      if (inLen == 0) return;
      if (x != z) {
        padRunSpinOrParallel_(inLen, static_cast<size_t>(inLen) * sizeof(T) * 2, [=](sd::LongType start, sd::LongType stop) {
          std::memcpy(z + start, x + start, static_cast<size_t>(stop - start) * sizeof(T));
        });
      }
      return;
    }

    // Single-axis dense C-order CONSTANT pad fast path: writes each output element ONCE
    // (fills left/right pad borders and memcpys the contiguous core in one spin-pool pass),
    // eliminating output.assign(padVal, true)'s full-buffer OpenMP double write on 1D audio conv
    // and relative-position pads (Piper dp.flows/enc_p, Kokoro HiFi-GAN/iSTFTNet).
    if (!all_paddings_zero && numPaddedAxes == 1 && singlePadAxis >= 0 && singleP0 >= 0 && singleP1 >= 0 &&
        padDenseC_(input.shapeInfo()) && padDenseC_(output.shapeInfo()) && x != z) {
      sd::LongType innerElems = 1;
      for (int d = singlePadAxis + 1; d < rank; ++d) innerElems *= xShapes[d];
      const sd::LongType inSpan = xShapes[singlePadAxis] * innerElems;
      const sd::LongType outSpan = zShape[singlePadAxis] * innerElems;
      const sd::LongType leftElems = singleP0 * innerElems;
      const sd::LongType rightElems = singleP1 * innerElems;
      const sd::LongType inLen = input.lengthOf();
      const sd::LongType outerCount = (outSpan > 0) ? (zLen / outSpan) : 0;
      if (outSpan > 0 && leftElems + inSpan + rightElems == outSpan &&
          outerCount * inSpan == inLen && outerCount * outSpan == zLen) {
        if (outerCount == 1 && zLen > 16384) {
          if (leftElems > 0) {
            padRunSpinOrParallel_(leftElems, static_cast<size_t>(leftElems) * sizeof(T),
                                  [=](sd::LongType start, sd::LongType stop) {
                                    std::fill_n(z + start, stop - start, padVal);
                                  });
          }
          if (inSpan > 0) {
            padRunSpinOrParallel_(inSpan, static_cast<size_t>(inSpan) * sizeof(T) * 2,
                                  [=](sd::LongType start, sd::LongType stop) {
                                    std::memcpy(z + leftElems + start, x + start,
                                                static_cast<size_t>(stop - start) * sizeof(T));
                                  });
          }
          if (rightElems > 0) {
            T* zRight = z + leftElems + inSpan;
            padRunSpinOrParallel_(rightElems, static_cast<size_t>(rightElems) * sizeof(T),
                                  [=](sd::LongType start, sd::LongType stop) {
                                    std::fill_n(zRight + start, stop - start, padVal);
                                  });
          }
          return;
        }
        const size_t inSpanBytes = static_cast<size_t>(inSpan) * sizeof(T);
        padRunSpinOrParallel_(outerCount, zTotalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType r = start; r < stop; ++r) {
            T* zr = z + r * outSpan;
            const T* xr = x + r * inSpan;
            if (leftElems > 0) std::fill_n(zr, leftElems, padVal);
            if (inSpan > 0) std::memcpy(zr + leftElems, xr, inSpanBytes);
            if (rightElems > 0) std::fill_n(zr + leftElems + inSpan, rightElems, padVal);
          }
        });
        return;
      }
    }

    sd::LongType paddingOffset;
    COORDS2INDEX(rank, zStrides, ptrPaddingCoords, paddingOffset);

    auto inputLastSize = xShapes[rank - 1];

    // fill everything with padding Value
    if (!all_paddings_zero) output.assign(padVal, true);

    // an empty input has no core: the output is padding only
    const sd::LongType inLen = input.lengthOf();
    if (inLen == 0) return;

    // fill the core from input
    auto coreZ = &(z[paddingOffset]);
    // iterate over core
    auto len = inLen / inputLastSize;
    const size_t inBytes = static_cast<size_t>(inLen) * sizeof(T) * 2;

    const auto maxThreads = std::min(16, std::max(1, sd::Environment::getInstance().maxMasterThreads()));
    if (len < maxThreads && inBytes > 65536) {
      // Fewer rows than threads (a single long row included): threads take element runs that
      // may start or end inside a row, so the copy uses every thread like the per-element CUDA kernel.
      const sd::LongType lastStrideX = xStrides[rankMinusOne];
      const sd::LongType lastStrideZ = zStrides[rankMinusOne];
      padRunSpinOrParallel_(inLen, inBytes, [=](sd::LongType start, sd::LongType stop) {
        sd::LongType rowCoords[SD_MAX_RANK] = {};
        sd::LongType linear = start;
        while (linear < stop) {
          const sd::LongType row = linear / inputLastSize;
          const sd::LongType column = linear % inputLastSize;
          const sd::LongType count = std::min<sd::LongType>(inputLastSize - column, stop - linear);
          sd::LongType xRowOffset = 0, zRowOffset = 0;
          if (rank > 1) {
            INDEX2COORDS(row, rankMinusOne, xShapes, rowCoords);
            COORDS2INDEX(rankMinusOne, xStrides, rowCoords, xRowOffset);
            COORDS2INDEX(rankMinusOne, zStrides, rowCoords, zRowOffset);
          }
          const T* xPtr = x + xRowOffset + column * lastStrideX;
          T* zPtr = coreZ + zRowOffset + column * lastStrideZ;
          if (lastStrideX == 1 && lastStrideZ == 1) {
            std::memcpy(zPtr, xPtr, static_cast<size_t>(count) * sizeof(T));
          } else {
            for (sd::LongType i = 0; i < count; i++) zPtr[i * lastStrideZ] = xPtr[i * lastStrideX];
          }
          linear += count;
        }
      });
      return;
    }

    padRunSpinOrParallel_(len, inBytes, [=](sd::LongType start, sd::LongType stop) {
      if (rank == 3) {
        copy_core_rank<T, 3>(x, coreZ, xShapes, xStrides, zStrides, start, stop);
      } else if (rank == 4) {
        copy_core_rank<T, 4>(x, coreZ, xShapes, xStrides, zStrides, start, stop);
      } else if (rank == 5) {
        copy_core_rank<T, 5>(x, coreZ, xShapes, xStrides, zStrides, start, stop);
      } else {
        copy_core_generic(rank, x, coreZ, xShapes, xStrides, zStrides, start, stop);
      }
    });

  } else {  // REFLECT and SYMMETRIC cases

    const sd::LongType shift1 = mode == 1 ? 0 : 1;  // REFLECT : SYMMETRIC
    const sd::LongType shift2 = mode == 1 ? 2 : 1;  // REFLECT : SYMMETRIC

    // Left paddings are read once, as integers, outside the per-element loop.
    sd::LongType leftPaddings[SD_MAX_RANK] = {};
    for (int j = 0; j < rank; ++j) leftPaddings[j] = paddings.e<sd::LongType>(j, 0);
    const sd::LongType* xStrides = input.stridesOf();
    const sd::LongType* zStrides = output.stridesOf();

    // Dense C-order row-wise fast path: compute outer coordinates once per row and memcpy the
    // unpadded middle span along the trailing axis.
    if (rank >= 1 && padDenseC_(input.shapeInfo()) && padDenseC_(output.shapeInfo()) && leftPaddings[rankMinusOne] >= 0) {
      const sd::LongType zLast = zShape[rankMinusOne];
      const sd::LongType xLast = xShape[rankMinusOne];
      const sd::LongType leftLast = leftPaddings[rankMinusOne];
      const sd::LongType numRows = zLen / zLast;
      const bool lastUnpadded = (xLast == zLast);
      const sd::LongType midStart = std::min<sd::LongType>(zLast, leftLast);
      const sd::LongType midEnd = std::min<sd::LongType>(zLast, leftLast + xLast);
      const size_t midBytes = midEnd > midStart ? static_cast<size_t>(midEnd - midStart) * sizeof(T) : 0;

      // Wave 113 CPU: Single-row large REFLECT/SYMMETRIC pad (e.g. Kokoro iSTFTNet 1D audio reflect pad):
      // parallelize the contiguous middle span copy across CPU spin pools instead of running single-threaded.
      if (numRows == 1 && !lastUnpadded && midBytes > 65536u && x != z) {
        for (sd::LongType c = 0; c < midStart; ++c) {
          z[c] = x[leftLast - c - shift1];
        }
        const sd::LongType midElems = midEnd - midStart;
        padRunSpinOrParallel_(midElems, midBytes * 2, [=](sd::LongType start, sd::LongType stop) {
          std::memcpy(z + midStart + start, x + start, static_cast<size_t>(stop - start) * sizeof(T));
        });
        for (sd::LongType c = midEnd; c < zLast; ++c) {
          z[c] = x[2 * xLast - (c - leftLast) - shift2];
        }
        return;
      }

      padRunSpinOrParallel_(numRows, zTotalBytes, [=](sd::LongType start, sd::LongType stop) {
        sd::LongType zCoords[SD_MAX_RANK], xCoords[SD_MAX_RANK];
        for (sd::LongType r = start; r < stop; ++r) {
          sd::LongType xRowBase = 0;
          if (rank > 1) {
            INDEX2COORDS(r, rankMinusOne, zShape, zCoords);
            for (int j = 0; j < rankMinusOne; ++j) {
              if (xShape[j] == zShape[j]) {
                xCoords[j] = zCoords[j];
              } else {
                sd::LongType xc = zCoords[j] - leftPaddings[j];
                if (xc < 0)
                  xc = -xc - shift1;
                else if (xc >= xShape[j])
                  xc = 2 * xShape[j] - xc - shift2;
                xCoords[j] = xc;
              }
            }
            COORDS2INDEX(rankMinusOne, xStrides, xCoords, xRowBase);
          }
          const T* xRow = x + xRowBase;
          T* zRow = z + r * zLast;
          if (lastUnpadded) {
            std::memcpy(zRow, xRow, static_cast<size_t>(zLast) * sizeof(T));
          } else {
            for (sd::LongType c = 0; c < midStart; ++c) {
              zRow[c] = xRow[leftLast - c - shift1];
            }
            if (midBytes > 0) {
              std::memcpy(zRow + midStart, xRow, midBytes);
            }
            for (sd::LongType c = midEnd; c < zLast; ++c) {
              zRow[c] = xRow[2 * xLast - (c - leftLast) - shift2];
            }
          }
        }
      });
      return;
    }

    padRunSpinOrParallel_(zLen, zTotalBytes, [=](sd::LongType start, sd::LongType stop) {
      sd::LongType zCoords[SD_MAX_RANK], xCoords[SD_MAX_RANK];

      for (sd::LongType i = start; i < stop; i++) {
        INDEX2COORDS(i, rank, zShape, zCoords);
        sd::LongType zOffset;
        COORDS2INDEX(rank, zStrides, zCoords, zOffset);

        memcpy(xCoords, zCoords, rank * sizeof(sd::LongType));

        for (int j = rankMinusOne; j >= 0; --j) {
          if (xShape[j] == zShape[j]) continue;

          xCoords[j] = zCoords[j] - leftPaddings[j];  // are ready to fill middle (within input dimension range)

          if (xCoords[j] < 0)
            xCoords[j] = -xCoords[j] - shift1;  // means fill from left
          else if (xCoords[j] >= xShape[j])
            xCoords[j] = 2 * xShape[j] - xCoords[j] - shift2;  // means fill from right
        }

        sd::LongType xOffset;
        COORDS2INDEX(rank, xStrides, xCoords, xOffset);
        z[zOffset] = x[xOffset];
      }
    });
  }
}


void pad(sd::LaunchContext* context, const int mode, NDArray& input, NDArray& paddings, NDArray& output,
         NDArray& padValue) {
  BUILD_SINGLE_SELECTOR(input.dataType(), pad_, (mode, input, paddings, output, padValue), SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void mirrorPad_(NDArray& input, NDArray& paddings, NDArray& output, const int mode) {
  // mode:  0 - REFLECT, else - SYMMETRIC
  const int reflBorder = (bool)mode ? 1 : 0;
  const int rank = input.rankOf();
  const sd::LongType outLen = output.lengthOf();
  if (outLen == 0) return;

  // Cache shape information
  const sd::LongType* inShapeInfo = input.shapeInfo();
  const sd::LongType* outShapeInfo = output.shapeInfo();
  const sd::LongType* outShape = shape::shapeOf(outShapeInfo);
  const sd::LongType* inStride = shape::stride(inShapeInfo);
  const sd::LongType* outStride = shape::stride(outShapeInfo);

  // Cache buffers
  T* outBuf = reinterpret_cast<T*>(output.buffer());
  const T* inBuf = reinterpret_cast<T const*>(input.buffer());
  const size_t totalBytes = static_cast<size_t>(outLen) * sizeof(T) * 2;

  if (rank <= 1) {
    // One mirrored axis (the CUDA helper's split too): a [1, n] input is rank 2 and takes the general
    // path, which honours its per-dimension paddings rows
    const sd::LongType inLen = input.lengthOf();
    const auto leftSide = paddings.e<sd::LongType>(0);
    const auto leftSideCorrected = leftSide - reflBorder;
    const sd::LongType len = 2 * (inLen - 1) + leftSide + reflBorder;
    const sd::LongType inStep = rank == 0 ? 0 : inStride[0];
    const sd::LongType outStep = outStride[0];

    padRunSpinOrParallel_(outLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; i++) {
        sd::LongType inIndex;
        if (i < leftSide)  // left side
          inIndex = leftSideCorrected - i;
        else if (i < leftSide + inLen)  // middle
          inIndex = i - leftSide;
        else  // right side
          inIndex = len - i;
        outBuf[i * outStep] = inBuf[inIndex * inStep];
      }
    });
  } else {
    // Cache input sizes on the stack (zero heap allocations)
    sd::LongType inSizes[SD_MAX_RANK] = {};
    sd::LongType leftSides[SD_MAX_RANK] = {};
    sd::LongType leftSidesCorrected[SD_MAX_RANK] = {};
    sd::LongType lens[SD_MAX_RANK] = {};
    // A rank-1 paddings [left, right] pads every dimension alike (as the shape function sizes it)
    const bool paddingsIsRank1 = paddings.rankOf() == 1;

    // Pre-calculate size-related values for each dimension. Paddings are counts, read as integers
    // whatever the data type (a BOOL or narrow-int T would collapse or wrap them).
    for (int j = 0; j < rank; ++j) {
      inSizes[j] = input.sizeAt(j);
      leftSides[j] = paddingsIsRank1 ? paddings.e<sd::LongType>(0) : paddings.e<sd::LongType>(j, 0);
      leftSidesCorrected[j] = leftSides[j] - reflBorder;
      lens[j] = 2 * (inSizes[j] - 1) + leftSides[j] + reflBorder;
    }

    // Dense C-order row-wise fast path: resolve outer axes once per row and memcpy the trailing middle.
    const int lastAxis = rank - 1;
    if (padDenseC_(inShapeInfo) && padDenseC_(outShapeInfo) && leftSides[lastAxis] >= 0) {
      const sd::LongType outLast = outShape[lastAxis];
      const sd::LongType inLast = inSizes[lastAxis];
      const sd::LongType leftLast = leftSides[lastAxis];
      const sd::LongType leftCorrLast = leftSidesCorrected[lastAxis];
      const sd::LongType lenLast = lens[lastAxis];
      const sd::LongType numRows = outLen / outLast;
      const sd::LongType midStart = std::min<sd::LongType>(outLast, leftLast);
      const sd::LongType midEnd = std::min<sd::LongType>(outLast, leftLast + inLast);
      const size_t midBytes = midEnd > midStart ? static_cast<size_t>(midEnd - midStart) * sizeof(T) : 0;

      padRunSpinOrParallel_(numRows, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        sd::LongType inIdx[SD_MAX_RANK], outIdx[SD_MAX_RANK];
        for (sd::LongType r = start; r < stop; ++r) {
          INDEX2COORDS(r, lastAxis, outShape, outIdx);
          for (int j = 0; j < lastAxis; ++j) {
            if (outIdx[j] < leftSides[j])
              inIdx[j] = leftSidesCorrected[j] - outIdx[j];
            else if (outIdx[j] < leftSides[j] + inSizes[j])
              inIdx[j] = outIdx[j] - leftSides[j];
            else
              inIdx[j] = lens[j] - outIdx[j];
          }
          sd::LongType inRowBase = 0;
          COORDS2INDEX(lastAxis, inStride, inIdx, inRowBase);
          const T* srcRow = inBuf + inRowBase;
          T* dstRow = outBuf + r * outLast;
          for (sd::LongType c = 0; c < midStart; ++c) {
            dstRow[c] = srcRow[leftCorrLast - c];
          }
          if (midBytes > 0) {
            std::memcpy(dstRow + midStart, srcRow, midBytes);
          }
          for (sd::LongType c = midEnd; c < outLast; ++c) {
            dstRow[c] = srcRow[lenLast - c];
          }
        }
      });
      return;
    }

    padRunSpinOrParallel_(outLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      // Pre-allocate coordinate arrays
      sd::LongType inIdx[SD_MAX_RANK], outIdx[SD_MAX_RANK];

      for (sd::LongType i = start; i < stop; i++) {
        INDEX2COORDS(i, rank, outShape, outIdx);

        for (int j = 0; j < rank; ++j) {
          if (outIdx[j] < leftSides[j])  // left side
            inIdx[j] = leftSidesCorrected[j] - outIdx[j];
          else if (outIdx[j] >= leftSides[j] && outIdx[j] < leftSides[j] + inSizes[j])  // middle
            inIdx[j] = outIdx[j] - leftSides[j];
          else  // right side
            inIdx[j] = lens[j] - outIdx[j];
        }

        sd::LongType outOffset, inOffset;
        COORDS2INDEX(rank, outStride, outIdx, outOffset);
        COORDS2INDEX(rank, inStride, inIdx, inOffset);
        outBuf[outOffset] = inBuf[inOffset];
      }
    });
  }
}
void mirrorPad(sd::LaunchContext* context, NDArray& input, NDArray& paddings, NDArray& output,
               const int mode) {
  BUILD_SINGLE_SELECTOR(input.dataType(), mirrorPad_, (input, paddings, output, mode), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void mirrorPad_,
                      (NDArray& input, NDArray& paddings, NDArray& output, const int mode),
                      SD_COMMON_TYPES);

////////////////////////////////////////////////////////////////////////


}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif