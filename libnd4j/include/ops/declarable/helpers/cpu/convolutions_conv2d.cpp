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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 18.09.2018
//
#include <array/NDArrayFactory.h>
#include <array/ShapeDescriptor.h>
#include <execution/Threads.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/convolution_compute_target.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/im2col.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <thread>
#include <type_traits>

#if NOT_EXCLUDED(OP_conv2d) || NOT_EXCLUDED(OP_sconv2d) || NOT_EXCLUDED(OP_pointwise_conv2d)

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
size_t cpuConv1dTileColBytes();
}  // namespace detail
namespace ops {

namespace {

// Bounded thread-local scratch storage for CPU conv2d im2col/tile buffers.
// Eliminates repeated mmap/munmap + zero-page-fault storms across 100+ conv1d/conv2d
// calls per TTS/vision forward pass while bounding retained RSS to <= 16 MiB per slot.
struct Conv2dThreadScratchPool_ {
  static constexpr size_t kMaxRetainedBytes = 16ULL * 1024ULL * 1024ULL;
  struct Slot {
    NDArray* storage = nullptr;
    size_t capBytes = 0;
    DataType dtype = DataType::FLOAT32;
    ~Slot() { delete storage; }
    DataBuffer* acquire(size_t needBytes, DataType dt, LaunchContext* ctx) {
      if (storage != nullptr && dtype == dt && capBytes >= needBytes) {
        return storage->dataBuffer();
      }
      const size_t elemBytes = std::max<size_t>(1, DataTypeUtils::sizeOf(dt));
      const size_t targetBytes = std::min(kMaxRetainedBytes, std::max(needBytes, capBytes));
      const LongType allocElems = static_cast<LongType>((targetBytes + elemBytes - 1) / elemBytes);
      delete storage;
      std::vector<LongType> allocShape = {allocElems};
      storage = new NDArray('c', allocShape, dt, ctx);
      capBytes = static_cast<size_t>(allocElems) * elemBytes;
      dtype = dt;
      return storage->dataBuffer();
    }
  };
  Slot col;
  Slot out;
  NDArray* zeroFloat = nullptr;
  ~Conv2dThreadScratchPool_() { delete zeroFloat; }
  NDArray* zeroScalar(LaunchContext* ctx) {
    if (zeroFloat == nullptr) {
      zeroFloat = NDArrayFactory::create(0.f, ctx);
    }
    return zeroFloat;
  }
};

Conv2dThreadScratchPool_& conv2dThreadScratch_() {
  thread_local Conv2dThreadScratchPool_ pool;
  return pool;
}

template <typename Fn>
void conv2dRunSpinOrParallel_(LongType totalRows, LongType totalElems, Fn&& fn) {
#if defined(__aarch64__)
  constexpr LongType kInlineThreshold = 65536;
#else
  constexpr LongType kInlineThreshold = 8192;
#endif
  if (totalRows <= 1 || totalElems <= kInlineThreshold) {
    if (totalRows > 0) fn(0, totalRows);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  LongType physMax = std::min<LongType>(16, envMax);
#if defined(__aarch64__) && !HAVE_ONEDNN
  // On <=4-core ARM64 with OpenBLAS (which spins its own workers between GEMMs), cap pure
  // memory-bandwidth im2col/copy loops to 2 threads: 2 Cortex-A72 cores already saturate LPDDR4
  // bandwidth without colliding 7 runnable threads (3 OpenBLAS spinners + 3 spin workers + caller)
  // onto 4 cores between consecutive tiled GEMM calls.
  static const bool kSmallArmOpenBlas = (std::thread::hardware_concurrency() <= 4);
  if (kSmallArmOpenBlas) {
    physMax = std::min<LongType>(physMax, 2);
  }
#endif
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType totalRows;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->totalRows / c->numTasks;
    const LongType rem = c->totalRows % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalElems <= 65536) {
    const int numTasks = static_cast<int>(std::min<LongType>({totalRows, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalRows, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(totalRows, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalRows, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void conv2d_(sd::graph::Context& block, NDArray* input, NDArray* weights, NDArray* bias,
                    NDArray* output, const LongType kH, const LongType kW, const LongType sH, const LongType sW, LongType pH, LongType pW,
                    const LongType dH, const LongType dW, const int paddingMode, const int isNCHW, const int wFormat) {

  // input   [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  // weights [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  // bias    [oC]
  // output  [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)

  LongType bS = input->sizeAt(0);
  LongType iC = ConvolutionUtils::inChannels(weights->shapeInfo(), wFormat);
  LongType oC = ConvolutionUtils::outChannels(weights->shapeInfo(), wFormat);
  LongType iH = ConvolutionUtils::inputHeight(input->shapeInfo(), isNCHW);
  LongType iW = ConvolutionUtils::inputWidth(input->shapeInfo(), isNCHW);
  
  // Get output dimensions from the already-allocated output array
  // DO NOT recalculate - the shape function has already determined the correct output shape
  LongType oH = ConvolutionUtils::outputHeight(output->shapeInfo(), isNCHW);
  LongType oW = ConvolutionUtils::outputWidth(output->shapeInfo(), isNCHW);

  // For SAME/CAUSAL padding modes, recalculate padding values to match the output shape
  // The output shape is already correct, we just need to compute the padding for im2col
  if (paddingMode == 1 || paddingMode == 2) {
    // Calculate padding using TF formula, given the known output size
    const LongType eKH = (kH - 1) * dH + 1;
    const LongType eKW = (kW - 1) * dW + 1;
    LongType totalPadH = std::max((LongType)0, (oH - 1) * sH + eKH - iH);
    LongType totalPadW = std::max((LongType)0, (oW - 1) * sW + eKW - iW);
    if (paddingMode == 1) {
      // SAME: centered padding
      pH = totalPadH / 2;
      pW = totalPadW / 2;
    } else {
      // CAUSAL: left-only padding
      pH = (kH - 1) * dH;
      pW = (kW - 1) * dW;
    }
  }
  // For VALID mode, use the passed-in pH and pW values

  auto isDenseC = [](NDArray* arr) -> bool {
    const LongType* si = arr->shapeInfo();
    if (shape::order(si) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(si))) return false;
    const int r = shape::rank(si);
    const LongType* shp = shape::shapeOf(si);
    const LongType* str = shape::stride(si);
    LongType expected = 1;
    for (int d = r - 1; d >= 0; --d) {
      if (shp[d] > 1 && str[d] != expected) return false;
      expected *= shp[d];
    }
    return true;
  };

  const DataType computeType = helpers::convolutionComputeType(output->dataType(), {input, weights, bias});
  const bool canWriteDirectNchw = isNCHW != 0 && output->dataType() == computeType && isDenseC(output) &&
                                  output->dataBuffer() != input->dataBuffer() &&
                                  output->dataBuffer() != weights->dataBuffer() &&
                                  (bias == nullptr || output->dataBuffer() != bias->dataBuffer()) &&
                                  bS > 0 && oC > 0 && iC > 0 && oH > 0 && oW > 0 && kH > 0 && kW > 0;
  if (canWriteDirectNchw) {
    const LongType K = iC * kH * kW;
    const LongType spatial = oH * oW;

    // Prepare weights as [oC, iC*kH*kW] in C-order: zero-copy when wFormat == 1 ([oC, iC, kH, kW], ONNX native).
    NDArray* weightsOIKW = nullptr;
    NDArray* wNchw2d = nullptr;
    std::vector<LongType> wNchwShape = {oC, K};
    if (wFormat == 1) {
      if (isDenseC(weights)) {
        wNchw2d = weights->reshape('c', wNchwShape, false);
      } else {
        weightsOIKW = weights->dup('c');
        wNchw2d = weightsOIKW->reshape('c', wNchwShape, false);
      }
    } else if (wFormat == 0) {
      std::vector<LongType> wPerm = {3, 2, 0, 1};
      NDArray* wp = weights->permute(wPerm, false, false);
      weightsOIKW = wp->dup('c');
      delete wp;
      wNchw2d = weightsOIKW->reshape('c', wNchwShape, false);
    } else {
      std::vector<LongType> wPerm = {0, 3, 1, 2};
      NDArray* wp = weights->permute(wPerm, false, false);
      weightsOIKW = wp->dup('c');
      delete wp;
      wNchw2d = weightsOIKW->reshape('c', wNchwShape, false);
    }

    auto* outBatchShapeInfo =
        ConstantShapeHelper::getInstance().createShapeInfo(output->dataType(), 'c', {oC, spatial});

    // Fast path A: 1x1 unstrided unpadded pointwise conv on dense NCHW input.
    // Zero im2col, zero col allocation, zero mmulResult copy, direct BLAS GEMM W[oC, iC] * X_b[iC, spatial] -> Y_b.
    const bool isPointwise1x1 =
        (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 && iH == oH && iW == oW && isDenseC(input));
    if (isPointwise1x1) {
      auto* inBatchShapeInfo =
          ConstantShapeHelper::getInstance().createShapeInfo(input->dataType(), 'c', {iC, spatial});
      const LongType inBatchStride = iC * spatial;
      const LongType outBatchStride = oC * spatial;
      for (LongType b = 0; b < bS; ++b) {
        NDArray inBatch(input->dataBuffer(), inBatchShapeInfo, input->getContext(),
                        input->offset() + b * inBatchStride, false);
        NDArray outBatch(output->dataBuffer(), outBatchShapeInfo, output->getContext(),
                         output->offset() + b * outBatchStride, false);
        MmulHelper::matmul(wNchw2d, &inBatch, &outBatch, false, false, 1.0, 0.0);
      }
      delete wNchw2d;
      delete weightsOIKW;
      helpers::addConvolutionBias(block, *output, bias, true);
      return;
    }

    // Fast path B: 1D convolution (iH==1, oH==1, kH==1, pH==0, sH==1, dH==1) with large col buffer.
    // Tile along oW using half of host LLC (512 KiB on 1 MiB-L2 ARM64 / Pi 4B, up to 8 MiB on desktop L3)
    // so im2col output stays cache-resident into GEMM instead of spilling to DRAM.
    const size_t maxTileColBytes = sd::detail::cpuConv1dTileColBytes();
    const size_t elemBytesX = sizeof(X);
    const size_t fullColBytes = static_cast<size_t>(K) * static_cast<size_t>(spatial) * elemBytesX;
    const bool isTiled1D = (iH == 1 && oH == 1 && kH == 1 && pH == 0 && sH == 1 && dH == 1 && sW > 0 &&
                            isDenseC(input) && fullColBytes > maxTileColBytes);
    if (isTiled1D) {
      const LongType maxTileW = std::max<LongType>(
          1, static_cast<LongType>(maxTileColBytes / std::max<size_t>(1, static_cast<size_t>(K) * elemBytesX)));
      const LongType tileW = std::min<LongType>(oW, maxTileW);
      const size_t colTileBytes = static_cast<size_t>(K) * static_cast<size_t>(tileW) * elemBytesX;
      const size_t outElemBytes = DataTypeUtils::sizeOf(output->dataType());
      const size_t outTileBytesTotal = static_cast<size_t>(oC) * static_cast<size_t>(tileW) * outElemBytes;

      auto& scratch = conv2dThreadScratch_();
      NDArray* ownedColTile = nullptr;
      DataBuffer* colTileDataBuf = nullptr;
      if (colTileBytes <= Conv2dThreadScratchPool_::kMaxRetainedBytes) {
        colTileDataBuf = scratch.col.acquire(colTileBytes, input->dataType(), input->getContext());
      } else {
        std::vector<LongType> colTileShape = {K, tileW};
        ownedColTile = new NDArray('c', colTileShape, input->dataType(), input->getContext());
        colTileDataBuf = ownedColTile->dataBuffer();
      }
      const bool canDirectStridedOut =
          oC > 4 &&
          (output->dataType() == DataType::FLOAT32 || output->dataType() == DataType::DOUBLE) &&
          output->dataType() == input->dataType() &&
          output->dataType() == weights->dataType() &&
          oW <= static_cast<LongType>(std::numeric_limits<int>::max());
      NDArray* ownedOutTile = nullptr;
      DataBuffer* outTileDataBuf = nullptr;
      if (!canDirectStridedOut) {
        if (outTileBytesTotal <= Conv2dThreadScratchPool_::kMaxRetainedBytes) {
          outTileDataBuf = scratch.out.acquire(outTileBytesTotal, output->dataType(), input->getContext());
        } else {
          std::vector<LongType> outTileShape = {oC, tileW};
          ownedOutTile = new NDArray('c', outTileShape, output->dataType(), input->getContext());
          outTileDataBuf = ownedOutTile->dataBuffer();
        }
      }

      const X* inBase = static_cast<const X*>(input->buffer());
      char* outBaseBytes = static_cast<char*>(output->buffer());
      const X zeroX = static_cast<X>(0);
      const bool fuseF32Bias =
          bias != nullptr && output->dataType() == DataType::FLOAT32 &&
          bias->dataType() == DataType::FLOAT32 && bias->lengthOf() == oC &&
          shape::isDenseRowMajor(bias->shapeInfo());
      const float* biasF32 = fuseF32Bias ? static_cast<const float*>(bias->buffer()) : nullptr;

      for (LongType b = 0; b < bS; ++b) {
        const X* inBatchPtr = inBase + b * iC * iW;
        char* outBatchBytes = outBaseBytes + static_cast<size_t>(b * oC * oW) * outElemBytes;

        for (LongType w0 = 0; w0 < oW; w0 += tileW) {
          const LongType tw = std::min<LongType>(tileW, oW - w0);
          NDArray colSlice(colTileDataBuf,
                           ConstantShapeHelper::getInstance().createShapeInfo(input->dataType(), 'c', {K, tw}),
                           input->getContext(), 0, false);

          X* colPtr = static_cast<X*>(colSlice.buffer());
          conv2dRunSpinOrParallel_(K, K * tw, [&](LongType start, LongType stop) {
            for (LongType r = start; r < stop; ++r) {
              const LongType c = r / kW;
              const LongType kw = r % kW;
              const X* inRow = inBatchPtr + c * iW;
              X* colRow = colPtr + r * tw;
              const LongType baseW = -pW + w0 * sW + kw * dW;
              LongType jStart = baseW >= 0 ? 0 : (-baseW + sW - 1) / sW;
              LongType jEnd = (iW - 1 - baseW) < 0 ? 0 : (iW - 1 - baseW) / sW + 1;
              if (jStart < 0) jStart = 0;
              if (jStart > tw) jStart = tw;
              if (jEnd < jStart) jEnd = jStart;
              if (jEnd > tw) jEnd = tw;
              if (jStart > 0) std::fill_n(colRow, jStart, zeroX);
              const LongType validCount = jEnd - jStart;
              if (validCount > 0) {
                if (sW == 1) {
                  std::memcpy(colRow + jStart, inRow + (baseW + jStart),
                              static_cast<size_t>(validCount) * sizeof(X));
                } else {
                  for (LongType j = jStart; j < jEnd; ++j) colRow[j] = inRow[baseW + j * sW];
                }
              }
              if (jEnd < tw) std::fill_n(colRow + jEnd, tw - jEnd, zeroX);
            }
          });

          if (canDirectStridedOut) {
            // Direct strided GEMM write into output[b, :, w0:w0+tw] with ldC = oW:
            // eliminates outTileDataBuf scratch and the entire outSlice -> outBatch copy pass.
            ShapeDescriptor outDesc(output->dataType(), 'c', {oC, tw}, {oW, 1});
            auto* outViewShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(&outDesc);
            NDArray outView(output->dataBuffer(), outViewShapeInfo, output->getContext(),
                            output->offset() + b * oC * oW + w0, false);
            MmulHelper::matmul(wNchw2d, &colSlice, &outView, false, false, 1.0, 0.0);
            if (fuseF32Bias) {
              float* dstBase = reinterpret_cast<float*>(outBatchBytes);
              auto addBiasInPlace = [&](LongType ocStart, LongType ocStop) {
                for (LongType oc = ocStart; oc < ocStop; ++oc) {
                  const float bVal = biasF32[oc];
                  float* dst = dstBase + oc * oW + w0;
                  PRAGMA_OMP_SIMD
                  for (LongType j = 0; j < tw; ++j) {
                    dst[j] += bVal;
                  }
                }
              };
#if defined(__aarch64__)
              if (oC * tw <= 131072) {
                addBiasInPlace(0, oC);
              } else {
                conv2dRunSpinOrParallel_(oC, oC * tw, addBiasInPlace);
              }
#else
              conv2dRunSpinOrParallel_(oC, oC * tw, addBiasInPlace);
#endif
            }
          } else {
            NDArray outSlice(outTileDataBuf,
                             ConstantShapeHelper::getInstance().createShapeInfo(output->dataType(), 'c', {oC, tw}),
                             input->getContext(), 0, false);
            MmulHelper::matmul(wNchw2d, &colSlice, &outSlice, false, false, 1.0, 0.0);

            if (fuseF32Bias) {
              const float* srcBase = static_cast<const float*>(outSlice.buffer());
              float* dstBase = reinterpret_cast<float*>(outBatchBytes);
              conv2dRunSpinOrParallel_(oC, oC * tw, [&](LongType ocStart, LongType ocStop) {
                for (LongType oc = ocStart; oc < ocStop; ++oc) {
                  const float bVal = biasF32[oc];
                  const float* src = srcBase + oc * tw;
                  float* dst = dstBase + oc * oW + w0;
                  PRAGMA_OMP_SIMD
                  for (LongType j = 0; j < tw; ++j) {
                    dst[j] = src[j] + bVal;
                  }
                }
              });
            } else {
              const char* outTileBytes = static_cast<const char*>(outSlice.buffer());
              const size_t rowCopyBytes = static_cast<size_t>(tw) * outElemBytes;
              for (LongType oc = 0; oc < oC; ++oc) {
                std::memcpy(outBatchBytes + static_cast<size_t>(oc * oW + w0) * outElemBytes,
                            outTileBytes + static_cast<size_t>(oc * tw) * outElemBytes, rowCopyBytes);
              }
            }
          }
        }
      }

      delete ownedOutTile;
      delete ownedColTile;
      delete wNchw2d;
      delete weightsOIKW;
      if (!fuseF32Bias) {
        helpers::addConvolutionBias(block, *output, bias, true);
      }
      return;
    }

    // Fast path C: General NCHW with contiguous C-order col [1, iC, kH, kW, oH, oW] (hits im2col's
    // denseRowCopy std::memcpy fast path) and direct GEMM into output (zero mmulResult, zero permute).
    // Reuse bounded thread-local scratch up to 16 MiB so repeated conv1d/conv2d calls avoid mmap churn.
    auto ctx = block.launchContext();
    auto& scratch = conv2dThreadScratch_();
    NDArray* zeroVal = scratch.zeroScalar(input->getContext());
    const LongType outBatchStride = oC * spatial;
    if (bS == 1 || isDenseC(input)) {
      auto* col6dShapeInfo =
          ConstantShapeHelper::getInstance().createShapeInfo(input->dataType(), 'c', {1, iC, kH, kW, oH, oW});
      auto* col2dShapeInfo =
          ConstantShapeHelper::getInstance().createShapeInfo(input->dataType(), 'c', {K, spatial});
      NDArray* ownedCol = nullptr;
      DataBuffer* colDataBuf = nullptr;
      if (fullColBytes <= Conv2dThreadScratchPool_::kMaxRetainedBytes) {
        colDataBuf = scratch.col.acquire(fullColBytes, input->dataType(), input->getContext());
      } else {
        std::vector<LongType> col6dShape = {1, iC, kH, kW, oH, oW};
        ownedCol = new NDArray('c', col6dShape, input->dataType(), input->getContext());
        colDataBuf = ownedCol->dataBuffer();
      }
      NDArray col(colDataBuf, col6dShapeInfo, input->getContext(), 0, false);
      NDArray col2d(colDataBuf, col2dShapeInfo, input->getContext(), 0, false);
      auto* inBatch4dShapeInfo =
          ConstantShapeHelper::getInstance().createShapeInfo(input->dataType(), 'c', {1, iC, iH, iW});
      const LongType inBatchStride = iC * iH * iW;
      for (LongType b = 0; b < bS; ++b) {
        if (bS == 1) {
          helpers::im2col(*ctx, *input, col, kH, kW, sH, sW, pH, pW, dH, dW, *zeroVal);
        } else {
          NDArray inBatch(input->dataBuffer(), inBatch4dShapeInfo, input->getContext(),
                          input->offset() + b * inBatchStride, false);
          helpers::im2col(*ctx, inBatch, col, kH, kW, sH, sW, pH, pW, dH, dW, *zeroVal);
        }
        NDArray outBatch(output->dataBuffer(), outBatchShapeInfo, output->getContext(),
                         output->offset() + b * outBatchStride, false);
        MmulHelper::matmul(wNchw2d, &col2d, &outBatch, false, false, 1.0, 0.0);
      }
      delete ownedCol;
    } else {
      std::vector<LongType> col6dBatchShape = {bS, iC, kH, kW, oH, oW};
      NDArray col('c', col6dBatchShape, input->dataType(), input->getContext());
      helpers::im2col(*ctx, *input, col, kH, kW, sH, sW, pH, pW, dH, dW, *zeroVal);
      auto* col2dShapeInfo =
          ConstantShapeHelper::getInstance().createShapeInfo(input->dataType(), 'c', {K, spatial});
      const LongType colBatchStride = K * spatial;
      for (LongType b = 0; b < bS; ++b) {
        NDArray colBatch(col.dataBuffer(), col2dShapeInfo, input->getContext(), b * colBatchStride, false);
        NDArray outBatch(output->dataBuffer(), outBatchShapeInfo, output->getContext(),
                         output->offset() + b * outBatchStride, false);
        MmulHelper::matmul(wNchw2d, &colBatch, &outBatch, false, false, 1.0, 0.0);
      }
    }
    delete wNchw2d;
    delete weightsOIKW;
    helpers::addConvolutionBias(block, *output, bias, true);
    return;
  }

  std::vector<LongType> wAxes;
  if (0 == wFormat)
    wAxes = {0, 1, 2};
  else if (1 == wFormat)
    wAxes = {2, 3, 1};
  else
    wAxes = {1, 2, 3};


  // Create col in C-order {bS, oH, oW, kH, kW, iC}.
  // im2col writes through colP strides, filling col so that
  // col[b, oh, ow, kh, kw, ic] = input patch value at that position.
  // C-order reshape of col to [bS*oH*oW, kH*kW*iC] then gives:
  //   row = spatial position (b, oh, ow)
  //   col = kernel+channel position (kH, kW, iC) in C-order
  std::vector<sd::LongType> colShape = {bS, oH, oW, kH, kW, iC};
  // Permute col [bS, oH, oW, kH, kW, iC] -> colP [bS, iC, kH, kW, oH, oW]
  // so im2col (which expects output [bS, iC, kH, kW, oH, oW]) writes correctly.
  // dim mapping: new0=old0(bS), new1=old5(iC), new2=old3(kH), new3=old4(kW), new4=old1(oH), new5=old2(oW)
  std::vector<sd::LongType> perm = {0, 5, 3, 4, 1, 2};
  NDArray *col = new NDArray('c', colShape, input->dataType(), input->getContext());

  // colP is a VIEW of col with shape [bS, iC, kH, kW, oH, oW] and permuted strides.
  // im2col indexes using colP's strides, which maps channel/kernel/spatial writes
  // into the correct positions in col's contiguous C-order buffer.
  NDArray *colP = col->permute(perm, false, false);

  // Push col (the owner) as intermediate result first - framework handles cleanup
  // colP (the view) will be pushed later and used by backward pass
  block.pushIntermediateResult(col);

  //----- calculation of output -----//
  auto ctx = block.launchContext();

  NDArray *inputNchw = nullptr;  // Track NHWC permutation for cleanup
  NDArray *zeroVal = NDArrayFactory::create(0.f, input->getContext());
  if (isNCHW) {
    helpers::im2col(*ctx, *input, *colP, kH, kW, sH, sW, pH, pW, dH, dW,
                    *zeroVal);
  } else {
    std::vector<sd::LongType> permute = {0, 3, 1, 2};
    // For NHWC, we need to permute the input to NCHW before im2col
    inputNchw = input->permute(permute, false, false);
    helpers::im2col(*ctx, *inputNchw, *colP, kH, kW, sH, sW, pH, pW, dH, dW,
                    *zeroVal);
  }

  delete zeroVal;
  block.pushIntermediateResult(colP);

  // Reshape col to [bS*oH*oW, kH*kW*iC] in C-order.
  // col is contiguous C-order [bS, oH, oW, kH, kW, iC], so this is zero-copy.
  // Row i = (b, oh, ow) in C-order: b*(oH*oW) + oh*oW + ow
  // Column j = (kh, kw, ic) in C-order: kh*(kW*iC) + kw*iC + ic
  std::vector<sd::LongType> colShape2d = {bS * oH * oW, kH * kW * iC};
  NDArray *colReshaped = col->reshape('c', colShape2d, false);

  // Prepare weights as [kH*kW*iC, oC] with rows in C-order of (kH, kW, iC)
  // to match the im2col column ordering.
  // When wFormat == 0 ([kH, kW, iC, oC]) and weights is already dense C-order,
  // reshape directly with zero copy (bit-exact with dup('c')).
  NDArray *weightsKWIO = nullptr;
  NDArray *reshapedW = nullptr;
  std::vector<sd::LongType> wShape = {kH * kW * iC, oC};
  if (wFormat == 0) {
    // [kH, kW, iC, oC] - already target layout, no permutation needed
    if (isDenseC(weights)) {
      reshapedW = weights->reshape('c', wShape, false);
    } else {
      weightsKWIO = weights->dup('c');
      reshapedW = weightsKWIO->reshape('c', wShape, false);
    }
  } else if (wFormat == 1) {
    // [oC, iC, kH, kW] -> [kH, kW, iC, oC]
    std::vector<sd::LongType> wPerm = {2, 3, 1, 0};
    NDArray *wp = weights->permute(wPerm, false, false);
    weightsKWIO = wp->dup('c');
    delete wp;
    reshapedW = weightsKWIO->reshape('c', wShape, false);
  } else {
    // [oC, kH, kW, iC] -> [kH, kW, iC, oC]
    std::vector<sd::LongType> wPerm = {1, 2, 3, 0};
    NDArray *wp = weights->permute(wPerm, false, false);
    weightsKWIO = wp->dup('c');
    delete wp;
    reshapedW = weightsKWIO->reshape('c', wShape, false);
  }

  // Matmul: [bS*oH*oW, kH*kW*iC] x [kH*kW*iC, oC] -> [bS*oH*oW, oC]
  std::vector<sd::LongType> mmulResultShape = {bS * oH * oW, oC};
  const bool canWriteDirectNhwc = !isNCHW && output->dataType() == computeType && isDenseC(output) &&
                                  output->dataBuffer() != input->dataBuffer() &&
                                  output->dataBuffer() != weights->dataBuffer() &&
                                  (bias == nullptr || output->dataBuffer() != bias->dataBuffer());
  if (canWriteDirectNhwc) {
    NDArray *out2d = output->reshape('c', mmulResultShape, false);
    MmulHelper::matmul(colReshaped, reshapedW, out2d, false, false, 1.0, 0.0);
    delete out2d;
    delete colReshaped;
    delete reshapedW;
    delete weightsKWIO;
    helpers::addConvolutionBias(block, *output, bias, false);
    if (inputNchw != nullptr) delete inputNchw;
    return;
  }

  // The GEMM result is the compute target (convolution_compute_target.h): the output's type joined with the data, the
  // weights and the bias. The bias is added to it below, at its own precision, and the assign into output is the one
  // rounding. When nothing is wider than the output this is the output's type and the result is bit-identical to
  // adding the bias in the output.
  NDArray mmulResult('c', mmulResultShape, computeType, output->getContext());
  MmulHelper::matmul(colReshaped, reshapedW, &mmulResult, false, false, 1.0, 0.0);

  // Clean up matmul intermediates
  delete colReshaped;
  delete reshapedW;
  delete weightsKWIO;

  // Reshape mmulResult to [bS, oH, oW, oC] (NHWC layout) in C-order.
  // Row i = b*(oH*oW) + oh*oW + ow maps back to (b, oh, ow) correctly.
  std::vector<sd::LongType> nhwcShape = {bS, oH, oW, oC};
  NDArray *outputNHWC = mmulResult.reshape('c', nhwcShape, false);

  //----- add biases if required, in the compute type, before the one rounding into output -----//
  helpers::addConvolutionBias(block, *outputNHWC, bias, false);

  if (isNCHW) {
    // [bS, oH, oW, oC] -> [bS, oC, oH, oW]
    std::vector<sd::LongType> nhwcToNchw = {0, 3, 1, 2};
    NDArray *outputNCHW = outputNHWC->permute(nhwcToNchw, false, false);
    output->assign(outputNCHW);
    delete outputNCHW;
  } else {
    output->assign(outputNHWC);
  }
  delete outputNHWC;

  // Clean up NHWC input permutation if created
  if (inputNchw != nullptr) {
    delete inputNchw;
  }
}
void ConvolutionUtils::conv2d(sd::graph::Context& block, NDArray* input, NDArray* weights,
                              NDArray* bias, NDArray* output, const LongType kH, const LongType kW, const LongType sH,
                              const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW, const int paddingMode,
                              const int isNCHW, const int wFormat) {
  // conv2d_ itself never touches X/Y: it builds col/weights/output through plain NDArray calls and
  // MmulHelper::matmul, which already promotes mixed int/float operands to the floating compute type
  // (ops::helpers::mixedGemmComputeType) -- BOOL included: mixedGemmComputeType keys on isR/DOUBLE and
  // NDArray::cast covers BOOL->FLOAT32, and im2col already copies/zero-pads every SD_COMMON_TYPES
  // storage. The op's own descriptor admits ANY input 0 (conv2d.cpp DECLARE_TYPES), so the dispatch
  // scans every common type (BOOL added to the numeric types, not just float), letting a BOOL or
  // integer input reach the mixed-GEMM path instead of throwing on an unmatched case.
  BUILD_SINGLE_SELECTOR_TWICE(
      input->dataType(), conv2d_,
      (block, input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, isNCHW, wFormat),
      SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
#endif
