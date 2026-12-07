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
// Weight dequantization — CPU implementation.
// AWQ, GPTQ, and Marlin format support.
//

#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/weight_dequant.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>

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
template <typename Fn>
static void wdRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 8192) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}
}  // namespace

//////////////////////////////////////////////////////////////////////////////
// AWQ group dequantization (CPU)
//////////////////////////////////////////////////////////////////////////////
template <typename S, typename Z>
static void awqDequantizeCpu_(NDArray* packedWeights, NDArray* scales, NDArray* zeros, NDArray* output,
                              int groupSize, int numBits) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  const LongType outFeatures = output->sizeAt(0);
  const LongType inFeatures = output->sizeAt(1);
  if (outFeatures <= 0 || inFeatures <= 0) return;
  const int codesPerByte = 8 / numBits;
  const AccT midpoint = static_cast<AccT>(1 << (numBits - 1));

  const uint8_t* packed = static_cast<const uint8_t*>(packedWeights->buffer());
  const S* scale = scales->bufferAsT<S>();
  const S* zero = zeros != nullptr ? zeros->bufferAsT<S>() : nullptr;
  Z* out = output->bufferAsT<Z>();
  const LongType pS0 = packedWeights->strideAt(0), pS1 = packedWeights->strideAt(1);
  const LongType sS0 = scales->strideAt(0), sS1 = scales->strideAt(1);
  const LongType zS0 = zeros != nullptr ? zeros->strideAt(0) : 0;
  const LongType zS1 = zeros != nullptr ? zeros->strideAt(1) : 0;
  const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1);
  const LongType gSize = std::max<LongType>(1, static_cast<LongType>(groupSize));

  wdRunSpinOrParallel_(outFeatures, outFeatures * inFeatures, [=](LongType start, LongType stop) {
    for (LongType n = start; n < stop; ++n) {
      const uint8_t* pRow = packed + n * pS0;
      const S* sRow = scale + n * sS0;
      const S* zRow = zero != nullptr ? (zero + n * zS0) : nullptr;
      Z* oRow = out + n * oS0;
      LongType group = 0;
      for (LongType kStart = 0; kStart < inFeatures; kStart += gSize, ++group) {
        const LongType kEnd = std::min<LongType>(kStart + gSize, inFeatures);
        const AccT groupScale = static_cast<AccT>(sRow[group * sS1]);
        const AccT groupZero = zRow != nullptr ? static_cast<AccT>(zRow[group * zS1]) : midpoint;
        if (oS1 == 1 && pS1 == 1 && codesPerByte == 2 && (kStart % 2 == 0)) {
          LongType k = kStart;
          for (; k + 1 < kEnd; k += 2) {
            const uint8_t byte = pRow[k >> 1];
            const AccT c0 = static_cast<AccT>(awqCode(byte, 0, numBits));
            const AccT c1 = static_cast<AccT>(awqCode(byte, 1, numBits));
            oRow[k] = static_cast<Z>((c0 - groupZero) * groupScale);
            oRow[k + 1] = static_cast<Z>((c1 - groupZero) * groupScale);
          }
          for (; k < kEnd; ++k) {
            const uint8_t byte = pRow[k >> 1];
            const AccT code = static_cast<AccT>(awqCode(byte, static_cast<int>(k & 1), numBits));
            oRow[k] = static_cast<Z>((code - groupZero) * groupScale);
          }
        } else {
          for (LongType k = kStart; k < kEnd; ++k) {
            const uint8_t byte = pRow[(k / codesPerByte) * pS1];
            const AccT code = static_cast<AccT>(awqCode(byte, static_cast<int>(k % codesPerByte), numBits));
            oRow[k * oS1] = static_cast<Z>((code - groupZero) * groupScale);
          }
        }
      }
    }
  });
}

//////////////////////////////////////////////////////////////////////////////
// AWQ group dequantization of AutoAWQ GEMM words (CPU)
//////////////////////////////////////////////////////////////////////////////
template <typename S, typename Z>
static void awqDequantizeWordsCpu_(NDArray* packedWeights, NDArray* scales, NDArray* zeros, NDArray* output,
                                   int groupSize) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  const LongType outFeatures = output->sizeAt(0);
  const LongType inFeatures = output->sizeAt(1);
  if (outFeatures <= 0 || inFeatures <= 0) return;
  const AccT midpoint = static_cast<AccT>(8);
  const bool zeroWords = zeros != nullptr && awqIsWordPacked(zeros);

  const uint32_t* packed = reinterpret_cast<const uint32_t*>(packedWeights->buffer());
  const S* scale = scales->bufferAsT<S>();
  const S* zeroValues = zeros != nullptr && !zeroWords ? zeros->bufferAsT<S>() : nullptr;
  const uint32_t* zeroPacked = zeroWords ? reinterpret_cast<const uint32_t*>(zeros->buffer()) : nullptr;
  Z* out = output->bufferAsT<Z>();
  const LongType pS0 = packedWeights->strideAt(0), pS1 = packedWeights->strideAt(1);
  const LongType sS0 = scales->strideAt(0), sS1 = scales->strideAt(1);
  const LongType zS0 = zeros != nullptr ? zeros->strideAt(0) : 0;
  const LongType zS1 = zeros != nullptr ? zeros->strideAt(1) : 0;
  const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1);
  const LongType gSize = std::max<LongType>(1, static_cast<LongType>(groupSize));

  wdRunSpinOrParallel_(outFeatures, outFeatures * inFeatures, [=](LongType start, LongType stop) {
    for (LongType n = start; n < stop; ++n) {
      const int channel = static_cast<int>(n % 8);
      const LongType wordColumn = n / 8;
      const uint32_t* pCol = packed + wordColumn * pS1;
      const S* sRow = scale + n * sS0;
      Z* oRow = out + n * oS0;
      LongType group = 0;
      for (LongType kStart = 0; kStart < inFeatures; kStart += gSize, ++group) {
        const LongType kEnd = std::min<LongType>(kStart + gSize, inFeatures);
        const AccT groupScale = static_cast<AccT>(sRow[group * sS1]);
        AccT groupZero = midpoint;
        if (zeroWords) {
          groupZero = static_cast<AccT>(awqWordCode(zeroPacked[group * zS0 + wordColumn * zS1], channel));
        } else if (zeroValues != nullptr) {
          groupZero = static_cast<AccT>(zeroValues[n * zS0 + group * zS1]);
        }
        if (oS1 == 1) {
          for (LongType k = kStart; k < kEnd; ++k) {
            const AccT code = static_cast<AccT>(awqWordCode(pCol[k * pS0], channel));
            oRow[k] = static_cast<Z>((code - groupZero) * groupScale);
          }
        } else {
          for (LongType k = kStart; k < kEnd; ++k) {
            const AccT code = static_cast<AccT>(awqWordCode(pCol[k * pS0], channel));
            oRow[k * oS1] = static_cast<Z>((code - groupZero) * groupScale);
          }
        }
      }
    }
  });
}

//////////////////////////////////////////////////////////////////////////////
// GPTQ dequantization (CPU)
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void gptqDequantizeCpu_(NDArray* packedWeights, NDArray* scales,
                                NDArray* zeros, NDArray* gIdx,
                                NDArray* output, int groupSize, int bits) {
    const LongType outFeatures = output->sizeAt(0);
    const LongType inFeatures = output->sizeAt(1);
    if (outFeatures <= 0 || inFeatures <= 0) return;

    const uint8_t* packed = reinterpret_cast<const uint8_t*>(packedWeights->buffer());
    const T* scalesPtr = scales->bufferAsT<T>();
    const uint32_t* zerosPtr = (zeros != nullptr) ?
        reinterpret_cast<const uint32_t*>(zeros->buffer()) : nullptr;
    const int32_t* gIdxPtr = (gIdx != nullptr) ?
        reinterpret_cast<const int32_t*>(gIdx->buffer()) : nullptr;
    T* outPtr = output->bufferAsT<T>();
    const LongType gSize = std::max<LongType>(1, static_cast<LongType>(groupSize));

    wdRunSpinOrParallel_(outFeatures, outFeatures * inFeatures, [=](LongType start, LongType stop) {
        if (gIdxPtr == nullptr) {
            for (LongType row = start; row < stop; ++row) {
                T* oRow = outPtr + row * inFeatures;
                const LongType zeroRowCol = row / 8;
                const int zeroShift = static_cast<int>(row % 8) * 4;
                LongType group = 0;
                for (LongType cStart = 0; cStart < inFeatures; cStart += gSize, ++group) {
                    const LongType cEnd = std::min<LongType>(cStart + gSize, inFeatures);
                    const float scale = static_cast<float>(scalesPtr[group * outFeatures + row]);
                    float zero = 0.0f;
                    if (zerosPtr != nullptr && bits == 4) {
                        const LongType zeroWordIdx = group * (outFeatures / 8) + zeroRowCol;
                        zero = static_cast<float>((zerosPtr[zeroWordIdx] >> zeroShift) & 0x0F);
                    }
                    if (bits == 4) {
                        const uint8_t* pRow = packed + row * (inFeatures / 2);
                        LongType col = cStart;
                        if ((col & 1) == 0) {
                            for (; col + 1 < cEnd; col += 2) {
                                const uint8_t pb = pRow[col >> 1];
                                oRow[col] = static_cast<T>((static_cast<float>(pb & 0x0F) - zero) * scale);
                                oRow[col + 1] = static_cast<T>((static_cast<float>((pb >> 4) & 0x0F) - zero) * scale);
                            }
                        }
                        for (; col < cEnd; ++col) {
                            const uint8_t pb = pRow[col >> 1];
                            const int iv = (col & 1) == 0 ? (pb & 0x0F) : ((pb >> 4) & 0x0F);
                            oRow[col] = static_cast<T>((static_cast<float>(iv) - zero) * scale);
                        }
                    } else {
                        const int8_t* pRow = reinterpret_cast<const int8_t*>(packed) + row * inFeatures;
                        for (LongType col = cStart; col < cEnd; ++col) {
                            oRow[col] = static_cast<T>((static_cast<float>(static_cast<int>(pRow[col])) - zero) * scale);
                        }
                    }
                }
            }
        } else {
            for (LongType row = start; row < stop; ++row) {
                T* oRow = outPtr + row * inFeatures;
                const LongType zeroRowCol = row / 8;
                const int zeroShift = static_cast<int>(row % 8) * 4;
                for (LongType col = 0; col < inFeatures; ++col) {
                    const int group = gIdxPtr[col];
                    int intVal;
                    if (bits == 4) {
                        const uint8_t packedByte = packed[row * (inFeatures / 2) + col / 2];
                        intVal = (col % 2 == 0) ? (packedByte & 0x0F) : ((packedByte >> 4) & 0x0F);
                    } else {
                        intVal = static_cast<int>(reinterpret_cast<const int8_t*>(packed)[row * inFeatures + col]);
                    }
                    const float scale = static_cast<float>(scalesPtr[group * outFeatures + row]);
                    float zero = 0.0f;
                    if (zerosPtr != nullptr && bits == 4) {
                        const LongType zeroWordIdx = group * (outFeatures / 8) + zeroRowCol;
                        zero = static_cast<float>((zerosPtr[zeroWordIdx] >> zeroShift) & 0x0F);
                    }
                    oRow[col] = static_cast<T>((static_cast<float>(intVal) - zero) * scale);
                }
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// Public: awqDequantize
//////////////////////////////////////////////////////////////////////////////
void awqDequantize(LaunchContext* context, NDArray* packedWeights, NDArray* scales, NDArray* zeros, NDArray* output,
                   int groupSize, int numBits) {
  awqDequantizeCheck(packedWeights, scales, zeros, output, groupSize, numBits);
  if (output->isEmpty()) return;
  NDArray::preparePrimaryUse({output}, {packedWeights, scales, zeros});
  if (awqIsWordPacked(packedWeights)) {
    // 4-byte words: the AutoAWQ GEMM layout (the check above has fixed numBits at 4)
    BUILD_DOUBLE_SELECTOR(scales->dataType(), output->dataType(), awqDequantizeWordsCpu_,
                          (packedWeights, scales, zeros, output, groupSize), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  } else {
    BUILD_DOUBLE_SELECTOR(scales->dataType(), output->dataType(), awqDequantizeCpu_,
                          (packedWeights, scales, zeros, output, groupSize, numBits), SD_FLOAT_TYPES,
                          SD_FLOAT_TYPES);
  }
  NDArray::registerPrimaryUse({output}, {packedWeights, scales, zeros});
}

//////////////////////////////////////////////////////////////////////////////
// Public: gptqDequantize
//////////////////////////////////////////////////////////////////////////////
void gptqDequantize(LaunchContext* context,
                     NDArray* packedWeights,
                     NDArray* scales,
                     NDArray* zeros,
                     NDArray* gIdx,
                     NDArray* output,
                     int groupSize,
                     int bits) {
    BUILD_SINGLE_SELECTOR(output->dataType(), gptqDequantizeCpu_,
                          (packedWeights, scales, zeros, gIdx, output, groupSize, bits),
                          SD_FLOAT_TYPES);

    output->tickWriteHost();
}

//////////////////////////////////////////////////////////////////////////////
// Public: marlinGemm
// CPU reference: dequantize to FP32 then standard GEMM.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void marlinGemmCpu_(NDArray* input,
                           NDArray* marlinWeights,
                           NDArray* scales,
                           NDArray* output,
                           int groupSize) {
    const LongType M = input->sizeAt(0);
    const LongType K = input->sizeAt(1);
    const LongType N = output->sizeAt(1);
    if (M <= 0 || K <= 0 || N <= 0) return;

    const uint8_t* packed = reinterpret_cast<const uint8_t*>(marlinWeights->buffer());
    const T* scalesPtr = scales->bufferAsT<T>();
    const T* inPtr = input->bufferAsT<T>();
    T* outPtr = output->bufferAsT<T>();
    const LongType gSize = (groupSize > 0) ? static_cast<LongType>(groupSize) : K;

    // Parallelize over M * N so decode (M == 1) still uses all physical cores on the spin pool.
    const LongType totalCells = M * N;
    wdRunSpinOrParallel_(totalCells, totalCells * K, [=](LongType start, LongType stop) {
        for (LongType cell = start; cell < stop; ++cell) {
            const LongType m = cell / N;
            const LongType n = cell % N;
            const T* inRow = inPtr + m * K;
            float acc = 0.0f;
            LongType group = 0;
            for (LongType kStart = 0; kStart < K; kStart += gSize, ++group) {
                const LongType kEnd = std::min<LongType>(kStart + gSize, K);
                const float scale = static_cast<float>(scalesPtr[group * N + n]);
                for (LongType k = kStart; k < kEnd; ++k) {
                    const LongType flatIdx = k * N + n;
                    const uint8_t packedByte = packed[flatIdx >> 1];
                    const int intVal = ((flatIdx & 1) == 0) ? (packedByte & 0x0F) : ((packedByte >> 4) & 0x0F);
                    const T weight = static_cast<T>((static_cast<float>(intVal) - 8.0f) * scale);
                    acc += static_cast<float>(inRow[k]) * static_cast<float>(weight);
                }
            }
            outPtr[m * N + n] = static_cast<T>(acc);
        }
    });
}

void marlinGemm(LaunchContext* context,
                 NDArray* input,
                 NDArray* marlinWeights,
                 NDArray* scales,
                 NDArray* output,
                 NDArray* workspace,
                 int groupSize) {
    (void)context;
    (void)workspace;
    const auto dtype = input->dataType();
    if (dtype != DataType::FLOAT32 && dtype != DataType::HALF) {
        THROW_EXCEPTION("marlinGemm (CPU): unsupported data type (use FLOAT32 or HALF)");
    }
    if (scales->dataType() != dtype) {
        THROW_EXCEPTION("marlinGemm (CPU): scales must match input data type");
    }
    if (output->dataType() != dtype) {
        THROW_EXCEPTION("marlinGemm (CPU): output must match input data type");
    }

    if (dtype == DataType::FLOAT32) {
        marlinGemmCpu_<float>(input, marlinWeights, scales, output, groupSize);
    } else {
        marlinGemmCpu_<float16>(input, marlinWeights, scales, output, groupSize);
    }

    output->tickWriteHost();
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
