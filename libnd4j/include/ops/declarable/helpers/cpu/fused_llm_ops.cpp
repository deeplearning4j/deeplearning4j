/* ******************************************************************************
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
// @author Adam Gibson
//
// CPU fallback implementations of fused LLM operations.
// These provide reference implementations when CUDA is not available.
//

#include <ops/declarable/helpers/fused_llm_ops.h>
#include <array/NDArray.h>
#include <helpers/Loops.h>
#include <helpers/MmulHelper.h>
#include <helpers/shape.h>
#include <execution/Threads.h>
#include <math/KernelMathConstants.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/activation_gradients.h>
#include <ops/declarable/helpers/dense_staging.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <ops/op_types.h>

#include <system/Environment.h>
#include <system/type_boilerplate.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#endif

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void fusedLlmRunSpinOrParallel_(LongType workItems, LongType totalElems, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalElems <= 4096) {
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
  if (totalElems <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}
}  // namespace

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool ropeHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static bool ropeHasAvx2F16c_() {
  static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  return supported;
}

// 8-wide AVX2 non-FMA Standard RoPE rotation:
// first = x*c - mate*s, second = x*s + mate*c with each product rounded before the sum
// (0-ULP bit-identical to ropeRotatePair<float> / RotationContract.h noContraction).
static __attribute__((target("avx2"))) void ropeRotateStandardAvx2F32_(
    const float* x0, const float* x1, const float* cosRow, const float* sinRow,
    float* z0, float* z1, LongType halfRotate) {
  LongType i = 0;
  for (; i + 8 <= halfRotate; i += 8) {
    const __m256 vx0 = _mm256_loadu_ps(x0 + i);
    const __m256 vx1 = _mm256_loadu_ps(x1 + i);
    const __m256 vc = _mm256_loadu_ps(cosRow + i);
    const __m256 vs = _mm256_loadu_ps(sinRow + i);
    const __m256 first = _mm256_sub_ps(_mm256_mul_ps(vx0, vc), _mm256_mul_ps(vx1, vs));
    const __m256 second = _mm256_add_ps(_mm256_mul_ps(vx0, vs), _mm256_mul_ps(vx1, vc));
    _mm256_storeu_ps(z0 + i, first);
    _mm256_storeu_ps(z1 + i, second);
  }
  for (; i < halfRotate; ++i) {
    float first, second;
    ropeRotatePair<float>(x0[i], x1[i], cosRow[i], sinRow[i], first, second);
    z0[i] = first;
    z1[i] = second;
  }
}

static __attribute__((target("avx2,f16c"))) void ropeRotateStandardAvx2F16_(
    const uint16_t* x0, const uint16_t* x1, const float* cosRow, const float* sinRow,
    uint16_t* z0, uint16_t* z1, LongType halfRotate) {
  const __m128i vCanonNan16 = _mm_set1_epi16(static_cast<short>(0x7fff));
  LongType i = 0;
  for (; i + 8 <= halfRotate; i += 8) {
    const __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + i)));
    const __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + i)));
    const __m256 vc = _mm256_loadu_ps(cosRow + i);
    const __m256 vs = _mm256_loadu_ps(sinRow + i);
    const __m256 first = _mm256_sub_ps(_mm256_mul_ps(vx0, vc), _mm256_mul_ps(vx1, vs));
    const __m256 second = _mm256_add_ps(_mm256_mul_ps(vx0, vs), _mm256_mul_ps(vx1, vc));
    __m128i fH = _mm256_cvtps_ph(first, _MM_FROUND_TO_NEAREST_INT);
    const __m256 fNan = _mm256_cmp_ps(first, first, _CMP_UNORD_Q);
    if (__builtin_expect(_mm256_movemask_ps(fNan) != 0, 0)) {
      const __m256i n32 = _mm256_castps_si256(fNan);
      const __m128i n16 = _mm_packs_epi32(_mm256_castsi256_si128(n32), _mm256_extracti128_si256(n32, 1));
      fH = _mm_blendv_epi8(fH, vCanonNan16, n16);
    }
    __m128i sH = _mm256_cvtps_ph(second, _MM_FROUND_TO_NEAREST_INT);
    const __m256 sNan = _mm256_cmp_ps(second, second, _CMP_UNORD_Q);
    if (__builtin_expect(_mm256_movemask_ps(sNan) != 0, 0)) {
      const __m256i n32 = _mm256_castps_si256(sNan);
      const __m128i n16 = _mm_packs_epi32(_mm256_castsi256_si128(n32), _mm256_extracti128_si256(n32, 1));
      sH = _mm_blendv_epi8(sH, vCanonNan16, n16);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(z0 + i), fH);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(z1 + i), sH);
  }
  for (; i < halfRotate; ++i) {
    float16 a0, a1;
    a0.data.x = x0[i];
    a1.data.x = x1[i];
    float first, second;
    ropeRotatePair<float>(static_cast<float>(a0), static_cast<float>(a1), cosRow[i], sinRow[i], first, second);
    z0[i] = static_cast<float16>(first).data.x;
    z1[i] = static_cast<float16>(second).data.x;
  }
}

static __attribute__((target("avx2"))) void ropeRotateStandardAvx2BF16_(
    const uint16_t* x0, const uint16_t* x1, const float* cosRow, const float* sinRow,
    uint16_t* z0, uint16_t* z1, LongType halfRotate) {
  const __m256i vOne = _mm256_set1_epi32(1);
  const __m256i vBias = _mm256_set1_epi32(0x7fff);
  const __m256i vCanonNan = _mm256_set1_epi32(0x7FC0);
  LongType i = 0;
  for (; i + 8 <= halfRotate; i += 8) {
    const __m256 vx0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + i))), 16));
    const __m256 vx1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + i))), 16));
    const __m256 vc = _mm256_loadu_ps(cosRow + i);
    const __m256 vs = _mm256_loadu_ps(sinRow + i);
    const __m256 first = _mm256_sub_ps(_mm256_mul_ps(vx0, vc), _mm256_mul_ps(vx1, vs));
    const __m256 second = _mm256_add_ps(_mm256_mul_ps(vx0, vs), _mm256_mul_ps(vx1, vc));
    const __m256i fu = _mm256_castps_si256(first);
    const __m256i fNan = _mm256_castps_si256(_mm256_cmp_ps(first, first, _CMP_UNORD_Q));
    const __m256i fRnd = _mm256_srli_epi32(_mm256_add_epi32(fu, _mm256_add_epi32(vBias, _mm256_and_si256(_mm256_srli_epi32(fu, 16), vOne))), 16);
    const __m256i fBf = _mm256_blendv_epi8(fRnd, vCanonNan, fNan);
    const __m128i f16 = _mm_packus_epi32(_mm256_castsi256_si128(fBf), _mm256_extracti128_si256(fBf, 1));
    const __m256i su = _mm256_castps_si256(second);
    const __m256i sNan = _mm256_castps_si256(_mm256_cmp_ps(second, second, _CMP_UNORD_Q));
    const __m256i sRnd = _mm256_srli_epi32(_mm256_add_epi32(su, _mm256_add_epi32(vBias, _mm256_and_si256(_mm256_srli_epi32(su, 16), vOne))), 16);
    const __m256i sBf = _mm256_blendv_epi8(sRnd, vCanonNan, sNan);
    const __m128i s16 = _mm_packus_epi32(_mm256_castsi256_si128(sBf), _mm256_extracti128_si256(sBf, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(z0 + i), f16);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(z1 + i), s16);
  }
  for (; i < halfRotate; ++i) {
    const bfloat16 a0 = bfloat16::fromBits(x0[i]);
    const bfloat16 a1 = bfloat16::fromBits(x1[i]);
    float first, second;
    ropeRotatePair<float>(static_cast<float>(a0), static_cast<float>(a1), cosRow[i], sinRow[i], first, second);
    z0[i] = static_cast<bfloat16>(first)._data;
    z1[i] = static_cast<bfloat16>(second)._data;
  }
}
#endif

// Operands of the loops below. Loops that walk their operands as dense row-major arrays of one type (the layer norm, the
// GELU, the bias + dropout + residual, the RMS norm + SwiGLU rows; row r of a layer norm at r * rowLen) take a copy of
// any other layout or type, as the CUDA kernels do: rows taken at multiples of the second-to-last stride, or elements
// at their offsets from the start of the buffer, were wrong for every layout whose leading dimensions are not one run
// (an F-ordered rank-3 array, a permuted view, a stepped view). The strides decide whether a layout is dense row-major
// (a view's offset is already in bufferAsT()); the order flag does not.
//
// denseInType / denseOutputInType: the shared staging contract (ops/declarable/helpers/dense_staging.h).

// The array loops that index their output through its own strides write in place of `a`: `a` itself when it is of the
// given type (the loops write that type), else a dense temporary the caller assigns to `a` and deletes. The typed loops
// are those of the four float types; for any other type the generic fallback writes through p(), which converts to
// the output's own type, so `a` is written as it is.
static NDArray* outputInType(NDArray* a, DataType dataType, LaunchContext* context) {
  const bool typedLoops = dataType == DataType::FLOAT32 || dataType == DataType::DOUBLE ||
                          dataType == DataType::HALF || dataType == DataType::BFLOAT16;
  if (a->dataType() == dataType || !typedLoops) return a;
  std::vector<LongType> dims(a->shapeOf(), a->shapeOf() + a->rankOf());
  return new NDArray('c', dims, dataType, context);
}

//////////////////////////////////////////////////////////////////////////////
// Fused GELU - x * sigmoid(1.702 * x)
//////////////////////////////////////////////////////////////////////////////

template <typename T>
static void fusedGELU_(NDArray* input, NDArray* output) {
  // in the type's aggregate type, as the CUDA kernel: float for the 16-bit types, the type itself otherwise (a double
  // computed in float lost its precision)
  using Acc = typename simdOps::AggregateType<T>::type;
  const LongType len = input->lengthOf();

  // The input and the output are dense row-major arrays of one type (fusedGELU stages any other layout or type): element
  // i of each is at offset i. The strides of a stepped view or an array of another order paired the elements of the two
  // by their offsets from the start of their buffers, which are not the same logical elements.
  const T* xBuf = input->bufferAsT<T>();
  T*       zBuf = output->bufferAsT<T>();

  fusedLlmRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
    PRAGMA_OMP_SIMD
    for (LongType i = start; i < stop; ++i) {
      const Acc x   = static_cast<Acc>(xBuf[i]);
      const Acc sig = static_cast<Acc>(1) /
                      (static_cast<Acc>(1) + sd::math::sd_exp<Acc, Acc>(-static_cast<Acc>(sd::math::kernel::kFastGeluScale) * x));
      zBuf[i] = static_cast<T>(x * sig);
    }
  });
}

void fusedGELU(NDArray* originalInput, NDArray* originalOutput, LaunchContext* context) {
  if (originalInput->lengthOf() == 0) return;
  const auto dataType = originalInput->dataType();

  NDArray::preparePrimaryUse({originalOutput}, {originalInput});

  // The CUDA helper's staging: the loop gets dense row-major arrays of the input's type (in place on a dense array, the
  // input and the output are one array).
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  BUILD_SINGLE_SELECTOR(dataType, fusedGELU_, (input, output), SD_FLOAT_TYPES);

  if (output != originalOutput) {
    originalOutput->assign(output);
    delete output;
  }
  if (input != originalInput) delete input;

  NDArray::registerPrimaryUse({originalOutput}, {originalInput});
}

//////////////////////////////////////////////////////////////////////////////
// SiLU derivative - sigmoid(x) + x / (2 + e^x + e^-x)
//////////////////////////////////////////////////////////////////////////////

template <typename T>
static void siluDerivative_(NDArray* input, NDArray* output) {
  using Acc = typename simdOps::AggregateType<T>::type;
  const LongType len = input->lengthOf();

  // dense row-major arrays of one type, as fusedGELU_ (siluDerivative stages any other layout or type)
  const T* xBuf = input->bufferAsT<T>();
  T*       zBuf = output->bufferAsT<T>();

  fusedLlmRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
    PRAGMA_OMP_SIMD
    for (LongType i = start; i < stop; ++i) {
      // s + x / (2 + e^x + e^-x) (activation_gradients.h): rounded to T once
      zBuf[i] = static_cast<T>(activation_gradient::siluDerivative<Acc>(static_cast<Acc>(xBuf[i])));
    }
  });
}

void siluDerivative(NDArray* originalInput, NDArray* originalOutput, LaunchContext* context) {
  if (originalInput->lengthOf() == 0) return;
  const auto dataType = originalInput->dataType();

  NDArray::preparePrimaryUse({originalOutput}, {originalInput});

  // fusedGELU's staging: dense row-major arrays of the input's type for the loop.
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  BUILD_SINGLE_SELECTOR(dataType, siluDerivative_, (input, output), SD_FLOAT_TYPES);

  if (output != originalOutput) {
    originalOutput->assign(output);
    delete output;
  }
  if (input != originalInput) delete input;

  NDArray::registerPrimaryUse({originalOutput}, {originalInput});
}

template <typename T>
static void fusedGELUBackward_(NDArray* input, NDArray* gradOut, NDArray* gradIn) {
  using Acc = typename simdOps::AggregateType<T>::type;
  const LongType len = input->lengthOf();

  // dense row-major arrays of one type, as the forward pass (fusedGELUBackward stages any other layout or type)
  const T* xBuf  = input->bufferAsT<T>();
  const T* doBuf = gradOut->bufferAsT<T>();
  T*       diBuf = gradIn->bufferAsT<T>();

  fusedLlmRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
    PRAGMA_OMP_SIMD
    for (LongType i = start; i < stop; ++i) {
      // d/dx[x * sigmoid(1.702*x)] = s + y / (2 + e^y + e^-y), y = 1.702 * x (activation_gradients.h): rounded to T once
      diBuf[i] = static_cast<T>(
          activation_gradient::fastGelu<Acc>(static_cast<Acc>(xBuf[i]), static_cast<Acc>(doBuf[i])));
    }
  });
}

void fusedGELUBackward(NDArray* originalInput, NDArray* originalGradOut, NDArray* originalGradIn,
                       LaunchContext* context) {
  if (originalInput->lengthOf() == 0) return;
  const auto dataType = originalInput->dataType();

  NDArray::preparePrimaryUse({originalGradIn}, {originalInput, originalGradOut});

  NDArray* input = denseInType(originalInput, dataType);
  NDArray* gradOut = denseInType(originalGradOut, dataType);
  NDArray* gradIn = denseOutputInType(originalGradIn, dataType, context);

  BUILD_SINGLE_SELECTOR(dataType, fusedGELUBackward_, (input, gradOut, gradIn), SD_FLOAT_TYPES);

  if (gradIn != originalGradIn) {
    originalGradIn->assign(gradIn);
    delete gradIn;
  }
  if (input != originalInput) delete input;
  if (gradOut != originalGradOut) delete gradOut;

  NDArray::registerPrimaryUse({originalGradIn}, {originalInput, originalGradOut});
}

//////////////////////////////////////////////////////////////////////////////
// fusedLayerNorm is not defined here: helpers::layerNorm (helpers/cpu/layer_norm.cpp, helpers/cuda/layer_norm.cu)
// already backs both layer_norm's fused path and fused_layer_norm (always-double CPU row statistics,
// Triton-bit-exact CUDA contract); no separate, less numerically careful duplicate is kept here.
//////////////////////////////////////////////////////////////////////////////

//////////////////////////////////////////////////////////////////////////////
// Fused RoPE
//////////////////////////////////////////////////////////////////////////////

template <typename T, typename Fn>
static void dispatchRopeTypedBuffers_(NDArray* in, NDArray* out, Fn& fn) {
  fn(in->bufferAsT<T>(), out->bufferAsT<T>());
}

void fusedRoPE(NDArray* input, NDArray* originalOutput, NDArray* positionArr,
               double freqBase, double freqScale, int ropeType, LaunchContext* context,
               int rotaryDims) {

  const int rank = input->rankOf();
  const LongType batch    = input->sizeAt(0);
  const LongType seqLen   = input->sizeAt(1);
  const LongType numHeads = (rank >= 4) ? input->sizeAt(2) : static_cast<LongType>(1);
  const LongType headDim  = (rank >= 4) ? input->sizeAt(3) : input->sizeAt(2);

  // On CPU, safe to read position scalar or per-batch [batch] vector directly.
  LongType positionOffset;
  if (positionArr->dataType() == DataType::INT64 && positionArr->buffer() != nullptr) {
    positionOffset = *positionArr->bufferAsT<LongType>();
  } else if (positionArr->dataType() == DataType::INT32 && positionArr->buffer() != nullptr) {
    positionOffset = static_cast<LongType>(*positionArr->bufferAsT<int32_t>());
  } else {
    positionOffset = positionArr->e<LongType>(0);
  }
  std::vector<LongType> batchPosVec;
  const LongType* batchPosPtr = nullptr;
  if (positionArr->lengthOf() > 1 && positionArr->lengthOf() >= batch) {
    batchPosVec.resize(static_cast<size_t>(batch));
    bool allEqual = true;
    for (LongType b = 0; b < batch; ++b) {
      batchPosVec[static_cast<size_t>(b)] = positionArr->e<LongType>(b);
      if (batchPosVec[static_cast<size_t>(b)] != positionOffset) allEqual = false;
    }
    if (!allEqual) batchPosPtr = batchPosVec.data();
  }

  // The loops below write the input's type through the output's own strides: an output of another type is written in
  // a copy that is assigned to it.
  NDArray* output = outputInType(originalOutput, input->dataType(), context);

  const LongType rotateDims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
  const LongType halfRotate = rotateDims / 2;

#if defined(SD_CUDA) || defined(SD_VULKAN)
  NDArray::preparePrimaryUse({output}, {input});
#endif

  // Expand strides to length-4 arrays regardless of actual rank.
  // shape::stride() returns shapeInfo[1+rank], which is the first stride entry.
  LongType xS[4] = {0, 0, 0, 1};
  LongType zS[4] = {0, 0, 0, 1};
  {
    const LongType* xs = shape::stride(input->shapeInfo());
    const LongType* zs = shape::stride(output->shapeInfo());
    if (rank == 4) {
      xS[0]=xs[0]; xS[1]=xs[1]; xS[2]=xs[2]; xS[3]=xs[3];
      zS[0]=zs[0]; zS[1]=zs[1]; zS[2]=zs[2]; zS[3]=zs[3];
    } else if (rank == 3) {
      // [batch, seq, head_dim] is one head: the head stride is never stepped through, and the element stride is the
      // last dimension's (1 only for a C-ordered, unstepped array: the F-ordered and stepped ones have another)
      xS[0]=xs[0]; xS[1]=xs[1]; xS[2]=0; xS[3]=xs[2];
      zS[0]=zs[0]; zS[1]=zs[1]; zS[2]=0; zS[3]=zs[2];
    } else {
      xS[0]=xs[0]; xS[1]=xs[1]; xS[2]=1; xS[3]=1;
      zS[0]=zs[0]; zS[1]=zs[1]; zS[2]=1; zS[3]=1;
    }
  }

  // Pre-compute inverse-frequency table: invFreq[i] = freqScale / freqBase^(2i/rotateDims)
  // Thread-local 1-entry cache avoids recomputing powf() and sinf()/cosf() 60x across identical
  // transformer layers for both decode (seqLen=1..8) and prefill (seqLen up to 65536).
  constexpr LongType kStackInvFreqCap = 256;
  constexpr LongType kMaxCachedRopeSeq = 65536;
  struct RopeFloatCache {
    bool invValid = false;
    float invFreqBase = 0.0f;
    float invFreqScale = 0.0f;
    LongType invRotateDims = 0;
    float invFreq[kStackInvFreqCap];

    bool trigValid = false;
    float trigFreqBase = 0.0f;
    float trigFreqScale = 0.0f;
    LongType trigRotateDims = 0;
    LongType trigPosOffset = 0;
    LongType trigSeqLen = 0;
    LongType trigHalfRotate = 0;
    std::vector<float> cosTable;
    std::vector<float> sinTable;
  };
  static thread_local RopeFloatCache tlRopeCache;

  const float freqBaseF = static_cast<float>(freqBase);
  const float freqScaleF = static_cast<float>(freqScale);
  float* invFreqHeap = (halfRotate > kStackInvFreqCap) ? new float[halfRotate] : nullptr;
  float* invFreq = invFreqHeap != nullptr ? invFreqHeap : tlRopeCache.invFreq;
  if (invFreqHeap != nullptr) {
    for (LongType i = 0; i < halfRotate; ++i) {
      invFreq[i] = ropeInverseFrequency<float>(freqBaseF, freqScaleF, static_cast<float>(i),
                                               static_cast<float>(rotateDims));
    }
  } else if (!tlRopeCache.invValid || tlRopeCache.invFreqBase != freqBaseF ||
             tlRopeCache.invFreqScale != freqScaleF || tlRopeCache.invRotateDims != rotateDims) {
    for (LongType i = 0; i < halfRotate; ++i) {
      tlRopeCache.invFreq[i] = ropeInverseFrequency<float>(freqBaseF, freqScaleF, static_cast<float>(i),
                                                           static_cast<float>(rotateDims));
    }
    tlRopeCache.invFreqBase = freqBaseF;
    tlRopeCache.invFreqScale = freqScaleF;
    tlRopeCache.invRotateDims = rotateDims;
    tlRopeCache.invValid = true;
    tlRopeCache.trigValid = false;
  }
  const bool useCachedFloatTrig =
      (batchPosPtr == nullptr && input->dataType() != DataType::DOUBLE && seqLen >= 1 &&
       seqLen <= kMaxCachedRopeSeq && halfRotate > 0 && halfRotate <= kStackInvFreqCap);
  if (useCachedFloatTrig &&
      (!tlRopeCache.trigValid || tlRopeCache.trigFreqBase != freqBaseF ||
       tlRopeCache.trigFreqScale != freqScaleF || tlRopeCache.trigRotateDims != rotateDims ||
       tlRopeCache.trigPosOffset != positionOffset || tlRopeCache.trigSeqLen != seqLen ||
       tlRopeCache.trigHalfRotate != halfRotate)) {
    const size_t totalTrig = static_cast<size_t>(seqLen) * static_cast<size_t>(halfRotate);
    if (tlRopeCache.cosTable.size() < totalTrig) tlRopeCache.cosTable.resize(totalTrig);
    if (tlRopeCache.sinTable.size() < totalTrig) tlRopeCache.sinTable.resize(totalTrig);
    float* cosOut = tlRopeCache.cosTable.data();
    float* sinOut = tlRopeCache.sinTable.data();
    const float* invF = tlRopeCache.invFreq;
    auto fillTrig = [&](LongType sStart, LongType sStop) {
      for (LongType s = sStart; s < sStop; ++s) {
        const float posF = static_cast<float>(positionOffset + s);
        float* cRow = cosOut + s * halfRotate;
        float* sRow = sinOut + s * halfRotate;
        for (LongType i = 0; i < halfRotate; ++i) {
          const float theta = posF * invF[i];
          cRow[i] = sd::math::sd_cos<float, float>(theta);
          sRow[i] = sd::math::sd_sin<float, float>(theta);
        }
      }
    };
    if (seqLen <= 8 || static_cast<LongType>(totalTrig) < 4096) {
      fillTrig(0, seqLen);
    } else {
      const LongType physThreads = std::min<LongType>(
          16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
      auto trigFunc = PRAGMA_THREADS_FOR { fillTrig(start, stop); };
      samediff::Threads::parallel_tad(trigFunc, 0, seqLen, 1, physThreads);
    }
    tlRopeCache.trigFreqBase = freqBaseF;
    tlRopeCache.trigFreqScale = freqScaleF;
    tlRopeCache.trigRotateDims = rotateDims;
    tlRopeCache.trigPosOffset = positionOffset;
    tlRopeCache.trigSeqLen = seqLen;
    tlRopeCache.trigHalfRotate = halfRotate;
    tlRopeCache.trigValid = true;
  }
  // Capture caller-thread table pointers before any parallel_tad dispatch so worker
  // threads never dereference their own uninitialized thread_local RopeFloatCache.
  const float* cachedCosBase = useCachedFloatTrig ? tlRopeCache.cosTable.data() : nullptr;
  const float* cachedSinBase = useCachedFloatTrig ? tlRopeCache.sinTable.data() : nullptr;

  // DOUBLE dispatch below recomputes the same table in double precision from the double freqBase/freqScale
  // (the op's T-args), so a DOUBLE rotation never sees a float-rounded frequency; FLOAT32/HALF/BFLOAT16 read
  // the float table above, their accumulator's precision.
  double* invFreqD = nullptr;
  if (input->dataType() == DataType::DOUBLE) {
    invFreqD = new double[halfRotate];
    for (LongType i = 0; i < halfRotate; ++i) {
      invFreqD[i] = ropeInverseFrequency<double>(freqBase, freqScale, static_cast<double>(i),
                                                 static_cast<double>(rotateDims));
    }
  }

  // Parallelise over (batch * seqLen * numHeads)
  const LongType outerSize = batch * seqLen * numHeads;
  const DataType dtype = input->dataType();

  // Typed dispatch — avoids per-element type conversion overhead
  auto applyRoPE = [&](auto* xBuf, auto* zBuf) {
    using T = std::remove_pointer_t<decltype(xBuf)>;
    using Acc = typename simdOps::AggregateType<T>::type;
    // Acc is double only for T=double; freqTable then points at invFreqD (also double). For
    // float/half/bf16, Acc is float and freqTable points at invFreq, unchanged from before.
    const Acc* freqTable;
    if constexpr (std::is_same_v<Acc, double>) {
      freqTable = invFreqD;
    } else {
      freqTable = invFreq;
    }

    // For DOUBLE with seqLen == 1, compute cos/sin once on stack; for float/half/bf16 with
    // seqLen <= kMaxCachedRopeSeq, reuse tlRopeCache across all heads and layers in this token.
    Acc cosStack[kStackInvFreqCap];
    Acc sinStack[kStackInvFreqCap];
    const bool useDoublePrecomputedTrig =
        batchPosPtr == nullptr && std::is_same_v<Acc, double> && (seqLen == 1 && halfRotate <= kStackInvFreqCap);
    if (useDoublePrecomputedTrig) {
      const Acc posF = static_cast<Acc>(static_cast<LongType>(positionOffset));
      for (LongType i = 0; i < halfRotate; ++i) {
        const Acc theta = posF * freqTable[i];
        cosStack[i] = sd::math::sd_cos<Acc, Acc>(theta);
        sinStack[i] = sd::math::sd_sin<Acc, Acc>(theta);
      }
    }

    auto runRoPERange = [&](LongType start, LongType stop) {
      if (start >= stop) return;
      LongType h = start % numHeads;
      LongType tmp = start / numHeads;
      LongType s = tmp % seqLen;
      LongType b = tmp / seqLen;
      for (auto idx = start; idx < stop; ++idx) {
        const LongType rowPos = batchPosPtr != nullptr ? batchPosPtr[b] : positionOffset;
        const Acc posF = static_cast<Acc>(rowPos + s);

        const T* xPtr = xBuf + b * xS[0] + s * xS[1] + h * xS[2];
        T*       zPtr = zBuf + b * zS[0] + s * zS[1] + h * zS[2];

        const Acc* cosRow = nullptr;
        const Acc* sinRow = nullptr;
        if constexpr (std::is_same_v<Acc, float>) {
          if (cachedCosBase != nullptr) {
            cosRow = cachedCosBase + s * halfRotate;
            sinRow = cachedSinBase + s * halfRotate;
          }
        } else if (useDoublePrecomputedTrig) {
          cosRow = cosStack;
          sinRow = sinStack;
        }

        if (ropeType == 1) {  // NeoX interleaved
          PRAGMA_OMP_SIMD
          for (LongType i = 0; i < halfRotate; ++i) {
            const Acc cosT = cosRow != nullptr ? cosRow[i] : sd::math::sd_cos<Acc, Acc>(posF * freqTable[i]);
            const Acc sinT = sinRow != nullptr ? sinRow[i] : sd::math::sd_sin<Acc, Acc>(posF * freqTable[i]);
            Acc first, second;
            ropeRotatePair<Acc>(static_cast<Acc>(xPtr[(2 * i) * xS[3]]), static_cast<Acc>(xPtr[(2 * i + 1) * xS[3]]),
                                cosT, sinT, first, second);
            zPtr[(2 * i)     * zS[3]] = static_cast<T>(first);
            zPtr[(2 * i + 1) * zS[3]] = static_cast<T>(second);
          }
          // Copy unrotated tail for NeoX
          for (LongType i = rotateDims; i < headDim; ++i) {
            zPtr[i * zS[3]] = xPtr[i * xS[3]];
          }
        } else {  // Standard (LLaMA / GPT-J)
          bool handledAvx2 = false;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (cosRow != nullptr && xS[3] == 1 && zS[3] == 1 && halfRotate >= 8) {
            if constexpr (std::is_same_v<T, float>) {
              if (ropeHasAvx2_()) {
                ropeRotateStandardAvx2F32_(xPtr, xPtr + halfRotate, cosRow, sinRow, zPtr, zPtr + halfRotate, halfRotate);
                if (rotateDims < headDim) {
                  std::memcpy(zPtr + rotateDims, xPtr + rotateDims,
                              static_cast<size_t>(headDim - rotateDims) * sizeof(float));
                }
                handledAvx2 = true;
              }
            }
#if defined(HAS_FLOAT16)
            else if constexpr (std::is_same_v<T, float16>) {
              if (ropeHasAvx2F16c_()) {
                const auto* xU = reinterpret_cast<const uint16_t*>(xPtr);
                auto* zU = reinterpret_cast<uint16_t*>(zPtr);
                ropeRotateStandardAvx2F16_(xU, xU + halfRotate, cosRow, sinRow, zU, zU + halfRotate, halfRotate);
                if (rotateDims < headDim) {
                  std::memcpy(zPtr + rotateDims, xPtr + rotateDims,
                              static_cast<size_t>(headDim - rotateDims) * sizeof(float16));
                }
                handledAvx2 = true;
              }
            }
#endif
#if defined(HAS_BFLOAT16)
            else if constexpr (std::is_same_v<T, bfloat16>) {
              if (ropeHasAvx2_()) {
                const auto* xU = reinterpret_cast<const uint16_t*>(xPtr);
                auto* zU = reinterpret_cast<uint16_t*>(zPtr);
                ropeRotateStandardAvx2BF16_(xU, xU + halfRotate, cosRow, sinRow, zU, zU + halfRotate, halfRotate);
                if (rotateDims < headDim) {
                  std::memcpy(zPtr + rotateDims, xPtr + rotateDims,
                              static_cast<size_t>(headDim - rotateDims) * sizeof(bfloat16));
                }
                handledAvx2 = true;
              }
            }
#endif
          }
#endif
          if (!handledAvx2) {
            PRAGMA_OMP_SIMD
            for (LongType i = 0; i < halfRotate; ++i) {
              const Acc cosT = cosRow != nullptr ? cosRow[i] : sd::math::sd_cos<Acc, Acc>(posF * freqTable[i]);
              const Acc sinT = sinRow != nullptr ? sinRow[i] : sd::math::sd_sin<Acc, Acc>(posF * freqTable[i]);
              Acc first, second;
              ropeRotatePair<Acc>(static_cast<Acc>(xPtr[i * xS[3]]), static_cast<Acc>(xPtr[(i + halfRotate) * xS[3]]),
                                  cosT, sinT, first, second);
              zPtr[i                * zS[3]] = static_cast<T>(first);
              zPtr[(i + halfRotate) * zS[3]] = static_cast<T>(second);
            }
            // Copy unrotated tail
            for (LongType i = rotateDims; i < headDim; ++i) {
              zPtr[i * zS[3]] = xPtr[i * xS[3]];
            }
          }
        }
        if (++h == numHeads) {
          h = 0;
          if (++s == seqLen) {
            s = 0;
            ++b;
          }
        }
      }
    };

    if (outerSize <= 1 || outerSize * headDim < 2048) {
      runRoPERange(0, outerSize);
    } else if (outerSize * headDim <= 65536) {
      const int numTasks = static_cast<int>(std::min<LongType>(8, outerSize));
      struct SpinCtx {
        decltype(runRoPERange)* fn;
        LongType outerSize;
        int numTasks;
      } ctx{&runRoPERange, outerSize, numTasks};
      auto spinFn = +[](int taskId, void* raw) {
        auto* c = static_cast<SpinCtx*>(raw);
        const LongType r0 = (static_cast<LongType>(taskId) * c->outerSize) / c->numTasks;
        const LongType r1 = (static_cast<LongType>(taskId + 1) * c->outerSize) / c->numTasks;
        if (r0 < r1) (*c->fn)(r0, r1);
      };
      if (!sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
        if (outerSize * headDim <= 16384) {
          runRoPERange(0, outerSize);
        } else {
          const LongType physThreads = std::min<LongType>(
              16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
          auto func = PRAGMA_THREADS_FOR { runRoPERange(start, stop); };
          samediff::Threads::parallel_tad(func, 0, outerSize, 1, std::min<LongType>(physThreads, outerSize));
        }
      }
    } else {
      const LongType physThreads = std::min<LongType>(
          16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
      const int nW = static_cast<int>(std::min<LongType>(physThreads, outerSize));
      bool ranSpin = false;
      if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
        struct RopeWideCtx {
          decltype(&runRoPERange) fn;
          LongType outerSize;
          int workers;
        } wctx{&runRoPERange, outerSize, nW};
        auto spinFn = +[](int taskId, void* raw) {
          auto* c = static_cast<RopeWideCtx*>(raw);
          const LongType r0 = (static_cast<LongType>(taskId) * c->outerSize) / c->workers;
          const LongType r1 = (static_cast<LongType>(taskId + 1) * c->outerSize) / c->workers;
          if (r0 < r1) (*c->fn)(r0, r1);
        };
        ranSpin = sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &wctx);
      }
      if (!ranSpin) {
        auto func = PRAGMA_THREADS_FOR {
          runRoPERange(start, stop);
        };
        samediff::Threads::parallel_tad(func, 0, outerSize, 1, physThreads);
      }
    }
  };

  if (DataTypeUtils::isR(dtype)) {
    BUILD_SINGLE_SELECTOR(dtype, dispatchRopeTypedBuffers_, (input, output, applyRoPE), SD_FLOAT_TYPES);
  } else {
    // Fallback for other types via virtual dispatch (rare)
    output->assign(input);
    const LongType outerSizeFb = batch * seqLen * numHeads;
    auto func = PRAGMA_THREADS_FOR {
      for (auto idx = start; idx < stop; ++idx) {
        const LongType h   = idx % numHeads;
        const LongType tmp = idx / numHeads;
        const LongType s   = tmp % seqLen;
        const LongType b   = tmp / seqLen;
        const LongType rowPos = batchPosPtr != nullptr ? batchPosPtr[b] : positionOffset;
        const float posF = static_cast<float>(rowPos + s);
        const LongType base = (b * seqLen + s) * numHeads * headDim + h * headDim;
        for (LongType i = 0; i < halfRotate; ++i) {
          const float theta = posF * invFreq[i];
          const float cosT  = sd::math::sd_cos<float, float>(theta);
          const float sinT  = sd::math::sd_sin<float, float>(theta);
          LongType idx1, idx2;
          if (ropeType == 1) { idx1 = base + i * 2; idx2 = base + i * 2 + 1; }
          else                { idx1 = base + i;     idx2 = base + i + halfRotate; }
          float first, second;
          ropeRotatePair<float>(input->e<float>(idx1), input->e<float>(idx2), cosT, sinT, first, second);
          output->p(idx1, first);
          output->p(idx2, second);
        }
      }
    };
    samediff::Threads::parallel_tad(func, 0, outerSizeFb);
  }

  delete[] invFreqHeap;
  delete[] invFreqD;
  if (output != originalOutput) {
    originalOutput->assign(output);
    delete output;
  }
#if defined(SD_CUDA) || defined(SD_VULKAN)
  NDArray::registerPrimaryUse({originalOutput}, {input});
#endif
}

void fusedRoPEBackward(NDArray* gradOut, NDArray* originalGradIn, int positionOffset,
                       double freqBase, double freqScale, int ropeType, LaunchContext* context,
                       int rotaryDims) {
  // The loops below write the gradient's type through the result's own strides: a result of another type is written
  // in a copy that is assigned to it.
  NDArray* gradIn = outputInType(originalGradIn, gradOut->dataType(), context);

  const int rank = gradOut->rankOf();
  const LongType batch    = gradOut->sizeAt(0);
  const LongType seqLen   = gradOut->sizeAt(1);
  const LongType numHeads = (rank >= 4) ? gradOut->sizeAt(2) : static_cast<LongType>(1);
  const LongType headDim  = (rank >= 4) ? gradOut->sizeAt(3) : gradOut->sizeAt(2);

  const LongType rotateDims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
  const LongType halfRotate = rotateDims / 2;

  NDArray::preparePrimaryUse({gradIn}, {gradOut});

  // Strides
  LongType gS[4] = {0, 0, 0, 1};
  LongType oS[4] = {0, 0, 0, 1};
  {
    const LongType* gs = shape::stride(gradOut->shapeInfo());
    const LongType* os = shape::stride(gradIn->shapeInfo());
    if (rank == 4) {
      gS[0]=gs[0]; gS[1]=gs[1]; gS[2]=gs[2]; gS[3]=gs[3];
      oS[0]=os[0]; oS[1]=os[1]; oS[2]=os[2]; oS[3]=os[3];
    } else if (rank == 3) {
      // one head, and the element stride is the last dimension's, as in the forward pass
      gS[0]=gs[0]; gS[1]=gs[1]; gS[2]=0; gS[3]=gs[2];
      oS[0]=os[0]; oS[1]=os[1]; oS[2]=0; oS[3]=os[2];
    } else {
      gS[0]=gs[0]; gS[1]=gs[1]; gS[2]=1; gS[3]=1;
      oS[0]=os[0]; oS[1]=os[1]; oS[2]=1; oS[3]=1;
    }
  }

  // Pre-compute invFreq — heap-allocated to support any headDim without stack overflow.
  float* invFreq = new float[halfRotate];
  for (LongType i = 0; i < halfRotate; ++i) {
    invFreq[i] = ropeInverseFrequency<float>(static_cast<float>(freqBase), static_cast<float>(freqScale),
                                             static_cast<float>(i), static_cast<float>(rotateDims));
  }
  // DOUBLE dispatch below recomputes the same table in double precision; see fusedRoPE's matching table.
  double* invFreqD = nullptr;
  if (gradOut->dataType() == DataType::DOUBLE) {
    invFreqD = new double[halfRotate];
    for (LongType i = 0; i < halfRotate; ++i) {
      invFreqD[i] = ropeInverseFrequency<double>(freqBase, freqScale, static_cast<double>(i),
                                                 static_cast<double>(rotateDims));
    }
  }

  const LongType outerSize = batch * seqLen * numHeads;
  const DataType dtype = gradOut->dataType();

  auto applyBwd = [&](auto* gBuf, auto* oBuf) {
    using T = std::remove_pointer_t<decltype(gBuf)>;
    using Acc = typename simdOps::AggregateType<T>::type;
    // Acc is double only for T=double; freqTable then points at invFreqD (also double). For
    // float/half/bf16, Acc is float and freqTable points at invFreq, unchanged from before.
    const Acc* freqTable;
    if constexpr (std::is_same_v<Acc, double>) {
      freqTable = invFreqD;
    } else {
      freqTable = invFreq;
    }

    auto func = PRAGMA_THREADS_FOR {
      for (auto idx = start; idx < stop; ++idx) {
        const LongType h   = idx % numHeads;
        const LongType tmp = idx / numHeads;
        const LongType s   = tmp % seqLen;
        const LongType b   = tmp / seqLen;
        const Acc posF = static_cast<Acc>(static_cast<LongType>(positionOffset) + s);

        const T* gPtr = gBuf + b * gS[0] + s * gS[1] + h * gS[2];
        T*       oPtr = oBuf + b * oS[0] + s * oS[1] + h * oS[2];

        if (ropeType == 1) {  // NeoX
          PRAGMA_OMP_SIMD
          for (LongType i = 0; i < halfRotate; ++i) {
            const Acc theta = posF * freqTable[i];
            const Acc cosT  = sd::math::sd_cos<Acc, Acc>(theta);
            const Acc sinT  = sd::math::sd_sin<Acc, Acc>(theta);
            Acc first, second;
            ropeRotatePairBackward<Acc>(static_cast<Acc>(gPtr[(2 * i) * gS[3]]),
                                        static_cast<Acc>(gPtr[(2 * i + 1) * gS[3]]), cosT, sinT, first, second);
            oPtr[(2 * i)     * oS[3]] = static_cast<T>(first);
            oPtr[(2 * i + 1) * oS[3]] = static_cast<T>(second);
          }
          for (LongType i = rotateDims; i < headDim; ++i) oPtr[i * oS[3]] = gPtr[i * gS[3]];
        } else {  // Standard
          PRAGMA_OMP_SIMD
          for (LongType i = 0; i < halfRotate; ++i) {
            const Acc theta = posF * freqTable[i];
            const Acc cosT  = sd::math::sd_cos<Acc, Acc>(theta);
            const Acc sinT  = sd::math::sd_sin<Acc, Acc>(theta);
            Acc first, second;
            ropeRotatePairBackward<Acc>(static_cast<Acc>(gPtr[i * gS[3]]),
                                        static_cast<Acc>(gPtr[(i + halfRotate) * gS[3]]), cosT, sinT, first, second);
            oPtr[i                * oS[3]] = static_cast<T>(first);
            oPtr[(i + halfRotate) * oS[3]] = static_cast<T>(second);
          }
          for (LongType i = rotateDims; i < headDim; ++i) oPtr[i * oS[3]] = gPtr[i * gS[3]];
        }
      }
    };
    samediff::Threads::parallel_tad(func, 0, outerSize);
  };

  if (DataTypeUtils::isR(dtype)) {
    BUILD_SINGLE_SELECTOR(dtype, dispatchRopeTypedBuffers_, (gradOut, gradIn, applyBwd), SD_FLOAT_TYPES);
  } else {
    gradIn->assign(gradOut);
    auto func = PRAGMA_THREADS_FOR {
      for (auto b = start; b < stop; ++b) {
        for (LongType s = 0; s < seqLen; s++) {
          const LongType pos = positionOffset + s;
          const float posF = static_cast<float>(pos);
          for (LongType h = 0; h < numHeads; h++) {
            const LongType base = (b * seqLen + s) * numHeads * headDim + h * headDim;
            for (LongType i = 0; i < halfRotate; i++) {
              const float theta = posF * invFreq[i];
              const float cosT  = sd::math::sd_cos<float, float>(theta);
              const float sinT  = sd::math::sd_sin<float, float>(theta);
              LongType idx1, idx2;
              if (ropeType == 1) { idx1 = base + i * 2; idx2 = base + i * 2 + 1; }
              else                { idx1 = base + i;     idx2 = base + i + halfRotate; }
              float first, second;
              ropeRotatePairBackward<float>(gradOut->e<float>(idx1), gradOut->e<float>(idx2), cosT, sinT, first, second);
              gradIn->p(idx1, first);
              gradIn->p(idx2, second);
            }
          }
        }
      }
    };
    samediff::Threads::parallel_for(func, 0, batch);
  }

  delete[] invFreq;
  delete[] invFreqD;
  if (gradIn != originalGradIn) {
    originalGradIn->assign(gradIn);
    delete gradIn;
  }
  NDArray::registerPrimaryUse({originalGradIn}, {gradOut});
}

//////////////////////////////////////////////////////////////////////////////
// Fused RoPE with pre-computed cos/sin (cached variant)
//////////////////////////////////////////////////////////////////////////////

void fusedRoPECached(NDArray* input, NDArray* cosValues, NDArray* sinValues,
                     NDArray* originalOutput, int ropeType, LaunchContext* context) {
  // The loops below write the input's type through the output's own strides: an output of another type is written in
  // a copy that is assigned to it.
  NDArray* output = outputInType(originalOutput, input->dataType(), context);

  const int rank    = input->rankOf();
  const LongType batch    = input->sizeAt(0);
  const LongType seqLen   = input->sizeAt(1);
  const LongType numHeads = (rank >= 4) ? input->sizeAt(2) : static_cast<LongType>(1);
  const LongType headDim  = (rank >= 4) ? input->sizeAt(3) : input->sizeAt(2);
  const LongType halfDim  = headDim / 2;

  NDArray::preparePrimaryUse({output}, {input, cosValues, sinValues});

  // Input strides
  LongType xS[4] = {0, 0, 0, 1};
  LongType zS[4] = {0, 0, 0, 1};
  {
    const LongType* xs = shape::stride(input->shapeInfo());
    const LongType* zs = shape::stride(output->shapeInfo());
    if (rank == 4) {
      xS[0]=xs[0]; xS[1]=xs[1]; xS[2]=xs[2]; xS[3]=xs[3];
      zS[0]=zs[0]; zS[1]=zs[1]; zS[2]=zs[2]; zS[3]=zs[3];
    } else if (rank == 3) {
      // [batch, seq, head_dim] is one head: the head stride is never stepped through, and the element stride is the
      // last dimension's (1 only for a C-ordered, unstepped array: the F-ordered and stepped ones have another)
      xS[0]=xs[0]; xS[1]=xs[1]; xS[2]=0; xS[3]=xs[2];
      zS[0]=zs[0]; zS[1]=zs[1]; zS[2]=0; zS[3]=zs[2];
    } else {
      xS[0]=xs[0]; xS[1]=xs[1]; xS[2]=1; xS[3]=1;
      zS[0]=zs[0]; zS[1]=zs[1]; zS[2]=1; zS[3]=1;
    }
  }

  // cos/sin strides (always FLOAT32 from ONNX/cache)
  // Cast if needed to float for consistent access
  NDArray* cosF = cosValues;
  NDArray* sinF = sinValues;
  NDArray* cosCast = nullptr;
  NDArray* sinCast = nullptr;
  if (cosValues->dataType() != DataType::FLOAT32) {
    cosCast = cosValues->cast(DataType::FLOAT32);
    cosF = cosCast;
  }
  if (sinValues->dataType() != DataType::FLOAT32) {
    sinCast = sinValues->cast(DataType::FLOAT32);
    sinF = sinCast;
  }

  const float* cosPtr = cosF->bufferAsT<float>();
  const float* sinPtr = sinF->bufferAsT<float>();

  // Extract actual strides from the cos and sin NDArrays, each from its own array (the tables have one shape, but
  // their layouts may differ: a slice of a larger cache and a dense copy of the other table, say).
  // cos/sin shape: [S, halfDim] (rank2), [B, S, halfDim] (rank3), or [B, S, 1, halfDim] (rank4).
  // These may be slices of a larger cache (non-contiguous), so we MUST use the real
  // NDArray strides rather than assuming contiguous layout (the regression bug).
  auto tableStrides = [](NDArray* table, LongType& batchStride, LongType& seqStride, LongType& halfDimStride) {
    const int tableRank = table->rankOf();
    batchStride   = 0;  // batch stride (0 = broadcast across batch for rank-2)
    seqStride     = 0;  // seq stride
    halfDimStride = 1;  // innermost (halfDim element) stride
    if (tableRank == 2) {
      // [S, halfDim] — no batch dim; broadcast across batch by keeping the batch stride 0
      seqStride     = table->strideAt(0);
      halfDimStride = table->strideAt(1);
    } else if (tableRank == 3) {
      // [B, S, halfDim]
      batchStride   = table->strideAt(0);
      seqStride     = table->strideAt(1);
      halfDimStride = table->strideAt(2);
    } else if (tableRank >= 4) {
      // [B, S, 1, halfDim] — skip the broadcast head dim (stride index 3 is innermost)
      batchStride   = table->strideAt(0);
      seqStride     = table->strideAt(1);
      halfDimStride = table->strideAt(3);
    }
  };
  LongType cosStride0, cosStride1, cosStride2, sinStride0, sinStride1, sinStride2;
  tableStrides(cosF, cosStride0, cosStride1, cosStride2);
  tableStrides(sinF, sinStride0, sinStride1, sinStride2);

  // DOUBLE dispatch below reads the cos/sin cache in double precision from its own buffer and
  // strides (a DOUBLE cast when the cache isn't already DOUBLE); FLOAT32/HALF/BFLOAT16 keep
  // reading cosPtr/sinPtr with cosStride0/1/2 and sinStride0/1/2 above, unchanged (byte-identical).
  // See fusedRoPE's matching table for rationale.
  NDArray* cosCastD = nullptr;
  NDArray* sinCastD = nullptr;
  const double* cosPtrD = nullptr;
  const double* sinPtrD = nullptr;
  LongType cosStride0D = 0, cosStride1D = 0, cosStride2D = 1;
  LongType sinStride0D = 0, sinStride1D = 0, sinStride2D = 1;
  if (input->dataType() == DataType::DOUBLE) {
    NDArray* cosD = cosValues;
    NDArray* sinD = sinValues;
    if (cosValues->dataType() != DataType::DOUBLE) {
      cosCastD = cosValues->cast(DataType::DOUBLE);
      cosD = cosCastD;
    }
    if (sinValues->dataType() != DataType::DOUBLE) {
      sinCastD = sinValues->cast(DataType::DOUBLE);
      sinD = sinCastD;
    }
    cosPtrD = cosD->bufferAsT<double>();
    sinPtrD = sinD->bufferAsT<double>();
    tableStrides(cosD, cosStride0D, cosStride1D, cosStride2D);
    tableStrides(sinD, sinStride0D, sinStride1D, sinStride2D);
  }

  const LongType outerSize = batch * seqLen * numHeads;

  const DataType dtype = input->dataType();

  auto applyCached = [&](auto* xBuf, auto* zBuf) {
    using T = std::remove_pointer_t<decltype(xBuf)>;
    using Acc = typename simdOps::AggregateType<T>::type;
    // Acc is double only for T=double; the cos/sin table then reads from the double-precision
    // cosPtrD/sinPtrD buffer (with its own strides). For float/half/bf16, Acc is float and the
    // table reads from cosPtr/sinPtr with cosStride0/1/2 and sinStride0/1/2, unchanged from before.
    const Acc* cosBase;
    const Acc* sinBase;
    LongType cBatchStride, cSeqStride, cHalfDimStride;
    LongType sBatchStride, sSeqStride, sHalfDimStride;
    if constexpr (std::is_same_v<Acc, double>) {
      cosBase = cosPtrD; sinBase = sinPtrD;
      cBatchStride = cosStride0D; cSeqStride = cosStride1D; cHalfDimStride = cosStride2D;
      sBatchStride = sinStride0D; sSeqStride = sinStride1D; sHalfDimStride = sinStride2D;
    } else {
      cosBase = cosPtr; sinBase = sinPtr;
      cBatchStride = cosStride0; cSeqStride = cosStride1; cHalfDimStride = cosStride2;
      sBatchStride = sinStride0; sSeqStride = sinStride1; sHalfDimStride = sinStride2;
    }

    auto runCachedRange = [&](LongType start, LongType stop) {
      if (start >= stop) return;
      LongType h = start % numHeads;
      LongType tmp = start / numHeads;
      LongType s = tmp % seqLen;
      LongType b = tmp / seqLen;
      for (auto idx = start; idx < stop; ++idx) {
        // Offset into the cos and sin tables using each one's real strides (handles non-contiguous slices).
        const Acc* cPtr = cosBase + b * cBatchStride + s * cSeqStride;
        const Acc* sPtr = sinBase + b * sBatchStride + s * sSeqStride;

        const T* xPtr = xBuf + b * xS[0] + s * xS[1] + h * xS[2];
        T*       zPtr = zBuf + b * zS[0] + s * zS[1] + h * zS[2];

        if (ropeType == 1) {  // NeoX interleaved
          for (LongType i = 0; i < halfDim; ++i) {
            const Acc cosT = cPtr[i * cHalfDimStride];
            const Acc sinT = sPtr[i * sHalfDimStride];
            Acc first, second;
            ropeRotatePair<Acc>(static_cast<Acc>(xPtr[(2 * i) * xS[3]]), static_cast<Acc>(xPtr[(2 * i + 1) * xS[3]]),
                                cosT, sinT, first, second);
            zPtr[(2 * i)     * zS[3]] = static_cast<T>(first);
            zPtr[(2 * i + 1) * zS[3]] = static_cast<T>(second);
          }
        } else {  // Standard (LLaMA / GPT-J)
          bool handledAvx2 = false;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (xS[3] == 1 && zS[3] == 1 && cHalfDimStride == 1 && sHalfDimStride == 1 && halfDim >= 8) {
            if constexpr (std::is_same_v<T, float>) {
              if (ropeHasAvx2_()) {
                ropeRotateStandardAvx2F32_(xPtr, xPtr + halfDim, cPtr, sPtr, zPtr, zPtr + halfDim, halfDim);
                handledAvx2 = true;
              }
            }
#if defined(HAS_FLOAT16)
            else if constexpr (std::is_same_v<T, float16>) {
              if (ropeHasAvx2F16c_()) {
                const auto* xU = reinterpret_cast<const uint16_t*>(xPtr);
                auto* zU = reinterpret_cast<uint16_t*>(zPtr);
                ropeRotateStandardAvx2F16_(xU, xU + halfDim, cPtr, sPtr, zU, zU + halfDim, halfDim);
                handledAvx2 = true;
              }
            }
#endif
#if defined(HAS_BFLOAT16)
            else if constexpr (std::is_same_v<T, bfloat16>) {
              if (ropeHasAvx2_()) {
                const auto* xU = reinterpret_cast<const uint16_t*>(xPtr);
                auto* zU = reinterpret_cast<uint16_t*>(zPtr);
                ropeRotateStandardAvx2BF16_(xU, xU + halfDim, cPtr, sPtr, zU, zU + halfDim, halfDim);
                handledAvx2 = true;
              }
            }
#endif
          }
#endif
          if (!handledAvx2) {
            for (LongType i = 0; i < halfDim; ++i) {
              const Acc cosT = cPtr[i * cHalfDimStride];
              const Acc sinT = sPtr[i * sHalfDimStride];
              Acc first, second;
              ropeRotatePair<Acc>(static_cast<Acc>(xPtr[i * xS[3]]), static_cast<Acc>(xPtr[(i + halfDim) * xS[3]]),
                                  cosT, sinT, first, second);
              zPtr[i           * zS[3]] = static_cast<T>(first);
              zPtr[(i + halfDim) * zS[3]] = static_cast<T>(second);
            }
          }
        }
        if (++h == numHeads) {
          h = 0;
          if (++s == seqLen) {
            s = 0;
            ++b;
          }
        }
      }
    };
    if (outerSize <= 1 || outerSize * headDim < 2048) {
      runCachedRange(0, outerSize);
    } else if (outerSize * headDim <= 65536) {
      const int numTasks = static_cast<int>(std::min<LongType>(8, outerSize));
      struct SpinCtx {
        decltype(runCachedRange)* fn;
        LongType outerSize;
        int numTasks;
      } ctx{&runCachedRange, outerSize, numTasks};
      auto spinFn = +[](int taskId, void* raw) {
        auto* c = static_cast<SpinCtx*>(raw);
        const LongType r0 = (static_cast<LongType>(taskId) * c->outerSize) / c->numTasks;
        const LongType r1 = (static_cast<LongType>(taskId + 1) * c->outerSize) / c->numTasks;
        if (r0 < r1) (*c->fn)(r0, r1);
      };
      if (!sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
        if (outerSize * headDim <= 16384) {
          runCachedRange(0, outerSize);
        } else {
          const LongType physThreads = std::min<LongType>(
              16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
          auto func = PRAGMA_THREADS_FOR { runCachedRange(start, stop); };
          samediff::Threads::parallel_tad(func, 0, outerSize, 1, std::min<LongType>(physThreads, outerSize));
        }
      }
    } else {
      const LongType physThreads = std::min<LongType>(
          16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
      const int nW = static_cast<int>(std::min<LongType>(physThreads, outerSize));
      bool ranSpin = false;
      if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
        struct RopeCachedWideCtx {
          decltype(&runCachedRange) fn;
          LongType outerSize;
          int workers;
        } wctx{&runCachedRange, outerSize, nW};
        auto spinFn = +[](int taskId, void* raw) {
          auto* c = static_cast<RopeCachedWideCtx*>(raw);
          const LongType r0 = (static_cast<LongType>(taskId) * c->outerSize) / c->workers;
          const LongType r1 = (static_cast<LongType>(taskId + 1) * c->outerSize) / c->workers;
          if (r0 < r1) (*c->fn)(r0, r1);
        };
        ranSpin = sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &wctx);
      }
      if (!ranSpin) {
        auto func = PRAGMA_THREADS_FOR { runCachedRange(start, stop); };
        samediff::Threads::parallel_tad(func, 0, outerSize, 1, physThreads);
      }
    }
  };

  if (DataTypeUtils::isR(dtype)) {
    BUILD_SINGLE_SELECTOR(dtype, dispatchRopeTypedBuffers_, (input, output, applyCached), SD_FLOAT_TYPES);
  } else {
    // Fallback
    output->assign(input);
    auto func = PRAGMA_THREADS_FOR {
      for (auto b = start; b < stop; ++b) {
        for (LongType s = 0; s < seqLen; s++) {
          for (LongType h = 0; h < numHeads; h++) {
            // Use real strides for non-contiguous cos/sin (same fix as the typed path above)
            const LongType cosOff = b * cosStride0 + s * cosStride1;
            const LongType sinOff = b * sinStride0 + s * sinStride1;
            for (LongType i = 0; i < halfDim; i++) {
              const float cosT = cosPtr[cosOff + i * cosStride2];
              const float sinT = sinPtr[sinOff + i * sinStride2];
              LongType idx1, idx2;
              if (ropeType == 1) {
                idx1 = ((b * seqLen + s) * numHeads + h) * headDim + i * 2;
                idx2 = idx1 + 1;
              } else {
                idx1 = ((b * seqLen + s) * numHeads + h) * headDim + i;
                idx2 = idx1 + halfDim;
              }
              float first, second;
              ropeRotatePair<float>(input->e<float>(idx1), input->e<float>(idx2), cosT, sinT, first, second);
              output->p(idx1, first);
              output->p(idx2, second);
            }
          }
        }
      }
    };
    samediff::Threads::parallel_for(func, 0, batch);
  }

  if (cosCast != nullptr) delete cosCast;
  if (sinCast != nullptr) delete sinCast;
  if (cosCastD != nullptr) delete cosCastD;
  if (sinCastD != nullptr) delete sinCastD;

  if (output != originalOutput) {
    originalOutput->assign(output);
    delete output;
  }
  NDArray::registerPrimaryUse({originalOutput}, {input, cosValues, sinValues});
}

//////////////////////////////////////////////////////////////////////////////
// Fused Bias + Dropout + Residual
// out = dropout(input + bias) + residual, with the bias vector broadcast along the
// last axis. The mask follows the dropout family contract in helpers/dropout.h
// (fixed root seed, logical C-order noise index, float draw), so it equals
// dropout(keepProb = 1 - dropoutProb, seed) on every backend and does not depend
// on the thread count. Kept values are scaled by 1 / keepProb. Seed 0 draws the
// context generator's stream and advances it by the element count, as dropout does.
//////////////////////////////////////////////////////////////////////////////

// offset == logical C-order linear index for every element of this array.
static bool cLinearLayout(NDArray* array) {
  LongType* shapeInfo = array->shapeInfo();
  if (!shape::strideDescendingCAscendingF(shapeInfo)) return false;
  return shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c';
}

template <typename T>
static void fusedBiasDropoutResidual_(NDArray* input, NDArray* bias, NDArray* residual, NDArray* output,
                                      double dropoutProb, const graph::RandomGenerator& baseRng, bool dropout) {
  // in the type's aggregate type, as the other fused ops: float for the 16-bit types, the type itself otherwise
  using Acc = typename simdOps::AggregateType<T>::type;
  const LongType length = input->lengthOf();
  const LongType features = input->sizeAt(-1);
  const LongType biasStride = bias->strideAt(0);
  const T* x = input->bufferAsT<T>();
  const T* b = bias->bufferAsT<T>();
  const T* r = residual->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  const int rank = input->rankOf();
  const LongType* shapeOf = input->shapeOf();
  const LongType* xStrides = input->stridesOf();
  const LongType* rStrides = residual->stridesOf();
  const LongType* zStrides = output->stridesOf();
  const bool dense = cLinearLayout(input) && cLinearLayout(residual) && cLinearLayout(output);
  const double keepProb = 1.0 - dropoutProb;
  const Acc scale = static_cast<Acc>(dropout && keepProb > 0.0 ? 1.0 / keepProb : 1.0);

  if (dense && biasStride == 1 && features > 0) {
    const LongType numRows = length / features;
    if (!dropout) {
      fusedLlmRunSpinOrParallel_(numRows, length, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
          const LongType base = row * features;
          const T* xRow = x + base;
          const T* rRow = r + base;
          T* zRow = z + base;
          PRAGMA_OMP_SIMD
          for (LongType f = 0; f < features; ++f) {
            const Acc value = static_cast<Acc>(xRow[f]) + static_cast<Acc>(b[f]);
            zRow[f] = static_cast<T>(value + static_cast<Acc>(rRow[f]));
          }
        }
      });
    } else {
      fusedLlmRunSpinOrParallel_(numRows, length, [=](LongType start, LongType stop) {
        graph::RandomGenerator rng = baseRng;
        for (LongType row = start; row < stop; ++row) {
          const LongType base = row * features;
          const T* xRow = x + base;
          const T* rRow = r + base;
          T* zRow = z + base;
          for (LongType f = 0; f < features; ++f) {
            Acc value = static_cast<Acc>(xRow[f]) + static_cast<Acc>(b[f]);
            value = dropoutKeep(rng, base + f, keepProb) ? value * scale : static_cast<Acc>(0);
            zRow[f] = static_cast<T>(value + static_cast<Acc>(rRow[f]));
          }
        }
      });
    }
    return;
  }

  fusedLlmRunSpinOrParallel_(length, length, [=](LongType start, LongType stop) {
    graph::RandomGenerator rng = baseRng;
    LongType coords[SD_MAX_RANK];
    for (LongType linear = start; linear < stop; ++linear) {
      LongType xOffset = linear, rOffset = linear, zOffset = linear;
      if (!dense) {
        INDEX2COORDS(linear, rank, shapeOf, coords);
        COORDS2INDEX(rank, xStrides, coords, xOffset);
        COORDS2INDEX(rank, rStrides, coords, rOffset);
        COORDS2INDEX(rank, zStrides, coords, zOffset);
      }
      Acc value = static_cast<Acc>(x[xOffset]) + static_cast<Acc>(b[(linear % features) * biasStride]);
      if (dropout) value = dropoutKeep(rng, linear, keepProb) ? value * scale : static_cast<Acc>(0);
      z[zOffset] = static_cast<T>(value + static_cast<Acc>(r[rOffset]));
    }
  });
}

void fusedBiasDropoutResidual(NDArray* originalInput, NDArray* originalBias, NDArray* originalResidual,
                              NDArray* originalOutput, double dropoutProb, LongType seed, graph::RandomGenerator& rng,
                              bool training, LaunchContext* context) {
  const auto dataType = originalInput->dataType();
  // A mask is drawn only in training with p > 0 (the op's random-state argument gate); an empty
  // input draws nothing, so it leaves the generator as the dropout helpers do (rewindH(0) is a step).
  const bool dropout = training && dropoutProb > 0.0;
  const bool drawsFromContext = dropout && seed == 0 && originalInput->lengthOf() > 0;
  const graph::RandomGenerator baseRng(DROPOUT_ROOT_SEED, drawsFromContext ? rng.nodeState() : seed);
  NDArray::preparePrimaryUse({originalOutput}, {originalInput, originalBias, originalResidual});

  // The CUDA helper's staging: the loops get dense row-major arrays of the input's type (a stepped view, an F-ordered
  // or permuted array, or an operand of another type goes through a copy; so does an output that is not one).
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* bias = denseInType(originalBias, dataType);
  NDArray* residual = denseInType(originalResidual, dataType);
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  BUILD_SINGLE_SELECTOR(dataType, fusedBiasDropoutResidual_,
                         (input, bias, residual, output, dropoutProb, baseRng, dropout),
                         SD_FLOAT_TYPES);
  if (drawsFromContext) rng.rewindH(static_cast<uint64_t>(originalInput->lengthOf()));

  if (output != originalOutput) {
    originalOutput->assign(output);
    delete output;
  }
  if (input != originalInput) delete input;
  if (bias != originalBias) delete bias;
  if (residual != originalResidual) delete residual;

  NDArray::registerPrimaryUse({originalOutput}, {originalInput, originalBias, originalResidual});
}

// fusedRmsNormSwiGLU / fusedRmsNormSwiGLUBackward are backend-neutral: see
// helpers/impl/fused_rms_norm_swiglu.cpp. No CPU-specific body here (decision 8: a single
// definition per symbol, impl/ as the authority).

// fusedLayerNorm / fusedLayerNormBackward are not defined here: helpers::layerNorm / helpers::layerNormBackward
// (helpers/cpu/layer_norm.cpp, helpers/cuda/layer_norm.cu) already back both layer_norm's fused path and
// fused_layer_norm / fused_layer_norm_bp (always-double CPU row statistics, Triton-bit-exact CUDA contract); no
// separate, less numerically careful duplicate is kept here.

//////////////////////////////////////////////////////////////////////////////
// Fused attention output projection
// output = reshape(attentionOutput, [B*S, H*D]) @ Wo  [+ bias]
//////////////////////////////////////////////////////////////////////////////

template <typename T>
static void biasAdd_(NDArray* output, NDArray* bias) {
  // sums in the type's aggregate type, as the CUDA kernel
  using Acc = typename simdOps::AggregateType<T>::type;
  // output: dense [batch, seq_len, out_dim] (fusedAttentionProjection stages any other layout or type), after the mmul
  // bias:   dense [out_dim] of the same type
  const LongType outDim    = output->sizeAt(-1);
  const LongType totalRows = output->lengthOf() / outDim;

  T*       oBuf = output->bufferAsT<T>();
  const T* bBuf = bias->bufferAsT<T>();

  fusedLlmRunSpinOrParallel_(totalRows, totalRows * outDim, [=](LongType start, LongType stop) {
    for (LongType row = start; row < stop; ++row) {
      T* oRow = oBuf + row * outDim;
      PRAGMA_OMP_SIMD
      for (LongType i = 0; i < outDim; ++i) {
        oRow[i] = static_cast<T>(static_cast<Acc>(oRow[i]) + static_cast<Acc>(bBuf[i]));
      }
    }
  });
}

void fusedAttentionProjection(NDArray* originalAttentionOutput, NDArray* Wo, NDArray* originalBias,
                               NDArray* originalOutput, LaunchContext* context) {
  NDArray::preparePrimaryUse({originalOutput}, {originalAttentionOutput, Wo, originalBias});

  // The CUDA helper's staging: the reshapes below are views of dense arrays (the reshape of any other layout returns a
  // copy, and the product written into a copy of the output would be lost) and the bias loop walks the output and the
  // bias as dense arrays of the output's type, so any other layout or type goes through a dense copy.
  NDArray* attentionOutput = denseInType(originalAttentionOutput, originalAttentionOutput->dataType());
  NDArray* output = denseOutputInType(originalOutput, originalOutput->dataType(), context);
  NDArray* bias = denseInType(originalBias, originalOutput->dataType());

  const int rank         = attentionOutput->rankOf();
  const LongType batch   = attentionOutput->sizeAt(0);
  const LongType seqLen  = attentionOutput->sizeAt(1);

  // hidden_dim: the product of the trailing dims (H*D for [B, S, H, D])
  LongType hiddenDim = 1;
  for (int d = 2; d < rank; d++) hiddenDim *= attentionOutput->sizeAt(d);

  // Step 1: reshape attention output to 2D [B*S, hidden_dim]
  // copyToNewBuff=false: create a view sharing the same buffer (the attention output is dense here).
  std::vector<LongType> flatShape = {batch * seqLen, hiddenDim};
  NDArray* attnFlat  = attentionOutput->reshape('c', flatShape, false);

  // Step 2: mmul [B*S, hidden_dim] x [hidden_dim, out_dim] -> [B*S, out_dim]
  // Output is [batch, seq_len, out_dim] so we need a 2D view of it as well.
  const LongType outDim = Wo->sizeAt(1);
  std::vector<LongType> outFlat2D = {batch * seqLen, outDim};
  NDArray* outFlat = output->reshape('c', outFlat2D, false);

  // Wo is read in its own storage, as the CUDA helper does: MmulHelper's mixed GEMM narrows no operand.
  MmulHelper::mmul(attnFlat, Wo, outFlat, 1.0, 0.0);

  delete attnFlat;
  delete outFlat;

  // Step 3: add bias if provided
  if (bias != nullptr) {
    BUILD_SINGLE_SELECTOR(output->dataType(), biasAdd_, (output, bias), SD_FLOAT_TYPES);
  }

  if (output != originalOutput) {
    originalOutput->assign(output);
    delete output;
  }
  if (attentionOutput != originalAttentionOutput) delete attentionOutput;
  if (bias != originalBias) delete bias;

  NDArray::registerPrimaryUse({originalOutput}, {originalAttentionOutput, Wo, originalBias});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
