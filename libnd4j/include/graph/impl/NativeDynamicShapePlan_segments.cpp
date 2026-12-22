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

/**
 * NativeDynamicShapePlan — Segment Management
 *
 * Contains computeSegmentShapeKey(),
 * executeSegmentWithGraphBackend(), and executeSegmentSlotBySlot().
 */

#include <graph/NativeDynamicShapePlan.h>
#include <legacy/NativeOps.h>
#include <graph/GraphBackendCommon.h>
#include <graph/GraphBackendCostModel.h>
#include <graph/GraphBackendResolver.h>
#include <graph/gpu/SymbolicShapeRanges.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <graph/GraphBackendNames.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspLoopStructure.h>
#include <graph/DspVerifyUtils.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspHashUtils.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/PlanExecutionContext.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/dispatch/ArithmeticSequenceContractSlot.h>
#include <graph/dispatch/ConstantSourceInput.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/DspThreadState.h>
#include <graph/DspSegmentLifecycle.h>
#include <ops/declarable/helpers/range.h>
#include <ops/ops.h>
#include <graph/WrittenInputOverlap.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/profiling/OpTimingTracker.h>
#include <graph/dispatch/OpCoverageLedger.h>
#include <system/config/DispatchEpoch.h>
#include <system/config/RoutingPolicy.h>
#include <graph/DspStreamGuard.h>
#include <execution/LaunchContext.h>
#include <graph/cpu/FunctionalReplayHandle.h>
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
#include <ops/declarable/helpers/rms_norm.h>
#include <ops/declarable/helpers/layer_norm.h>
#include <ops/declarable/helpers/activation_mul.h>
#include <ops/declarable/helpers/assign.h>
#include <ops/declarable/helpers/broadcastableFused.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/causal_conv1d.h>
#include <ops/declarable/helpers/gated_delta_rule.h>
#if !defined(SD_TPU)
#include <array/HostActualScalar.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <ops/declarable/platform/mkldnn/OneDnnFastConv1d.h>
#include <helpers/KernelSelectionEnvironment.h>
#include <ops/declarable/helpers/kv_window.h>
#endif
#endif
#include <helpers/MmulHelper.h>
#include <helpers/reshapeCopy.h>
#include <helpers/ShapeUtils.h>
#include <system/Environment.h>
#include <memory>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
namespace sd {
namespace detail {
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
}  // namespace detail
namespace ops {
namespace helpers {
SD_LIB_HIDDEN void fusedUnaryTanhF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnarySigmoidF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedGatedTanhSigmoidF32(const float* a, const float* b, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnaryExpF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnaryNegF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnaryPreciseGeluF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnarySqrtF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnaryRsqrtF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedUnarySquareF32(const float* x, float* z, LongType len);
SD_LIB_HIDDEN void fusedScalarStridedF32(NDArray& x, float scalar, NDArray& z, int opCode, bool swapXY);
#if NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
SD_LIB_HIDDEN bool tryRunCpuDirectDepthwiseConv2dF32(
    NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
    LongType kH, LongType kW, LongType sH, LongType sW,
    LongType pH, LongType pW, LongType dH, LongType dW,
    int paddingMode, int isNCHW, int wFormat);
#endif
}  // namespace helpers
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && NOT_EXCLUDED(OP_lstmLayer)
namespace platforms {
SD_LIB_HIDDEN bool tryRunCpuDirectF32LstmB1(
    NDArray* x, NDArray* Wx, NDArray* Wr, NDArray* b, NDArray* hI, NDArray* cI,
    int directionMode, NDArray* h, NDArray* hL, NDArray* cL, int dataFormat);
}  // namespace platforms
#endif
namespace helpers {
#if NOT_EXCLUDED(OP_concat)
void concat(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output, const int axis);
#endif
}  // namespace helpers
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
namespace platforms {
bool tryRunOneDnnFast1dConvWithPostScaleF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual, NDArray* z,
                                           LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                           int weightLayout, bool applyLeakyRelu, float leakyReluAlpha,
                                           bool applyInputLeakyRelu, float inputLeakyAlpha,
                                           int postScaleMode, float postScaleVal);
bool tryRunOneDnnFast1dConvWithPostAdd2ScaleF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual,
                                               NDArray* residual2, NDArray* z,
                                               LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                               int weightLayout, bool applyLeakyRelu, float leakyReluAlpha,
                                               bool applyInputLeakyRelu, float inputLeakyAlpha,
                                               int postScaleMode, float postScaleVal);
bool tryRunOneDnnFast1dConvWithPostAdd3ScaleF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual,
                                               NDArray* residual2, NDArray* residual3, NDArray* z,
                                               LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                               int weightLayout, bool applyLeakyRelu, float leakyReluAlpha,
                                               bool applyInputLeakyRelu, float inputLeakyAlpha,
                                               int postScaleMode, float postScaleVal);
bool tryRunOneDnnFast1dDeconvWithLeakyOutF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* z,
                                             NDArray* leakyZ, float leakyAlpha,
                                             LongType kW, LongType sW, LongType pW, LongType dW,
                                             LongType iW, LongType oW, int weightLayout);
}  // namespace platforms
#endif
}  // namespace ops
namespace detail {
SD_LIB_HIDDEN bool tryRunCpuSpinMatmulBiasF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* z, bool transB);
SD_LIB_HIDDEN bool tryRunCpuSpinMatmulBiasActF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* z, bool transB, int postAct);
}  // namespace detail
}  // namespace sd

namespace {

enum class SbsNormParamMode { SCALAR, PER_ROW, PER_COL };
enum class SbsNormEpilogueKind { AFFINE, AFFINE_LEAKY_RELU, AFFINE_SNAKE1D };

static bool sbsReadScalarFloat(sd::NDArray* arr, float& outVal) {
  if (arr == nullptr || arr->lengthOf() != 1) return false;
  const sd::DataType dt = arr->dataType();
  if (dt == sd::DataType::FLOAT32) {
    outVal = *static_cast<const float*>(arr->buffer());
    return true;
  }
  if (dt == sd::DataType::DOUBLE) {
    outVal = static_cast<float>(*static_cast<const double*>(arr->buffer()));
    return true;
  }
  if (dt == sd::DataType::INT64) {
    outVal = static_cast<float>(*static_cast<const int64_t*>(arr->buffer()));
    return true;
  }
  if (dt == sd::DataType::INT32) {
    outVal = static_cast<float>(*static_cast<const int32_t*>(arr->buffer()));
    return true;
  }
  return false;
}

static bool sbsClassifyNormParam(sd::NDArray* arr, sd::NDArray* xArr, sd::LongType numRows, sd::LongType rowLen,
                                 SbsNormParamMode& mode) {
  if (arr == nullptr || arr->dataType() != sd::DataType::FLOAT32 ||
      arr->dataBuffer() == nullptr || arr->dataBuffer()->primary() == nullptr) {
    return false;
  }
  const sd::LongType len = arr->lengthOf();
  if (len == 1) {
    mode = SbsNormParamMode::SCALAR;
    return true;
  }
  // Check that non-singleton dimensions are tightly packed in C order (stride 1 at the
  // rightmost dim with size > 1), which accepts both 'c' and 'f' [1, C, 1] tensors while
  // rejecting arbitrary non-contiguous strided views.
  auto isPackedC = [](sd::NDArray* a) -> bool {
    if (shape::isDenseRowMajor(a->shapeInfo())) return true;
    const int r = a->rankOf();
    sd::LongType expectedStride = 1;
    for (int d = r - 1; d >= 0; --d) {
      const sd::LongType sz = a->sizeAt(d);
      if (sz <= 1) continue;
      if (a->strideAt(d) != expectedStride) return false;
      expectedStride *= sz;
    }
    return true;
  };
  if (!isPackedC(arr)) {
    return false;
  }
  if (len == numRows && arr->rankOf() >= 2 && arr->rankOf() <= xArr->rankOf() && arr->sizeAt(-1) == 1) {
    const int shift = xArr->rankOf() - arr->rankOf();
    bool leadingMatch = true;
    for (int d = 0; d < shift; ++d) {
      if (xArr->sizeAt(d) != 1) { leadingMatch = false; break; }
    }
    for (int d = 0; leadingMatch && d < arr->rankOf() - 1; ++d) {
      if (arr->sizeAt(d) != xArr->sizeAt(shift + d)) leadingMatch = false;
    }
    if (leadingMatch) {
      mode = SbsNormParamMode::PER_ROW;
      return true;
    }
  }
  if (len == rowLen && (arr->rankOf() == 1 || arr->sizeAt(-1) == rowLen)) {
    mode = SbsNormParamMode::PER_COL;
    return true;
  }
  return false;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <bool ReturnSquare>
__attribute__((noinline, target("avx2,fma"))) static __m256 sbsAvx2SinHugeF32_(__m256 x) {
  alignas(32) float inArr[8];
  alignas(32) float outArr[8];
  _mm256_store_ps(inArr, x);
  for (int k = 0; k < 8; ++k) {
    const float sv = std::sin(inArr[k]);
    outArr[k] = ReturnSquare ? (sv * sv) : sv;
  }
  return _mm256_load_ps(outArr);
}

template <bool ReturnSquare>
__attribute__((always_inline, target("avx2,fma"))) static inline __m256 sbsAvx2SinSlowF32_(__m256 x) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 absX = _mm256_andnot_ps(vSignMask, x);
  const int hugeOrNan = _mm256_movemask_ps(_mm256_cmp_ps(absX, _mm256_set1_ps(1.0e7f), _CMP_NLE_UQ));
  if (__builtin_expect(hugeOrNan != 0, 0)) {
    return sbsAvx2SinHugeF32_<ReturnSquare>(x);
  }
  const __m256d xLo = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
  const __m256d xHi = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
  const __m256d v2OverPiD = _mm256_set1_pd(0.636619772367581343075535053490057448);
  const __m256d yLo = _mm256_round_pd(_mm256_mul_pd(xLo, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d yHi = _mm256_round_pd(_mm256_mul_pd(xHi, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d pi2HiD = _mm256_set1_pd(1.570796326734125614166259765625);
  const __m256d pi2LoD = _mm256_set1_pd(6.07710050650619224932e-11);
  const __m256d rLo = _mm256_fnmadd_pd(yLo, pi2LoD, _mm256_fnmadd_pd(yLo, pi2HiD, xLo));
  const __m256d rHi = _mm256_fnmadd_pd(yHi, pi2LoD, _mm256_fnmadd_pd(yHi, pi2HiD, xHi));
  const __m256 r = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(rLo)), _mm256_cvtpd_ps(rHi), 1);
  const __m256i q = _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvtpd_epi32(yLo)), _mm256_cvtpd_epi32(yHi), 1);
  const __m256 r2 = _mm256_mul_ps(r, r);
  __m256 sp = _mm256_set1_ps(-1.9515295891e-4f);
  sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.3321608736e-3f));
  sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.6666654611e-1f));
  const __m256 sinR = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), sp, r);
  __m256 cp = _mm256_set1_ps(2.443315711809948e-5f);
  cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.388731625493765e-3f));
  cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.166664568298827e-2f));
  const __m256 r4 = _mm256_mul_ps(r2, r2);
  const __m256 cosR = _mm256_fmadd_ps(r4, cp, _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), r2, _mm256_set1_ps(1.0f)));
  const __m256i oddMask = _mm256_slli_epi32(q, 31);
  const __m256 res = _mm256_blendv_ps(sinR, cosR, _mm256_castsi256_ps(oddMask));
  if constexpr (ReturnSquare) {
    return _mm256_mul_ps(res, res);
  }
  const __m256i negBit = _mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30);
  return _mm256_xor_ps(res, _mm256_castsi256_ps(negBit));
}

template <bool ReturnSquare>
__attribute__((always_inline, target("avx2,fma"))) static inline void sbsAvx2SinLarge2x8F32_(
    __m256 x0, __m256 x1, __m256& out0, __m256& out1) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 vHuge = _mm256_set1_ps(1.0e7f);
  const __m256 vBad = _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(vSignMask, x0), vHuge, _CMP_NLE_UQ),
                                   _mm256_cmp_ps(_mm256_andnot_ps(vSignMask, x1), vHuge, _CMP_NLE_UQ));
  if (__builtin_expect(_mm256_movemask_ps(vBad) != 0, 0)) {
    out0 = sbsAvx2SinSlowF32_<ReturnSquare>(x0);
    out1 = sbsAvx2SinSlowF32_<ReturnSquare>(x1);
    return;
  }
  const __m256d v2OverPiD = _mm256_set1_pd(0.636619772367581343075535053490057448);
  const __m256d pi2HiD = _mm256_set1_pd(1.570796326734125614166259765625);
  const __m256d pi2LoD = _mm256_set1_pd(6.07710050650619224932e-11);

  const __m256d x0Lo = _mm256_cvtps_pd(_mm256_castps256_ps128(x0));
  const __m256d x0Hi = _mm256_cvtps_pd(_mm256_extractf128_ps(x0, 1));
  const __m256d x1Lo = _mm256_cvtps_pd(_mm256_castps256_ps128(x1));
  const __m256d x1Hi = _mm256_cvtps_pd(_mm256_extractf128_ps(x1, 1));

  const __m256d y0Lo = _mm256_round_pd(_mm256_mul_pd(x0Lo, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d y0Hi = _mm256_round_pd(_mm256_mul_pd(x0Hi, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d y1Lo = _mm256_round_pd(_mm256_mul_pd(x1Lo, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d y1Hi = _mm256_round_pd(_mm256_mul_pd(x1Hi, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

  const __m256d r0Lo = _mm256_fnmadd_pd(y0Lo, pi2LoD, _mm256_fnmadd_pd(y0Lo, pi2HiD, x0Lo));
  const __m256d r0Hi = _mm256_fnmadd_pd(y0Hi, pi2LoD, _mm256_fnmadd_pd(y0Hi, pi2HiD, x0Hi));
  const __m256d r1Lo = _mm256_fnmadd_pd(y1Lo, pi2LoD, _mm256_fnmadd_pd(y1Lo, pi2HiD, x1Lo));
  const __m256d r1Hi = _mm256_fnmadd_pd(y1Hi, pi2LoD, _mm256_fnmadd_pd(y1Hi, pi2HiD, x1Hi));

  const __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(r0Lo)), _mm256_cvtpd_ps(r0Hi), 1);
  const __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(r1Lo)), _mm256_cvtpd_ps(r1Hi), 1);
  const __m256i q0 =
      _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvtpd_epi32(y0Lo)), _mm256_cvtpd_epi32(y0Hi), 1);
  const __m256i q1 =
      _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvtpd_epi32(y1Lo)), _mm256_cvtpd_epi32(y1Hi), 1);

  const __m256 r2_0 = _mm256_mul_ps(r0, r0);
  const __m256 r2_1 = _mm256_mul_ps(r1, r1);
  const __m256 r4_0 = _mm256_mul_ps(r2_0, r2_0);
  const __m256 r4_1 = _mm256_mul_ps(r2_1, r2_1);

  const __m256 sc1 = _mm256_set1_ps(-1.6666654611e-1f);
  const __m256 sc2 = _mm256_set1_ps(8.3321608736e-3f);
  const __m256 sc3 = _mm256_set1_ps(-1.9515295891e-4f);
  const __m256 sp0 = _mm256_fmadd_ps(r4_0, sc3, _mm256_fmadd_ps(r2_0, sc2, sc1));
  const __m256 sp1 = _mm256_fmadd_ps(r4_1, sc3, _mm256_fmadd_ps(r2_1, sc2, sc1));
  const __m256 sinR0 = _mm256_fmadd_ps(_mm256_mul_ps(r0, r2_0), sp0, r0);
  const __m256 sinR1 = _mm256_fmadd_ps(_mm256_mul_ps(r1, r2_1), sp1, r1);

  const __m256 cc1 = _mm256_set1_ps(4.166664568298827e-2f);
  const __m256 cc2 = _mm256_set1_ps(-1.388731625493765e-3f);
  const __m256 cc3 = _mm256_set1_ps(2.443315711809948e-5f);
  const __m256 vHalf = _mm256_set1_ps(0.5f);
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 cp0 = _mm256_fmadd_ps(r4_0, cc3, _mm256_fmadd_ps(r2_0, cc2, cc1));
  const __m256 cp1 = _mm256_fmadd_ps(r4_1, cc3, _mm256_fmadd_ps(r2_1, cc2, cc1));
  const __m256 cosR0 = _mm256_fmadd_ps(r4_0, cp0, _mm256_fnmadd_ps(vHalf, r2_0, vOne));
  const __m256 cosR1 = _mm256_fmadd_ps(r4_1, cp1, _mm256_fnmadd_ps(vHalf, r2_1, vOne));

  const __m256 res0 = _mm256_blendv_ps(sinR0, cosR0, _mm256_castsi256_ps(_mm256_slli_epi32(q0, 31)));
  const __m256 res1 = _mm256_blendv_ps(sinR1, cosR1, _mm256_castsi256_ps(_mm256_slli_epi32(q1, 31)));
  if constexpr (ReturnSquare) {
    out0 = _mm256_mul_ps(res0, res0);
    out1 = _mm256_mul_ps(res1, res1);
    return;
  }
  const __m256i vTwo = _mm256_set1_epi32(2);
  out0 = _mm256_xor_ps(res0, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q0, vTwo), 30)));
  out1 = _mm256_xor_ps(res1, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q1, vTwo), 30)));
}

template <bool ReturnSquare>
__attribute__((target("avx2,fma"))) static inline __m256 sbsAvx2SinCoreF32(__m256 x) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 absX = _mm256_andnot_ps(vSignMask, x);
  const __m256 vLimit = _mm256_set1_ps(8192.0f);
  const int slowMask = _mm256_movemask_ps(_mm256_cmp_ps(absX, vLimit, _CMP_NLE_UQ));
  if (__builtin_expect(slowMask != 0, 0)) {
    return sbsAvx2SinSlowF32_<ReturnSquare>(x);
  }
  const __m256 v2OverPi = _mm256_set1_ps(0.636619772367581343075535f);
  const __m256 y = _mm256_round_ps(_mm256_mul_ps(x, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i q = _mm256_cvtps_epi32(y);
  const __m256 dp1 = _mm256_set1_ps(1.5703125f);
  const __m256 dp2 = _mm256_set1_ps(4.837512969970703125e-4f);
  const __m256 dp3 = _mm256_set1_ps(7.549789948768648e-8f);
  __m256 r = _mm256_fnmadd_ps(y, dp1, x);
  r = _mm256_fnmadd_ps(y, dp2, r);
  r = _mm256_fnmadd_ps(y, dp3, r);
  const __m256 r2 = _mm256_mul_ps(r, r);
  __m256 sp = _mm256_set1_ps(-1.9515295891e-4f);
  sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.3321608736e-3f));
  sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.6666654611e-1f));
  const __m256 sinR = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), sp, r);
  __m256 cp = _mm256_set1_ps(2.443315711809948e-5f);
  cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.388731625493765e-3f));
  cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.166664568298827e-2f));
  const __m256 r4 = _mm256_mul_ps(r2, r2);
  const __m256 cosR = _mm256_fmadd_ps(r4, cp, _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), r2, _mm256_set1_ps(1.0f)));
  const __m256i oddMask = _mm256_slli_epi32(q, 31);
  const __m256 res = _mm256_blendv_ps(sinR, cosR, _mm256_castsi256_ps(oddMask));
  if constexpr (ReturnSquare) {
    return _mm256_mul_ps(res, res);
  }
  const __m256i negBit = _mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30);
  return _mm256_xor_ps(res, _mm256_castsi256_ps(negBit));
}

__attribute__((target("avx2,fma"))) static inline __m256 sbsAvx2SinF32(__m256 x) {
  return sbsAvx2SinCoreF32<false>(x);
}

__attribute__((target("avx2,fma"))) static inline __m256 sbsAvx2SinSqF32(__m256 x) {
  return sbsAvx2SinCoreF32<true>(x);
}

template <bool ReturnSquare>
__attribute__((always_inline, target("avx2,fma"))) static inline void sbsAvx2SinCore2x8F32(
    __m256 x0, __m256 x1, __m256& out0, __m256& out1) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 absX0 = _mm256_andnot_ps(vSignMask, x0);
  const __m256 absX1 = _mm256_andnot_ps(vSignMask, x1);
  const __m256 vLimit = _mm256_set1_ps(8192.0f);
  const __m256 vBad = _mm256_or_ps(_mm256_cmp_ps(absX0, vLimit, _CMP_NLE_UQ),
                                   _mm256_cmp_ps(absX1, vLimit, _CMP_NLE_UQ));
  if (__builtin_expect(_mm256_movemask_ps(vBad) != 0, 0)) {
    sbsAvx2SinLarge2x8F32_<ReturnSquare>(x0, x1, out0, out1);
    return;
  }
  const __m256 v2OverPi = _mm256_set1_ps(0.636619772367581343075535f);
  const __m256 y0 = _mm256_round_ps(_mm256_mul_ps(x0, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 y1 = _mm256_round_ps(_mm256_mul_ps(x1, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i q0 = _mm256_cvtps_epi32(y0);
  const __m256i q1 = _mm256_cvtps_epi32(y1);
  const __m256 dp1 = _mm256_set1_ps(1.5703125f);
  const __m256 dp2 = _mm256_set1_ps(4.837512969970703125e-4f);
  const __m256 dp3 = _mm256_set1_ps(7.549789948768648e-8f);
  __m256 r0 = _mm256_fnmadd_ps(y0, dp1, x0);
  __m256 r1 = _mm256_fnmadd_ps(y1, dp1, x1);
  r0 = _mm256_fnmadd_ps(y0, dp2, r0);
  r1 = _mm256_fnmadd_ps(y1, dp2, r1);
  r0 = _mm256_fnmadd_ps(y0, dp3, r0);
  r1 = _mm256_fnmadd_ps(y1, dp3, r1);

  const __m256 r2_0 = _mm256_mul_ps(r0, r0);
  const __m256 r2_1 = _mm256_mul_ps(r1, r1);
  const __m256 r4_0 = _mm256_mul_ps(r2_0, r2_0);
  const __m256 r4_1 = _mm256_mul_ps(r2_1, r2_1);

  const __m256 sc1 = _mm256_set1_ps(-1.6666654611e-1f);
  const __m256 sc2 = _mm256_set1_ps(8.3321608736e-3f);
  const __m256 sc3 = _mm256_set1_ps(-1.9515295891e-4f);
  const __m256 sp0 = _mm256_fmadd_ps(r4_0, sc3, _mm256_fmadd_ps(r2_0, sc2, sc1));
  const __m256 sp1 = _mm256_fmadd_ps(r4_1, sc3, _mm256_fmadd_ps(r2_1, sc2, sc1));
  const __m256 sinR0 = _mm256_fmadd_ps(_mm256_mul_ps(r0, r2_0), sp0, r0);
  const __m256 sinR1 = _mm256_fmadd_ps(_mm256_mul_ps(r1, r2_1), sp1, r1);

  const __m256 cc1 = _mm256_set1_ps(4.166664568298827e-2f);
  const __m256 cc2 = _mm256_set1_ps(-1.388731625493765e-3f);
  const __m256 cc3 = _mm256_set1_ps(2.443315711809948e-5f);
  const __m256 vHalf = _mm256_set1_ps(0.5f);
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 cp0 = _mm256_fmadd_ps(r4_0, cc3, _mm256_fmadd_ps(r2_0, cc2, cc1));
  const __m256 cp1 = _mm256_fmadd_ps(r4_1, cc3, _mm256_fmadd_ps(r2_1, cc2, cc1));
  const __m256 cosR0 = _mm256_fmadd_ps(r4_0, cp0, _mm256_fnmadd_ps(vHalf, r2_0, vOne));
  const __m256 cosR1 = _mm256_fmadd_ps(r4_1, cp1, _mm256_fnmadd_ps(vHalf, r2_1, vOne));

  const __m256i odd0 = _mm256_slli_epi32(q0, 31);
  const __m256i odd1 = _mm256_slli_epi32(q1, 31);
  const __m256 res0 = _mm256_blendv_ps(sinR0, cosR0, _mm256_castsi256_ps(odd0));
  const __m256 res1 = _mm256_blendv_ps(sinR1, cosR1, _mm256_castsi256_ps(odd1));
  if constexpr (ReturnSquare) {
    out0 = _mm256_mul_ps(res0, res0);
    out1 = _mm256_mul_ps(res1, res1);
    return;
  }
  const __m256i vTwo = _mm256_set1_epi32(2);
  const __m256i neg0 = _mm256_slli_epi32(_mm256_and_si256(q0, vTwo), 30);
  const __m256i neg1 = _mm256_slli_epi32(_mm256_and_si256(q1, vTwo), 30);
  out0 = _mm256_xor_ps(res0, _mm256_castsi256_ps(neg0));
  out1 = _mm256_xor_ps(res1, _mm256_castsi256_ps(neg1));
}

__attribute__((target("avx2,fma"))) static void sbsFusedNormEpilogueRowsAvx2(
    const float* x, float* meanOut, float* varOut, float* stdOut, float* finalOut,
    const float* gamma, SbsNormParamMode gammaMode, const float* beta, SbsNormParamMode betaMode,
    const float* alpha, SbsNormParamMode alphaMode, const float* invAlpha, SbsNormParamMode invAlphaMode,
    bool snakeDiv, float eps, float leakyAlpha, SbsNormEpilogueKind epKind,
    sd::LongType rowBegin, sd::LongType rowEnd, sd::LongType rowLen) {
  const double invLen = 1.0 / static_cast<double>(rowLen);
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vLeaky = _mm256_set1_ps(leakyAlpha);
  const bool perColAffine = (gammaMode == SbsNormParamMode::PER_COL || betaMode == SbsNormParamMode::PER_COL);
  for (sd::LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* outr = finalOut + r * rowLen;
    // Single-pass shifted FP64 mean + variance (eliminates 2nd input read pass for 99.99% of rows;
    // falls back to exact 2nd pass only on catastrophic cancellation where var < 1% of shifted E[d^2]).
    const float x0f = (rowLen > 0 && std::isfinite(xr[0])) ? xr[0] : 0.0f;
    const double x0d = static_cast<double>(x0f);
    const __m256d vx0 = _mm256_set1_pd(x0d);
    __m256d sd0 = _mm256_setzero_pd(), sd1 = _mm256_setzero_pd(), sd2 = _mm256_setzero_pd(), sd3 = _mm256_setzero_pd();
    __m256d sq0 = _mm256_setzero_pd(), sq1 = _mm256_setzero_pd(), sq2 = _mm256_setzero_pd(), sq3 = _mm256_setzero_pd();
    sd::LongType j = 0;
    for (; j + 16 <= rowLen; j += 16) {
      const __m256 f0 = _mm256_loadu_ps(xr + j);
      const __m256 f1 = _mm256_loadu_ps(xr + j + 8);
      const __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(f0)), vx0);
      const __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(f0, 1)), vx0);
      const __m256d d2 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(f1)), vx0);
      const __m256d d3 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(f1, 1)), vx0);
      sd0 = _mm256_add_pd(sd0, d0);
      sd1 = _mm256_add_pd(sd1, d1);
      sd2 = _mm256_add_pd(sd2, d2);
      sd3 = _mm256_add_pd(sd3, d3);
      sq0 = _mm256_fmadd_pd(d0, d0, sq0);
      sq1 = _mm256_fmadd_pd(d1, d1, sq1);
      sq2 = _mm256_fmadd_pd(d2, d2, sq2);
      sq3 = _mm256_fmadd_pd(d3, d3, sq3);
    }
    sd0 = _mm256_add_pd(_mm256_add_pd(sd0, sd1), _mm256_add_pd(sd2, sd3));
    sq0 = _mm256_add_pd(_mm256_add_pd(sq0, sq1), _mm256_add_pd(sq2, sq3));
    for (; j + 8 <= rowLen; j += 8) {
      const __m256 f0 = _mm256_loadu_ps(xr + j);
      const __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(f0)), vx0);
      const __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(f0, 1)), vx0);
      sd0 = _mm256_add_pd(sd0, _mm256_add_pd(d0, d1));
      sq0 = _mm256_fmadd_pd(d0, d0, sq0);
      sq0 = _mm256_fmadd_pd(d1, d1, sq0);
    }
    alignas(32) double tmpD[4];
    _mm256_store_pd(tmpD, sd0);
    double sumD = (tmpD[0] + tmpD[1]) + (tmpD[2] + tmpD[3]);
    _mm256_store_pd(tmpD, sq0);
    double sumD2 = (tmpD[0] + tmpD[1]) + (tmpD[2] + tmpD[3]);
    for (; j < rowLen; ++j) {
      const double d = static_cast<double>(xr[j]) - x0d;
      sumD += d;
      sumD2 += d * d;
    }
    const double meanD = sumD * invLen;
    const float mean = static_cast<float>(x0d + meanD);
    if (meanOut != nullptr) meanOut[r] = mean;

    const __m256 vMean = _mm256_set1_ps(mean);
    const double meanSqD = sumD2 * invLen;
    const double varRaw = meanSqD - meanD * meanD;
    float var = 0.0f;
    if (__builtin_expect(std::isfinite(sumD2) && sumD2 >= 0.0 &&
                         (sumD2 == 0.0 || varRaw >= 0.01 * meanSqD), 1)) {
      var = static_cast<float>(varRaw > 0.0 ? varRaw : 0.0);
    } else {
      __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps(), q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
      j = 0;
      for (; j + 32 <= rowLen; j += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vMean);
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 16), vMean);
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 24), vMean);
        q0 = _mm256_fmadd_ps(d0, d0, q0);
        q1 = _mm256_fmadd_ps(d1, d1, q1);
        q2 = _mm256_fmadd_ps(d2, d2, q2);
        q3 = _mm256_fmadd_ps(d3, d3, q3);
      }
      q0 = _mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3));
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        q0 = _mm256_fmadd_ps(d, d, q0);
      }
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, q0);
      double sumSq = static_cast<double>(tmp[0]) + static_cast<double>(tmp[1]) + static_cast<double>(tmp[2]) +
                     static_cast<double>(tmp[3]) + static_cast<double>(tmp[4]) + static_cast<double>(tmp[5]) +
                     static_cast<double>(tmp[6]) + static_cast<double>(tmp[7]);
      for (; j < rowLen; ++j) {
        const float d = xr[j] - mean;
        sumSq += static_cast<double>(d * d);
      }
      var = static_cast<float>(sumSq * invLen);
    }
    if (varOut != nullptr) varOut[r] = var;
    const float stdVal = std::sqrt(var + eps);
    if (stdOut != nullptr) stdOut[r] = stdVal;
    const float invStd = 1.0f / stdVal;

    if (epKind == SbsNormEpilogueKind::AFFINE_SNAKE1D && !perColAffine &&
        alphaMode != SbsNormParamMode::PER_COL && invAlphaMode != SbsNormParamMode::PER_COL) {
      const float g = (gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0];
      const float b = (betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0];
      const float a = (alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0];
      const float invA = snakeDiv ? (1.0f / ((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]))
                                  : ((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
      const float effScale = invStd * g;
      const __m256 vScale = _mm256_set1_ps(effScale);
      const __m256 vBias = _mm256_set1_ps(b);
      const __m256 vAlpha = _mm256_set1_ps(a);
      const __m256 vInvAlpha = _mm256_set1_ps(invA);
      j = 0;
      for (; j + 16 <= rowLen; j += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vMean);
        const __m256 y0 = _mm256_fmadd_ps(d0, vScale, vBias);
        const __m256 y1 = _mm256_fmadd_ps(d1, vScale, vBias);
        __m256 s2_0, s2_1;
        sbsAvx2SinCore2x8F32<true>(_mm256_mul_ps(y0, vAlpha), _mm256_mul_ps(y1, vAlpha), s2_0, s2_1);
        _mm256_storeu_ps(outr + j, _mm256_fmadd_ps(s2_0, vInvAlpha, y0));
        _mm256_storeu_ps(outr + j + 8, _mm256_fmadd_ps(s2_1, vInvAlpha, y1));
      }
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 y = _mm256_fmadd_ps(d, vScale, vBias);
        const __m256 s2 = sbsAvx2SinSqF32(_mm256_mul_ps(y, vAlpha));
        const __m256 out = _mm256_fmadd_ps(s2, vInvAlpha, y);
        _mm256_storeu_ps(outr + j, out);
      }
      for (; j < rowLen; ++j) {
        const float y = (xr[j] - mean) * effScale + b;
        const float s = std::sin(y * a);
        outr[j] = y + (s * s) * invA;
      }
    } else if (epKind == SbsNormEpilogueKind::AFFINE_LEAKY_RELU && !perColAffine) {
      const float g = (gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0];
      const float b = (betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0];
      const float effScale = invStd * g;
      const __m256 vScale = _mm256_set1_ps(effScale);
      const __m256 vBias = _mm256_set1_ps(b);
      j = 0;
      for (; j + 16 <= rowLen; j += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vMean);
        const __m256 y0 = _mm256_fmadd_ps(d0, vScale, vBias);
        const __m256 y1 = _mm256_fmadd_ps(d1, vScale, vBias);
        const __m256 m0 = _mm256_cmp_ps(y0, vZero, _CMP_LT_OQ);
        const __m256 m1 = _mm256_cmp_ps(y1, vZero, _CMP_LT_OQ);
        _mm256_storeu_ps(outr + j, _mm256_blendv_ps(y0, _mm256_mul_ps(y0, vLeaky), m0));
        _mm256_storeu_ps(outr + j + 8, _mm256_blendv_ps(y1, _mm256_mul_ps(y1, vLeaky), m1));
      }
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 y = _mm256_fmadd_ps(d, vScale, vBias);
        const __m256 mask = _mm256_cmp_ps(y, vZero, _CMP_LT_OQ);
        _mm256_storeu_ps(outr + j, _mm256_blendv_ps(y, _mm256_mul_ps(y, vLeaky), mask));
      }
      for (; j < rowLen; ++j) {
        const float y = (xr[j] - mean) * effScale + b;
        outr[j] = (y < 0.0f) ? (y * leakyAlpha) : y;
      }
    } else {
      const __m256 vInvStd = _mm256_set1_ps(invStd);
      const __m256 vGConst = (gammaMode == SbsNormParamMode::PER_COL) ? vZero
                             : _mm256_set1_ps((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
      const __m256 vBConst = (betaMode == SbsNormParamMode::PER_COL) ? vZero
                             : _mm256_set1_ps((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]);
      j = 0;
      for (; j + 8 <= rowLen; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vMean);
        const __m256 norm = _mm256_mul_ps(d, vInvStd);
        const __m256 vg = (gammaMode == SbsNormParamMode::PER_COL) ? _mm256_loadu_ps(gamma + j) : vGConst;
        const __m256 vb = (betaMode == SbsNormParamMode::PER_COL) ? _mm256_loadu_ps(beta + j) : vBConst;
        __m256 y = _mm256_fmadd_ps(norm, vg, vb);
        if (epKind == SbsNormEpilogueKind::AFFINE_LEAKY_RELU) {
          const __m256 mask = _mm256_cmp_ps(y, vZero, _CMP_LT_OQ);
          y = _mm256_blendv_ps(y, _mm256_mul_ps(y, vLeaky), mask);
        } else if (epKind == SbsNormEpilogueKind::AFFINE_SNAKE1D) {
          const __m256 va = (alphaMode == SbsNormParamMode::PER_COL) ? _mm256_loadu_ps(alpha + j)
                            : _mm256_set1_ps((alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
          const __m256 via = (invAlphaMode == SbsNormParamMode::PER_COL) ? _mm256_loadu_ps(invAlpha + j)
                             : _mm256_set1_ps((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
          const __m256 s = sbsAvx2SinF32(_mm256_mul_ps(y, va));
          const __m256 s2 = _mm256_mul_ps(s, s);
          y = snakeDiv ? _mm256_add_ps(y, _mm256_div_ps(s2, via)) : _mm256_fmadd_ps(s2, via, y);
        }
        _mm256_storeu_ps(outr + j, y);
      }
      for (; j < rowLen; ++j) {
        const float g = (gammaMode == SbsNormParamMode::PER_COL) ? gamma[j]
                        : ((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
        const float b = (betaMode == SbsNormParamMode::PER_COL) ? beta[j]
                        : ((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]);
        float y = ((xr[j] - mean) * invStd) * g + b;
        if (epKind == SbsNormEpilogueKind::AFFINE_LEAKY_RELU) {
          if (y < 0.0f) y *= leakyAlpha;
        } else if (epKind == SbsNormEpilogueKind::AFFINE_SNAKE1D) {
          const float a = (alphaMode == SbsNormParamMode::PER_COL) ? alpha[j]
                          : ((alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
          const float ia = (invAlphaMode == SbsNormParamMode::PER_COL) ? invAlpha[j]
                           : ((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
          const float s = std::sin(y * a);
          y += snakeDiv ? ((s * s) / ia) : ((s * s) * ia);
        }
        outr[j] = y;
      }
    }
  }
}
#elif defined(__aarch64__)
template <bool ReturnSquare>
static inline float32x4_t sbsNeonSinCoreF32(float32x4_t x) {
  const float32x4_t vAbs = vabsq_f32(x);
  const uint32x4_t vBad = vorrq_u32(vcgtq_f32(vAbs, vdupq_n_f32(8192.0f)), vmvnq_u32(vceqq_f32(x, x)));
  int32x4_t qInt;
  float32x4_t r;
  if (__builtin_expect(vmaxvq_u32(vBad) != 0, 0)) {
    const uint32x4_t vBadBig = vorrq_u32(vcgtq_f32(vAbs, vdupq_n_f32(1.0e7f)), vmvnq_u32(vceqq_f32(x, x)));
    if (__builtin_expect(vmaxvq_u32(vBadBig) != 0, 0)) {
      alignas(16) float in[4], out[4];
      vst1q_f32(in, x);
      for (int i = 0; i < 4; ++i) {
        const float sv = std::sin(in[i]);
        out[i] = ReturnSquare ? (sv * sv) : sv;
      }
      return vld1q_f32(out);
    }
    const float64x2_t xLo = vcvt_f64_f32(vget_low_f32(vAbs));
    const float64x2_t xHi = vcvt_f64_f32(vget_high_f32(vAbs));
    const float64x2_t vInvPi2D = vdupq_n_f64(0.636619772367581343075535053490057448);
    const float64x2_t yLo = vrndnq_f64(vmulq_f64(xLo, vInvPi2D));
    const float64x2_t yHi = vrndnq_f64(vmulq_f64(xHi, vInvPi2D));
    const float64x2_t pi2HiD = vdupq_n_f64(1.570796326734125614166259765625);
    const float64x2_t pi2LoD = vdupq_n_f64(6.07710050650619224932e-11);
    const float64x2_t rLo = vfmsq_f64(vfmsq_f64(xLo, yLo, pi2HiD), yLo, pi2LoD);
    const float64x2_t rHi = vfmsq_f64(vfmsq_f64(xHi, yHi, pi2HiD), yHi, pi2LoD);
    r = vcombine_f32(vcvt_f32_f64(rLo), vcvt_f32_f64(rHi));
    qInt = vcombine_s32(vmovn_s64(vcvtnq_s64_f64(yLo)), vmovn_s64(vcvtnq_s64_f64(yHi)));
  } else {
    const float32x4_t vInvPi2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t vPi2Hi = vdupq_n_f32(1.57079637050628662109f);
    const float32x4_t vPi2Lo = vdupq_n_f32(-4.37113900018624283e-8f);
    const float32x4_t vPi2Lo2 = vdupq_n_f32(1.99795946498322e-15f);
    qInt = vcvtnq_s32_f32(vmulq_f32(vAbs, vInvPi2));
    const float32x4_t qf = vcvtq_f32_s32(qInt);
    r = vfmsq_f32(vAbs, qf, vPi2Hi);
    r = vfmsq_f32(r, qf, vPi2Lo);
    r = vfmsq_f32(r, qf, vPi2Lo2);
  }
  const float32x4_t r2 = vmulq_f32(r, r);
  float32x4_t ps = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), r2, vdupq_n_f32(-1.9515295891e-4f));
  ps = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), r2, ps);
  const float32x4_t sinPoly = vfmaq_f32(r, vmulq_f32(r, r2), ps);
  float32x4_t pc = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), r2, vdupq_n_f32(2.443315711809948e-5f));
  pc = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), r2, pc);
  const float32x4_t cosPoly = vfmaq_f32(vfmsq_f32(vdupq_n_f32(1.0f), r2, vdupq_n_f32(0.5f)), vmulq_f32(r2, r2), pc);
  const uint32x4_t useCos = vtstq_u32(vreinterpretq_u32_s32(qInt), vdupq_n_u32(1U));
  const float32x4_t mag = vbslq_f32(useCos, cosPoly, sinPoly);
  if constexpr (ReturnSquare) {
    return vmulq_f32(mag, mag);
  }
  const float32x4_t vSign = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000U)));
  const uint32x4_t negMask = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(qInt), vdupq_n_u32(2U)), 30);
  return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(mag), veorq_u32(vreinterpretq_u32_f32(vSign), negMask)));
}

static inline float32x4_t sbsNeonSinF32(float32x4_t x) {
  return sbsNeonSinCoreF32<false>(x);
}

static inline float32x4_t sbsNeonSinSqF32(float32x4_t x) {
  return sbsNeonSinCoreF32<true>(x);
}

template <bool ReturnSquare>
static inline void sbsNeonSinCore2x4F32(float32x4_t x0, float32x4_t x1, float32x4_t& out0, float32x4_t& out1) {
  const float32x4_t vAbs0 = vabsq_f32(x0);
  const float32x4_t vAbs1 = vabsq_f32(x1);
  const float32x4_t vLim = vdupq_n_f32(8192.0f);
  const uint32x4_t vBad0 = vorrq_u32(vcgtq_f32(vAbs0, vLim), vmvnq_u32(vceqq_f32(x0, x0)));
  const uint32x4_t vBad1 = vorrq_u32(vcgtq_f32(vAbs1, vLim), vmvnq_u32(vceqq_f32(x1, x1)));
  if (__builtin_expect(vmaxvq_u32(vorrq_u32(vBad0, vBad1)) != 0, 0)) {
    out0 = sbsNeonSinCoreF32<ReturnSquare>(x0);
    out1 = sbsNeonSinCoreF32<ReturnSquare>(x1);
    return;
  }
  const float32x4_t vInvPi2 = vdupq_n_f32(0.63661977236758134308f);
  const float32x4_t vPi2Hi = vdupq_n_f32(1.57079637050628662109f);
  const float32x4_t vPi2Lo = vdupq_n_f32(-4.37113900018624283e-8f);
  const float32x4_t vPi2Lo2 = vdupq_n_f32(1.99795946498322e-15f);
  const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vAbs0, vInvPi2));
  const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vAbs1, vInvPi2));
  const float32x4_t qf0 = vcvtq_f32_s32(q0);
  const float32x4_t qf1 = vcvtq_f32_s32(q1);
  float32x4_t r0 = vfmsq_f32(vAbs0, qf0, vPi2Hi);
  float32x4_t r1 = vfmsq_f32(vAbs1, qf1, vPi2Hi);
  r0 = vfmsq_f32(r0, qf0, vPi2Lo);
  r1 = vfmsq_f32(r1, qf1, vPi2Lo);
  r0 = vfmsq_f32(r0, qf0, vPi2Lo2);
  r1 = vfmsq_f32(r1, qf1, vPi2Lo2);
  const float32x4_t r2_0 = vmulq_f32(r0, r0);
  const float32x4_t r2_1 = vmulq_f32(r1, r1);
  const float32x4_t r4_0 = vmulq_f32(r2_0, r2_0);
  const float32x4_t r4_1 = vmulq_f32(r2_1, r2_1);

  const float32x4_t sc1 = vdupq_n_f32(-1.6666654611e-1f);
  const float32x4_t sc2 = vdupq_n_f32(8.3321608736e-3f);
  const float32x4_t sc3 = vdupq_n_f32(-1.9515295891e-4f);
  const float32x4_t ps0 = vfmaq_f32(vfmaq_f32(sc1, r2_0, sc2), r4_0, sc3);
  const float32x4_t ps1 = vfmaq_f32(vfmaq_f32(sc1, r2_1, sc2), r4_1, sc3);
  const float32x4_t sin0 = vfmaq_f32(r0, vmulq_f32(r0, r2_0), ps0);
  const float32x4_t sin1 = vfmaq_f32(r1, vmulq_f32(r1, r2_1), ps1);

  const float32x4_t cc1 = vdupq_n_f32(4.166664568298827e-2f);
  const float32x4_t cc2 = vdupq_n_f32(-1.388731625493765e-3f);
  const float32x4_t cc3 = vdupq_n_f32(2.443315711809948e-5f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vHalf = vdupq_n_f32(0.5f);
  const float32x4_t pc0 = vfmaq_f32(vfmaq_f32(cc1, r2_0, cc2), r4_0, cc3);
  const float32x4_t pc1 = vfmaq_f32(vfmaq_f32(cc1, r2_1, cc2), r4_1, cc3);
  const float32x4_t cos0 = vfmaq_f32(vfmsq_f32(vOne, r2_0, vHalf), r4_0, pc0);
  const float32x4_t cos1 = vfmaq_f32(vfmsq_f32(vOne, r2_1, vHalf), r4_1, pc1);

  const uint32x4_t uOne = vdupq_n_u32(1U);
  const float32x4_t mag0 = vbslq_f32(vtstq_u32(vreinterpretq_u32_s32(q0), uOne), cos0, sin0);
  const float32x4_t mag1 = vbslq_f32(vtstq_u32(vreinterpretq_u32_s32(q1), uOne), cos1, sin1);
  if constexpr (ReturnSquare) {
    out0 = vmulq_f32(mag0, mag0);
    out1 = vmulq_f32(mag1, mag1);
    return;
  }
  const uint32x4_t uSign = vdupq_n_u32(0x80000000U);
  const uint32x4_t uTwo = vdupq_n_u32(2U);
  const uint32x4_t sgn0 = vandq_u32(vreinterpretq_u32_f32(x0), uSign);
  const uint32x4_t sgn1 = vandq_u32(vreinterpretq_u32_f32(x1), uSign);
  const uint32x4_t neg0 = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(q0), uTwo), 30);
  const uint32x4_t neg1 = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(q1), uTwo), 30);
  out0 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(mag0), veorq_u32(sgn0, neg0)));
  out1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(mag1), veorq_u32(sgn1, neg1)));
}

static void sbsFusedNormEpilogueRowsNeon(
    const float* __restrict x, float* __restrict meanOut, float* __restrict varOut,
    float* __restrict stdOut, float* __restrict finalOut,
    const float* __restrict gamma, SbsNormParamMode gammaMode,
    const float* __restrict beta, SbsNormParamMode betaMode,
    const float* __restrict alpha, SbsNormParamMode alphaMode,
    const float* __restrict invAlpha, SbsNormParamMode invAlphaMode,
    bool snakeDiv, float eps, float leakyAlpha, SbsNormEpilogueKind epKind,
    sd::LongType rBegin, sd::LongType rEnd, sd::LongType rowLen) {
  const double invLen = 1.0 / static_cast<double>(rowLen);
  const bool rowConstParams = (gammaMode != SbsNormParamMode::PER_COL && betaMode != SbsNormParamMode::PER_COL &&
                               (epKind != SbsNormEpilogueKind::AFFINE_SNAKE1D ||
                                (alphaMode != SbsNormParamMode::PER_COL && invAlphaMode != SbsNormParamMode::PER_COL)));
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vLeaky = vdupq_n_f32(leakyAlpha);
  for (sd::LongType r = rBegin; r < rEnd; ++r) {
    const float* __restrict xr = x + r * rowLen;
    float* __restrict outr = finalOut + r * rowLen;
    const float x0f = (rowLen > 0 && std::isfinite(xr[0])) ? xr[0] : 0.0f;
    const double x0d = static_cast<double>(x0f);
    const float64x2_t vx0 = vdupq_n_f64(x0d);
    float64x2_t sd0 = vdupq_n_f64(0.0), sd1 = vdupq_n_f64(0.0), sd2 = vdupq_n_f64(0.0), sd3 = vdupq_n_f64(0.0);
    float64x2_t sq0 = vdupq_n_f64(0.0), sq1 = vdupq_n_f64(0.0), sq2 = vdupq_n_f64(0.0), sq3 = vdupq_n_f64(0.0);
    sd::LongType j = 0;
    for (; j + 8 <= rowLen; j += 8) {
      const float32x4_t f0 = vld1q_f32(xr + j);
      const float32x4_t f1 = vld1q_f32(xr + j + 4);
      const float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(f0)), vx0);
      const float64x2_t d1 = vsubq_f64(vcvt_f64_f32(vget_high_f32(f0)), vx0);
      const float64x2_t d2 = vsubq_f64(vcvt_f64_f32(vget_low_f32(f1)), vx0);
      const float64x2_t d3 = vsubq_f64(vcvt_f64_f32(vget_high_f32(f1)), vx0);
      sd0 = vaddq_f64(sd0, d0);
      sd1 = vaddq_f64(sd1, d1);
      sd2 = vaddq_f64(sd2, d2);
      sd3 = vaddq_f64(sd3, d3);
      sq0 = vfmaq_f64(sq0, d0, d0);
      sq1 = vfmaq_f64(sq1, d1, d1);
      sq2 = vfmaq_f64(sq2, d2, d2);
      sq3 = vfmaq_f64(sq3, d3, d3);
    }
    sd0 = vaddq_f64(vaddq_f64(sd0, sd1), vaddq_f64(sd2, sd3));
    sq0 = vaddq_f64(vaddq_f64(sq0, sq1), vaddq_f64(sq2, sq3));
    for (; j + 4 <= rowLen; j += 4) {
      const float32x4_t f0 = vld1q_f32(xr + j);
      const float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(f0)), vx0);
      const float64x2_t d1 = vsubq_f64(vcvt_f64_f32(vget_high_f32(f0)), vx0);
      sd0 = vaddq_f64(sd0, vaddq_f64(d0, d1));
      sq0 = vfmaq_f64(sq0, d0, d0);
      sq0 = vfmaq_f64(sq0, d1, d1);
    }
    double sumD = vaddvq_f64(sd0);
    double sumD2 = vaddvq_f64(sq0);
    for (; j < rowLen; ++j) {
      const double d = static_cast<double>(xr[j]) - x0d;
      sumD += d;
      sumD2 += d * d;
    }
    const double meanD = sumD * invLen;
    const float mean = static_cast<float>(x0d + meanD);
    if (meanOut != nullptr) meanOut[r] = mean;

    const double meanSqD = sumD2 * invLen;
    const double varRaw = meanSqD - meanD * meanD;
    float var = 0.0f;
    if (__builtin_expect(std::isfinite(sumD2) && sumD2 >= 0.0 &&
                         (sumD2 == 0.0 || varRaw >= 0.01 * meanSqD), 1)) {
      var = static_cast<float>(varRaw > 0.0 ? varRaw : 0.0);
    } else {
      const float32x4_t vMean = vdupq_n_f32(mean);
      float32x4_t vacc0 = vdupq_n_f32(0.0f), vacc1 = vdupq_n_f32(0.0f);
      float32x4_t vacc2 = vdupq_n_f32(0.0f), vacc3 = vdupq_n_f32(0.0f);
      j = 0;
      for (; j + 16 <= rowLen; j += 16) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j), vMean);
        const float32x4_t d1 = vsubq_f32(vld1q_f32(xr + j + 4), vMean);
        const float32x4_t d2 = vsubq_f32(vld1q_f32(xr + j + 8), vMean);
        const float32x4_t d3 = vsubq_f32(vld1q_f32(xr + j + 12), vMean);
        vacc0 = vfmaq_f32(vacc0, d0, d0);
        vacc1 = vfmaq_f32(vacc1, d1, d1);
        vacc2 = vfmaq_f32(vacc2, d2, d2);
        vacc3 = vfmaq_f32(vacc3, d3, d3);
      }
      vacc0 = vaddq_f32(vaddq_f32(vacc0, vacc1), vaddq_f32(vacc2, vacc3));
      for (; j + 4 <= rowLen; j += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(xr + j), vMean);
        vacc0 = vfmaq_f32(vacc0, d, d);
      }
      double vsum = static_cast<double>(vaddvq_f32(vacc0));
      for (; j < rowLen; ++j) {
        const float d = xr[j] - mean;
        vsum += static_cast<double>(d * d);
      }
      var = static_cast<float>(vsum * invLen);
    }
    if (varOut != nullptr) varOut[r] = var;
    const float sdVal = std::sqrt(var + eps);
    if (stdOut != nullptr) stdOut[r] = sdVal;
    const float invStd = 1.0f / sdVal;

    if (rowConstParams) {
      const float g = (gammaMode == SbsNormParamMode::SCALAR) ? gamma[0] : gamma[r];
      const float b = (betaMode == SbsNormParamMode::SCALAR) ? beta[0] : beta[r];
      const float scale = invStd * g;
      const float bias = b - mean * scale;
      const float32x4_t vScale = vdupq_n_f32(scale);
      const float32x4_t vBias = vdupq_n_f32(bias);
      j = 0;
      if (epKind == SbsNormEpilogueKind::AFFINE) {
        for (; j + 8 <= rowLen; j += 8) {
          vst1q_f32(outr + j, vfmaq_f32(vBias, vld1q_f32(xr + j), vScale));
          vst1q_f32(outr + j + 4, vfmaq_f32(vBias, vld1q_f32(xr + j + 4), vScale));
        }
        for (; j + 4 <= rowLen; j += 4) vst1q_f32(outr + j, vfmaq_f32(vBias, vld1q_f32(xr + j), vScale));
        for (; j < rowLen; ++j) outr[j] = xr[j] * scale + bias;
      } else if (epKind == SbsNormEpilogueKind::AFFINE_LEAKY_RELU) {
        for (; j + 8 <= rowLen; j += 8) {
          const float32x4_t y0 = vfmaq_f32(vBias, vld1q_f32(xr + j), vScale);
          const float32x4_t y1 = vfmaq_f32(vBias, vld1q_f32(xr + j + 4), vScale);
          vst1q_f32(outr + j, vbslq_f32(vcgeq_f32(y0, vZero), y0, vmulq_f32(y0, vLeaky)));
          vst1q_f32(outr + j + 4, vbslq_f32(vcgeq_f32(y1, vZero), y1, vmulq_f32(y1, vLeaky)));
        }
        for (; j + 4 <= rowLen; j += 4) {
          const float32x4_t y = vfmaq_f32(vBias, vld1q_f32(xr + j), vScale);
          vst1q_f32(outr + j, vbslq_f32(vcgeq_f32(y, vZero), y, vmulq_f32(y, vLeaky)));
        }
        for (; j < rowLen; ++j) {
          const float y = xr[j] * scale + bias;
          outr[j] = (y >= 0.0f) ? y : (y * leakyAlpha);
        }
      } else {
        const float a = (alphaMode == SbsNormParamMode::SCALAR) ? alpha[0] : alpha[r];
        const float invA = snakeDiv ? (1.0f / ((invAlphaMode == SbsNormParamMode::SCALAR) ? invAlpha[0] : invAlpha[r]))
                                    : ((invAlphaMode == SbsNormParamMode::SCALAR) ? invAlpha[0] : invAlpha[r]);
        const float32x4_t vAlpha = vdupq_n_f32(a);
        const float32x4_t vInvAlpha = vdupq_n_f32(invA);
        for (; j + 8 <= rowLen; j += 8) {
          const float32x4_t y0 = vfmaq_f32(vBias, vld1q_f32(xr + j), vScale);
          const float32x4_t y1 = vfmaq_f32(vBias, vld1q_f32(xr + j + 4), vScale);
          float32x4_t s2_0, s2_1;
          sbsNeonSinCore2x4F32<true>(vmulq_f32(y0, vAlpha), vmulq_f32(y1, vAlpha), s2_0, s2_1);
          vst1q_f32(outr + j, vfmaq_f32(y0, s2_0, vInvAlpha));
          vst1q_f32(outr + j + 4, vfmaq_f32(y1, s2_1, vInvAlpha));
        }
        for (; j + 4 <= rowLen; j += 4) {
          const float32x4_t y = vfmaq_f32(vBias, vld1q_f32(xr + j), vScale);
          const float32x4_t s2 = sbsNeonSinSqF32(vmulq_f32(y, vAlpha));
          vst1q_f32(outr + j, vfmaq_f32(y, s2, vInvAlpha));
        }
        for (; j < rowLen; ++j) {
          const float y = xr[j] * scale + bias;
          const float s = std::sin(y * a);
          outr[j] = y + (s * s) * invA;
        }
      }
    } else {
      const float32x4_t vMean = vdupq_n_f32(mean);
      const float32x4_t vInvStd = vdupq_n_f32(invStd);
      const float gRow = (gammaMode == SbsNormParamMode::SCALAR) ? gamma[0] : (gammaMode == SbsNormParamMode::PER_ROW ? gamma[r] : 0.0f);
      const float bRow = (betaMode == SbsNormParamMode::SCALAR) ? beta[0] : (betaMode == SbsNormParamMode::PER_ROW ? beta[r] : 0.0f);
      const float aRow = (epKind == SbsNormEpilogueKind::AFFINE_SNAKE1D)
                             ? ((alphaMode == SbsNormParamMode::SCALAR) ? alpha[0] : (alphaMode == SbsNormParamMode::PER_ROW ? alpha[r] : 0.0f))
                             : 0.0f;
      const float iaRow = (epKind == SbsNormEpilogueKind::AFFINE_SNAKE1D)
                              ? ((invAlphaMode == SbsNormParamMode::SCALAR) ? invAlpha[0] : (invAlphaMode == SbsNormParamMode::PER_ROW ? invAlpha[r] : 0.0f))
                              : 0.0f;
      const float32x4_t vGRow = vdupq_n_f32(gRow), vBRow = vdupq_n_f32(bRow);
      const float32x4_t vARow = vdupq_n_f32(aRow), vIARow = vdupq_n_f32(iaRow);
      j = 0;
      for (; j + 4 <= rowLen; j += 4) {
        const float32x4_t vg = (gammaMode == SbsNormParamMode::PER_COL) ? vld1q_f32(gamma + j) : vGRow;
        const float32x4_t vb = (betaMode == SbsNormParamMode::PER_COL) ? vld1q_f32(beta + j) : vBRow;
        const float32x4_t y = vfmaq_f32(vb, vmulq_f32(vsubq_f32(vld1q_f32(xr + j), vMean), vInvStd), vg);
        if (epKind == SbsNormEpilogueKind::AFFINE) {
          vst1q_f32(outr + j, y);
        } else if (epKind == SbsNormEpilogueKind::AFFINE_LEAKY_RELU) {
          vst1q_f32(outr + j, vbslq_f32(vcgeq_f32(y, vZero), y, vmulq_f32(y, vLeaky)));
        } else {
          const float32x4_t va = (alphaMode == SbsNormParamMode::PER_COL) ? vld1q_f32(alpha + j) : vARow;
          const float32x4_t via = (invAlphaMode == SbsNormParamMode::PER_COL) ? vld1q_f32(invAlpha + j) : vIARow;
          const float32x4_t s = sbsNeonSinF32(vmulq_f32(y, va));
          const float32x4_t s2 = vmulq_f32(s, s);
          vst1q_f32(outr + j, snakeDiv ? vaddq_f32(y, vdivq_f32(s2, via)) : vfmaq_f32(y, s2, via));
        }
      }
      for (; j < rowLen; ++j) {
        const float g = (gammaMode == SbsNormParamMode::PER_COL) ? gamma[j] : gRow;
        const float b = (betaMode == SbsNormParamMode::PER_COL) ? beta[j] : bRow;
        float y = ((xr[j] - mean) * invStd) * g + b;
        if (epKind == SbsNormEpilogueKind::AFFINE_LEAKY_RELU) {
          if (y < 0.0f) y *= leakyAlpha;
        } else if (epKind == SbsNormEpilogueKind::AFFINE_SNAKE1D) {
          const float a = (alphaMode == SbsNormParamMode::PER_COL) ? alpha[j] : aRow;
          const float ia = (invAlphaMode == SbsNormParamMode::PER_COL) ? invAlpha[j] : iaRow;
          const float s = std::sin(y * a);
          y += snakeDiv ? ((s * s) / ia) : ((s * s) * ia);
        }
        outr[j] = y;
      }
    }
  }
}
#endif

static void sbsFusedNormEpilogueRowsPortable(
    const float* x, float* meanOut, float* varOut, float* stdOut, float* finalOut,
    const float* gamma, SbsNormParamMode gammaMode, const float* beta, SbsNormParamMode betaMode,
    const float* alpha, SbsNormParamMode alphaMode, const float* invAlpha, SbsNormParamMode invAlphaMode,
    bool snakeDiv, float eps, float leakyAlpha, SbsNormEpilogueKind epKind,
    sd::LongType rowBegin, sd::LongType rowEnd, sd::LongType rowLen) {
  const double invLen = 1.0 / static_cast<double>(rowLen);
  for (sd::LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* outr = finalOut + r * rowLen;
    double sum = 0.0;
    for (sd::LongType j = 0; j < rowLen; ++j) sum += static_cast<double>(xr[j]);
    const float mean = static_cast<float>(sum * invLen);
    if (meanOut != nullptr) meanOut[r] = mean;
    double sumSq = 0.0;
    for (sd::LongType j = 0; j < rowLen; ++j) {
      const float d = xr[j] - mean;
      sumSq += static_cast<double>(d * d);
    }
    const float var = static_cast<float>(sumSq * invLen);
    if (varOut != nullptr) varOut[r] = var;
    const float stdVal = std::sqrt(var + eps);
    if (stdOut != nullptr) stdOut[r] = stdVal;
    const float invStd = 1.0f / stdVal;
    for (sd::LongType j = 0; j < rowLen; ++j) {
      const float g = (gammaMode == SbsNormParamMode::PER_COL) ? gamma[j]
                      : ((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
      const float b = (betaMode == SbsNormParamMode::PER_COL) ? beta[j]
                      : ((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]);
      float y = ((xr[j] - mean) * invStd) * g + b;
      if (epKind == SbsNormEpilogueKind::AFFINE_LEAKY_RELU) {
        if (y < 0.0f) y *= leakyAlpha;
      } else if (epKind == SbsNormEpilogueKind::AFFINE_SNAKE1D) {
        const float a = (alphaMode == SbsNormParamMode::PER_COL) ? alpha[j]
                        : ((alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
        const float ia = (invAlphaMode == SbsNormParamMode::PER_COL) ? invAlpha[j]
                         : ((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
        const float s = std::sin(y * a);
        y += snakeDiv ? ((s * s) / ia) : ((s * s) * ia);
      }
      outr[j] = y;
    }
  }
}

static void runSbsFusedNormEpilogueF32(
    const float* x, float* meanOut, float* varOut, float* stdOut, float* finalOut,
    const float* gamma, SbsNormParamMode gammaMode, const float* beta, SbsNormParamMode betaMode,
    const float* alpha, SbsNormParamMode alphaMode, const float* invAlpha, SbsNormParamMode invAlphaMode,
    bool snakeDiv, float eps, float leakyAlpha, SbsNormEpilogueKind epKind,
    sd::LongType numRows, sd::LongType rowLen) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2 = false;
#endif
  const sd::LongType totalElems = numRows * rowLen;
  if (numRows >= 2 && totalElems >= 16384) {
    const int maxThreads = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<sd::LongType>(
        static_cast<sd::LongType>(maxThreads),
        std::min<sd::LongType>(numRows, std::max<sd::LongType>(1, totalElems / 8192))));
    if (nTasks >= 2) {
      struct TaskCtx {
        const float* x;
        float* meanOut;
        float* varOut;
        float* stdOut;
        float* finalOut;
        const float* gamma;
        SbsNormParamMode gammaMode;
        const float* beta;
        SbsNormParamMode betaMode;
        const float* alpha;
        SbsNormParamMode alphaMode;
        const float* invAlpha;
        SbsNormParamMode invAlphaMode;
        bool snakeDiv;
        float eps;
        float leakyAlpha;
        SbsNormEpilogueKind epKind;
        sd::LongType numRows;
        sd::LongType rowLen;
        int nTasks;
        bool useAvx2;
      } ctx{x, meanOut, varOut, stdOut, finalOut, gamma, gammaMode, beta, betaMode, alpha, alphaMode, invAlpha,
            invAlphaMode, snakeDiv, eps, leakyAlpha, epKind, numRows, rowLen, nTasks, useAvx2};
      auto fn = [](int tid, void* vctx) {
        const auto* c = static_cast<const TaskCtx*>(vctx);
        const sd::LongType r0 = (c->numRows * tid) / c->nTasks;
        const sd::LongType r1 = (c->numRows * (tid + 1)) / c->nTasks;
        if (r0 >= r1) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (c->useAvx2) {
          sbsFusedNormEpilogueRowsAvx2(c->x, c->meanOut, c->varOut, c->stdOut, c->finalOut,
                                       c->gamma, c->gammaMode, c->beta, c->betaMode,
                                       c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                       c->snakeDiv, c->eps, c->leakyAlpha, c->epKind, r0, r1, c->rowLen);
          return;
        }
#elif defined(__aarch64__)
        sbsFusedNormEpilogueRowsNeon(c->x, c->meanOut, c->varOut, c->stdOut, c->finalOut,
                                     c->gamma, c->gammaMode, c->beta, c->betaMode,
                                     c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                     c->snakeDiv, c->eps, c->leakyAlpha, c->epKind, r0, r1, c->rowLen);
        return;
#endif
        sbsFusedNormEpilogueRowsPortable(c->x, c->meanOut, c->varOut, c->stdOut, c->finalOut,
                                         c->gamma, c->gammaMode, c->beta, c->betaMode,
                                         c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                         c->snakeDiv, c->eps, c->leakyAlpha, c->epKind, r0, r1, c->rowLen);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, fn, &ctx)) return;
    }
  }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    sbsFusedNormEpilogueRowsAvx2(x, meanOut, varOut, stdOut, finalOut, gamma, gammaMode, beta, betaMode,
                                 alpha, alphaMode, invAlpha, invAlphaMode, snakeDiv, eps, leakyAlpha, epKind,
                                 0, numRows, rowLen);
    return;
  }
#elif defined(__aarch64__)
  sbsFusedNormEpilogueRowsNeon(x, meanOut, varOut, stdOut, finalOut, gamma, gammaMode, beta, betaMode,
                               alpha, alphaMode, invAlpha, invAlphaMode, snakeDiv, eps, leakyAlpha, epKind,
                               0, numRows, rowLen);
  return;
#endif
  sbsFusedNormEpilogueRowsPortable(x, meanOut, varOut, stdOut, finalOut, gamma, gammaMode, beta, betaMode,
                                   alpha, alphaMode, invAlpha, invAlphaMode, snakeDiv, eps, leakyAlpha, epKind,
                                   0, numRows, rowLen);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2,fma"))) static void sbsFusedAffineSnake1dRowsAvx2(
    const float* x, float* finalOut,
    const float* gamma, SbsNormParamMode gammaMode, const float* beta, SbsNormParamMode betaMode,
    const float* alpha, SbsNormParamMode alphaMode, const float* invAlpha, SbsNormParamMode invAlphaMode,
    bool hasAffine, bool snakeDiv, sd::LongType rowBegin, sd::LongType rowEnd, sd::LongType rowLen) {
  const bool perColAny =
      (hasAffine && (gammaMode == SbsNormParamMode::PER_COL || betaMode == SbsNormParamMode::PER_COL)) ||
      alphaMode == SbsNormParamMode::PER_COL || invAlphaMode == SbsNormParamMode::PER_COL;
  for (sd::LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* outr = finalOut + r * rowLen;
    if (!perColAny) {
      const float g = hasAffine ? ((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]) : 1.0f;
      const float b = hasAffine ? ((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]) : 0.0f;
      const float a = (alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0];
      const float iaRaw = (invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0];
      const float invA = snakeDiv ? (1.0f / iaRaw) : iaRaw;
      const __m256 vG = _mm256_set1_ps(g);
      const __m256 vB = _mm256_set1_ps(b);
      const __m256 vAlpha = _mm256_set1_ps(a);
      const __m256 vInvAlpha = _mm256_set1_ps(invA);
      sd::LongType j = 0;
      if (hasAffine) {
        for (; j + 16 <= rowLen; j += 16) {
          const __m256 y0 = _mm256_fmadd_ps(_mm256_loadu_ps(xr + j), vG, vB);
          const __m256 y1 = _mm256_fmadd_ps(_mm256_loadu_ps(xr + j + 8), vG, vB);
          __m256 s2_0, s2_1;
          sbsAvx2SinCore2x8F32<true>(_mm256_mul_ps(y0, vAlpha), _mm256_mul_ps(y1, vAlpha), s2_0, s2_1);
          _mm256_storeu_ps(outr + j, _mm256_fmadd_ps(s2_0, vInvAlpha, y0));
          _mm256_storeu_ps(outr + j + 8, _mm256_fmadd_ps(s2_1, vInvAlpha, y1));
        }
        for (; j + 8 <= rowLen; j += 8) {
          const __m256 xv = _mm256_loadu_ps(xr + j);
          const __m256 y = _mm256_fmadd_ps(xv, vG, vB);
          const __m256 s2 = sbsAvx2SinSqF32(_mm256_mul_ps(y, vAlpha));
          const __m256 out = _mm256_fmadd_ps(s2, vInvAlpha, y);
          _mm256_storeu_ps(outr + j, out);
        }
        for (; j < rowLen; ++j) {
          const float y = xr[j] * g + b;
          const float s = std::sin(y * a);
          outr[j] = y + (s * s) * invA;
        }
      } else {
        for (; j + 16 <= rowLen; j += 16) {
          const __m256 y0 = _mm256_loadu_ps(xr + j);
          const __m256 y1 = _mm256_loadu_ps(xr + j + 8);
          __m256 s2_0, s2_1;
          sbsAvx2SinCore2x8F32<true>(_mm256_mul_ps(y0, vAlpha), _mm256_mul_ps(y1, vAlpha), s2_0, s2_1);
          _mm256_storeu_ps(outr + j, _mm256_fmadd_ps(s2_0, vInvAlpha, y0));
          _mm256_storeu_ps(outr + j + 8, _mm256_fmadd_ps(s2_1, vInvAlpha, y1));
        }
        for (; j + 8 <= rowLen; j += 8) {
          const __m256 y = _mm256_loadu_ps(xr + j);
          const __m256 s2 = sbsAvx2SinSqF32(_mm256_mul_ps(y, vAlpha));
          const __m256 out = _mm256_fmadd_ps(s2, vInvAlpha, y);
          _mm256_storeu_ps(outr + j, out);
        }
        for (; j < rowLen; ++j) {
          const float y = xr[j];
          const float s = std::sin(y * a);
          outr[j] = y + (s * s) * invA;
        }
      }
    } else {
      const __m256 vZero = _mm256_setzero_ps();
      const __m256 vGConst = (!hasAffine || gammaMode == SbsNormParamMode::PER_COL) ? vZero
                             : _mm256_set1_ps((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
      const __m256 vBConst = (!hasAffine || betaMode == SbsNormParamMode::PER_COL) ? vZero
                             : _mm256_set1_ps((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]);
      const __m256 vAConst = (alphaMode == SbsNormParamMode::PER_COL) ? vZero
                             : _mm256_set1_ps((alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
      const __m256 vIAConst = (invAlphaMode == SbsNormParamMode::PER_COL) ? vZero
                              : _mm256_set1_ps((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
      sd::LongType j = 0;
      for (; j + 8 <= rowLen; j += 8) {
        __m256 y = _mm256_loadu_ps(xr + j);
        if (hasAffine) {
          const __m256 vg = (gammaMode == SbsNormParamMode::PER_COL) ? _mm256_loadu_ps(gamma + j) : vGConst;
          const __m256 vb = (betaMode == SbsNormParamMode::PER_COL) ? _mm256_loadu_ps(beta + j) : vBConst;
          y = _mm256_fmadd_ps(y, vg, vb);
        }
        const __m256 va = (alphaMode == SbsNormParamMode::PER_COL) ? _mm256_loadu_ps(alpha + j) : vAConst;
        const __m256 via = (invAlphaMode == SbsNormParamMode::PER_COL) ? _mm256_loadu_ps(invAlpha + j) : vIAConst;
        const __m256 s = sbsAvx2SinF32(_mm256_mul_ps(y, va));
        const __m256 s2 = _mm256_mul_ps(s, s);
        const __m256 out = snakeDiv ? _mm256_add_ps(y, _mm256_div_ps(s2, via)) : _mm256_fmadd_ps(s2, via, y);
        _mm256_storeu_ps(outr + j, out);
      }
      for (; j < rowLen; ++j) {
        float y = xr[j];
        if (hasAffine) {
          const float g = (gammaMode == SbsNormParamMode::PER_COL) ? gamma[j]
                          : ((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
          const float b = (betaMode == SbsNormParamMode::PER_COL) ? beta[j]
                          : ((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]);
          y = y * g + b;
        }
        const float a = (alphaMode == SbsNormParamMode::PER_COL) ? alpha[j]
                        : ((alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
        const float ia = (invAlphaMode == SbsNormParamMode::PER_COL) ? invAlpha[j]
                         : ((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
        const float s = std::sin(y * a);
        outr[j] = y + (snakeDiv ? ((s * s) / ia) : ((s * s) * ia));
      }
    }
  }
}
#elif defined(__aarch64__)
static void sbsFusedAffineSnake1dRowsNeon(
    const float* x, float* finalOut,
    const float* gamma, SbsNormParamMode gammaMode, const float* beta, SbsNormParamMode betaMode,
    const float* alpha, SbsNormParamMode alphaMode, const float* invAlpha, SbsNormParamMode invAlphaMode,
    bool hasAffine, bool snakeDiv, sd::LongType rowBegin, sd::LongType rowEnd, sd::LongType rowLen) {
  const bool perColAny =
      (hasAffine && (gammaMode == SbsNormParamMode::PER_COL || betaMode == SbsNormParamMode::PER_COL)) ||
      alphaMode == SbsNormParamMode::PER_COL || invAlphaMode == SbsNormParamMode::PER_COL;
  for (sd::LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* outr = finalOut + r * rowLen;
    if (!perColAny) {
      const float g = hasAffine ? ((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]) : 1.0f;
      const float b = hasAffine ? ((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]) : 0.0f;
      const float a = (alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0];
      const float iaRaw = (invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0];
      const float invA = snakeDiv ? (1.0f / iaRaw) : iaRaw;
      const float32x4_t vG = vdupq_n_f32(g);
      const float32x4_t vB = vdupq_n_f32(b);
      const float32x4_t vAlpha = vdupq_n_f32(a);
      const float32x4_t vInvAlpha = vdupq_n_f32(invA);
      sd::LongType j = 0;
      for (; j + 8 <= rowLen; j += 8) {
        float32x4_t y0 = vld1q_f32(xr + j);
        float32x4_t y1 = vld1q_f32(xr + j + 4);
        if (hasAffine) {
          y0 = vfmaq_f32(vB, y0, vG);
          y1 = vfmaq_f32(vB, y1, vG);
        }
        float32x4_t s2_0, s2_1;
        sbsNeonSinCore2x4F32<true>(vmulq_f32(y0, vAlpha), vmulq_f32(y1, vAlpha), s2_0, s2_1);
        vst1q_f32(outr + j, vfmaq_f32(y0, s2_0, vInvAlpha));
        vst1q_f32(outr + j + 4, vfmaq_f32(y1, s2_1, vInvAlpha));
      }
      for (; j + 4 <= rowLen; j += 4) {
        float32x4_t y = vld1q_f32(xr + j);
        if (hasAffine) y = vfmaq_f32(vB, y, vG);
        const float32x4_t s2 = sbsNeonSinSqF32(vmulq_f32(y, vAlpha));
        vst1q_f32(outr + j, vfmaq_f32(y, s2, vInvAlpha));
      }
      for (; j < rowLen; ++j) {
        const float y = hasAffine ? (xr[j] * g + b) : xr[j];
        const float s = std::sin(y * a);
        outr[j] = y + (s * s) * invA;
      }
    } else {
      for (sd::LongType j = 0; j < rowLen; ++j) {
        float y = xr[j];
        if (hasAffine) {
          const float g = (gammaMode == SbsNormParamMode::PER_COL) ? gamma[j]
                          : ((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
          const float b = (betaMode == SbsNormParamMode::PER_COL) ? beta[j]
                          : ((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]);
          y = y * g + b;
        }
        const float a = (alphaMode == SbsNormParamMode::PER_COL) ? alpha[j]
                        : ((alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
        const float ia = (invAlphaMode == SbsNormParamMode::PER_COL) ? invAlpha[j]
                         : ((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
        const float s = std::sin(y * a);
        outr[j] = y + (snakeDiv ? ((s * s) / ia) : ((s * s) * ia));
      }
    }
  }
}
#endif

static void sbsFusedAffineSnake1dRowsPortable(
    const float* x, float* finalOut,
    const float* gamma, SbsNormParamMode gammaMode, const float* beta, SbsNormParamMode betaMode,
    const float* alpha, SbsNormParamMode alphaMode, const float* invAlpha, SbsNormParamMode invAlphaMode,
    bool hasAffine, bool snakeDiv, sd::LongType rowBegin, sd::LongType rowEnd, sd::LongType rowLen) {
  for (sd::LongType r = rowBegin; r < rowEnd; ++r) {
    const float* xr = x + r * rowLen;
    float* outr = finalOut + r * rowLen;
    for (sd::LongType j = 0; j < rowLen; ++j) {
      float y = xr[j];
      if (hasAffine) {
        const float g = (gammaMode == SbsNormParamMode::PER_COL) ? gamma[j]
                        : ((gammaMode == SbsNormParamMode::PER_ROW) ? gamma[r] : gamma[0]);
        const float b = (betaMode == SbsNormParamMode::PER_COL) ? beta[j]
                        : ((betaMode == SbsNormParamMode::PER_ROW) ? beta[r] : beta[0]);
        y = y * g + b;
      }
      const float a = (alphaMode == SbsNormParamMode::PER_COL) ? alpha[j]
                      : ((alphaMode == SbsNormParamMode::PER_ROW) ? alpha[r] : alpha[0]);
      const float ia = (invAlphaMode == SbsNormParamMode::PER_COL) ? invAlpha[j]
                       : ((invAlphaMode == SbsNormParamMode::PER_ROW) ? invAlpha[r] : invAlpha[0]);
      const float s = std::sin(y * a);
      outr[j] = y + (snakeDiv ? ((s * s) / ia) : ((s * s) * ia));
    }
  }
}

static void runSbsFusedAffineSnake1dF32(
    const float* x, float* finalOut,
    const float* gamma, SbsNormParamMode gammaMode, const float* beta, SbsNormParamMode betaMode,
    const float* alpha, SbsNormParamMode alphaMode, const float* invAlpha, SbsNormParamMode invAlphaMode,
    bool hasAffine, bool snakeDiv, sd::LongType numRows, sd::LongType rowLen) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2 = false;
#endif
  const sd::LongType totalElems = numRows * rowLen;
  if (numRows >= 2 && totalElems >= 16384) {
    const int maxThreads = sd::detail::cpuWideSpinPoolMaxThreads();
    const int nTasks = static_cast<int>(std::min<sd::LongType>(
        static_cast<sd::LongType>(maxThreads),
        std::min<sd::LongType>(numRows, std::max<sd::LongType>(1, totalElems / 8192))));
    if (nTasks >= 2) {
      struct TaskCtx {
        const float* x;
        float* finalOut;
        const float* gamma;
        SbsNormParamMode gammaMode;
        const float* beta;
        SbsNormParamMode betaMode;
        const float* alpha;
        SbsNormParamMode alphaMode;
        const float* invAlpha;
        SbsNormParamMode invAlphaMode;
        bool hasAffine;
        bool snakeDiv;
        sd::LongType numRows;
        sd::LongType rowLen;
        int nTasks;
        bool useAvx2;
      } ctx{x, finalOut, gamma, gammaMode, beta, betaMode, alpha, alphaMode, invAlpha, invAlphaMode,
            hasAffine, snakeDiv, numRows, rowLen, nTasks, useAvx2};
      auto fn = [](int tid, void* vctx) {
        const auto* c = static_cast<const TaskCtx*>(vctx);
        const sd::LongType r0 = (c->numRows * tid) / c->nTasks;
        const sd::LongType r1 = (c->numRows * (tid + 1)) / c->nTasks;
        if (r0 >= r1) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (c->useAvx2) {
          sbsFusedAffineSnake1dRowsAvx2(c->x, c->finalOut, c->gamma, c->gammaMode, c->beta, c->betaMode,
                                        c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                        c->hasAffine, c->snakeDiv, r0, r1, c->rowLen);
          return;
        }
#elif defined(__aarch64__)
        sbsFusedAffineSnake1dRowsNeon(c->x, c->finalOut, c->gamma, c->gammaMode, c->beta, c->betaMode,
                                      c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                      c->hasAffine, c->snakeDiv, r0, r1, c->rowLen);
        return;
#endif
        sbsFusedAffineSnake1dRowsPortable(c->x, c->finalOut, c->gamma, c->gammaMode, c->beta, c->betaMode,
                                          c->alpha, c->alphaMode, c->invAlpha, c->invAlphaMode,
                                          c->hasAffine, c->snakeDiv, r0, r1, c->rowLen);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, fn, &ctx)) return;
    }
  }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    sbsFusedAffineSnake1dRowsAvx2(x, finalOut, gamma, gammaMode, beta, betaMode,
                                  alpha, alphaMode, invAlpha, invAlphaMode,
                                  hasAffine, snakeDiv, 0, numRows, rowLen);
    return;
  }
#elif defined(__aarch64__)
  sbsFusedAffineSnake1dRowsNeon(x, finalOut, gamma, gammaMode, beta, betaMode,
                                alpha, alphaMode, invAlpha, invAlphaMode,
                                hasAffine, snakeDiv, 0, numRows, rowLen);
  return;
#endif
  sbsFusedAffineSnake1dRowsPortable(x, finalOut, gamma, gammaMode, beta, betaMode,
                                    alpha, alphaMode, invAlpha, invAlphaMode,
                                    hasAffine, snakeDiv, 0, numRows, rowLen);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2"))) static void sbsLeakyReluRangeAvx2(
    const float* x, float* z, float alpha, sd::LongType start, sd::LongType stop) {
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vAlpha = _mm256_set1_ps(alpha);
  sd::LongType i = start;
  for (; i + 32 <= stop; i += 32) {
    const __m256 x0 = _mm256_loadu_ps(x + i);
    const __m256 x1 = _mm256_loadu_ps(x + i + 8);
    const __m256 x2 = _mm256_loadu_ps(x + i + 16);
    const __m256 x3 = _mm256_loadu_ps(x + i + 24);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(x0, _mm256_mul_ps(x0, vAlpha), _mm256_cmp_ps(x0, vZero, _CMP_LT_OQ)));
    _mm256_storeu_ps(z + i + 8, _mm256_blendv_ps(x1, _mm256_mul_ps(x1, vAlpha), _mm256_cmp_ps(x1, vZero, _CMP_LT_OQ)));
    _mm256_storeu_ps(z + i + 16, _mm256_blendv_ps(x2, _mm256_mul_ps(x2, vAlpha), _mm256_cmp_ps(x2, vZero, _CMP_LT_OQ)));
    _mm256_storeu_ps(z + i + 24, _mm256_blendv_ps(x3, _mm256_mul_ps(x3, vAlpha), _mm256_cmp_ps(x3, vZero, _CMP_LT_OQ)));
  }
  for (; i + 8 <= stop; i += 8) {
    const __m256 xv = _mm256_loadu_ps(x + i);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(xv, _mm256_mul_ps(xv, vAlpha), _mm256_cmp_ps(xv, vZero, _CMP_LT_OQ)));
  }
  for (; i < stop; ++i) {
    const float v = x[i];
    z[i] = (v < 0.0f) ? (v * alpha) : v;
  }
}

__attribute__((target("avx2,fma"))) static void sbsSinRangeAvx2Fma(
    const float* x, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 r0, r1;
    sbsAvx2SinCore2x8F32<false>(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i + 8), r0, r1);
    _mm256_storeu_ps(z + i, r0);
    _mm256_storeu_ps(z + i + 8, r1);
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, sbsAvx2SinF32(_mm256_loadu_ps(x + i)));
  }
  for (; i < stop; ++i) z[i] = std::sin(x[i]);
}
#elif defined(__aarch64__)
static void sbsLeakyReluRangeNeon(
    const float* x, float* z, float alpha, sd::LongType start, sd::LongType stop) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vAlpha = vdupq_n_f32(alpha);
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    const float32x4_t x0 = vld1q_f32(x + i);
    const float32x4_t x1 = vld1q_f32(x + i + 4);
    const float32x4_t x2 = vld1q_f32(x + i + 8);
    const float32x4_t x3 = vld1q_f32(x + i + 12);
    vst1q_f32(z + i, vbslq_f32(vcltq_f32(x0, vZero), vmulq_f32(x0, vAlpha), x0));
    vst1q_f32(z + i + 4, vbslq_f32(vcltq_f32(x1, vZero), vmulq_f32(x1, vAlpha), x1));
    vst1q_f32(z + i + 8, vbslq_f32(vcltq_f32(x2, vZero), vmulq_f32(x2, vAlpha), x2));
    vst1q_f32(z + i + 12, vbslq_f32(vcltq_f32(x3, vZero), vmulq_f32(x3, vAlpha), x3));
  }
  for (; i + 4 <= stop; i += 4) {
    const float32x4_t xv = vld1q_f32(x + i);
    vst1q_f32(z + i, vbslq_f32(vcltq_f32(xv, vZero), vmulq_f32(xv, vAlpha), xv));
  }
  for (; i < stop; ++i) {
    const float v = x[i];
    z[i] = (v < 0.0f) ? (v * alpha) : v;
  }
}

static void sbsSinRangeNeon(const float* x, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    float32x4_t r0, r1;
    sbsNeonSinCore2x4F32<false>(vld1q_f32(x + i), vld1q_f32(x + i + 4), r0, r1);
    vst1q_f32(z + i, r0);
    vst1q_f32(z + i + 4, r1);
  }
  for (; i + 4 <= stop; i += 4) {
    vst1q_f32(z + i, sbsNeonSinF32(vld1q_f32(x + i)));
  }
  for (; i < stop; ++i) z[i] = std::sin(x[i]);
}
#endif

static void sbsRunLeakyReluF32(const float* x, float* z, float alpha, sd::LongType len) {
  if (len <= 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  auto runRange = [&](sd::LongType s, sd::LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      sbsLeakyReluRangeAvx2(x, z, alpha, s, e);
      return;
    }
#elif defined(__aarch64__)
    sbsLeakyReluRangeNeon(x, z, alpha, s, e);
    return;
#endif
    for (sd::LongType i = s; i < e; ++i) {
      const float v = x[i];
      z[i] = (v < 0.0f) ? (v * alpha) : v;
    }
  };
  if (len >= 65536) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 32768));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

static void sbsRunSinF32(const float* x, float* z, sd::LongType len) {
  if (len <= 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  constexpr bool useAvx2Fma = false;
#endif
  auto runRange = [&](sd::LongType s, sd::LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      sbsSinRangeAvx2Fma(x, z, s, e);
      return;
    }
#elif defined(__aarch64__)
    sbsSinRangeNeon(x, z, s, e);
    return;
#endif
    for (sd::LongType i = s; i < e; ++i) z[i] = std::sin(x[i]);
  };
  if (len >= 8192) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 4096));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

static void sbsZeroBytes(void* dst, size_t nbytes) {
  if (dst == nullptr || nbytes == 0) return;
  if (nbytes >= 262144) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<size_t>(static_cast<size_t>(maxT), nbytes / 131072));
    if (nTasks >= 2) {
      struct Ctx {
        uint8_t* base;
        size_t nbytes;
        int nTasks;
      } ctx{static_cast<uint8_t*>(dst), nbytes, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const size_t s = (tid == 0) ? 0 : (((static_cast<size_t>(tid) * c->nbytes) / c->nTasks) & ~size_t(63));
        const size_t e = (tid + 1 == c->nTasks)
                             ? c->nbytes
                             : (((static_cast<size_t>(tid + 1) * c->nbytes) / c->nTasks) & ~size_t(63));
        if (s < e) std::memset(c->base + s, 0, e - s);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  std::memset(dst, 0, nbytes);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) void sbsTranspose2dSliceAvx2F32_(
    const float* tBase, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  sd::LongType r = rStart;
  for (; r + 8 <= rStop; r += 8) {
    sd::LongType c = 0;
    for (; c + 8 <= cols; c += 8) {
      const float* tp = tBase + c * tColStride + r;
      __m256 r0 = _mm256_loadu_ps(tp + 0 * tColStride);
      __m256 r1 = _mm256_loadu_ps(tp + 1 * tColStride);
      __m256 r2 = _mm256_loadu_ps(tp + 2 * tColStride);
      __m256 r3 = _mm256_loadu_ps(tp + 3 * tColStride);
      __m256 r4 = _mm256_loadu_ps(tp + 4 * tColStride);
      __m256 r5 = _mm256_loadu_ps(tp + 5 * tColStride);
      __m256 r6 = _mm256_loadu_ps(tp + 6 * tColStride);
      __m256 r7 = _mm256_loadu_ps(tp + 7 * tColStride);
      __m256 t0 = _mm256_unpacklo_ps(r0, r1);
      __m256 t1 = _mm256_unpackhi_ps(r0, r1);
      __m256 t2 = _mm256_unpacklo_ps(r2, r3);
      __m256 t3 = _mm256_unpackhi_ps(r2, r3);
      __m256 t4 = _mm256_unpacklo_ps(r4, r5);
      __m256 t5 = _mm256_unpackhi_ps(r4, r5);
      __m256 t6 = _mm256_unpacklo_ps(r6, r7);
      __m256 t7 = _mm256_unpackhi_ps(r6, r7);
      __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
      float* zp = zBase + r * cols + c;
      _mm256_storeu_ps(zp + 0 * cols, _mm256_permute2f128_ps(s0, s4, 0x20));
      _mm256_storeu_ps(zp + 1 * cols, _mm256_permute2f128_ps(s1, s5, 0x20));
      _mm256_storeu_ps(zp + 2 * cols, _mm256_permute2f128_ps(s2, s6, 0x20));
      _mm256_storeu_ps(zp + 3 * cols, _mm256_permute2f128_ps(s3, s7, 0x20));
      _mm256_storeu_ps(zp + 4 * cols, _mm256_permute2f128_ps(s0, s4, 0x31));
      _mm256_storeu_ps(zp + 5 * cols, _mm256_permute2f128_ps(s1, s5, 0x31));
      _mm256_storeu_ps(zp + 6 * cols, _mm256_permute2f128_ps(s2, s6, 0x31));
      _mm256_storeu_ps(zp + 7 * cols, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      for (sd::LongType k = 0; k < 8; ++k) zBase[(r + k) * cols + c] = tp[k];
    }
  }
  for (; r < rStop; ++r) {
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) zp[c] = tBase[c * tColStride + r];
  }
}
#elif defined(__aarch64__)
static void sbsTranspose2dSliceNeonF32_(
    const float* tBase, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  sd::LongType r = rStart;
  for (; r + 4 <= rStop; r += 4) {
    sd::LongType c = 0;
    for (; c + 4 <= cols; c += 4) {
      const float* tp = tBase + c * tColStride + r;
      float32x4_t r0 = vld1q_f32(tp + 0 * tColStride);
      float32x4_t r1 = vld1q_f32(tp + 1 * tColStride);
      float32x4_t r2 = vld1q_f32(tp + 2 * tColStride);
      float32x4_t r3 = vld1q_f32(tp + 3 * tColStride);
      float32x4x2_t a01 = vtrnq_f32(r0, r1);
      float32x4x2_t a23 = vtrnq_f32(r2, r3);
      float* zp = zBase + r * cols + c;
      vst1q_f32(zp + 0 * cols, vcombine_f32(vget_low_f32(a01.val[0]), vget_low_f32(a23.val[0])));
      vst1q_f32(zp + 1 * cols, vcombine_f32(vget_low_f32(a01.val[1]), vget_low_f32(a23.val[1])));
      vst1q_f32(zp + 2 * cols, vcombine_f32(vget_high_f32(a01.val[0]), vget_high_f32(a23.val[0])));
      vst1q_f32(zp + 3 * cols, vcombine_f32(vget_high_f32(a01.val[1]), vget_high_f32(a23.val[1])));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      for (sd::LongType k = 0; k < 4; ++k) zBase[(r + k) * cols + c] = tp[k];
    }
  }
  for (; r < rStop; ++r) {
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) zp[c] = tBase[c * tColStride + r];
  }
}
#endif

static void sbsTranspose2dSliceF32(
    const float* tBase, float* zBase,
    sd::LongType rows, sd::LongType cols, sd::LongType tColStride) {
  if (rows <= 0 || cols <= 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  auto runRows = [&](sd::LongType r0, sd::LongType r1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2 && (r1 - r0) >= 8 && cols >= 8) {
      sbsTranspose2dSliceAvx2F32_(tBase, zBase, r0, r1, cols, tColStride);
      return;
    }
#elif defined(__aarch64__)
    if ((r1 - r0) >= 4 && cols >= 4) {
      sbsTranspose2dSliceNeonF32_(tBase, zBase, r0, r1, cols, tColStride);
      return;
    }
#endif
    for (sd::LongType r = r0; r < r1; ++r) {
      float* zp = zBase + r * cols;
      for (sd::LongType c = 0; c < cols; ++c) zp[c] = tBase[c * tColStride + r];
    }
  };
  const sd::LongType elems = rows * cols;
  if (rows >= 16 && elems >= 16384) {
    const bool useWide = (elems >= 65536);
    const int maxT = std::max(1, useWide ? sd::detail::cpuWideSpinPoolMaxThreads()
                                         : sd::detail::cpuDecodeSpinPoolMaxThreads());
    const sd::LongType rowBlocks = (rows + 7) / 8;
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, std::min<sd::LongType>(rowBlocks, elems / 8192)));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRows)* fn;
        sd::LongType rows;
        int nTasks;
      } ctx{&runRows, rows, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType r0 = ((static_cast<sd::LongType>(tid) * c->rows) / c->nTasks) & ~sd::LongType(7);
        const sd::LongType r1 =
            (tid + 1 == c->nTasks)
                ? c->rows
                : (((static_cast<sd::LongType>(tid + 1) * c->rows) / c->nTasks) & ~sd::LongType(7));
        if (r0 < r1) (*c->fn)(r0, r1);
      };
      if (useWide ? sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)
                  : sd::detail::tryRunCpuDecodeSpinTasks(nTasks, task, &ctx)) {
        return;
      }
    }
  }
  runRows(0, rows);
}

static void sbsCopyStridedToDenseF32(sd::NDArray* src, float* dst) {
  const int rank = src->rankOf();
  const sd::LongType* dims = shape::shapeOf(src->shapeInfo());
  const sd::LongType* strides = shape::stride(src->shapeInfo());
  const auto* base = static_cast<const float*>(src->bufferWithOffset(0));
  if (rank <= 0) {
    dst[0] = base[0];
    return;
  }
  const sd::LongType lastDim = dims[rank - 1];
  const sd::LongType lastStride = strides[rank - 1];
  if (rank >= 2 && strides[rank - 2] == 1 && lastStride >= dims[rank - 2]) {
    const sd::LongType rows = dims[rank - 2];
    const sd::LongType cols = lastDim;
    const sd::LongType sliceElems = rows * cols;
    sd::LongType outer = 1;
    for (int d = 0; d < rank - 2; ++d) outer *= dims[d];
    if (outer == 1) {
      sbsTranspose2dSliceF32(base, dst, rows, cols, lastStride);
      return;
    }
    sd::LongType coords[SD_MAX_RANK] = {};
    for (sd::LongType o = 0; o < outer; ++o) {
      sd::LongType off = 0;
      for (int d = 0; d < rank - 2; ++d) off += coords[d] * strides[d];
      sbsTranspose2dSliceF32(base + off, dst + o * sliceElems, rows, cols, lastStride);
      for (int d = rank - 3; d >= 0; --d) {
        if (++coords[d] < dims[d]) break;
        coords[d] = 0;
      }
    }
    return;
  }
  sd::LongType numRows = 1;
  for (int d = 0; d < rank - 1; ++d) numRows *= dims[d];
  auto copyRowRange = [&](sd::LongType r0, sd::LongType r1) {
    sd::LongType coords[SD_MAX_RANK] = {};
    sd::LongType tmp = r0;
    for (int d = rank - 2; d >= 0; --d) {
      coords[d] = tmp % dims[d];
      tmp /= dims[d];
    }
    for (sd::LongType r = r0; r < r1; ++r) {
      sd::LongType rowOff = 0;
      for (int d = 0; d < rank - 1; ++d) rowOff += coords[d] * strides[d];
      const float* sp = base + rowOff;
      float* dp = dst + r * lastDim;
      if (lastStride == 1) {
        std::memcpy(dp, sp, static_cast<size_t>(lastDim) * sizeof(float));
      } else {
        for (sd::LongType j = 0; j < lastDim; ++j) dp[j] = sp[j * lastStride];
      }
      for (int d = rank - 2; d >= 0; --d) {
        if (++coords[d] < dims[d]) break;
        coords[d] = 0;
      }
    }
  };
  const sd::LongType totalElems = numRows * lastDim;
  if (numRows >= 8 && totalElems >= 16384) {
    const bool useWide = (totalElems >= 65536);
    const int maxT = std::max(1, useWide ? sd::detail::cpuWideSpinPoolMaxThreads()
                                         : sd::detail::cpuDecodeSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, std::min<sd::LongType>(numRows, totalElems / 8192)));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(copyRowRange)* fn;
        sd::LongType numRows;
        int nTasks;
      } ctx{&copyRowRange, numRows, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType r0 = (static_cast<sd::LongType>(tid) * c->numRows) / c->nTasks;
        const sd::LongType r1 = (static_cast<sd::LongType>(tid + 1) * c->numRows) / c->nTasks;
        if (r0 < r1) (*c->fn)(r0, r1);
      };
      if (useWide ? sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)
                  : sd::detail::tryRunCpuDecodeSpinTasks(nTasks, task, &ctx)) {
        return;
      }
    }
  }
  copyRowRange(0, numRows);
}

enum class SbsCmpOp : uint8_t { EQ = 0, NE = 1, GT = 2, LT = 3, GE = 4, LE = 5 };

static inline bool sbsCmpScalarF32(float a, float b, SbsCmpOp op) {
  switch (op) {
    case SbsCmpOp::EQ: return a == b;
    case SbsCmpOp::NE: return a != b;
    case SbsCmpOp::GT: return a > b;
    case SbsCmpOp::LT: return a < b;
    case SbsCmpOp::GE: return a >= b;
    case SbsCmpOp::LE: return a <= b;
  }
  return false;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static const uint64_t* sbsCmpMask8ToBytesTable() {
  static const struct Table {
    uint64_t lut[256];
    Table() {
      for (uint32_t m = 0; m < 256; ++m) {
        uint64_t v = 0;
        for (uint32_t k = 0; k < 8; ++k) {
          if ((m >> k) & 1u) v |= (uint64_t(1) << (k * 8u));
        }
        lut[m] = v;
      }
    }
  } kTable;
  return kTable.lut;
}

template <int CmpImm, int Mode>
__attribute__((target("avx2"))) static void sbsCmpRangeF32Avx2Impl_(
    const float* a, const float* b, float scalarVal, uint8_t* z, sd::LongType start, sd::LongType stop, SbsCmpOp op) {
  const uint64_t* lut = sbsCmpMask8ToBytesTable();
  const __m256 vScalar = _mm256_set1_ps(scalarVal);
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 lhs0, rhs0, lhs1, rhs1;
    if constexpr (Mode == 0) {
      lhs0 = _mm256_loadu_ps(a + i);
      rhs0 = _mm256_loadu_ps(b + i);
      lhs1 = _mm256_loadu_ps(a + i + 8);
      rhs1 = _mm256_loadu_ps(b + i + 8);
    } else if constexpr (Mode == 1) {
      lhs0 = _mm256_loadu_ps(a + i);
      rhs0 = vScalar;
      lhs1 = _mm256_loadu_ps(a + i + 8);
      rhs1 = vScalar;
    } else {
      lhs0 = vScalar;
      rhs0 = _mm256_loadu_ps(b + i);
      lhs1 = vScalar;
      rhs1 = _mm256_loadu_ps(b + i + 8);
    }
    const int m0 = _mm256_movemask_ps(_mm256_cmp_ps(lhs0, rhs0, CmpImm));
    const int m1 = _mm256_movemask_ps(_mm256_cmp_ps(lhs1, rhs1, CmpImm));
    std::memcpy(z + i, &lut[m0], 8);
    std::memcpy(z + i + 8, &lut[m1], 8);
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 lhs0, rhs0;
    if constexpr (Mode == 0) {
      lhs0 = _mm256_loadu_ps(a + i);
      rhs0 = _mm256_loadu_ps(b + i);
    } else if constexpr (Mode == 1) {
      lhs0 = _mm256_loadu_ps(a + i);
      rhs0 = vScalar;
    } else {
      lhs0 = vScalar;
      rhs0 = _mm256_loadu_ps(b + i);
    }
    const int m0 = _mm256_movemask_ps(_mm256_cmp_ps(lhs0, rhs0, CmpImm));
    std::memcpy(z + i, &lut[m0], 8);
  }
  for (; i < stop; ++i) {
    const float lv = (Mode == 2) ? scalarVal : a[i];
    const float rv = (Mode == 1) ? scalarVal : b[i];
    z[i] = static_cast<uint8_t>(sbsCmpScalarF32(lv, rv, op));
  }
}

template <int Mode>
static void sbsCmpRangeF32Avx2Dispatch_(
    const float* a, const float* b, float scalarVal, uint8_t* z, sd::LongType start, sd::LongType stop, SbsCmpOp op) {
  switch (op) {
    case SbsCmpOp::EQ: sbsCmpRangeF32Avx2Impl_<_CMP_EQ_OQ, Mode>(a, b, scalarVal, z, start, stop, op); break;
    case SbsCmpOp::NE: sbsCmpRangeF32Avx2Impl_<_CMP_NEQ_UQ, Mode>(a, b, scalarVal, z, start, stop, op); break;
    case SbsCmpOp::GT: sbsCmpRangeF32Avx2Impl_<_CMP_GT_OQ, Mode>(a, b, scalarVal, z, start, stop, op); break;
    case SbsCmpOp::LT: sbsCmpRangeF32Avx2Impl_<_CMP_LT_OQ, Mode>(a, b, scalarVal, z, start, stop, op); break;
    case SbsCmpOp::GE: sbsCmpRangeF32Avx2Impl_<_CMP_GE_OQ, Mode>(a, b, scalarVal, z, start, stop, op); break;
    case SbsCmpOp::LE: sbsCmpRangeF32Avx2Impl_<_CMP_LE_OQ, Mode>(a, b, scalarVal, z, start, stop, op); break;
  }
}
#elif defined(__aarch64__)
template <SbsCmpOp Op, int Mode>
static void sbsCmpRangeF32NeonImpl_(
    const float* a, const float* b, float scalarVal, uint8_t* z, sd::LongType start, sd::LongType stop) {
  const float32x4_t vScalar = vdupq_n_f32(scalarVal);
  const uint8x8_t vOne = vdup_n_u8(1);
  auto cmpVec = [](float32x4_t l, float32x4_t r) -> uint32x4_t {
    if constexpr (Op == SbsCmpOp::EQ) return vceqq_f32(l, r);
    else if constexpr (Op == SbsCmpOp::NE) return vmvnq_u32(vceqq_f32(l, r));
    else if constexpr (Op == SbsCmpOp::GT) return vcgtq_f32(l, r);
    else if constexpr (Op == SbsCmpOp::LT) return vcltq_f32(l, r);
    else if constexpr (Op == SbsCmpOp::GE) return vcgeq_f32(l, r);
    else return vcleq_f32(l, r);
  };
  sd::LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    float32x4_t lhs0, rhs0, lhs1, rhs1;
    if constexpr (Mode == 0) {
      lhs0 = vld1q_f32(a + i); rhs0 = vld1q_f32(b + i);
      lhs1 = vld1q_f32(a + i + 4); rhs1 = vld1q_f32(b + i + 4);
    } else if constexpr (Mode == 1) {
      lhs0 = vld1q_f32(a + i); rhs0 = vScalar;
      lhs1 = vld1q_f32(a + i + 4); rhs1 = vScalar;
    } else {
      lhs0 = vScalar; rhs0 = vld1q_f32(b + i);
      lhs1 = vScalar; rhs1 = vld1q_f32(b + i + 4);
    }
    const uint16x8_t m16 = vcombine_u16(vmovn_u32(cmpVec(lhs0, rhs0)), vmovn_u32(cmpVec(lhs1, rhs1)));
    vst1_u8(z + i, vand_u8(vmovn_u16(m16), vOne));
  }
  for (; i < stop; ++i) {
    const float lv = (Mode == 2) ? scalarVal : a[i];
    const float rv = (Mode == 1) ? scalarVal : b[i];
    z[i] = static_cast<uint8_t>(sbsCmpScalarF32(lv, rv, Op));
  }
}

template <int Mode>
static void sbsCmpRangeF32NeonDispatch_(
    const float* a, const float* b, float scalarVal, uint8_t* z, sd::LongType start, sd::LongType stop, SbsCmpOp op) {
  switch (op) {
    case SbsCmpOp::EQ: sbsCmpRangeF32NeonImpl_<SbsCmpOp::EQ, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsCmpOp::NE: sbsCmpRangeF32NeonImpl_<SbsCmpOp::NE, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsCmpOp::GT: sbsCmpRangeF32NeonImpl_<SbsCmpOp::GT, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsCmpOp::LT: sbsCmpRangeF32NeonImpl_<SbsCmpOp::LT, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsCmpOp::GE: sbsCmpRangeF32NeonImpl_<SbsCmpOp::GE, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsCmpOp::LE: sbsCmpRangeF32NeonImpl_<SbsCmpOp::LE, Mode>(a, b, scalarVal, z, start, stop); break;
  }
}
#endif

static void sbsRunCompareF32(const float* a, const float* b, float scalarVal, uint8_t* z,
                             sd::LongType len, SbsCmpOp op, int mode, bool allowSpin = true) {
  if (len <= 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  auto runRange = [&](sd::LongType s, sd::LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2 && (e - s) >= 8) {
      if (mode == 0) sbsCmpRangeF32Avx2Dispatch_<0>(a, b, scalarVal, z, s, e, op);
      else if (mode == 1) sbsCmpRangeF32Avx2Dispatch_<1>(a, b, scalarVal, z, s, e, op);
      else sbsCmpRangeF32Avx2Dispatch_<2>(a, b, scalarVal, z, s, e, op);
      return;
    }
#elif defined(__aarch64__)
    if ((e - s) >= 8) {
      if (mode == 0) sbsCmpRangeF32NeonDispatch_<0>(a, b, scalarVal, z, s, e, op);
      else if (mode == 1) sbsCmpRangeF32NeonDispatch_<1>(a, b, scalarVal, z, s, e, op);
      else sbsCmpRangeF32NeonDispatch_<2>(a, b, scalarVal, z, s, e, op);
      return;
    }
#endif
    for (sd::LongType i = s; i < e; ++i) {
      const float lv = (mode == 2) ? scalarVal : a[i];
      const float rv = (mode == 1) ? scalarVal : b[i];
      z[i] = static_cast<uint8_t>(sbsCmpScalarF32(lv, rv, op));
    }
  };
  if (allowSpin && len >= 32768) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 16384));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

template <typename T>
static void sbsRunCompareInt(const T* a, const T* b, T scalarVal, uint8_t* z,
                             sd::LongType len, SbsCmpOp op, int mode, bool allowSpin = true) {
  if (len <= 0) return;
  auto runRange = [&](sd::LongType s, sd::LongType e) {
    auto exec = [&](auto cmpFn) {
      if (mode == 0) {
        for (sd::LongType i = s; i < e; ++i) z[i] = static_cast<uint8_t>(cmpFn(a[i], b[i]));
      } else if (mode == 1) {
        for (sd::LongType i = s; i < e; ++i) z[i] = static_cast<uint8_t>(cmpFn(a[i], scalarVal));
      } else {
        for (sd::LongType i = s; i < e; ++i) z[i] = static_cast<uint8_t>(cmpFn(scalarVal, b[i]));
      }
    };
    switch (op) {
      case SbsCmpOp::EQ: exec([](T l, T r) { return l == r; }); break;
      case SbsCmpOp::NE: exec([](T l, T r) { return l != r; }); break;
      case SbsCmpOp::GT: exec([](T l, T r) { return l > r; }); break;
      case SbsCmpOp::LT: exec([](T l, T r) { return l < r; }); break;
      case SbsCmpOp::GE: exec([](T l, T r) { return l >= r; }); break;
      case SbsCmpOp::LE: exec([](T l, T r) { return l <= r; }); break;
    }
  };
  if (allowSpin && len >= 32768) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 16384));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

enum class SbsBoolBinOp : uint8_t {
  AND = 0, OR = 1, XOR = 2, EQ = 3, NE = 4, GT = 5, LT = 6, GE = 7, LE = 8
};

static inline uint8_t sbsBoolBinOpScalar(uint8_t a, uint8_t b, SbsBoolBinOp op) {
  const uint8_t a1 = (a != 0) ? 1u : 0u;
  const uint8_t b1 = (b != 0) ? 1u : 0u;
  switch (op) {
    case SbsBoolBinOp::AND: return a1 & b1;
    case SbsBoolBinOp::OR:  return a1 | b1;
    case SbsBoolBinOp::XOR:
    case SbsBoolBinOp::NE:  return a1 ^ b1;
    case SbsBoolBinOp::EQ:  return static_cast<uint8_t>(a1 == b1);
    case SbsBoolBinOp::GT:  return static_cast<uint8_t>(a1 > b1);
    case SbsBoolBinOp::LT:  return static_cast<uint8_t>(a1 < b1);
    case SbsBoolBinOp::GE:  return static_cast<uint8_t>(a1 >= b1);
    case SbsBoolBinOp::LE:  return static_cast<uint8_t>(a1 <= b1);
  }
  return 0u;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <SbsBoolBinOp Op>
static SD_INLINE __attribute__((target("avx2"))) __m256i sbsBoolBinOpApplyAvx2_(
    __m256i l, __m256i r, __m256i vOne) {
  if constexpr (Op == SbsBoolBinOp::AND) return _mm256_and_si256(l, r);
  else if constexpr (Op == SbsBoolBinOp::OR) return _mm256_or_si256(l, r);
  else if constexpr (Op == SbsBoolBinOp::XOR || Op == SbsBoolBinOp::NE) return _mm256_xor_si256(l, r);
  else if constexpr (Op == SbsBoolBinOp::EQ) return _mm256_xor_si256(_mm256_xor_si256(l, r), vOne);
  else if constexpr (Op == SbsBoolBinOp::GT) return _mm256_andnot_si256(r, l);
  else if constexpr (Op == SbsBoolBinOp::LT) return _mm256_andnot_si256(l, r);
  else if constexpr (Op == SbsBoolBinOp::GE) return _mm256_xor_si256(_mm256_andnot_si256(l, r), vOne);
  else return _mm256_xor_si256(_mm256_andnot_si256(r, l), vOne);
}

template <SbsBoolBinOp Op, int Mode>
__attribute__((target("avx2"))) static void sbsBoolBinOpRangeAvx2Impl_(
    const uint8_t* a, const uint8_t* b, uint8_t scalarVal, uint8_t* z, sd::LongType start, sd::LongType stop) {
  const __m256i vOne = _mm256_set1_epi8(1);
  const __m256i vS = _mm256_set1_epi8(scalarVal != 0 ? 1 : 0);
  sd::LongType i = start;
  for (; i + 32 <= stop; i += 32) {
    __m256i lv, rv;
    if constexpr (Mode == 0) {
      lv = _mm256_min_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), vOne);
      rv = _mm256_min_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)), vOne);
    } else if constexpr (Mode == 1) {
      lv = _mm256_min_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), vOne);
      rv = vS;
    } else {
      lv = vS;
      rv = _mm256_min_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)), vOne);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(z + i), sbsBoolBinOpApplyAvx2_<Op>(lv, rv, vOne));
  }
  for (; i < stop; ++i) {
    const uint8_t lv = (Mode == 2) ? scalarVal : a[i];
    const uint8_t rv = (Mode == 1) ? scalarVal : b[i];
    z[i] = sbsBoolBinOpScalar(lv, rv, Op);
  }
}

template <int Mode>
static void sbsBoolBinOpRangeAvx2Dispatch_(
    const uint8_t* a, const uint8_t* b, uint8_t scalarVal, uint8_t* z, sd::LongType start, sd::LongType stop,
    SbsBoolBinOp op) {
  switch (op) {
    case SbsBoolBinOp::AND: sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::AND, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::OR:  sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::OR, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::XOR: sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::XOR, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::EQ:  sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::EQ, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::NE:  sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::NE, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::GT:  sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::GT, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::LT:  sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::LT, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::GE:  sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::GE, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::LE:  sbsBoolBinOpRangeAvx2Impl_<SbsBoolBinOp::LE, Mode>(a, b, scalarVal, z, start, stop); break;
  }
}
#elif defined(__aarch64__)
template <SbsBoolBinOp Op, int Mode>
static void sbsBoolBinOpRangeNeonImpl_(
    const uint8_t* a, const uint8_t* b, uint8_t scalarVal, uint8_t* z, sd::LongType start, sd::LongType stop) {
  const uint8x16_t vOne = vdupq_n_u8(1);
  const uint8x16_t vS = vdupq_n_u8(scalarVal != 0 ? 1u : 0u);
  auto applyVec = [&](uint8x16_t l, uint8x16_t r) -> uint8x16_t {
    if constexpr (Op == SbsBoolBinOp::AND) return vandq_u8(l, r);
    else if constexpr (Op == SbsBoolBinOp::OR) return vorrq_u8(l, r);
    else if constexpr (Op == SbsBoolBinOp::XOR || Op == SbsBoolBinOp::NE) return veorq_u8(l, r);
    else if constexpr (Op == SbsBoolBinOp::EQ) return veorq_u8(veorq_u8(l, r), vOne);
    else if constexpr (Op == SbsBoolBinOp::GT) return vbicq_u8(l, r);
    else if constexpr (Op == SbsBoolBinOp::LT) return vbicq_u8(r, l);
    else if constexpr (Op == SbsBoolBinOp::GE) return veorq_u8(vbicq_u8(r, l), vOne);
    else return veorq_u8(vbicq_u8(l, r), vOne);
  };
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    uint8x16_t lv, rv;
    if constexpr (Mode == 0) {
      lv = vminq_u8(vld1q_u8(a + i), vOne);
      rv = vminq_u8(vld1q_u8(b + i), vOne);
    } else if constexpr (Mode == 1) {
      lv = vminq_u8(vld1q_u8(a + i), vOne);
      rv = vS;
    } else {
      lv = vS;
      rv = vminq_u8(vld1q_u8(b + i), vOne);
    }
    vst1q_u8(z + i, applyVec(lv, rv));
  }
  for (; i < stop; ++i) {
    const uint8_t lv = (Mode == 2) ? scalarVal : a[i];
    const uint8_t rv = (Mode == 1) ? scalarVal : b[i];
    z[i] = sbsBoolBinOpScalar(lv, rv, Op);
  }
}

template <int Mode>
static void sbsBoolBinOpRangeNeonDispatch_(
    const uint8_t* a, const uint8_t* b, uint8_t scalarVal, uint8_t* z, sd::LongType start, sd::LongType stop,
    SbsBoolBinOp op) {
  switch (op) {
    case SbsBoolBinOp::AND: sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::AND, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::OR:  sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::OR, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::XOR: sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::XOR, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::EQ:  sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::EQ, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::NE:  sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::NE, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::GT:  sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::GT, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::LT:  sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::LT, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::GE:  sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::GE, Mode>(a, b, scalarVal, z, start, stop); break;
    case SbsBoolBinOp::LE:  sbsBoolBinOpRangeNeonImpl_<SbsBoolBinOp::LE, Mode>(a, b, scalarVal, z, start, stop); break;
  }
}
#endif

static void sbsBoolBinOpRange(const uint8_t* a, const uint8_t* b, uint8_t scalarVal, uint8_t* z,
                              sd::LongType start, sd::LongType stop, SbsBoolBinOp op, int mode) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
  if (useAvx2 && (stop - start) >= 32) {
    if (mode == 0) sbsBoolBinOpRangeAvx2Dispatch_<0>(a, b, scalarVal, z, start, stop, op);
    else if (mode == 1) sbsBoolBinOpRangeAvx2Dispatch_<1>(a, b, scalarVal, z, start, stop, op);
    else sbsBoolBinOpRangeAvx2Dispatch_<2>(a, b, scalarVal, z, start, stop, op);
    return;
  }
#elif defined(__aarch64__)
  if ((stop - start) >= 16) {
    if (mode == 0) sbsBoolBinOpRangeNeonDispatch_<0>(a, b, scalarVal, z, start, stop, op);
    else if (mode == 1) sbsBoolBinOpRangeNeonDispatch_<1>(a, b, scalarVal, z, start, stop, op);
    else sbsBoolBinOpRangeNeonDispatch_<2>(a, b, scalarVal, z, start, stop, op);
    return;
  }
#endif
  for (sd::LongType i = start; i < stop; ++i) {
    const uint8_t lv = (mode == 2) ? scalarVal : a[i];
    const uint8_t rv = (mode == 1) ? scalarVal : b[i];
    z[i] = sbsBoolBinOpScalar(lv, rv, op);
  }
}

static void sbsRunBoolBinOp(const uint8_t* a, const uint8_t* b, uint8_t scalarVal, uint8_t* z,
                            sd::LongType len, SbsBoolBinOp op, int mode) {
  if (len <= 0) return;
  auto runRange = [&](sd::LongType s, sd::LongType e) {
    sbsBoolBinOpRange(a, b, scalarVal, z, s, e, op, mode);
  };
  if (len >= 65536) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 32768));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

static inline SbsBoolBinOp sbsCmpOpToBoolBinOp(SbsCmpOp op) {
  switch (op) {
    case SbsCmpOp::EQ: return SbsBoolBinOp::EQ;
    case SbsCmpOp::NE: return SbsBoolBinOp::NE;
    case SbsCmpOp::GT: return SbsBoolBinOp::GT;
    case SbsCmpOp::LT: return SbsBoolBinOp::LT;
    case SbsCmpOp::GE: return SbsBoolBinOp::GE;
    case SbsCmpOp::LE: return SbsBoolBinOp::LE;
  }
  return SbsBoolBinOp::EQ;
}

// General right-aligned dense NumPy broadcast for comparison & boolean binary ops.
// Dispatches each contiguous inner row to the AVX2/NEON inner kernels (vec-vec, vec-scalar, scalar-vec, or memset).
static void sbsRunCompareOrBoolBroadcastRows(
    const void* xPtr, const void* yPtr, uint8_t* zPtr, sd::DataType dt,
    bool isBoolLogical, SbsBoolBinOp boolOp, SbsCmpOp cmpOp,
    int outRank, const sd::LongType* outDims,
    const sd::LongType* xBcastStrides, const sd::LongType* yBcastStrides) {
  const sd::LongType innerLen = outDims[outRank - 1];
  sd::LongType numRows = 1;
  for (int d = 0; d < outRank - 1; ++d) numRows *= outDims[d];
  if (numRows <= 0 || innerLen <= 0) return;
  const sd::LongType totalElems = numRows * innerLen;
  const sd::LongType xInner = xBcastStrides[outRank - 1];
  const sd::LongType yInner = yBcastStrides[outRank - 1];
  const int rowMode = (xInner != 0 && yInner != 0) ? 0
                      : (xInner != 0 ? 1 : (yInner != 0 ? 2 : 3));
  const int outerRank = outRank - 1;

  auto runRows = [&](sd::LongType rStart, sd::LongType rStop) {
    for (sd::LongType r = rStart; r < rStop; ++r) {
      sd::LongType rem = r;
      sd::LongType xOff = 0;
      sd::LongType yOff = 0;
      for (int d = outerRank - 1; d >= 0; --d) {
        const sd::LongType dim = outDims[d];
        const sd::LongType coord = (dim > 1) ? (rem % dim) : 0;
        if (dim > 1) rem /= dim;
        xOff += coord * xBcastStrides[d];
        yOff += coord * yBcastStrides[d];
      }
      uint8_t* zRow = zPtr + r * innerLen;
      if (isBoolLogical || dt == sd::DataType::BOOL) {
        const SbsBoolBinOp bop = isBoolLogical ? boolOp : sbsCmpOpToBoolBinOp(cmpOp);
        const auto* xp = static_cast<const uint8_t*>(xPtr) + xOff;
        const auto* yp = static_cast<const uint8_t*>(yPtr) + yOff;
        if (rowMode == 3) {
          std::memset(zRow, sbsBoolBinOpScalar(xp[0], yp[0], bop), static_cast<size_t>(innerLen));
        } else {
          const uint8_t sv = (rowMode == 1) ? yp[0] : ((rowMode == 2) ? xp[0] : 0u);
          sbsBoolBinOpRange(xp, yp, sv, zRow, 0, innerLen, bop, rowMode);
        }
      } else if (dt == sd::DataType::FLOAT32) {
        const auto* xp = static_cast<const float*>(xPtr) + xOff;
        const auto* yp = static_cast<const float*>(yPtr) + yOff;
        if (rowMode == 3) {
          std::memset(zRow, static_cast<uint8_t>(sbsCmpScalarF32(xp[0], yp[0], cmpOp)), static_cast<size_t>(innerLen));
        } else {
          const float sv = (rowMode == 1) ? yp[0] : ((rowMode == 2) ? xp[0] : 0.0f);
          sbsRunCompareF32(xp, yp, sv, zRow, innerLen, cmpOp, rowMode, /*allowSpin=*/(numRows == 1));
        }
      } else if (dt == sd::DataType::INT64) {
        const auto* xp = static_cast<const int64_t*>(xPtr) + xOff;
        const auto* yp = static_cast<const int64_t*>(yPtr) + yOff;
        if (rowMode == 3) {
          const int64_t l = xp[0], rv = yp[0];
          bool res = false;
          switch (cmpOp) {
            case SbsCmpOp::EQ: res = (l == rv); break;
            case SbsCmpOp::NE: res = (l != rv); break;
            case SbsCmpOp::GT: res = (l > rv); break;
            case SbsCmpOp::LT: res = (l < rv); break;
            case SbsCmpOp::GE: res = (l >= rv); break;
            case SbsCmpOp::LE: res = (l <= rv); break;
          }
          std::memset(zRow, static_cast<uint8_t>(res), static_cast<size_t>(innerLen));
        } else {
          const int64_t sv = (rowMode == 1) ? yp[0] : ((rowMode == 2) ? xp[0] : 0);
          sbsRunCompareInt<int64_t>(xp, yp, sv, zRow, innerLen, cmpOp, rowMode, /*allowSpin=*/(numRows == 1));
        }
      } else {
        const auto* xp = static_cast<const int32_t*>(xPtr) + xOff;
        const auto* yp = static_cast<const int32_t*>(yPtr) + yOff;
        if (rowMode == 3) {
          const int32_t l = xp[0], rv = yp[0];
          bool res = false;
          switch (cmpOp) {
            case SbsCmpOp::EQ: res = (l == rv); break;
            case SbsCmpOp::NE: res = (l != rv); break;
            case SbsCmpOp::GT: res = (l > rv); break;
            case SbsCmpOp::LT: res = (l < rv); break;
            case SbsCmpOp::GE: res = (l >= rv); break;
            case SbsCmpOp::LE: res = (l <= rv); break;
          }
          std::memset(zRow, static_cast<uint8_t>(res), static_cast<size_t>(innerLen));
        } else {
          const int32_t sv = (rowMode == 1) ? yp[0] : ((rowMode == 2) ? xp[0] : 0);
          sbsRunCompareInt<int32_t>(xp, yp, sv, zRow, innerLen, cmpOp, rowMode, /*allowSpin=*/(numRows == 1));
        }
      }
    }
  };

  if (numRows >= 2 && totalElems >= 32768) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(
        {numRows, static_cast<sd::LongType>(maxT), std::max<sd::LongType>(2, totalElems / 16384)}));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRows)* fn;
        sd::LongType numRows;
        int nTasks;
      } ctx{&runRows, numRows, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->numRows) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->numRows) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRows(0, numRows);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2"))) static void sbsReluRangeAvx2F32_(
    const float* x, float* z, sd::LongType start, sd::LongType stop) {
  const __m256 vZero = _mm256_setzero_ps();
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    const __m256 v1 = _mm256_loadu_ps(x + i + 8);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(v0, vZero, _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ)));
    _mm256_storeu_ps(z + i + 8, _mm256_blendv_ps(v1, vZero, _mm256_cmp_ps(v1, vZero, _CMP_LT_OQ)));
  }
  for (; i + 8 <= stop; i += 8) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(v0, vZero, _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ)));
  }
  for (; i < stop; ++i) {
    const float v = x[i];
    z[i] = (v < 0.0f) ? 0.0f : v;
  }
}

__attribute__((target("avx2"))) static void sbsCastBoolToF32Avx2_(
    const uint8_t* x, float* z, sd::LongType start, sd::LongType stop) {
  const __m256i vZeroI = _mm256_setzero_si256();
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vOne = _mm256_set1_ps(1.0f);
  sd::LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + i));
    const __m256i i32 = _mm256_cvtepu8_epi32(b8);
    const __m256i isZero = _mm256_cmpeq_epi32(i32, vZeroI);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(vOne, vZero, _mm256_castsi256_ps(isZero)));
  }
  for (; i < stop; ++i) z[i] = (x[i] != 0) ? 1.0f : 0.0f;
}

__attribute__((target("avx2"))) static void sbsCastI32ToF32Avx2_(
    const int32_t* x, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i))));
    _mm256_storeu_ps(z + i + 8, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 8))));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i))));
  }
  for (; i < stop; ++i) z[i] = static_cast<float>(x[i]);
}

template <bool XScalar, bool YScalar>
__attribute__((target("avx2"))) static void sbsWhereF32Avx2_(
    const uint8_t* cond, const float* x, const float* y, float xS, float yS, float* z,
    sd::LongType start, sd::LongType stop) {
  const __m256i vZeroI = _mm256_setzero_si256();
  const __m256 vXS = _mm256_set1_ps(xS);
  const __m256 vYS = _mm256_set1_ps(yS);
  sd::LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(cond + i));
    const __m256i isFalse = _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(b8), vZeroI);
    const __m256 xv = XScalar ? vXS : _mm256_loadu_ps(x + i);
    const __m256 yv = YScalar ? vYS : _mm256_loadu_ps(y + i);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(xv, yv, _mm256_castsi256_ps(isFalse)));
  }
  for (; i < stop; ++i) {
    z[i] = (cond[i] != 0) ? (XScalar ? xS : x[i]) : (YScalar ? yS : y[i]);
  }
}
#elif defined(__aarch64__)
static void sbsReluRangeNeonF32_(const float* x, float* z, sd::LongType start, sd::LongType stop) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  sd::LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    const float32x4_t v0 = vld1q_f32(x + i);
    const float32x4_t v1 = vld1q_f32(x + i + 4);
    vst1q_f32(z + i, vbslq_f32(vcltq_f32(v0, vZero), vZero, v0));
    vst1q_f32(z + i + 4, vbslq_f32(vcltq_f32(v1, vZero), vZero, v1));
  }
  for (; i + 4 <= stop; i += 4) {
    const float32x4_t v0 = vld1q_f32(x + i);
    vst1q_f32(z + i, vbslq_f32(vcltq_f32(v0, vZero), vZero, v0));
  }
  for (; i < stop; ++i) {
    const float v = x[i];
    z[i] = (v < 0.0f) ? 0.0f : v;
  }
}
#endif

static void sbsRunReluF32(const float* x, float* z, sd::LongType len) {
  if (len <= 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#endif
  auto runRange = [&](sd::LongType s, sd::LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      sbsReluRangeAvx2F32_(x, z, s, e);
      return;
    }
#elif defined(__aarch64__)
    sbsReluRangeNeonF32_(x, z, s, e);
    return;
#endif
    for (sd::LongType i = s; i < e; ++i) {
      const float v = x[i];
      z[i] = (v < 0.0f) ? 0.0f : v;
    }
  };
  if (len >= 65536) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 32768));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

static void sbsRunWhereF32(const uint8_t* cond, const float* x, const float* y, float xS, float yS, float* z,
                           sd::LongType len, bool xScalar, bool yScalar) {
  if (len <= 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#endif
  auto runRange = [&](sd::LongType s, sd::LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2 && (e - s) >= 8) {
      if (!xScalar && !yScalar) sbsWhereF32Avx2_<false, false>(cond, x, y, xS, yS, z, s, e);
      else if (xScalar && !yScalar) sbsWhereF32Avx2_<true, false>(cond, x, y, xS, yS, z, s, e);
      else if (!xScalar && yScalar) sbsWhereF32Avx2_<false, true>(cond, x, y, xS, yS, z, s, e);
      else sbsWhereF32Avx2_<true, true>(cond, x, y, xS, yS, z, s, e);
      return;
    }
#endif
    for (sd::LongType i = s; i < e; ++i) {
      z[i] = (cond[i] != 0) ? (xScalar ? xS : x[i]) : (yScalar ? yS : y[i]);
    }
  };
  if (len >= 32768) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 16384));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

template <typename SrcT, typename DstT>
static void sbsRunCastDense(const void* src, void* dst, sd::LongType len) {
  if (len <= 0) return;
  const auto* sp = static_cast<const SrcT*>(src);
  auto* dp = static_cast<DstT*>(dst);
  auto runRange = [&](sd::LongType s, sd::LongType e) {
    if constexpr (std::is_same<SrcT, DstT>::value) {
      std::memcpy(dp + s, sp + s, static_cast<size_t>(e - s) * sizeof(DstT));
      return;
    }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if constexpr (std::is_same<SrcT, uint8_t>::value && std::is_same<DstT, float>::value) {
      static const bool useAvx2 = __builtin_cpu_supports("avx2");
      if (useAvx2 && (e - s) >= 8) {
        sbsCastBoolToF32Avx2_(sp, dp, s, e);
        return;
      }
    } else if constexpr (std::is_same<SrcT, int32_t>::value && std::is_same<DstT, float>::value) {
      static const bool useAvx2 = __builtin_cpu_supports("avx2");
      if (useAvx2 && (e - s) >= 8) {
        sbsCastI32ToF32Avx2_(sp, dp, s, e);
        return;
      }
    }
#endif
    if constexpr (std::is_same<DstT, uint8_t>::value) {
      for (sd::LongType i = s; i < e; ++i) dp[i] = (sp[i] != static_cast<SrcT>(0)) ? 1u : 0u;
    } else if constexpr (std::is_same<SrcT, uint8_t>::value) {
      for (sd::LongType i = s; i < e; ++i) dp[i] = (sp[i] != 0u) ? static_cast<DstT>(1) : static_cast<DstT>(0);
    } else {
      for (sd::LongType i = s; i < e; ++i) dp[i] = static_cast<DstT>(sp[i]);
    }
  };
  if (len >= 32768) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 16384));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

enum class SbsAdd3ScaleMode : uint8_t { NONE = 0, MUL = 1, DIV = 2 };

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <SbsAdd3ScaleMode Mode, bool ApplyLeaky>
static SD_INLINE __attribute__((target("avx2"))) __m256 sbsAdd3FinishAvx2(
    __m256 s, __m256 vScale, __m256 vZero, __m256 vAlpha) {
  if constexpr (Mode == SbsAdd3ScaleMode::MUL) {
    s = _mm256_mul_ps(s, vScale);
  } else if constexpr (Mode == SbsAdd3ScaleMode::DIV) {
    s = _mm256_div_ps(s, vScale);
  }
  if constexpr (ApplyLeaky) {
    s = _mm256_blendv_ps(s, _mm256_mul_ps(s, vAlpha), _mm256_cmp_ps(s, vZero, _CMP_LT_OQ));
  }
  return s;
}

template <SbsAdd3ScaleMode Mode, bool ApplyLeaky>
__attribute__((target("avx2"))) static void sbsAdd3RangeAvx2Kernel(
    const float* a, const float* b, const float* c, float* z,
    sd::LongType start, sd::LongType stop, float scale, float leakyAlpha) {
  const __m256 vScale = _mm256_set1_ps(scale);
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vAlpha = _mm256_set1_ps(leakyAlpha);
  sd::LongType i = start;
  for (; i + 32 <= stop; i += 32) {
    const __m256 s0 = sbsAdd3FinishAvx2<Mode, ApplyLeaky>(
        _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)), _mm256_loadu_ps(c + i)),
        vScale, vZero, vAlpha);
    const __m256 s1 = sbsAdd3FinishAvx2<Mode, ApplyLeaky>(
        _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)), _mm256_loadu_ps(c + i + 8)),
        vScale, vZero, vAlpha);
    const __m256 s2 = sbsAdd3FinishAvx2<Mode, ApplyLeaky>(
        _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)), _mm256_loadu_ps(c + i + 16)),
        vScale, vZero, vAlpha);
    const __m256 s3 = sbsAdd3FinishAvx2<Mode, ApplyLeaky>(
        _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)), _mm256_loadu_ps(c + i + 24)),
        vScale, vZero, vAlpha);
    _mm256_storeu_ps(z + i, s0);
    _mm256_storeu_ps(z + i + 8, s1);
    _mm256_storeu_ps(z + i + 16, s2);
    _mm256_storeu_ps(z + i + 24, s3);
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, sbsAdd3FinishAvx2<Mode, ApplyLeaky>(
        _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)), _mm256_loadu_ps(c + i)),
        vScale, vZero, vAlpha));
  }
  for (; i < stop; ++i) {
    float v = (a[i] + b[i]) + c[i];
    if constexpr (Mode == SbsAdd3ScaleMode::MUL) v *= scale;
    else if constexpr (Mode == SbsAdd3ScaleMode::DIV) v /= scale;
    if constexpr (ApplyLeaky) v = (v < 0.0f) ? (v * leakyAlpha) : v;
    z[i] = v;
  }
}

static void sbsAdd3RangeAvx2(
    const float* a, const float* b, const float* c, float* z,
    sd::LongType start, sd::LongType stop, SbsAdd3ScaleMode scaleMode, float scale,
    bool applyLeakyRelu, float leakyAlpha) {
  if (!applyLeakyRelu) {
    if (scaleMode == SbsAdd3ScaleMode::NONE) sbsAdd3RangeAvx2Kernel<SbsAdd3ScaleMode::NONE, false>(a, b, c, z, start, stop, scale, leakyAlpha);
    else if (scaleMode == SbsAdd3ScaleMode::MUL) sbsAdd3RangeAvx2Kernel<SbsAdd3ScaleMode::MUL, false>(a, b, c, z, start, stop, scale, leakyAlpha);
    else sbsAdd3RangeAvx2Kernel<SbsAdd3ScaleMode::DIV, false>(a, b, c, z, start, stop, scale, leakyAlpha);
  } else {
    if (scaleMode == SbsAdd3ScaleMode::NONE) sbsAdd3RangeAvx2Kernel<SbsAdd3ScaleMode::NONE, true>(a, b, c, z, start, stop, scale, leakyAlpha);
    else if (scaleMode == SbsAdd3ScaleMode::MUL) sbsAdd3RangeAvx2Kernel<SbsAdd3ScaleMode::MUL, true>(a, b, c, z, start, stop, scale, leakyAlpha);
    else sbsAdd3RangeAvx2Kernel<SbsAdd3ScaleMode::DIV, true>(a, b, c, z, start, stop, scale, leakyAlpha);
  }
}
#elif defined(__aarch64__)
template <SbsAdd3ScaleMode Mode, bool ApplyLeaky>
static void sbsAdd3RangeNeonKernel(
    const float* a, const float* b, const float* c, float* z,
    sd::LongType start, sd::LongType stop, float scale, float leakyAlpha) {
  const float32x4_t vScale = vdupq_n_f32(scale);
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vAlpha = vdupq_n_f32(leakyAlpha);
  auto finishVec = [&](float32x4_t s) -> float32x4_t {
    if constexpr (Mode == SbsAdd3ScaleMode::MUL) {
      s = vmulq_f32(s, vScale);
    } else if constexpr (Mode == SbsAdd3ScaleMode::DIV) {
      s = vdivq_f32(s, vScale);
    }
    if constexpr (ApplyLeaky) {
      s = vbslq_f32(vcltq_f32(s, vZero), vmulq_f32(s, vAlpha), s);
    }
    return s;
  };
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    vst1q_f32(z + i, finishVec(vaddq_f32(vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)), vld1q_f32(c + i))));
    vst1q_f32(z + i + 4, finishVec(vaddq_f32(vaddq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)), vld1q_f32(c + i + 4))));
    vst1q_f32(z + i + 8, finishVec(vaddq_f32(vaddq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)), vld1q_f32(c + i + 8))));
    vst1q_f32(z + i + 12, finishVec(vaddq_f32(vaddq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)), vld1q_f32(c + i + 12))));
  }
  for (; i + 4 <= stop; i += 4) {
    vst1q_f32(z + i, finishVec(vaddq_f32(vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)), vld1q_f32(c + i))));
  }
  for (; i < stop; ++i) {
    float v = (a[i] + b[i]) + c[i];
    if constexpr (Mode == SbsAdd3ScaleMode::MUL) v *= scale;
    else if constexpr (Mode == SbsAdd3ScaleMode::DIV) v /= scale;
    if constexpr (ApplyLeaky) v = (v < 0.0f) ? (v * leakyAlpha) : v;
    z[i] = v;
  }
}

static void sbsAdd3RangeNeon(
    const float* a, const float* b, const float* c, float* z,
    sd::LongType start, sd::LongType stop, SbsAdd3ScaleMode scaleMode, float scale,
    bool applyLeakyRelu, float leakyAlpha) {
  if (!applyLeakyRelu) {
    if (scaleMode == SbsAdd3ScaleMode::NONE) sbsAdd3RangeNeonKernel<SbsAdd3ScaleMode::NONE, false>(a, b, c, z, start, stop, scale, leakyAlpha);
    else if (scaleMode == SbsAdd3ScaleMode::MUL) sbsAdd3RangeNeonKernel<SbsAdd3ScaleMode::MUL, false>(a, b, c, z, start, stop, scale, leakyAlpha);
    else sbsAdd3RangeNeonKernel<SbsAdd3ScaleMode::DIV, false>(a, b, c, z, start, stop, scale, leakyAlpha);
  } else {
    if (scaleMode == SbsAdd3ScaleMode::NONE) sbsAdd3RangeNeonKernel<SbsAdd3ScaleMode::NONE, true>(a, b, c, z, start, stop, scale, leakyAlpha);
    else if (scaleMode == SbsAdd3ScaleMode::MUL) sbsAdd3RangeNeonKernel<SbsAdd3ScaleMode::MUL, true>(a, b, c, z, start, stop, scale, leakyAlpha);
    else sbsAdd3RangeNeonKernel<SbsAdd3ScaleMode::DIV, true>(a, b, c, z, start, stop, scale, leakyAlpha);
  }
}
#endif

static void sbsRunAdd3F32(const float* a, const float* b, const float* c, float* z,
                          sd::LongType len, SbsAdd3ScaleMode scaleMode, float scale,
                          bool applyLeakyRelu = false, float leakyAlpha = 0.0f) {
  if (len <= 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
#else
  constexpr bool useAvx2 = false;
#endif
  auto runRange = [&](sd::LongType s, sd::LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      sbsAdd3RangeAvx2(a, b, c, z, s, e, scaleMode, scale, applyLeakyRelu, leakyAlpha);
      return;
    }
#elif defined(__aarch64__)
    sbsAdd3RangeNeon(a, b, c, z, s, e, scaleMode, scale, applyLeakyRelu, leakyAlpha);
    return;
#endif
    if (!applyLeakyRelu) {
      if (scaleMode == SbsAdd3ScaleMode::NONE) {
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = (a[i] + b[i]) + c[i];
      } else if (scaleMode == SbsAdd3ScaleMode::MUL) {
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = ((a[i] + b[i]) + c[i]) * scale;
      } else {
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = ((a[i] + b[i]) + c[i]) / scale;
      }
    } else {
      if (scaleMode == SbsAdd3ScaleMode::NONE) {
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) {
          float v = (a[i] + b[i]) + c[i];
          z[i] = (v < 0.0f) ? (v * leakyAlpha) : v;
        }
      } else if (scaleMode == SbsAdd3ScaleMode::MUL) {
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) {
          float v = ((a[i] + b[i]) + c[i]) * scale;
          z[i] = (v < 0.0f) ? (v * leakyAlpha) : v;
        }
      } else {
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) {
          float v = ((a[i] + b[i]) + c[i]) / scale;
          z[i] = (v < 0.0f) ? (v * leakyAlpha) : v;
        }
      }
    }
  };
  if (len >= 65536) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 32768));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* ct = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * ct->len) / ct->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * ct->len) / ct->nTasks;
        if (s < e) (*ct->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

enum class SbsScalarBinOp : uint8_t { ADD = 0, SUB = 1, MUL = 2, DIV = 3, RSUB = 4, RDIV = 5 };

static void sbsRunScalarBinOpF32(const float* x, float scalar, float* z, sd::LongType len, SbsScalarBinOp op) {
  if (len <= 0) return;
  auto runRange = [&](sd::LongType s, sd::LongType e) {
    switch (op) {
      case SbsScalarBinOp::ADD:
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = x[i] + scalar;
        break;
      case SbsScalarBinOp::SUB:
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = x[i] - scalar;
        break;
      case SbsScalarBinOp::MUL:
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = x[i] * scalar;
        break;
      case SbsScalarBinOp::DIV:
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = x[i] / scalar;
        break;
      case SbsScalarBinOp::RSUB:
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = scalar - x[i];
        break;
      case SbsScalarBinOp::RDIV:
        PRAGMA_OMP_SIMD
        for (sd::LongType i = s; i < e; ++i) z[i] = scalar / x[i];
        break;
    }
  };
  if (len >= 65536) {
    const int maxT = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
    const int nTasks = static_cast<int>(std::min<sd::LongType>(maxT, len / 32768));
    if (nTasks >= 2) {
      struct Ctx {
        decltype(runRange)* fn;
        sd::LongType len;
        int nTasks;
      } ctx{&runRange, len, nTasks};
      auto task = [](int tid, void* raw) {
        const auto* c = static_cast<const Ctx*>(raw);
        const sd::LongType s = (static_cast<sd::LongType>(tid) * c->len) / c->nTasks;
        const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->len) / c->nTasks;
        if (s < e) (*c->fn)(s, e);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nTasks, task, &ctx)) return;
    }
  }
  runRange(0, len);
}

}  // namespace
#endif

// GraphSegment static methods (moved from header to avoid Environment.h in NativeDynamicShapePlan.h)
int GraphSegment::maxOomRetries() { return sd::Environment::getInstance().dspCaptureOomMaxRetries(); }
int GraphSegment::retryInterval() { return sd::Environment::getInstance().dspCaptureOomRetryInterval(); }

// Include compiled graph backend implementations conditionally
#include <config.h>
#if !defined(SD_VULKAN)
#if HAVE_ONEDNN
#include <graph/cpu/OneDnnGraphBackend.h>
#endif
#if HAVE_ARMCOMPUTE
#include <graph/cpu/AclGraphBackend.h>
#endif
#if HAVE_MLIR
#include <graph/cpu/MlirCpuGraphBackend.h>
#if defined(__ANDROID__) || (defined(__linux__) && defined(__aarch64__))
#include <graph/cpu/ArmHybridGraphBackend.h>
#endif
#endif
#if HAVE_NNAPI
#include <graph/cpu/NnapiGraphBackend.h>
#endif
#if HAVE_MLX
#include <graph/cpu/MlxGraphBackend.h>
#endif
#if HAVE_OPENVINO
#include <graph/cpu/OpenVinoGraphBackend.h>
#endif
#ifdef SD_TPU
#include <graph/tpu/TpuGraphBackend.h>
#endif
#ifdef HAVE_HEXAGON_MLIR
#include <graph/hexagon/HexagonGraphBackend.h>
#endif
#endif
// TritonGraphBackend::setOrderedRangeExecutor/clearOrderedRangeExecutor and
// GraphBackend::NativeSlotExecutor are needed below (ADR-0144 data-dependent-
// extent dispatch, see executeSegmentWithSpecificBackend) to install the same
// ordered-range gap executor segDispatchCaptureOrDirect installs for its own
// Triton capture/direct dispatch (NativeDynamicShapePlan_gpubackend.cu).
#if defined(SD_CUDA) && HAVE_TRITON
#include <graph/gpu/TritonGraphBackend.h>
#endif
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
#include <graph/vulkan/VulkanGraphBackend.h>
#endif
namespace sd {
#if !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
namespace detail {
bool tryCpuOnnxMhaInPlaceDecode(NDArray* query, NDArray* key, NDArray* value,
                                NDArray* pastKey, NDArray* pastValue,
                                NDArray* output, NDArray* attnBias,
                                const void* cachePosPtr,
                                LongType numHeads, LongType numKvHeads,
                                LongType headDim, LongType valueDim,
                                double scale);
}  // namespace detail
#endif
namespace graph {

void resetBuildSegmentsLiveMemoEntries();

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
namespace {
struct CpuSbsReusePool {
  static constexpr size_t kMinBytes = 16ULL * 1024ULL;
  static constexpr size_t kMaxArrays = 256;
#if defined(__aarch64__)
  static constexpr size_t kMaxBytes = 64ULL * 1024ULL * 1024ULL;
#else
  static constexpr size_t kMaxBytes = 128ULL * 1024ULL * 1024ULL;
#endif
  std::vector<NDArray*> arrays;
  std::vector<uint64_t> lastUseSeqs;
  uint64_t putSeq = 0;
  size_t totalBytes = 0;
  size_t hits = 0;
  size_t misses = 0;
  size_t puts = 0;
  size_t evictions = 0;
  size_t maxCount = 0;
  size_t maxBytes = 0;

  void put(NDArray* arr) {
    if (arr == nullptr) return;
    if (!arr->isView() && arr->ownsDataBuffer() &&
        arr->dataBuffer() != nullptr && arr->dataBuffer()->isValid() && !arr->isEmpty() &&
        !DataTypeUtils::isS(arr->dataType()) && arr->offset() == 0) {
      const size_t bytes = arr->dataBuffer()->getLenInBytes();
      if (bytes >= kMinBytes && bytes <= kMaxBytes) {
        while (!arrays.empty() && (arrays.size() >= kMaxArrays || totalBytes + bytes > kMaxBytes)) {
          // Evict true LRU entry via O(1) swap-with-back instead of arrays.front()
          // (take() swaps back into matchIdx, so index 0 is not oldest).
          size_t lruIdx = 0;
          uint64_t minSeq = lastUseSeqs[0];
          for (size_t i = 1; i < lastUseSeqs.size(); ++i) {
            if (lastUseSeqs[i] < minSeq) {
              minSeq = lastUseSeqs[i];
              lruIdx = i;
            }
          }
          NDArray* victim = arrays[lruIdx];
          if (victim != nullptr && victim->dataBuffer() != nullptr && victim->dataBuffer()->isValid()) {
            totalBytes -= victim->dataBuffer()->getLenInBytes();
          }
          delete victim;
          arrays[lruIdx] = arrays.back();
          arrays.pop_back();
          lastUseSeqs[lruIdx] = lastUseSeqs.back();
          lastUseSeqs.pop_back();
          ++evictions;
        }
        arrays.push_back(arr);
        lastUseSeqs.push_back(++putSeq);
        totalBytes += bytes;
        ++puts;
        if (arrays.size() > maxCount) maxCount = arrays.size();
        if (totalBytes > maxBytes) maxBytes = totalBytes;
        return;
      }
    }
    delete arr;
  }

  NDArray* take(const LongType* wantShape, DataType dt, bool zeroMemory) {
    // Never install a shapeInfo carrying ARRAY_IS_VIEW onto an owning pooled NDArray:
    // NDArray::~NDArray() skips `delete _buffer` when ArrayOptions::isView(_shapeInfo) is set,
    // which would permanently leak the pooled DataBuffer.
    if (wantShape == nullptr || ArrayOptions::isView(wantShape)) return nullptr;
    const LongType wantLen = shape::length(wantShape);
    if (wantLen <= 0) return nullptr;
    const size_t elemSize = DataTypeUtils::sizeOf(dt);
    if (elemSize == 0) return nullptr;
    const size_t wantBytes = static_cast<size_t>(wantLen) * elemSize;
    if (wantBytes < kMinBytes) return nullptr;
    if (arrays.empty()) {
      ++misses;
      return nullptr;
    }
    // Pass 1 (LIFO): exact shapeInfo match first (hottest cache lines, zero metadata mutation),
    // else exact byte-size match, else best-fit within 2x capacity.
    // For large audio/vocoder tensors (>= 512 KB), if no <= 2x buffer is available, allow a
    // secondary best-fit up to max(8x, 32 MB) so shorter/medium TTS sentences reuse already-warm
    // multi-MB buffers instead of mmap-ing a separate set and munmap-evicting the large set.
    size_t matchIdx = arrays.size();
    bool exactShape = false;
    bool exactBytes = false;
    size_t bestFitIdx = arrays.size();
    size_t bestFitBytes = 0;
    size_t largeFallbackIdx = arrays.size();
    size_t largeFallbackBytes = 0;
    const size_t maxFitBytes = wantBytes <= (SIZE_MAX / 2) ? (wantBytes * 2) : SIZE_MAX;
    const bool allowLargeFallback = (wantBytes >= 512ULL * 1024ULL);
    const size_t maxLargeFallbackBytes =
        allowLargeFallback
            ? std::max<size_t>(wantBytes <= (SIZE_MAX / 8) ? (wantBytes * 8) : SIZE_MAX, 32ULL * 1024ULL * 1024ULL)
            : 0;
    for (size_t idx = arrays.size(); idx > 0; --idx) {
      NDArray* cand = arrays[idx - 1];
      if (cand == nullptr || cand->dataType() != dt) continue;
      auto* db = cand->dataBuffer();
      if (db == nullptr || !db->isValid()) continue;
      const size_t candBytes = db->getLenInBytes();
      if (candBytes < wantBytes) continue;
      if (shape::equalsStrict(cand->shapeInfo(), wantShape)) {
        matchIdx = idx - 1;
        exactShape = true;
        break;
      }
      if (!exactBytes && candBytes == wantBytes) {
        matchIdx = idx - 1;
        exactBytes = true;
      } else if (!exactBytes && candBytes <= maxFitBytes &&
                 (bestFitIdx == arrays.size() || candBytes < bestFitBytes)) {
        bestFitIdx = idx - 1;
        bestFitBytes = candBytes;
      } else if (!exactBytes && allowLargeFallback && candBytes <= maxLargeFallbackBytes &&
                 (largeFallbackIdx == arrays.size() || candBytes < largeFallbackBytes)) {
        largeFallbackIdx = idx - 1;
        largeFallbackBytes = candBytes;
      }
    }
    if (matchIdx == arrays.size()) {
      if (bestFitIdx < arrays.size()) matchIdx = bestFitIdx;
      else if (largeFallbackIdx < arrays.size()) matchIdx = largeFallbackIdx;
    }
    if (matchIdx < arrays.size()) {
      NDArray* cand = arrays[matchIdx];
      totalBytes -= cand->dataBuffer()->getLenInBytes();
      arrays[matchIdx] = arrays.back();
      arrays.pop_back();
      lastUseSeqs[matchIdx] = lastUseSeqs.back();
      lastUseSeqs.pop_back();
      if (!exactShape) {
        cand->setShapeInfo(const_cast<LongType*>(wantShape));
      }
      if (zeroMemory && cand->buffer() != nullptr) {
        std::memset(cand->buffer(), 0, wantBytes);
      }
      ++hits;
      return cand;
    }
    ++misses;
    return nullptr;
  }

  void clear() {
    for (NDArray* arr : arrays) delete arr;
    arrays.clear();
    lastUseSeqs.clear();
    totalBytes = 0;
  }

  ~CpuSbsReusePool() { clear(); }
};

thread_local CpuSbsReusePool* tlCpuSbsReusePool = nullptr;
thread_local CpuSbsReusePool tlCpuPlanReusePool;
thread_local int tlCpuPlanPoolDepth = 0;

struct CpuReclaimPlanCache {
  const NativeDynamicShapePlan* planPtr = nullptr;
  const NativeSlot* slotsPtr = nullptr;
  int numSlots = 0;
  int totalOutputSlots = 0;
  const int* reqPtr = nullptr;
  int numReq = 0;
  const GraphSegment* segmentsPtr = nullptr;
  size_t numSegments = 0;
  uint64_t segmentsSig = 0;
  int execMode = -1;
  bool isFirstExec = false;
  bool colorMapApplied = false;
  size_t maxAllocCount = 0;
  int frozenConstCount = 0;
  std::vector<int> cpuLastUse;
  std::vector<int> slotProducer;
  std::vector<int> expiringHead;
  std::vector<int> expiringNext;
  std::vector<int> slotCtxUserOffsets;
  std::vector<int> slotCtxUsers;
};

struct CpuExecReclaimState {
  const NativeDynamicShapePlan* planPtr = nullptr;
  int execCount = -1;
  bool initialized = false;
  std::unordered_set<DataBuffer*> pinnedBuffers;
  std::vector<int> expiredDynamicSlots;
  std::vector<int> pendingPostSegmentExpire;
  std::vector<uint8_t> slotDynState;  // 0=untracked, 1=live, 2=expired, 3=post_seg_expire, 4=waiting_on_live_buf
  std::vector<DataBuffer*> slotTrackedBuf;
  std::unordered_map<DataBuffer*, int> liveBufRefCount;
  std::unordered_map<DataBuffer*, std::vector<int>> waitingOnLiveBuf;
  size_t lastDeferredCount = 0;
  int lastReclaimSyncedStep = -1;

  void reset() {
    planPtr = nullptr;
    execCount = -1;
    initialized = false;
    pinnedBuffers.clear();
    expiredDynamicSlots.clear();
    pendingPostSegmentExpire.clear();
    slotDynState.clear();
    slotTrackedBuf.clear();
    liveBufRefCount.clear();
    waitingOnLiveBuf.clear();
    lastDeferredCount = 0;
    lastReclaimSyncedStep = -1;
  }

  inline bool isBufLive(DataBuffer* db) const {
    if (db == nullptr) return false;
    auto it = liveBufRefCount.find(db);
    return it != liveBufRefCount.end() && it->second > 0;
  }

  inline void markSlotLive(int si, DataBuffer* db, bool isPostSeg) {
    slotDynState[si] = isPostSeg ? 3 : 1;
    slotTrackedBuf[si] = db;
    if (db != nullptr) {
      ++liveBufRefCount[db];
    }
  }

  inline void unmarkSlotLive(int si) {
    DataBuffer* oldDb = slotTrackedBuf[si];
    if (oldDb == nullptr) return;
    slotTrackedBuf[si] = nullptr;
    auto it = liveBufRefCount.find(oldDb);
    if (it != liveBufRefCount.end()) {
      if (--(it->second) <= 0) {
        liveBufRefCount.erase(it);
        auto wit = waitingOnLiveBuf.find(oldDb);
        if (wit != waitingOnLiveBuf.end()) {
          for (int wsi : wit->second) {
            if (wsi >= 0 && wsi < static_cast<int>(slotDynState.size()) && slotDynState[wsi] == 4) {
              slotDynState[wsi] = 2;
              expiredDynamicSlots.push_back(wsi);
            }
          }
          waitingOnLiveBuf.erase(wit);
        }
      }
    }
  }

  inline void markSlotExpired(int si) {
    if (slotTrackedBuf[si] != nullptr) {
      unmarkSlotLive(si);
    }
    slotDynState[si] = 2;
    expiredDynamicSlots.push_back(si);
  }
};

thread_local CpuReclaimPlanCache tlCpuReclaimPlanCache;
thread_local CpuExecReclaimState tlCpuExecReclaimState;

struct CpuSbsReusePoolGuard {
  CpuSbsReusePool localPool;
  CpuSbsReusePool* prev = nullptr;
  bool active = false;
  bool ownsLocalPool = false;

  explicit CpuSbsReusePoolGuard(bool enable) : active(enable) {
    if (active) {
      if (tlCpuSbsReusePool == nullptr) {
        prev = tlCpuSbsReusePool;
        tlCpuSbsReusePool = &localPool;
        ownsLocalPool = true;
      }
    }
  }
  CpuSbsReusePool* pool() { return tlCpuSbsReusePool != nullptr ? tlCpuSbsReusePool : &localPool; }
  ~CpuSbsReusePoolGuard() {
    if (active && ownsLocalPool) {
      if (DSP_DIAG_ENABLED(TIMING) && (localPool.puts > 0 || localPool.hits > 0 || localPool.misses > 0)) {
        DSP_DIAG(TIMING,
                 "cpu_sbs_pool_stats hits=%zu misses=%zu puts=%zu evictions=%zu maxCount=%zu maxMB=%.1f",
                 localPool.hits, localPool.misses, localPool.puts, localPool.evictions, localPool.maxCount,
                 static_cast<double>(localPool.maxBytes) / (1024.0 * 1024.0));
      }
      tlCpuSbsReusePool = prev;
      localPool.clear();
    }
  }
};

void retireCpuExpiredSlotsImpl(
    int cappedStep,
    const std::vector<int>& cpuLastUse,
    const std::vector<int>& slotCtxUserOffsets,
    const std::vector<int>& slotCtxUsers,
    const std::unordered_set<DataBuffer*>& protectedWeightBuffers,
    const std::vector<NDArray*>& deferredSlotDeletes,
    NDArray** outputSlots,
    SlotBufferInfo* slotOwnership,
    Context** contextPool,
    std::unordered_set<NDArray*>& planOwnedArrays,
    CpuExecReclaimState& execState,
    CpuSbsReusePool* reusePool,
    const char* diagTag) {
  if (deferredSlotDeletes.size() != execState.lastDeferredCount) {
    for (size_t di = execState.lastDeferredCount; di < deferredSlotDeletes.size(); ++di) {
      NDArray* arr = deferredSlotDeletes[di];
      if (arr != nullptr && arr->dataBuffer() != nullptr) execState.pinnedBuffers.insert(arr->dataBuffer());
    }
    execState.lastDeferredCount = deferredSlotDeletes.size();
  }
  if (execState.expiredDynamicSlots.empty()) return;

  thread_local std::vector<int> retireSlots;
  thread_local std::vector<NDArray*> retiringVec;
  thread_local std::vector<NDArray*> borrowers;
  thread_local std::vector<NDArray*> owners;
  retireSlots.clear();
  retiringVec.clear();
  borrowers.clear();
  owners.clear();

  // O(1)-amortized retirement: drain expiredDynamicSlots in one pass. Any expired slot whose
  // DataBuffer* is still held by a live or post-segment-pending dynamic slot moves into
  // waitingOnLiveBuf[db] (state 4) and is woken strictly when liveBufRefCount[db] drops to 0.
  for (int si : execState.expiredDynamicSlots) {
    if (execState.slotDynState[si] != 2) continue;
    NDArray* arr = outputSlots[si];
    if (arr == nullptr) {
      execState.slotDynState[si] = 0;
      continue;
    }
    DataBuffer* db = arr->dataBuffer();
    if (db == nullptr || protectedWeightBuffers.count(db) != 0 || execState.pinnedBuffers.count(db) != 0) {
      execState.slotDynState[si] = 0;
      continue;
    }
    if (execState.isBufLive(db)) {
      execState.slotDynState[si] = 4;
      execState.waitingOnLiveBuf[db].push_back(si);
      continue;
    }
    retireSlots.push_back(si);
    execState.slotDynState[si] = 0;
  }
  execState.expiredDynamicSlots.clear();

  if (retireSlots.empty()) return;

  for (int si : retireSlots) {
    NDArray* arr = outputSlots[si];
    if (arr != nullptr && planOwnedArrays.count(arr) != 0) {
      bool dup = false;
      for (NDArray* seen : retiringVec) {
        if (seen == arr) { dup = true; break; }
      }
      if (!dup) {
        const bool owner = arr->ownsDataBuffer() && !ArrayOptions::isView(arr->shapeInfo());
        if (!owner || arr->dataBuffer()->isValid()) {
          retiringVec.push_back(arr);
          (owner ? owners : borrowers).push_back(arr);
        }
      }
    }
  }
  if (retiringVec.empty()) return;

  auto retiringContains = [&](NDArray* p) -> bool {
    if (p == nullptr) return false;
    for (NDArray* r : retiringVec) {
      if (r == p) return true;
    }
    return false;
  };
  for (int si : retireSlots) {
    if (retiringContains(outputSlots[si])) {
      outputSlots[si] = nullptr;
      if (slotOwnership != nullptr) slotOwnership[si].reset();
      if (contextPool != nullptr) {
        const int beg = slotCtxUserOffsets[static_cast<size_t>(si)];
        const int end = slotCtxUserOffsets[static_cast<size_t>(si) + 1];
        for (int u = beg; u < end; ++u) {
          const int s = slotCtxUsers[static_cast<size_t>(u)];
          if (contextPool[s] == nullptr) continue;
          for (auto*& arr : contextPool[s]->fastpath_in())
            if (retiringContains(arr)) arr = nullptr;
          for (auto*& arr : contextPool[s]->fastpath_out())
            if (retiringContains(arr)) arr = nullptr;
        }
      }
    }
  }
  for (NDArray* arr : retiringVec) planOwnedArrays.erase(arr);
  for (NDArray* arr : borrowers) delete arr;
  for (NDArray* arr : owners) {
    if (reusePool != nullptr) reusePool->put(arr);
    else delete arr;
  }
  DSP_DIAG(MEMORY, "%s: step=%d wrappers=%zu", diagTag, cappedStep, retiringVec.size());
}
}  // namespace

void beginCpuPlanExecutionReusePool() {
  if (tlCpuPlanPoolDepth++ == 0) {
    // Keep warm physical pages pooled across consecutive plan executions on this thread
    // (bounded by CpuSbsReusePool::kMaxBytes = 64 MB) to eliminate ~15k mmap/munmap
    // zero-page faults per dynamic-length TTS sentence. Cleared on plan teardown via
    // clearCpuPlanExecutionReusePool().
    tlCpuPlanReusePool.hits = 0;
    tlCpuPlanReusePool.misses = 0;
    tlCpuPlanReusePool.puts = 0;
    tlCpuPlanReusePool.evictions = 0;
    tlCpuPlanReusePool.maxCount = tlCpuPlanReusePool.arrays.size();
    tlCpuPlanReusePool.maxBytes = tlCpuPlanReusePool.totalBytes;
    tlCpuSbsReusePool = &tlCpuPlanReusePool;
    tlCpuExecReclaimState.reset();
  }
}

void endCpuPlanExecutionReusePool() {
  if (tlCpuPlanPoolDepth <= 0) return;
  if (--tlCpuPlanPoolDepth == 0) {
    if (DSP_DIAG_ENABLED(TIMING) &&
        (tlCpuPlanReusePool.puts > 0 || tlCpuPlanReusePool.hits > 0 || tlCpuPlanReusePool.misses > 0)) {
      DSP_DIAG(TIMING,
               "cpu_sbs_pool_stats hits=%zu misses=%zu puts=%zu evictions=%zu maxCount=%zu maxMB=%.1f",
               tlCpuPlanReusePool.hits, tlCpuPlanReusePool.misses, tlCpuPlanReusePool.puts,
               tlCpuPlanReusePool.evictions, tlCpuPlanReusePool.maxCount,
               static_cast<double>(tlCpuPlanReusePool.maxBytes) / (1024.0 * 1024.0));
    }
    tlCpuSbsReusePool = nullptr;
    tlCpuExecReclaimState.reset();
  }
}

void clearCpuPlanExecutionReusePool() {
  if (tlCpuPlanPoolDepth == 0) {
    tlCpuPlanReusePool.clear();
    tlCpuExecReclaimState.reset();
  }
}

bool isCpuSbsReusePoolActive() { return tlCpuSbsReusePool != nullptr; }

NDArray* takeFromCpuSbsReusePool(const LongType* wantShape, DataType dt, bool zeroMemory) {
  return tlCpuSbsReusePool != nullptr ? tlCpuSbsReusePool->take(wantShape, dt, zeroMemory) : nullptr;
}
#endif

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
static bool tryExecuteCpuInlineViewOrMetaSlot(
    NativeDynamicShapePlan* plan,
    NativeSlot* slots,
    NDArray** outputSlots,
    int totalOutputSlots,
    SlotBufferInfo* slotOwnership,
    Context** contextPool,
    const std::unordered_set<DataBuffer*>& protectedWeightBuffers,
    std::vector<uint32_t>& dirtySlotGenerations,
    uint32_t currentDirtyGeneration,
    NDArray** externalArrays,
    int numExt,
    int targetSlotIdx,
    bool updateOwnershipNow) {
  NativeSlot& slot = slots[targetSlotIdx];
  if (slot.wiring.numOutputs != 1 || slot.ident.opName.empty() || slot.isInPlaceFused()) {
    return false;
  }
  if (slot.hasDynamicOutputSize() &&
      slot.ident.opName != "strided_slice" && slot.ident.opName != "create" &&
      slot.ident.opName != "reshape" && slot.ident.opName != "reshape_no_copy" &&
      slot.ident.opName != "range") {
    return false;
  }
  const int outSi = slot.wiring.outputSlotIndices[0];
  if (outSi < 0 || outSi >= totalOutputSlots) return false;

  auto resolveInput = [&](int inputOrdinal) -> NDArray* {
    if (inputOrdinal < 0 || inputOrdinal >= slot.wiring.numInputs || slot.wiring.inputSourceIndices == nullptr) {
      return nullptr;
    }
    const int src = slot.wiring.inputSourceIndices[inputOrdinal];
    return (src < 0)
        ? ((-(src + 1) < numExt) ? externalArrays[-(src + 1)] : nullptr)
        : ((src < totalOutputSlots) ? outputSlots[src] : nullptr);
  };

  auto readScalarInt = [](NDArray* arr, LongType& outVal) -> bool {
    if (arr == nullptr || arr->isEmpty() || arr->lengthOf() != 1 || arr->buffer() == nullptr) return false;
    const DataType dt = arr->dataType();
    if (dt == DataType::INT64) {
      outVal = *arr->bufferAsT<LongType>();
      return true;
    }
    if (dt == DataType::INT32) {
      outVal = static_cast<LongType>(*arr->bufferAsT<int32_t>());
      return true;
    }
    return false;
  };

  auto readSmallIntVec = [](NDArray* arr, LongType* dst, int maxN, int& outN) -> bool {
    if (arr == nullptr || arr->isEmpty() || arr->buffer() == nullptr || arr->rankOf() > 1) return false;
    const LongType len = arr->lengthOf();
    if (len <= 0 || len > maxN) return false;
    if (arr->rankOf() == 1 && len > 1 && arr->strideAt(0) != 1) return false;
    const DataType dt = arr->dataType();
    if (dt == DataType::INT64) {
      const LongType* p = arr->bufferAsT<LongType>();
      for (LongType i = 0; i < len; ++i) dst[i] = p[i];
      outN = static_cast<int>(len);
      return true;
    }
    if (dt == DataType::INT32) {
      const int32_t* p = arr->bufferAsT<int32_t>();
      for (LongType i = 0; i < len; ++i) dst[i] = static_cast<LongType>(p[i]);
      outN = static_cast<int>(len);
      return true;
    }
    return false;
  };

  auto installViewOutput = [&](NDArray* in0, int in0Src, int vRank, const LongType* vDims,
                               const LongType* vStrides, char order, bool denseC,
                               LongType relOffset) -> bool {
    if (in0 == nullptr || in0->isEmpty() || in0->dataBuffer() == nullptr ||
        !in0->dataBuffer()->isValid() || in0->dataBuffer()->primary() == nullptr ||
        DataTypeUtils::isS(in0->dataType()) ||
        vRank < 0 || vRank > SD_MAX_RANK) {
      return false;
    }
    const DataType dt = in0->dataType();
    const LongType absOffset = in0->offset() + relOffset;
    if (absOffset < 0) return false;
    LongType outLen = 1;
    LongType maxDelta = 0;
    for (int d = 0; d < vRank; ++d) {
      if (vDims[d] <= 0) return false;
      outLen *= vDims[d];
      if (!denseC && vDims[d] > 1) {
        if (vStrides[d] < 0) return false;
        maxDelta += (vDims[d] - 1) * vStrides[d];
      }
    }
    if (outLen <= 0 || outLen > in0->lengthOf()) return false;
    if (denseC) maxDelta = outLen - 1;
    const LongType bufElems = static_cast<LongType>(in0->dataBuffer()->getNumElements());
    if (absOffset + maxDelta >= bufElems) return false;

    // Zero-lock, zero-alloc exact reuse check directly against stack dims/strides.
    // Note: existing->shapeInfo() has ARRAY_IS_VIEW set, so never compare with equalsStrict
    // against a non-view ConstantShapeHelper descriptor.
    NDArray* existing = outputSlots[outSi];
    if (existing != nullptr && existing->dataBuffer() == in0->dataBuffer() &&
        existing->offset() == absOffset && existing->dataType() == dt &&
        existing->ordering() == order && existing->rankOf() == vRank) {
      bool exactMatch = true;
      if (vRank > 0) {
        const LongType* exDims = shape::shapeOf(existing->shapeInfo());
        const LongType* exStrides = shape::stride(existing->shapeInfo());
        if (denseC) {
          if (!shape::isDenseRowMajor(existing->shapeInfo())) {
            exactMatch = false;
          } else {
            for (int d = 0; d < vRank; ++d) {
              if (exDims[d] != vDims[d]) { exactMatch = false; break; }
            }
          }
        } else {
          for (int d = 0; d < vRank; ++d) {
            if (exDims[d] != vDims[d] || (vDims[d] > 1 && exStrides[d] != vStrides[d])) {
              exactMatch = false;
              break;
            }
          }
        }
      }
      if (exactMatch) {
        slot.slotPhase.isViewProducer = true;
        dirtySlotGenerations[outSi] = currentDirtyGeneration;
        slot.bumpGeneration();
        return true;
      }
    }
    if (existing != nullptr && !existing->isView() && existing->dataBuffer() != nullptr &&
        (protectedWeightBuffers.count(existing->dataBuffer()) != 0 ||
         (slotOwnership != nullptr && slotOwnership[outSi].ownership == BufferOwnership::SLOT_OWNED &&
          slotOwnership[outSi].viewRefCount > 0))) {
      return false;
    }

    const LongType* viewShapeInfo = nullptr;
    // Lock-free fast path: if this slot's cached view shapeInfo already matches the exact
    // rank, dtype, order, flags, dims, and strides, reuse it directly and avoid two
    // ConstantShapeHelper mutex lookups per view op (e.g. Kokoro's 147x strided_slice).
    if (!slot.shapeCache.cachedOutputShapes.empty()) {
      const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
      if (cached != nullptr && ArrayOptions::isView(cached) &&
          ArrayOptions::dataType(cached) == dt && shape::order(cached) == order &&
          shape::rank(cached) == vRank) {
        if (vRank == 0) {
          viewShapeInfo = cached;
        } else {
          const bool copyOffsetMatch =
              denseC ? !ArrayOptions::hasPropertyBitSet(cached, ARRAY_COPY_OFFSET_INPUT_0)
                     : ((relOffset == 0) == ArrayOptions::hasPropertyBitSet(cached, ARRAY_COPY_OFFSET_INPUT_0));
          if (copyOffsetMatch && (!denseC || shape::isDenseRowMajor(cached))) {
            const LongType* cDims = shape::shapeOf(cached);
            const LongType* cStrides = shape::stride(cached);
            bool cachedMatch = true;
            for (int d = 0; d < vRank; ++d) {
              if (cDims[d] != vDims[d] || (!denseC && cStrides[d] != vStrides[d])) {
                cachedMatch = false;
                break;
              }
            }
            if (cachedMatch) viewShapeInfo = cached;
          }
        }
      }
    }
    if (viewShapeInfo == nullptr) {
      if (vRank == 0) {
        viewShapeInfo = ConstantShapeHelper::getInstance().scalarShapeInfo(dt);
      } else if (denseC) {
        viewShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dt, 'c', vRank, const_cast<LongType*>(vDims), -1);
      } else {
        LongType cand[SD_MAX_SHAPEINFOLENGTH] = {};
        cand[0] = vRank;
        shape::setShape(cand, const_cast<LongType*>(vDims));
        shape::setStride(cand, const_cast<LongType*>(vStrides));
        shape::setOrder(cand, order);
        ArrayOptions::resetFlags(cand);
        if (relOffset == 0) ArrayOptions::togglePropertyBit(cand, ARRAY_COPY_OFFSET_INPUT_0);
        ArrayOptions::setDataType(cand, dt);
        viewShapeInfo = ConstantShapeHelper::getInstance().createFromExisting(cand);
      }
      if (viewShapeInfo == nullptr) return false;
      // Mark the interned descriptor with ARRAY_IS_VIEW so newView->isView() is true
      // (NDArray's borrowed-DataBuffer constructor does not set ARRAY_IS_VIEW itself;
      // without it, fast ownership tracking classifies views as SLOT_OWNED).
      auto* viewShapeBuf = ConstantShapeHelper::getInstance().bufferForShapeInfoWithView(
          const_cast<LongType*>(viewShapeInfo));
      if (viewShapeBuf == nullptr || viewShapeBuf->primary() == nullptr) return false;
      viewShapeInfo = viewShapeBuf->primary();
    }

    NDArray* newView = new NDArray(in0->dataBuffer(), const_cast<LongType*>(viewShapeInfo),
                                   LaunchContext::defaultContext(), absOffset);
    plan->writeOutputSlot(outSi, newView, "view-op-install");
    slot.slotPhase.isViewProducer = true;
    if (slot.shapeCache.cachedOutputShapes.empty()) {
      slot.shapeCache.cachedOutputShapes.push_back(viewShapeInfo);
    } else {
      slot.shapeCache.cachedOutputShapes[0] = viewShapeInfo;
    }
    if (contextPool != nullptr && contextPool[targetSlotIdx] != nullptr) {
      contextPool[targetSlotIdx]->setOutputArray(0, newView);
    }
    if (updateOwnershipNow && slotOwnership != nullptr) {
      DataBuffer* db = newView->dataBuffer();
      if (in0Src < 0) {
        resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
        auto& info = slotOwnership[outSi];
        info.deviceId = db->deviceId();
        info.ownership = BufferOwnership::VIEW_OF_WEIGHT;
        info.parentSlotIdx = -1;
        info.dataBuffer = db;
      } else if (in0Src < totalOutputSlots) {
        const auto& srcInfo = slotOwnership[in0Src];
        if (srcInfo.ownership == BufferOwnership::VIEW_OF_WEIGHT && srcInfo.dataBuffer == db) {
          resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
          auto& info = slotOwnership[outSi];
          info.deviceId = db->deviceId();
          info.ownership = BufferOwnership::VIEW_OF_WEIGHT;
          info.parentSlotIdx = -1;
          info.dataBuffer = db;
        } else if (srcInfo.ownership == BufferOwnership::SLOT_OWNED && srcInfo.dataBuffer == db &&
                   in0Src < outSi && outputSlots[in0Src] != nullptr && outputSlots[in0Src]->dataBuffer() == db) {
          resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
          auto& info = slotOwnership[outSi];
          info.deviceId = db->deviceId();
          info.ownership = BufferOwnership::VIEW_OF_SLOT;
          info.parentSlotIdx = in0Src;
          info.dataBuffer = db;
          slotOwnership[in0Src].addViewRef();
        } else if (srcInfo.ownership == BufferOwnership::VIEW_OF_SLOT &&
                   srcInfo.parentSlotIdx >= 0 && srcInfo.parentSlotIdx < outSi &&
                   outputSlots[srcInfo.parentSlotIdx] != nullptr &&
                   outputSlots[srcInfo.parentSlotIdx]->dataBuffer() == db) {
          const int pIdx = srcInfo.parentSlotIdx;
          resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
          auto& info = slotOwnership[outSi];
          info.deviceId = db->deviceId();
          info.ownership = BufferOwnership::VIEW_OF_SLOT;
          info.parentSlotIdx = pIdx;
          info.dataBuffer = db;
          if (slotOwnership[pIdx].ownership == BufferOwnership::SLOT_OWNED) {
            slotOwnership[pIdx].addViewRef();
          }
        } else {
          classifyAndUpdateOwnership(
              slotOwnership[outSi], newView, outSi,
              externalArrays, numExt,
              outputSlots, totalOutputSlots, slotOwnership);
        }
      }
    }
    dirtySlotGenerations[outSi] = currentDirtyGeneration;
    slot.bumpGeneration();
    return true;
  };

  auto acquireOwnedMetaOutput = [&](const LongType* wantShape, DataType wantDt) -> NDArray* {
    if (wantShape == nullptr) return nullptr;
    NDArray* existing = outputSlots[outSi];
    if (existing != nullptr) {
      if (existing->isView() || existing->dataBuffer() == nullptr || existing->buffer() == nullptr ||
          existing->dataType() != wantDt || !shape::equalsStrict(existing->shapeInfo(), wantShape)) {
        return nullptr;
      }
      if (slotOwnership != nullptr) {
        const auto own = slotOwnership[outSi].ownership;
        if (own != BufferOwnership::SLOT_OWNED && own != BufferOwnership::WORKSPACE) return nullptr;
      }
      return existing;
    }
    NDArray* fresh = nullptr;
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
    if (!DataTypeUtils::isS(wantDt)) {
      fresh = takeFromCpuSbsReusePool(wantShape, wantDt, false);
    }
#endif
    if (fresh == nullptr) {
      fresh = new NDArray(const_cast<LongType*>(wantShape), wantDt, true, LaunchContext::defaultContext(), false);
    }
    plan->writeOutputSlot(outSi, fresh, "normal-alloc-output");
    if (slot.shapeCache.cachedOutputShapes.empty()) {
      slot.shapeCache.cachedOutputShapes.push_back(wantShape);
    } else {
      slot.shapeCache.cachedOutputShapes[0] = wantShape;
    }
    if (contextPool != nullptr && contextPool[targetSlotIdx] != nullptr) {
      contextPool[targetSlotIdx]->setOutputArray(0, fresh);
    }
    if (slotOwnership != nullptr && fresh->dataBuffer() != nullptr) {
      resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
      auto& info = slotOwnership[outSi];
      info.deviceId = fresh->dataBuffer()->deviceId();
      info.ownership = BufferOwnership::SLOT_OWNED;
      info.parentSlotIdx = -1;
      info.dataBuffer = fresh->dataBuffer();
    }
    return fresh;
  };

  const char c0 = slot.ident.opName[0];

  // 1) Zero-copy view ops: strided_slice, expand_dims, squeeze, permute, reshape, reshape_no_copy
  if (slot.isViewCapableOp() && slot.wiring.numInputs >= 1) {
    const int in0Src = slot.wiring.inputSourceIndices[0];
    NDArray* in0 = resolveInput(0);
    if (in0 != nullptr && !in0->isEmpty() && in0->dataBuffer() != nullptr &&
        !DataTypeUtils::isS(in0->dataType())) {
      const DataType dt = in0->dataType();
      if (c0 == 's' && slot.ident.opName == "strided_slice" && slot.args.numIArgs >= 5 &&
          slot.args.iArgs != nullptr && slot.args.numDArgs == 0) {
        // Match DECLARE_SHAPE_FN(strided_slice) exact iArgs layout:
        // [0]=begin_mask, [1]=ellipsis_mask, [2]=end_mask, [3]=new_axis_mask, [4]=shrink_axis_mask
        const LongType beginMask = slot.args.iArgs[0];
        const LongType ellipsisMask = slot.args.iArgs[1];
        const LongType endMask = slot.args.iArgs[2];
        const LongType newAxisMask = slot.args.iArgs[3];
        const LongType shrinkAxisMask = slot.args.iArgs[4];
        const int xRank = in0->rankOf();
        const bool leadEllipsisLastAxis = (ellipsisMask == 1 && shrinkAxisMask == 0 && newAxisMask == 0);
        if ((ellipsisMask == 0 || leadEllipsisLastAxis) && newAxisMask == 0 &&
            xRank > 0 && xRank <= SD_MAX_RANK) {
          LongType bStack[SD_MAX_RANK], eStack[SD_MAX_RANK], sStack[SD_MAX_RANK];
          int nB = 0, nE = 0, nS = 0;
          bool readOk = false;
          const int dimValues = slot.args.numIArgs - 5;
          if (dimValues > 0 && (dimValues % 3) == 0) {
            const int elems = dimValues / 3;
            if (elems > 0 && (leadEllipsisLastAxis ? (elems == 2) : (elems <= xRank))) {
              for (int i = 0; i < elems; ++i) {
                bStack[i] = slot.args.iArgs[5 + i];
                eStack[i] = slot.args.iArgs[5 + elems + i];
                sStack[i] = slot.args.iArgs[5 + elems * 2 + i];
              }
              nB = nE = nS = elems;
              readOk = true;
            }
          } else if (dimValues == 0 && slot.wiring.numInputs >= 3) {
            if (readSmallIntVec(resolveInput(1), bStack, SD_MAX_RANK, nB) &&
                readSmallIntVec(resolveInput(2), eStack, SD_MAX_RANK, nE) &&
                nB == nE && (leadEllipsisLastAxis ? (nB == 2) : (nB <= xRank))) {
              if (slot.wiring.numInputs >= 4) {
                readOk = readSmallIntVec(resolveInput(3), sStack, SD_MAX_RANK, nS) && nS == nB;
              } else {
                for (int i = 0; i < nB; ++i) sStack[i] = 1;
                nS = nB;
                readOk = true;
              }
            }
          }
          if (readOk) {
            const LongType* inDims = shape::shapeOf(in0->shapeInfo());
            const LongType* inStrides = shape::stride(in0->shapeInfo());
            LongType outDims[SD_MAX_RANK], outStrides[SD_MAX_RANK];
            int outRank = 0;
            LongType viewOffset = 0;
            bool valid = true;
            for (int d = 0; d < xRank; ++d) {
              const LongType dim = inDims[d];
              if (dim <= 0) { valid = false; break; }
              int specIdx = -1;
              if (leadEllipsisLastAxis) {
                if (d == xRank - 1) specIdx = 1;
              } else if (d < nB) {
                specIdx = d;
              }
              const LongType step = (specIdx >= 0) ? sStack[specIdx] : 1;
              if (step <= 0) { valid = false; break; }
              const bool shrinkAxis = (specIdx >= 0 && (shrinkAxisMask & (1LL << specIdx)) != 0);
              if (shrinkAxis) {
                LongType b = bStack[specIdx];
                if (b < 0) b += dim;
                if (b < 0 || b >= dim) { valid = false; break; }
                viewOffset += b * inStrides[d];
                continue;
              }
              LongType b = (specIdx >= 0 && !(beginMask & (1LL << specIdx))) ? bStack[specIdx] : 0;
              LongType e = (specIdx >= 0 && !(endMask & (1LL << specIdx))) ? eStack[specIdx] : dim;
              if (b < 0) b += dim;
              if (e < 0) e += dim;
              if (b < 0) b = 0;
              else if (b > dim) b = dim;
              if (e < 0) e = 0;
              else if (e > dim) e = dim;
              if (e <= b) { valid = false; break; }
              outDims[outRank] = (e - b + step - 1) / step;
              outStrides[outRank] = inStrides[d] * step;
              viewOffset += b * inStrides[d];
              ++outRank;
            }
            if (valid && outRank >= 0) {
              if (installViewOutput(in0, in0Src, outRank, outDims, outStrides,
                                    outRank == 0 ? 'c' : in0->ordering(),
                                    /*denseC=*/(outRank == 0), viewOffset)) {
                return true;
              }
            }
            // Fast inline single-axis negative-stride strided_slice (e.g. Piper VITS Flow Flip:
            // reverses [1, 192, T] along axis 1 with step=-1 -> ~8 us vs 273 us generic strided_slice).
            if (!valid && ellipsisMask == 0 && shrinkAxisMask == 0 && newAxisMask == 0 &&
                !in0->hasPaddedBuffer() && in0->dataBuffer()->primary() != nullptr &&
                (xRank == 1 || in0->ordering() == 'c') && shape::isDenseRowMajor(in0->shapeInfo())) {
              int negAxis = -1;
              bool canFlip = true;
              LongType flipB = 0, flipE = -1;
              for (int d = 0; d < xRank; ++d) {
                const LongType dim = inDims[d];
                if (dim <= 0) { canFlip = false; break; }
                const int specIdx = (d < nB) ? d : -1;
                const LongType step = (specIdx >= 0) ? sStack[specIdx] : 1;
                if (step == 1) {
                  LongType b = (specIdx >= 0 && !(beginMask & (1LL << specIdx))) ? bStack[specIdx] : 0;
                  LongType e = (specIdx >= 0 && !(endMask & (1LL << specIdx))) ? eStack[specIdx] : dim;
                  if (b < 0) b += dim;
                  if (e < 0) e += dim;
                  if (b < 0) b = 0;
                  else if (b > dim) b = dim;
                  if (e < 0) e = 0;
                  else if (e > dim) e = dim;
                  if (b != 0 || e != dim) { canFlip = false; break; }
                } else if (step == -1 && negAxis == -1) {
                  negAxis = d;
                  LongType b = (beginMask & (1LL << specIdx)) ? (dim - 1) : bStack[specIdx];
                  LongType e = (endMask & (1LL << specIdx)) ? -1 : eStack[specIdx];
                  if (!(beginMask & (1LL << specIdx))) {
                    if (b < 0) b += dim;
                    if (b < -1) b = -1;
                    else if (b > dim - 1) b = dim - 1;
                  }
                  if (!(endMask & (1LL << specIdx))) {
                    if (e < 0) e += dim;
                    if (e < -1) e = -1;
                    else if (e > dim - 1) e = dim - 1;
                  }
                  if (b <= e || b < 0 || b >= dim || e < -1 || e >= dim) { canFlip = false; break; }
                  flipB = b;
                  flipE = e;
                } else {
                  canFlip = false;
                  break;
                }
              }
              if (canFlip && negAxis >= 0) {
                const LongType outAxisLen = flipB - flipE;
                LongType flipOutDims[SD_MAX_RANK];
                for (int d = 0; d < xRank; ++d) flipOutDims[d] = (d == negAxis) ? outAxisLen : inDims[d];
                const LongType* flipOutShape =
                    ConstantShapeHelper::getInstance().createShapeInfo(dt, 'c', xRank, flipOutDims);
                NDArray* outArr = acquireOwnedMetaOutput(flipOutShape, dt);
                const size_t elemSz = in0->sizeOfT();
                if (outArr != nullptr && elemSz > 0 && outArr->dataBuffer() != nullptr &&
                    outArr->dataBuffer() != in0->dataBuffer()) {
                  LongType outer = 1, inner = 1;
                  for (int d = 0; d < negAxis; ++d) outer *= inDims[d];
                  for (int d = negAxis + 1; d < xRank; ++d) inner *= inDims[d];
                  const LongType inAxisLen = inDims[negAxis];
                  const size_t sliceBytes = static_cast<size_t>(inner) * elemSz;
                  const auto* srcBase = static_cast<const uint8_t*>(in0->bufferWithOffset(0));
                  auto* dstBase = static_cast<uint8_t*>(outArr->bufferWithOffset(0));
                  const LongType totalSlices = outer * outAxisLen;
                  const size_t totalOutBytes = static_cast<size_t>(totalSlices) * sliceBytes;
                  auto copyRange = [&](LongType s0, LongType s1) {
                    for (LongType idx = s0; idx < s1; ++idx) {
                      const LongType o = idx / outAxisLen;
                      const LongType k = idx % outAxisLen;
                      const LongType srcK = flipB - k;
                      const uint8_t* sp = srcBase + static_cast<size_t>(o * inAxisLen + srcK) * sliceBytes;
                      uint8_t* dp = dstBase + static_cast<size_t>(idx) * sliceBytes;
                      std::memcpy(dp, sp, sliceBytes);
                    }
                  };
                  bool ranPar = false;
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_TPU)
                  if (totalSlices >= 16 && totalOutBytes >= 65536u) {
                    const int envMax = std::max(1, Environment::getInstance().maxMasterThreads());
                    const int cap = std::min(envMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
                    const int nTasks = static_cast<int>(std::min<LongType>(
                        {totalSlices, static_cast<LongType>(cap),
                         std::max<LongType>(2, static_cast<LongType>(totalOutBytes / 65536u))}));
                    if (nTasks > 1) {
                      struct FlipCtx { decltype(copyRange)* fn; LongType total; int nTasks; } fctx{&copyRange, totalSlices, nTasks};
                      auto ffn = [](int tid, void* raw) {
                        const auto* c = static_cast<const FlipCtx*>(raw);
                        const LongType a = (c->total * tid) / c->nTasks;
                        const LongType b = (c->total * (tid + 1)) / c->nTasks;
                        if (b > a) (*(c->fn))(a, b);
                      };
                      ranPar = sd::detail::tryRunCpuDecodeSpinTasks(nTasks, ffn, &fctx);
                    }
                  }
#endif
                  if (!ranPar) copyRange(0, totalSlices);
                  outArr->tickWriteHost();
                  dirtySlotGenerations[outSi] = currentDirtyGeneration;
                  slot.bumpGeneration();
                  return true;
                }
              }
            }
          }
        }
      } else if (c0 == 'e' && slot.ident.opName == "expand_dims" &&
                 in0->rankOf() >= 0 && in0->rankOf() < SD_MAX_RANK) {
        LongType axis = 0;
        bool haveAxis = false;
        if (slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr) {
          axis = slot.args.iArgs[0];
          haveAxis = true;
        } else if (slot.wiring.numInputs >= 2) {
          haveAxis = readScalarInt(resolveInput(1), axis);
        }
        const int inRank = in0->rankOf();
        const int outRank = inRank + 1;
        if (haveAxis) {
          if (axis < 0) axis += outRank;
          if (axis >= 0 && axis < outRank) {
            LongType outDims[SD_MAX_RANK];
            const bool isDenseC =
                (inRank == 0) || (in0->ordering() == 'c' && shape::isDenseRowMajor(in0->shapeInfo()));
            if (isDenseC) {
              for (int id = 0, od = 0; od < outRank; ++od) {
                outDims[od] = (od == static_cast<int>(axis)) ? 1 : in0->sizeAt(id++);
              }
              if (installViewOutput(in0, in0Src, outRank, outDims, nullptr, 'c',
                                    /*denseC=*/true, 0)) {
                return true;
              }
            } else {
              LongType outStrides[SD_MAX_RANK];
              const LongType* inDims = shape::shapeOf(in0->shapeInfo());
              const LongType* inStrides = shape::stride(in0->shapeInfo());
              for (int id = 0, od = 0; od < outRank; ++od) {
                if (od == static_cast<int>(axis)) {
                  outDims[od] = 1;
                  outStrides[od] = (id < inRank) ? (inDims[id] * inStrides[id]) : 1;
                } else {
                  outDims[od] = inDims[id];
                  outStrides[od] = inStrides[id];
                  ++id;
                }
              }
              if (installViewOutput(in0, in0Src, outRank, outDims, outStrides, in0->ordering(),
                                    /*denseC=*/false, 0)) {
                return true;
              }
            }
          }
        }
      } else if (c0 == 's' && slot.ident.opName == "squeeze" &&
                 !in0->hasPaddedBuffer() && in0->rankOf() >= 1 && in0->lengthOf() > 1) {
        const int inRank = in0->rankOf();
        uint32_t dropMask = 0;
        bool axesOk = true;
        if (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) {
          for (int k = 0; k < slot.args.numIArgs; ++k) {
            LongType a = slot.args.iArgs[k];
            if (a < 0) a += inRank;
            if (a < 0 || a >= inRank) { axesOk = false; break; }
            dropMask |= (1u << a);
          }
        } else if (slot.wiring.numInputs >= 2) {
          LongType axStack[SD_MAX_RANK];
          int nAx = 0;
          if (!readSmallIntVec(resolveInput(1), axStack, SD_MAX_RANK, nAx)) {
            axesOk = false;
          } else {
            for (int k = 0; k < nAx; ++k) {
              LongType a = axStack[k];
              if (a < 0) a += inRank;
              if (a < 0 || a >= inRank) { axesOk = false; break; }
              dropMask |= (1u << a);
            }
          }
        } else {
          for (int d = 0; d < inRank; ++d) {
            if (in0->sizeAt(d) == 1) dropMask |= (1u << d);
          }
        }
        if (axesOk) {
          LongType outDims[SD_MAX_RANK];
          LongType outStrides[SD_MAX_RANK];
          int outRank = 0;
          for (int d = 0; d < inRank; ++d) {
            if (in0->sizeAt(d) == 1 && (dropMask & (1u << d)) != 0) continue;
            outDims[outRank] = in0->sizeAt(d);
            outStrides[outRank] = in0->strideAt(d);
            ++outRank;
          }
          if (outRank >= 1) {
            bool outIsDenseC = (in0->ordering() == 'c');
            if (outIsDenseC) {
              LongType expected = 1;
              for (int d = outRank - 1; d >= 0; --d) {
                if (outDims[d] > 1 && outStrides[d] != expected) {
                  outIsDenseC = false;
                  break;
                }
                expected *= outDims[d];
              }
            }
            if (installViewOutput(in0, in0Src, outRank, outDims, outIsDenseC ? nullptr : outStrides,
                                  outIsDenseC ? 'c' : in0->ordering(), /*denseC=*/outIsDenseC, 0)) {
              return true;
            }
          }
        }
      } else if (c0 == 'p' && slot.ident.opName == "permute" &&
                 in0->rankOf() >= 1 && in0->rankOf() <= SD_MAX_RANK) {
        const int rank = in0->rankOf();
        LongType permAxes[SD_MAX_RANK];
        int nPerm = 0;
        bool havePerm = false;
        if (slot.wiring.numInputs >= 2) {
          havePerm = readSmallIntVec(resolveInput(1), permAxes, SD_MAX_RANK, nPerm) && nPerm == rank;
        } else if (slot.wiring.numInputs == 1 && slot.args.numIArgs == rank && slot.args.iArgs != nullptr) {
          for (int d = 0; d < rank; ++d) permAxes[d] = slot.args.iArgs[d];
          nPerm = rank;
          havePerm = true;
        } else if (slot.wiring.numInputs == 1 && slot.args.numIArgs == 0) {
          for (int d = 0; d < rank; ++d) permAxes[d] = rank - 1 - d;
          nPerm = rank;
          havePerm = true;
        }
        if (havePerm) {
          uint32_t seenMask = 0;
          LongType outDims[SD_MAX_RANK], outStrides[SD_MAX_RANK];
          bool permOk = true;
          for (int d = 0; d < rank; ++d) {
            LongType p = permAxes[d];
            if (p < 0) p += rank;
            if (p < 0 || p >= rank || (seenMask & (1u << p)) != 0) { permOk = false; break; }
            seenMask |= (1u << p);
            outDims[d] = in0->sizeAt(static_cast<int>(p));
            outStrides[d] = in0->strideAt(static_cast<int>(p));
          }
          if (permOk) {
            if (installViewOutput(in0, in0Src, rank, outDims, outStrides, in0->ordering(),
                                  /*denseC=*/false, 0)) {
              return true;
            }
          }
        }
      } else if (c0 == 'r' && (slot.ident.opName == "reshape_no_copy" || slot.ident.opName == "reshape") &&
                 in0->rankOf() >= 1 && in0->lengthOf() >= 1 &&
                 (slot.args.numBArgs == 0 || (slot.args.bArgs != nullptr && !slot.args.bArgs[0]))) {
        LongType reqDims[SD_MAX_RANK];
        int outRank = 0;
        bool reqOk = false;
        const bool isNoCopy = (slot.ident.opName == "reshape_no_copy");
        if (slot.wiring.numInputs == 2 &&
            (slot.args.numIArgs == 0 ||
             (slot.args.numIArgs == 1 && slot.args.iArgs != nullptr &&
              slot.args.iArgs[0] == -static_cast<LongType>('c')))) {
          reqOk = readSmallIntVec(resolveInput(1), reqDims, SD_MAX_RANK, outRank);
        } else if (isNoCopy && slot.wiring.numInputs == 1 && slot.args.numIArgs >= 2 &&
                   slot.args.iArgs != nullptr &&
                   slot.args.iArgs[slot.args.numIArgs - 1] == -static_cast<LongType>('c') &&
                   slot.args.numIArgs - 1 <= SD_MAX_RANK) {
          outRank = slot.args.numIArgs - 1;
          for (int d = 0; d < outRank; ++d) reqDims[d] = slot.args.iArgs[d];
          reqOk = true;
        } else if (!isNoCopy && slot.wiring.numInputs == 1 && slot.args.numIArgs >= 1 &&
                   slot.args.iArgs != nullptr) {
          int startIdx = 0;
          bool cOrderOk = true;
          if (slot.args.iArgs[0] == -static_cast<LongType>('c')) {
            startIdx = 1;
          } else if (slot.args.iArgs[0] == -static_cast<LongType>('f')) {
            cOrderOk = false;
          }
          const int cnt = slot.args.numIArgs - startIdx;
          if (cOrderOk && cnt >= 1 && cnt <= SD_MAX_RANK) {
            outRank = cnt;
            for (int d = 0; d < outRank; ++d) reqDims[d] = slot.args.iArgs[startIdx + d];
            reqOk = true;
          }
        }
        if (reqOk && outRank >= 1) {
          LongType knownProd = 1;
          int negIdx = -1;
          bool validDims = true;
          for (int d = 0; d < outRank; ++d) {
            if (reqDims[d] == -1) {
              if (negIdx >= 0) { validDims = false; break; }
              negIdx = d;
            } else if (reqDims[d] == 0) {
              if (d >= in0->rankOf() || in0->sizeAt(d) <= 0) { validDims = false; break; }
              reqDims[d] = in0->sizeAt(d);
              knownProd *= reqDims[d];
            } else if (reqDims[d] > 0) {
              knownProd *= reqDims[d];
            } else {
              validDims = false;
              break;
            }
          }
          const LongType inLen = in0->lengthOf();
          if (validDims && knownProd > 0) {
            if (negIdx >= 0) {
              if ((inLen % knownProd) != 0) validDims = false;
              else reqDims[negIdx] = inLen / knownProd;
            } else if (knownProd != inLen) {
              validDims = false;
            }
          }
          if (validDims) {
            if (in0->ordering() == 'c' && shape::isDenseRowMajor(in0->shapeInfo())) {
              if (installViewOutput(in0, in0Src, outRank, reqDims, nullptr, 'c',
                                    /*denseC=*/true, 0)) {
                return true;
              }
            }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
            else if (!in0->isS() && !in0->hasPaddedBuffer() &&
                     in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr) {
              // Non-dense C-order reshape copy (e.g. Piper 6x encoder attention permute -> reshape_no_copy):
              // reuse dense C output from CpuSbsReusePool + SIMD tiled transpose copy directly,
              // bypassing Context/calculateOutputShape/DelegatedOp allocation overhead.
              const DataType outDt = in0->dataType();
              NDArray* outArr = outputSlots[outSi];
              bool ready = false;
              if (outArr != nullptr) {
                const bool ownWritable =
                    !outArr->isView() &&
                    outArr->dataBuffer() != nullptr && outArr->dataBuffer()->primary() != nullptr &&
                    outArr->dataBuffer() != in0->dataBuffer() &&
                    outArr->dataType() == outDt && outArr->ordering() == 'c' &&
                    outArr->rankOf() == outRank && shape::isDenseRowMajor(outArr->shapeInfo()) &&
                    (slotOwnership == nullptr ||
                     slotOwnership[outSi].ownership == BufferOwnership::SLOT_OWNED ||
                     slotOwnership[outSi].ownership == BufferOwnership::WORKSPACE);
                if (ownWritable) {
                  const LongType* exDims = shape::shapeOf(outArr->shapeInfo());
                  ready = true;
                  for (int d = 0; d < outRank; ++d) {
                    if (exDims[d] != reqDims[d]) { ready = false; break; }
                  }
                }
              } else {
                const LongType* wantShape = nullptr;
                if (!slot.shapeCache.cachedOutputShapes.empty()) {
                  const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
                  if (cached != nullptr && !ArrayOptions::isView(cached) &&
                      ArrayOptions::dataType(cached) == outDt && shape::order(cached) == 'c' &&
                      shape::rank(cached) == outRank && shape::isDenseRowMajor(cached)) {
                    const LongType* cDims = shape::shapeOf(cached);
                    bool match = true;
                    for (int d = 0; d < outRank; ++d) {
                      if (cDims[d] != reqDims[d]) { match = false; break; }
                    }
                    if (match) wantShape = cached;
                  }
                }
                if (wantShape == nullptr) {
                  wantShape = ConstantShapeHelper::getInstance().createShapeInfo(outDt, 'c', outRank, reqDims);
                }
                if (wantShape != nullptr) {
                  outArr = takeFromCpuSbsReusePool(wantShape, outDt, false);
                  if (outArr == nullptr) {
                    outArr = new NDArray(const_cast<LongType*>(wantShape), outDt, true,
                                         LaunchContext::defaultContext(), false);
                  }
                  if (outArr != nullptr && outArr->dataBuffer() != nullptr &&
                      outArr->dataBuffer()->primary() != nullptr &&
                      outArr->dataBuffer() != in0->dataBuffer()) {
                    plan->writeOutputSlot(outSi, outArr, "normal-alloc-output");
                    if (slot.shapeCache.cachedOutputShapes.empty()) {
                      slot.shapeCache.cachedOutputShapes.push_back(wantShape);
                    } else {
                      slot.shapeCache.cachedOutputShapes[0] = wantShape;
                    }
                    if (contextPool != nullptr && contextPool[targetSlotIdx] != nullptr) {
                      contextPool[targetSlotIdx]->setOutputArray(0, outArr);
                    }
                    if (updateOwnershipNow && slotOwnership != nullptr) {
                      resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
                      auto& info = slotOwnership[outSi];
                      info.deviceId = outArr->dataBuffer()->deviceId();
                      info.ownership = BufferOwnership::SLOT_OWNED;
                      info.parentSlotIdx = -1;
                      info.dataBuffer = outArr->dataBuffer();
                    }
                    ready = true;
                  }
                }
              }
              if (ready) {
                sd::ops::helpers::writeReshapedElements(in0, outArr, 'c');
                outArr->tickWriteHost();
                dirtySlotGenerations[outSi] = currentDirtyGeneration;
                slot.bumpGeneration();
                return true;
              }
            }
#endif
          }
        }
      }
    }
  }

  // 2) Tiny owned metadata & zero-fill creation ops (works when outArr != nullptr or == nullptr)
  if (((c0 == 's' || c0 == 'g' || c0 == 'c' || c0 == 'z' || c0 == 'p') && slot.wiring.numInputs >= 1) ||
      (c0 == 'r' && (slot.ident.opName == "range" || slot.ident.opName == "rank"))) {
    auto isZeroBitNumericDt = [](DataType dt) -> bool {
      switch (dt) {
        case DataType::FLOAT32:
        case DataType::DOUBLE:
        case DataType::HALF:
        case DataType::BFLOAT16:
        case DataType::INT8:
        case DataType::UINT8:
        case DataType::INT16:
        case DataType::UINT16:
        case DataType::INT32:
        case DataType::UINT32:
        case DataType::INT64:
        case DataType::UINT64:
        case DataType::BOOL:
          return true;
        default:
          return false;
      }
    };
    auto runInlineDenseCreateOrZero = [&](int outRank, const LongType* outDims, DataType outDt,
                                          bool zeroMem) -> bool {
      if (outRank < 1 || outRank > SD_MAX_RANK || !isZeroBitNumericDt(outDt)) return false;
      const size_t elemSz = DataTypeUtils::sizeOf(outDt);
      if (elemSz == 0) return false;
      LongType totalElems = 1;
      for (int d = 0; d < outRank; ++d) {
        if (outDims[d] <= 0) return false;
        if (totalElems > (std::numeric_limits<LongType>::max() / outDims[d])) return false;
        totalElems *= outDims[d];
      }
      if (static_cast<uint64_t>(totalElems) > (SIZE_MAX / elemSz)) return false;
      const size_t wantBytes = static_cast<size_t>(totalElems) * elemSz;

      NDArray* existing = outputSlots[outSi];
      if (existing != nullptr) {
        if (existing->isView() || existing->dataBuffer() == nullptr || existing->buffer() == nullptr ||
            existing->dataType() != outDt || existing->ordering() != 'c' ||
            existing->rankOf() != outRank || !shape::isDenseRowMajor(existing->shapeInfo())) {
          return false;
        }
        if (slotOwnership != nullptr) {
          const auto own = slotOwnership[outSi].ownership;
          if (own != BufferOwnership::SLOT_OWNED && own != BufferOwnership::WORKSPACE) return false;
        }
        const LongType* exDims = shape::shapeOf(existing->shapeInfo());
        for (int d = 0; d < outRank; ++d) {
          if (exDims[d] != outDims[d]) return false;
        }
        if (zeroMem) sbsZeroBytes(existing->bufferWithOffset(0), wantBytes);
        existing->tickWriteHost();
        dirtySlotGenerations[outSi] = currentDirtyGeneration;
        slot.bumpGeneration();
        return true;
      }

      const LongType* wantShape = nullptr;
      if (!slot.shapeCache.cachedOutputShapes.empty()) {
        const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
        if (cached != nullptr && !ArrayOptions::isView(cached) &&
            ArrayOptions::dataType(cached) == outDt && shape::order(cached) == 'c' &&
            shape::rank(cached) == outRank && shape::isDenseRowMajor(cached)) {
          const LongType* cDims = shape::shapeOf(cached);
          bool match = true;
          for (int d = 0; d < outRank; ++d) {
            if (cDims[d] != outDims[d]) { match = false; break; }
          }
          if (match) wantShape = cached;
        }
      }
      if (wantShape == nullptr) {
        wantShape = ConstantShapeHelper::getInstance().createShapeInfo(outDt, 'c', outRank,
                                                                       const_cast<LongType*>(outDims));
      }
      if (wantShape == nullptr) return false;

      NDArray* fresh = nullptr;
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
      fresh = takeFromCpuSbsReusePool(wantShape, outDt, false);
      if (fresh != nullptr && zeroMem) {
        sbsZeroBytes(fresh->bufferWithOffset(0), wantBytes);
      }
#endif
      if (fresh == nullptr) {
        if (zeroMem && wantBytes >= 262144) {
          fresh = new NDArray(const_cast<LongType*>(wantShape), outDt, true, LaunchContext::defaultContext(), false);
          sbsZeroBytes(fresh->bufferWithOffset(0), wantBytes);
        } else {
          fresh = new NDArray(const_cast<LongType*>(wantShape), outDt, true, LaunchContext::defaultContext(), zeroMem);
        }
      }
      plan->writeOutputSlot(outSi, fresh, "normal-alloc-output");
      if (slot.shapeCache.cachedOutputShapes.empty()) {
        slot.shapeCache.cachedOutputShapes.push_back(wantShape);
      } else {
        slot.shapeCache.cachedOutputShapes[0] = wantShape;
      }
      if (contextPool != nullptr && contextPool[targetSlotIdx] != nullptr) {
        contextPool[targetSlotIdx]->setOutputArray(0, fresh);
      }
      if (slotOwnership != nullptr && fresh->dataBuffer() != nullptr) {
        resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
        auto& info = slotOwnership[outSi];
        info.deviceId = fresh->dataBuffer()->deviceId();
        info.ownership = BufferOwnership::SLOT_OWNED;
        info.parentSlotIdx = -1;
        info.dataBuffer = fresh->dataBuffer();
      }
      fresh->tickWriteHost();
      dirtySlotGenerations[outSi] = currentDirtyGeneration;
      slot.bumpGeneration();
      return true;
    };

    if (c0 == 'c' && slot.ident.opName == "create" && slot.wiring.numInputs == 1 &&
        slot.args.numIArgs >= 2 && slot.args.iArgs != nullptr) {
      const char order = static_cast<char>(slot.args.iArgs[0]);
      const DataType outDt = DataTypeUtils::fromInt(static_cast<int>(slot.args.iArgs[1]));
      const bool initZero = (slot.args.numBArgs > 0 && slot.args.bArgs != nullptr) ? slot.args.bArgs[0] : true;
      if (order == 'c') {
        LongType dims[SD_MAX_RANK];
        int outRank = 0;
        if (readSmallIntVec(resolveInput(0), dims, SD_MAX_RANK, outRank) &&
            runInlineDenseCreateOrZero(outRank, dims, outDt, initZero)) {
          return true;
        }
      }
    } else if (c0 == 'z' &&
               (slot.ident.opName == "zeroslike" || slot.ident.opName == "zeros_as" ||
                slot.ident.opName == "zeros_like") &&
               slot.wiring.numInputs == 1 && slot.args.numIArgs == 0 && slot.args.numTArgs == 0 &&
               slot.args.numBArgs == 0 &&
               (slot.args.numDArgs == 0 || (slot.args.numDArgs == 1 && slot.args.dArgs != nullptr))) {
      NDArray* in0 = resolveInput(0);
      if (in0 != nullptr && !in0->isEmpty() && in0->ordering() == 'c' &&
          in0->rankOf() >= 1 && in0->rankOf() <= SD_MAX_RANK) {
        const DataType outDt =
            (slot.args.numDArgs == 1 && slot.args.dArgs != nullptr) ? slot.args.dArgs[0] : in0->dataType();
        const LongType* inDims = shape::shapeOf(in0->shapeInfo());
        if (runInlineDenseCreateOrZero(in0->rankOf(), inDims, outDt, /*zeroMem=*/true)) {
          return true;
        }
      }
    } else if (c0 == 's' && slot.ident.opName == "shape_of" && slot.wiring.numInputs == 1) {
      NDArray* in0 = resolveInput(0);
      if (in0 != nullptr && in0->rankOf() > 0) {
        DataType outDt = DataType::INT64;
        if (slot.args.numDArgs > 0 && slot.args.dArgs != nullptr) {
          outDt = slot.args.dArgs[0];
        } else if (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) {
          outDt = DataTypeUtils::fromInt(static_cast<int>(slot.args.iArgs[0]));
        }
        if (outDt == DataType::INT64 || outDt == DataType::INT32) {
          const int rank = in0->rankOf();
          const LongType* outShape = nullptr;
          if (!slot.shapeCache.cachedOutputShapes.empty()) {
            const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
            if (cached != nullptr && !ArrayOptions::isView(cached) &&
                ArrayOptions::dataType(cached) == outDt && shape::order(cached) == 'c' &&
                shape::rank(cached) == 1 && shape::shapeOf(cached)[0] == rank &&
                shape::isDenseRowMajor(cached)) {
              outShape = cached;
            }
          }
          if (outShape == nullptr) {
            outShape = ConstantShapeHelper::getInstance().vectorShapeInfo(rank, outDt);
          }
          NDArray* outArr = acquireOwnedMetaOutput(outShape, outDt);
          if (outArr != nullptr) {
            if (outDt == DataType::INT64) {
              LongType* dst = outArr->bufferAsT<LongType>();
              for (int d = 0; d < rank; ++d) dst[d] = in0->sizeAt(d);
            } else {
              int32_t* dst = outArr->bufferAsT<int32_t>();
              for (int d = 0; d < rank; ++d) dst[d] = static_cast<int32_t>(in0->sizeAt(d));
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
    } else if (c0 == 's' && slot.ident.opName == "size_at" && slot.wiring.numInputs == 1 &&
               slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr) {
      NDArray* in0 = resolveInput(0);
      if (in0 != nullptr) {
        const DataType outDt = (slot.args.numDArgs > 0 && slot.args.dArgs != nullptr)
                                   ? slot.args.dArgs[0]
                                   : DataType::INT64;
        if (outDt == DataType::INT64 || outDt == DataType::INT32) {
          const int rank = in0->rankOf();
          LongType dim = slot.args.iArgs[0];
          if (dim < 0) dim += rank;
          if (dim >= 0 && dim < rank) {
            const LongType* outShape = nullptr;
            if (!slot.shapeCache.cachedOutputShapes.empty()) {
              const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
              if (cached != nullptr && !ArrayOptions::isView(cached) &&
                  ArrayOptions::dataType(cached) == outDt && shape::rank(cached) == 0) {
                outShape = cached;
              }
            }
            if (outShape == nullptr) {
              outShape = ConstantShapeHelper::getInstance().scalarShapeInfo(outDt);
            }
            NDArray* outArr = acquireOwnedMetaOutput(outShape, outDt);
            if (outArr != nullptr) {
              const LongType sz = in0->sizeAt(static_cast<int>(dim));
              if (outDt == DataType::INT64) *outArr->bufferAsT<LongType>() = sz;
              else *outArr->bufferAsT<int32_t>() = static_cast<int32_t>(sz);
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          }
        }
      }
    } else if (c0 == 'g' && slot.ident.opName == "gather" &&
               (slot.wiring.numInputs == 1 || slot.wiring.numInputs == 2) &&
               slot.args.numTArgs == 0 && slot.args.numDArgs == 0) {
      // Fast inline CPU gather on any axis 0 <= axis < inRank (e.g. ALBERT 48x shape_of->gather
      // scalar dims, Kokoro embedding/row gathers, and Piper Duration Predictor's 105 spline bin
      // gathers on axis 0..rank-1): strictly validates 0 <= idx < limit (falling back to
      // executeSlot on any out-of-range index so checkIndices / zero-slice semantics stay exact).
      NDArray* in0 = resolveInput(0);
      if (in0 != nullptr && !in0->isEmpty() && in0->lengthOf() > 0 && in0->rankOf() >= 1 &&
          in0->rankOf() <= SD_MAX_RANK && in0->dataBuffer() != nullptr &&
          in0->dataBuffer()->primary() != nullptr && !DataTypeUtils::isS(in0->dataType()) &&
          !in0->hasPaddedBuffer() &&
          (in0->rankOf() == 1 || in0->ordering() == 'c') && shape::isDenseRowMajor(in0->shapeInfo())) {
        const int inRank = in0->rankOf();
        LongType axis = (slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr) ? slot.args.iArgs[0] : 0;
        if (axis < 0) axis += inRank;
        if (axis >= 0 && axis < inRank) {
          LongType outer = 1;
          for (int d = 0; d < axis; ++d) outer *= in0->sizeAt(d);
          const LongType limit = in0->sizeAt(static_cast<int>(axis));
          LongType inner = 1;
          for (int d = static_cast<int>(axis) + 1; d < inRank; ++d) inner *= in0->sizeAt(d);
          const DataType dt = in0->dataType();
          const size_t elemBytes = in0->sizeOfT();
          const size_t innerBytes = static_cast<size_t>(inner) * elemBytes;
          NDArray* idxArr = (slot.wiring.numInputs == 2) ? resolveInput(1) : nullptr;
          bool okGather = false;
          int outRank = 0;
          LongType outDims[SD_MAX_RANK];
          LongType idxLen = 0;
          DataType idxDt = DataType::INT64;
          const void* idxBuf = nullptr;
          const LongType* iArgIndices = nullptr;
          if (idxArr != nullptr) {
            if (!idxArr->isEmpty() && idxArr->lengthOf() > 0 && idxArr->dataBuffer() != nullptr &&
                idxArr->dataBuffer()->primary() != nullptr && !idxArr->hasPaddedBuffer() &&
                (idxArr->dataType() == DataType::INT64 || idxArr->dataType() == DataType::INT32) &&
                (idxArr->rankOf() == 0 ||
                 ((idxArr->rankOf() == 1 || idxArr->ordering() == 'c') &&
                  shape::isDenseRowMajor(idxArr->shapeInfo())))) {
              const int idxRank = idxArr->rankOf();
              outRank = idxRank + (inRank - 1);
              if (outRank >= 0 && outRank <= SD_MAX_RANK) {
                int od = 0;
                for (int d = 0; d < axis; ++d) outDims[od++] = in0->sizeAt(d);
                for (int d = 0; d < idxRank; ++d) outDims[od++] = idxArr->sizeAt(d);
                for (int d = static_cast<int>(axis) + 1; d < inRank; ++d) outDims[od++] = in0->sizeAt(d);
                idxLen = idxArr->lengthOf();
                idxDt = idxArr->dataType();
                idxBuf = idxArr->bufferWithOffset(0);
                okGather = true;
              }
            }
          } else if (slot.args.numIArgs >= 2 && slot.args.iArgs != nullptr) {
            const LongType nIdx = static_cast<LongType>(slot.args.numIArgs - 1);
            outRank = (nIdx == 1 ? 0 : 1) + (inRank - 1);
            if (outRank >= 0 && outRank <= SD_MAX_RANK) {
              int od = 0;
              for (int d = 0; d < axis; ++d) outDims[od++] = in0->sizeAt(d);
              if (nIdx > 1) outDims[od++] = nIdx;
              for (int d = static_cast<int>(axis) + 1; d < inRank; ++d) outDims[od++] = in0->sizeAt(d);
              idxLen = nIdx;
              iArgIndices = slot.args.iArgs + 1;
              okGather = true;
            }
          }
          if (okGather && outer > 0 && limit > 0 && idxLen > 0 && innerBytes > 0) {
            bool boundsOk = true;
            if (iArgIndices != nullptr) {
              for (LongType i = 0; i < idxLen; ++i) {
                if (iArgIndices[i] < 0 || iArgIndices[i] >= limit) { boundsOk = false; break; }
              }
            } else if (idxDt == DataType::INT64) {
              const auto* p = static_cast<const int64_t*>(idxBuf);
              for (LongType i = 0; i < idxLen; ++i) {
                if (p[i] < 0 || p[i] >= limit) { boundsOk = false; break; }
              }
            } else {
              const auto* p = static_cast<const int32_t*>(idxBuf);
              for (LongType i = 0; i < idxLen; ++i) {
                if (p[i] < 0 || p[i] >= limit) { boundsOk = false; break; }
              }
            }
            if (boundsOk) {
              const LongType* outShape = nullptr;
              if (!slot.shapeCache.cachedOutputShapes.empty()) {
                const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
                if (cached != nullptr && !ArrayOptions::isView(cached) &&
                    ArrayOptions::dataType(cached) == dt && shape::rank(cached) == outRank &&
                    (outRank == 0 || (shape::order(cached) == 'c' && shape::isDenseRowMajor(cached)))) {
                  bool match = true;
                  if (outRank > 0) {
                    const LongType* cDims = shape::shapeOf(cached);
                    for (int d = 0; d < outRank; ++d) {
                      if (cDims[d] != outDims[d]) { match = false; break; }
                    }
                  }
                  if (match) outShape = cached;
                }
              }
              if (outShape == nullptr) {
                outShape = (outRank == 0)
                               ? ConstantShapeHelper::getInstance().scalarShapeInfo(dt)
                               : ConstantShapeHelper::getInstance().createShapeInfo(dt, 'c', outRank, outDims);
              }
              NDArray* outArr = acquireOwnedMetaOutput(outShape, dt);
              if (outArr != nullptr && outArr->dataBuffer() != nullptr &&
                  outArr->dataBuffer() != in0->dataBuffer() &&
                  (idxArr == nullptr || outArr->dataBuffer() != idxArr->dataBuffer())) {
                const auto* srcBase = static_cast<const uint8_t*>(in0->bufferWithOffset(0));
                auto* dstBase = static_cast<uint8_t*>(outArr->bufferWithOffset(0));
                if (inner == 1 && elemBytes == 4) {
                  const auto* src32 = reinterpret_cast<const uint32_t*>(srcBase);
                  auto* dst32 = reinterpret_cast<uint32_t*>(dstBase);
                  if (iArgIndices != nullptr) {
                    for (LongType o = 0; o < outer; ++o) {
                      const uint32_t* sRow = src32 + o * limit;
                      uint32_t* dRow = dst32 + o * idxLen;
                      for (LongType i = 0; i < idxLen; ++i) dRow[i] = sRow[iArgIndices[i]];
                    }
                  } else if (idxDt == DataType::INT64) {
                    const auto* p = static_cast<const int64_t*>(idxBuf);
                    for (LongType o = 0; o < outer; ++o) {
                      const uint32_t* sRow = src32 + o * limit;
                      uint32_t* dRow = dst32 + o * idxLen;
                      for (LongType i = 0; i < idxLen; ++i) dRow[i] = sRow[p[i]];
                    }
                  } else {
                    const auto* p = static_cast<const int32_t*>(idxBuf);
                    for (LongType o = 0; o < outer; ++o) {
                      const uint32_t* sRow = src32 + o * limit;
                      uint32_t* dRow = dst32 + o * idxLen;
                      for (LongType i = 0; i < idxLen; ++i) dRow[i] = sRow[p[i]];
                    }
                  }
                } else if (inner == 1 && elemBytes == 8) {
                  const auto* src64 = reinterpret_cast<const uint64_t*>(srcBase);
                  auto* dst64 = reinterpret_cast<uint64_t*>(dstBase);
                  if (iArgIndices != nullptr) {
                    for (LongType o = 0; o < outer; ++o) {
                      const uint64_t* sRow = src64 + o * limit;
                      uint64_t* dRow = dst64 + o * idxLen;
                      for (LongType i = 0; i < idxLen; ++i) dRow[i] = sRow[iArgIndices[i]];
                    }
                  } else if (idxDt == DataType::INT64) {
                    const auto* p = static_cast<const int64_t*>(idxBuf);
                    for (LongType o = 0; o < outer; ++o) {
                      const uint64_t* sRow = src64 + o * limit;
                      uint64_t* dRow = dst64 + o * idxLen;
                      for (LongType i = 0; i < idxLen; ++i) dRow[i] = sRow[p[i]];
                    }
                  } else {
                    const auto* p = static_cast<const int32_t*>(idxBuf);
                    for (LongType o = 0; o < outer; ++o) {
                      const uint64_t* sRow = src64 + o * limit;
                      uint64_t* dRow = dst64 + o * idxLen;
                      for (LongType i = 0; i < idxLen; ++i) dRow[i] = sRow[p[i]];
                    }
                  }
                } else {
                  const size_t srcOuterStride = static_cast<size_t>(limit) * innerBytes;
                  const size_t dstOuterStride = static_cast<size_t>(idxLen) * innerBytes;
                  if (iArgIndices != nullptr) {
                    for (LongType o = 0; o < outer; ++o) {
                      const uint8_t* sRow = srcBase + static_cast<size_t>(o) * srcOuterStride;
                      uint8_t* dRow = dstBase + static_cast<size_t>(o) * dstOuterStride;
                      for (LongType i = 0; i < idxLen; ++i) {
                        std::memcpy(dRow + static_cast<size_t>(i) * innerBytes,
                                    sRow + static_cast<size_t>(iArgIndices[i]) * innerBytes, innerBytes);
                      }
                    }
                  } else if (idxDt == DataType::INT64) {
                    const auto* p = static_cast<const int64_t*>(idxBuf);
                    for (LongType o = 0; o < outer; ++o) {
                      const uint8_t* sRow = srcBase + static_cast<size_t>(o) * srcOuterStride;
                      uint8_t* dRow = dstBase + static_cast<size_t>(o) * dstOuterStride;
                      for (LongType i = 0; i < idxLen; ++i) {
                        std::memcpy(dRow + static_cast<size_t>(i) * innerBytes,
                                    sRow + static_cast<size_t>(p[i]) * innerBytes, innerBytes);
                      }
                    }
                  } else {
                    const auto* p = static_cast<const int32_t*>(idxBuf);
                    for (LongType o = 0; o < outer; ++o) {
                      const uint8_t* sRow = srcBase + static_cast<size_t>(o) * srcOuterStride;
                      uint8_t* dRow = dstBase + static_cast<size_t>(o) * dstOuterStride;
                      for (LongType i = 0; i < idxLen; ++i) {
                        std::memcpy(dRow + static_cast<size_t>(i) * innerBytes,
                                    sRow + static_cast<size_t>(p[i]) * innerBytes, innerBytes);
                      }
                    }
                  }
                }
                outArr->tickWriteHost();
                dirtySlotGenerations[outSi] = currentDirtyGeneration;
                slot.bumpGeneration();
                return true;
              }
            }
          }
        }
      }
    } else if (c0 == 's' && slot.ident.opName == "stack" && slot.wiring.numInputs >= 1 &&
               slot.wiring.numInputs <= 8 && slot.args.numDArgs == 0 &&
               (slot.args.numIArgs == 0 ||
                (slot.args.iArgs != nullptr && (slot.args.iArgs[0] == 0 || slot.args.iArgs[0] == -1)))) {
      NDArray* in0 = resolveInput(0);
      if (in0 != nullptr && !in0->isEmpty() && in0->buffer() != nullptr && in0->rankOf() == 0 &&
          (in0->dataType() == DataType::INT64 || in0->dataType() == DataType::INT32)) {
        const DataType outDt = in0->dataType();
        NDArray* inPtrs[8];
        bool allOk = true;
        for (int k = 0; k < slot.wiring.numInputs; ++k) {
          NDArray* ink = resolveInput(k);
          if (ink == nullptr || ink->isEmpty() || ink->buffer() == nullptr ||
              ink->rankOf() != 0 || ink->dataType() != outDt) {
            allOk = false;
            break;
          }
          inPtrs[k] = ink;
        }
        if (allOk) {
          const LongType* outShape =
              ConstantShapeHelper::getInstance().vectorShapeInfo(slot.wiring.numInputs, outDt);
          NDArray* outArr = acquireOwnedMetaOutput(outShape, outDt);
          if (outArr != nullptr) {
            if (outDt == DataType::INT64) {
              LongType* dst = outArr->bufferAsT<LongType>();
              for (int k = 0; k < slot.wiring.numInputs; ++k) dst[k] = *inPtrs[k]->bufferAsT<LongType>();
            } else {
              int32_t* dst = outArr->bufferAsT<int32_t>();
              for (int k = 0; k < slot.wiring.numInputs; ++k) dst[k] = *inPtrs[k]->bufferAsT<int32_t>();
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      } else if (in0 != nullptr && !in0->isEmpty() && in0->buffer() != nullptr &&
                 in0->rankOf() >= 1 && in0->rankOf() < SD_MAX_RANK &&
                 !DataTypeUtils::isS(in0->dataType()) && !in0->hasPaddedBuffer() &&
                 in0->ordering() == 'c' && shape::isDenseRowMajor(in0->shapeInfo()) &&
                 (slot.args.numIArgs == 0 || (slot.args.iArgs != nullptr && slot.args.iArgs[0] == 0))) {
        const DataType outDt = in0->dataType();
        const size_t elemSz = in0->sizeOfT();
        const LongType inLen = in0->lengthOf();
        const int inRank = in0->rankOf();
        NDArray* inPtrs[8];
        bool allOk = (elemSz > 0 && inLen > 0);
        for (int k = 0; allOk && k < slot.wiring.numInputs; ++k) {
          NDArray* ink = resolveInput(k);
          if (ink == nullptr || ink->isEmpty() || ink->buffer() == nullptr ||
              ink->dataType() != outDt || ink->hasPaddedBuffer() ||
              !ink->isSameShape(in0) || ink->ordering() != 'c' ||
              !shape::isDenseRowMajor(ink->shapeInfo())) {
            allOk = false;
            break;
          }
          inPtrs[k] = ink;
        }
        if (allOk) {
          LongType outDims[SD_MAX_RANK];
          outDims[0] = slot.wiring.numInputs;
          for (int d = 0; d < inRank; ++d) outDims[d + 1] = in0->sizeAt(d);
          const LongType* outShape =
              ConstantShapeHelper::getInstance().createShapeInfo(outDt, 'c', inRank + 1, outDims);
          NDArray* outArr = acquireOwnedMetaOutput(outShape, outDt);
          bool noAlias = (outArr != nullptr && outArr->dataBuffer() != nullptr);
          for (int k = 0; noAlias && k < slot.wiring.numInputs; ++k) {
            if (outArr->dataBuffer() == inPtrs[k]->dataBuffer()) noAlias = false;
          }
          if (noAlias) {
            const size_t sliceBytes = static_cast<size_t>(inLen) * elemSz;
            auto* dstBase = static_cast<uint8_t*>(outArr->bufferWithOffset(0));
            for (int k = 0; k < slot.wiring.numInputs; ++k) {
              std::memcpy(dstBase + static_cast<size_t>(k) * sliceBytes,
                          inPtrs[k]->bufferWithOffset(0), sliceBytes);
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
    } else if (c0 == 'p' && slot.ident.opName == "pad" &&
               (slot.wiring.numInputs == 2 || slot.wiring.numInputs == 3) &&
               slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr && slot.args.numDArgs == 0) {
      // Fast inline CPU pad (CONSTANT / REFLECT / SYMMETRIC): eliminates Context/ShapeList/
      // calculateOutputShape/padValue allocations on Kokoro & Piper conv1d padding (~1.3-1.5 ms).
      const LongType mode = slot.args.iArgs[0];
      NDArray* in0 = resolveInput(0);
      NDArray* padArr = resolveInput(1);
      if ((mode == 0 || mode == 1 || mode == 2) &&
          in0 != nullptr && !in0->isEmpty() && in0->lengthOf() > 0 && in0->rankOf() >= 1 &&
          in0->rankOf() <= SD_MAX_RANK && !in0->hasPaddedBuffer() &&
          in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
          !DataTypeUtils::isS(in0->dataType()) &&
          (in0->rankOf() == 1 || in0->ordering() == 'c') && shape::isDenseRowMajor(in0->shapeInfo()) &&
          padArr != nullptr && !padArr->isEmpty() && !padArr->hasPaddedBuffer() &&
          padArr->dataBuffer() != nullptr && padArr->dataBuffer()->primary() != nullptr &&
          padArr->rankOf() == 2 && padArr->sizeAt(0) == in0->rankOf() && padArr->sizeAt(1) == 2 &&
          (padArr->dataType() == DataType::INT64 || padArr->dataType() == DataType::INT32) &&
          padArr->ordering() == 'c' && shape::isDenseRowMajor(padArr->shapeInfo())) {
        const int rank = in0->rankOf();
        const DataType dt = in0->dataType();
        const size_t elemSz = in0->sizeOfT();
        LongType padBefore[SD_MAX_RANK];
        LongType padAfter[SD_MAX_RANK];
        LongType inDims[SD_MAX_RANK];
        LongType outDims[SD_MAX_RANK];
        bool dimsOk = (elemSz > 0);
        int paddedAxisCount = 0;
        int singlePadAxis = rank - 1;
        LongType totalOutElems = 1;
        for (int d = 0; d < rank && dimsOk; ++d) {
          inDims[d] = in0->sizeAt(d);
          if (padArr->dataType() == DataType::INT64) {
            const auto* pp = static_cast<const int64_t*>(padArr->bufferWithOffset(0));
            padBefore[d] = static_cast<LongType>(pp[d * 2 + 0]);
            padAfter[d] = static_cast<LongType>(pp[d * 2 + 1]);
          } else {
            const auto* pp = static_cast<const int32_t*>(padArr->bufferWithOffset(0));
            padBefore[d] = static_cast<LongType>(pp[d * 2 + 0]);
            padAfter[d] = static_cast<LongType>(pp[d * 2 + 1]);
          }
          if (padBefore[d] < 0 || padAfter[d] < 0) { dimsOk = false; break; }
          if (mode == 1 && (padBefore[d] > inDims[d] - 1 || padAfter[d] > inDims[d] - 1)) { dimsOk = false; break; }
          if (mode == 2 && (padBefore[d] > inDims[d] || padAfter[d] > inDims[d])) { dimsOk = false; break; }
          if (padBefore[d] != 0 || padAfter[d] != 0) {
            ++paddedAxisCount;
            singlePadAxis = d;
          }
          outDims[d] = inDims[d] + padBefore[d] + padAfter[d];
          if (outDims[d] <= 0 || totalOutElems > (std::numeric_limits<LongType>::max() / outDims[d])) {
            dimsOk = false; break;
          }
          totalOutElems *= outDims[d];
        }
        bool padValOk = true;
        bool isZeroPadVal = true;
        uint64_t padBits = 0;
        if (dimsOk && mode == 0) {
          if (slot.wiring.numInputs == 3) {
            NDArray* pvArr = resolveInput(2);
            if (pvArr == nullptr || pvArr->isEmpty() || pvArr->lengthOf() < 1 ||
                pvArr->dataType() != dt || pvArr->dataBuffer() == nullptr ||
                pvArr->dataBuffer()->primary() == nullptr || elemSz > sizeof(padBits)) {
              padValOk = false;
            } else {
              std::memcpy(&padBits, pvArr->bufferWithOffset(0), elemSz);
              isZeroPadVal = (padBits == 0u);
            }
          } else if (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) {
            const double tv = slot.args.tArgs[0];
            if (dt == DataType::FLOAT32) {
              const float fv = static_cast<float>(tv);
              std::memcpy(&padBits, &fv, sizeof(fv));
              isZeroPadVal = (padBits == 0u);
            } else if (dt == DataType::INT64) {
              const int64_t iv = static_cast<int64_t>(tv);
              std::memcpy(&padBits, &iv, sizeof(iv));
              isZeroPadVal = (padBits == 0u);
            } else if (dt == DataType::INT32) {
              const int32_t iv = static_cast<int32_t>(tv);
              std::memcpy(&padBits, &iv, sizeof(iv));
              isZeroPadVal = (padBits == 0u);
            } else if (dt == DataType::DOUBLE) {
              std::memcpy(&padBits, &tv, sizeof(tv));
              isZeroPadVal = (padBits == 0u);
            } else if (tv == 0.0 && !std::signbit(tv) && isZeroBitNumericDt(dt)) {
              isZeroPadVal = true;
            } else {
              padValOk = false;
            }
          } else {
            isZeroPadVal = isZeroBitNumericDt(dt);
            if (!isZeroPadVal) padValOk = false;
          }
        }
        const bool canRunSingleAxis =
            dimsOk && padValOk && paddedAxisCount <= 1 &&
            (mode != 0 || isZeroPadVal || elemSz == 1 || elemSz == 2 || elemSz == 4 || elemSz == 8);
        const bool canRunMultiAxisZero =
            dimsOk && padValOk && paddedAxisCount > 1 && mode == 0 && isZeroPadVal;
        if (canRunSingleAxis || canRunMultiAxisZero) {
          const LongType* outShape = nullptr;
          if (!slot.shapeCache.cachedOutputShapes.empty()) {
            const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
            if (cached != nullptr && !ArrayOptions::isView(cached) &&
                ArrayOptions::dataType(cached) == dt && shape::rank(cached) == rank &&
                shape::order(cached) == 'c' && shape::isDenseRowMajor(cached)) {
              bool match = true;
              const LongType* cDims = shape::shapeOf(cached);
              for (int d = 0; d < rank; ++d) {
                if (cDims[d] != outDims[d]) { match = false; break; }
              }
              if (match) outShape = cached;
            }
          }
          if (outShape == nullptr) {
            outShape = ConstantShapeHelper::getInstance().createShapeInfo(dt, 'c', rank, outDims);
          }
          NDArray* outArr = acquireOwnedMetaOutput(outShape, dt);
          if (outArr != nullptr && outArr->dataBuffer() != nullptr &&
              outArr->dataBuffer() != in0->dataBuffer() &&
              outArr->dataBuffer() != padArr->dataBuffer()) {
            const auto* srcBase = static_cast<const uint8_t*>(in0->bufferWithOffset(0));
            auto* dstBase = static_cast<uint8_t*>(outArr->bufferWithOffset(0));
            const size_t totalOutBytes = static_cast<size_t>(totalOutElems) * elemSz;
            if (canRunSingleAxis) {
              if (paddedAxisCount == 0) {
                std::memcpy(dstBase, srcBase, totalOutBytes);
              } else {
                // General single-axis pad (covers [1,C,T] last-axis pad AND 4D [1,C,T,1] /
                // NHWC [1,1,T,C] conv2d/depthwise_conv2d pads without O(C*T) odometer overhead).
                LongType outer = 1;
                for (int d = 0; d < singlePadAxis; ++d) outer *= inDims[d];
                const LongType inW = inDims[singlePadAxis];
                const LongType outW = outDims[singlePadAxis];
                const LongType pL = padBefore[singlePadAxis];
                const LongType pR = padAfter[singlePadAxis];
                LongType inner = 1;
                for (int d = singlePadAxis + 1; d < rank; ++d) inner *= inDims[d];
                const size_t unitBytes = static_cast<size_t>(inner) * elemSz;
                const size_t inRowBytes = static_cast<size_t>(inW) * unitBytes;
                const size_t outRowBytes = static_cast<size_t>(outW) * unitBytes;
                const size_t leftBytes = static_cast<size_t>(pL) * unitBytes;
                const size_t rightBytes = static_cast<size_t>(pR) * unitBytes;
                const LongType leftElems = pL * inner;
                const LongType rightElems = pR * inner;
                uint32_t v32 = 0;
                if (elemSz == 4 && !isZeroPadVal) std::memcpy(&v32, &padBits, 4);
                const bool fastZeroInsert2x32 =
                    (mode == 0 && isZeroPadVal && elemSz == 4 && inW == 1 && inner == 1 && pL == 0 && pR == 1);
                const bool fastSingleElem32 =
                    (mode == 0 && elemSz == 4 && inW == 1 && inner == 1 && outW <= 16);
                const bool fastSmallBorder32 =
                    (mode == 0 && elemSz == 4 && leftElems <= 16 && rightElems <= 16);
                auto fillConstElems = [&](uint8_t* ptr, LongType cnt) {
                  if (cnt <= 0) return;
                  if (elemSz == 4 && cnt <= 16) {
                    auto* p32 = reinterpret_cast<uint32_t*>(ptr);
                    for (LongType i = 0; i < cnt; ++i) p32[i] = v32;
                  } else if (isZeroPadVal) {
                    std::memset(ptr, 0, static_cast<size_t>(cnt) * elemSz);
                  } else if (elemSz == 4) {
                    auto* p32 = reinterpret_cast<uint32_t*>(ptr);
                    for (LongType i = 0; i < cnt; ++i) p32[i] = v32;
                  } else if (elemSz == 8) {
                    auto* p64 = reinterpret_cast<uint64_t*>(ptr);
                    for (LongType i = 0; i < cnt; ++i) p64[i] = padBits;
                  } else if (elemSz == 2) {
                    uint16_t v16 = 0;
                    std::memcpy(&v16, &padBits, 2);
                    auto* p16 = reinterpret_cast<uint16_t*>(ptr);
                    for (LongType i = 0; i < cnt; ++i) p16[i] = v16;
                  } else {
                    std::memset(ptr, static_cast<int>(padBits & 0xFFu), static_cast<size_t>(cnt));
                  }
                };
                auto padRows = [&](LongType r0, LongType r1) {
                  if (fastZeroInsert2x32) {
                    const auto* s32 = reinterpret_cast<const uint32_t*>(srcBase);
                    auto* d32 = reinterpret_cast<uint32_t*>(dstBase);
                    PRAGMA_OMP_SIMD
                    for (LongType r = r0; r < r1; ++r) {
                      d32[r * 2] = s32[r];
                      d32[r * 2 + 1] = 0u;
                    }
                    return;
                  }
                  if (fastSingleElem32) {
                    const auto* s32 = reinterpret_cast<const uint32_t*>(srcBase);
                    auto* d32 = reinterpret_cast<uint32_t*>(dstBase);
                    for (LongType r = r0; r < r1; ++r) {
                      uint32_t* dr = d32 + r * outW;
                      for (LongType i = 0; i < pL; ++i) dr[i] = v32;
                      dr[pL] = s32[r];
                      for (LongType i = 0; i < pR; ++i) dr[pL + 1 + i] = v32;
                    }
                    return;
                  }
                  if (fastSmallBorder32) {
                    const LongType inRowElems = inW * inner;
                    const LongType outRowElems = outW * inner;
                    const auto* s32 = reinterpret_cast<const uint32_t*>(srcBase);
                    auto* d32 = reinterpret_cast<uint32_t*>(dstBase);
                    for (LongType r = r0; r < r1; ++r) {
                      uint32_t* dr = d32 + r * outRowElems;
                      const uint32_t* sr = s32 + r * inRowElems;
                      for (LongType i = 0; i < leftElems; ++i) dr[i] = v32;
                      std::memcpy(dr + leftElems, sr, inRowBytes);
                      for (LongType i = 0; i < rightElems; ++i) dr[leftElems + inRowElems + i] = v32;
                    }
                    return;
                  }
                  for (LongType r = r0; r < r1; ++r) {
                    const uint8_t* sRow = srcBase + static_cast<size_t>(r) * inRowBytes;
                    uint8_t* dRow = dstBase + static_cast<size_t>(r) * outRowBytes;
                    if (mode == 0) {
                      if (leftBytes > 0) fillConstElems(dRow, leftElems);
                      std::memcpy(dRow + leftBytes, sRow, inRowBytes);
                      if (rightBytes > 0) fillConstElems(dRow + leftBytes + inRowBytes, rightElems);
                    } else {
                      const LongType edgeOff = (mode == 1) ? 1 : 0;  // REFLECT excludes edge, SYMMETRIC includes edge
                      for (LongType k = 0; k < pL; ++k) {
                        const LongType srcIdx = (pL - 1 - k) + edgeOff;
                        std::memcpy(dRow + static_cast<size_t>(k) * unitBytes,
                                    sRow + static_cast<size_t>(srcIdx) * unitBytes, unitBytes);
                      }
                      std::memcpy(dRow + leftBytes, sRow, inRowBytes);
                      for (LongType k = 0; k < pR; ++k) {
                        const LongType srcIdx = (inW - 1 - edgeOff) - k;
                        std::memcpy(dRow + leftBytes + inRowBytes + static_cast<size_t>(k) * unitBytes,
                                    sRow + static_cast<size_t>(srcIdx) * unitBytes, unitBytes);
                      }
                    }
                  }
                };
                bool ranPar = false;
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_TPU)
                if (outer >= 2 && totalOutBytes >= 32768u) {
                  const int envMax = std::max(1, Environment::getInstance().maxMasterThreads());
                  if (totalOutBytes <= 524288u) {
                    const int cap = std::min(envMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
                    const int nTasks = static_cast<int>(std::min<LongType>(
                        {outer, static_cast<LongType>(cap),
                         std::max<LongType>(2, static_cast<LongType>(totalOutBytes / 32768u))}));
                    if (nTasks > 1) {
                      struct PadCtx { decltype(padRows)* fn; LongType outer; int nTasks; } pctx{&padRows, outer, nTasks};
                      auto pfn = [](int tid, void* raw) {
                        const auto* c = static_cast<const PadCtx*>(raw);
                        const LongType o0 = (c->outer * tid) / c->nTasks;
                        const LongType o1 = (c->outer * (tid + 1)) / c->nTasks;
                        if (o1 > o0) (*(c->fn))(o0, o1);
                      };
                      ranPar = sd::detail::tryRunCpuDecodeSpinTasks(nTasks, pfn, &pctx);
                    }
                  } else {
                    const int cap = std::min(envMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
                    const int nTasks = static_cast<int>(std::min<LongType>(
                        {outer, static_cast<LongType>(cap),
                         std::max<LongType>(2, static_cast<LongType>(totalOutBytes / 65536u))}));
                    if (nTasks > 1) {
                      struct PadCtx { decltype(padRows)* fn; LongType outer; int nTasks; } pctx{&padRows, outer, nTasks};
                      auto pfn = [](int tid, void* raw) {
                        const auto* c = static_cast<const PadCtx*>(raw);
                        const LongType o0 = (c->outer * tid) / c->nTasks;
                        const LongType o1 = (c->outer * (tid + 1)) / c->nTasks;
                        if (o1 > o0) (*(c->fn))(o0, o1);
                      };
                      ranPar = sd::detail::tryRunCpuWideSpinTasks(nTasks, pfn, &pctx);
                    }
                  }
                }
#endif
                if (!ranPar) padRows(0, outer);
              }
            } else {
              // Multi-axis CONSTANT zero-pad: coalesce trailing unpadded dims into contiguous copy unit.
              sbsZeroBytes(dstBase, totalOutBytes);
              int lastPadAxis = rank - 1;
              while (lastPadAxis > 0 && padBefore[lastPadAxis] == 0 && padAfter[lastPadAxis] == 0) {
                --lastPadAxis;
              }
              LongType copyElems = inDims[lastPadAxis];
              for (int d = lastPadAxis + 1; d < rank; ++d) copyElems *= inDims[d];
              const size_t copyBytes = static_cast<size_t>(copyElems) * elemSz;
              LongType outStrides[SD_MAX_RANK];
              outStrides[rank - 1] = 1;
              for (int d = rank - 2; d >= 0; --d) outStrides[d] = outStrides[d + 1] * outDims[d + 1];
              const LongType outerRows = in0->lengthOf() / copyElems;
              LongType coords[SD_MAX_RANK] = {};
              const LongType baseOff = padBefore[lastPadAxis] * outStrides[lastPadAxis];
              if (copyBytes == 4) {
                const auto* s32 = reinterpret_cast<const uint32_t*>(srcBase);
                auto* d32 = reinterpret_cast<uint32_t*>(dstBase);
                for (LongType r = 0; r < outerRows; ++r) {
                  LongType dstElemOff = baseOff;
                  for (int d = 0; d < lastPadAxis; ++d) {
                    dstElemOff += (coords[d] + padBefore[d]) * outStrides[d];
                  }
                  d32[dstElemOff] = s32[r];
                  for (int d = lastPadAxis - 1; d >= 0; --d) {
                    if (++coords[d] < inDims[d]) break;
                    coords[d] = 0;
                  }
                }
              } else {
                for (LongType r = 0; r < outerRows; ++r) {
                  LongType dstElemOff = baseOff;
                  for (int d = 0; d < lastPadAxis; ++d) {
                    dstElemOff += (coords[d] + padBefore[d]) * outStrides[d];
                  }
                  std::memcpy(dstBase + static_cast<size_t>(dstElemOff) * elemSz,
                              srcBase + static_cast<size_t>(r) * copyBytes, copyBytes);
                  for (int d = lastPadAxis - 1; d >= 0; --d) {
                    if (++coords[d] < inDims[d]) break;
                    coords[d] = 0;
                  }
                }
              }
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
    } else if (c0 == 'r' && slot.ident.opName == "rank" && slot.wiring.numInputs == 1 &&
               slot.args.numIArgs == 0 && slot.args.numTArgs == 0) {
      NDArray* in0 = resolveInput(0);
      if (in0 != nullptr) {
        const DataType outDt = (slot.args.numDArgs > 0 && slot.args.dArgs != nullptr)
                                   ? slot.args.dArgs[0]
                                   : DataType::INT64;
        if (outDt == DataType::INT64 || outDt == DataType::INT32 ||
            outDt == DataType::FLOAT32 || outDt == DataType::DOUBLE) {
          const LongType* outShape = nullptr;
          if (!slot.shapeCache.cachedOutputShapes.empty()) {
            const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
            if (cached != nullptr && !ArrayOptions::isView(cached) &&
                ArrayOptions::dataType(cached) == outDt && shape::rank(cached) == 0) {
              outShape = cached;
            }
          }
          if (outShape == nullptr) {
            outShape = ConstantShapeHelper::getInstance().scalarShapeInfo(outDt);
          }
          NDArray* outArr = acquireOwnedMetaOutput(outShape, outDt);
          if (outArr != nullptr) {
            const LongType rk = static_cast<LongType>(in0->rankOf());
            if (outDt == DataType::INT64) *outArr->bufferAsT<LongType>() = rk;
            else if (outDt == DataType::INT32) *outArr->bufferAsT<int32_t>() = static_cast<int32_t>(rk);
            else if (outDt == DataType::FLOAT32) *outArr->bufferAsT<float>() = static_cast<float>(rk);
            else *outArr->bufferAsT<double>() = static_cast<double>(rk);
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
    } else if (c0 == 'r' && slot.ident.opName == "range" && slot.wiring.numInputs <= 3) {
      // Inline CPU range for FLOAT32 / INT64 / INT32 (uses range.h exact length + non-FMA element formula).
      const bool hasDArg = (slot.args.numDArgs > 0 && slot.args.dArgs != nullptr);
      DataType outDt = DataType::UNKNOWN;
      bool isIntMode = false;
      LongType steps = 0;
      double startD = 0.0, limitD = 0.0, deltaD = 1.0;
      LongType startI = 0, limitI = 0, deltaI = 1;
      bool okRange = false;
      if (slot.wiring.numInputs > 0) {
        NDArray* a0 = resolveInput(0);
        NDArray* a1 = (slot.wiring.numInputs >= 2) ? resolveInput(1) : nullptr;
        NDArray* a2 = (slot.wiring.numInputs >= 3) ? resolveInput(2) : nullptr;
        if (a0 != nullptr && !a0->isEmpty() && a0->lengthOf() == 1 && a0->buffer() != nullptr &&
            (slot.wiring.numInputs < 2 || (a1 != nullptr && !a1->isEmpty() && a1->lengthOf() == 1 && a1->buffer() != nullptr)) &&
            (slot.wiring.numInputs < 3 || (a2 != nullptr && !a2->isEmpty() && a2->lengthOf() == 1 && a2->buffer() != nullptr))) {
          const DataType inDt = a0->dataType();
          outDt = hasDArg ? slot.args.dArgs[0] : inDt;
          if (inDt == DataType::FLOAT32 && outDt == DataType::FLOAT32 &&
              (a1 == nullptr || a1->dataType() == DataType::FLOAT32) &&
              (a2 == nullptr || a2->dataType() == DataType::FLOAT32)) {
            if (slot.wiring.numInputs == 1) {
              limitD = static_cast<double>(*a0->bufferAsT<float>());
            } else if (slot.wiring.numInputs == 2) {
              startD = static_cast<double>(*a0->bufferAsT<float>());
              limitD = static_cast<double>(*a1->bufferAsT<float>());
            } else {
              startD = static_cast<double>(*a0->bufferAsT<float>());
              limitD = static_cast<double>(*a1->bufferAsT<float>());
              deltaD = static_cast<double>(*a2->bufferAsT<float>());
            }
            if (std::isfinite(startD) && std::isfinite(limitD) && std::isfinite(deltaD) &&
                limitD != startD && deltaD != 0.0) {
              steps = sd::ops::helpers::rangeLengthFloat(startD, limitD, deltaD);
              isIntMode = false;
              okRange = (steps > 0);
            }
          } else if ((inDt == DataType::INT64 || inDt == DataType::INT32) &&
                     (outDt == DataType::INT64 || outDt == DataType::INT32)) {
            LongType v0 = 0, v1 = 0, v2 = 1;
            const bool r0 = readScalarInt(a0, v0);
            const bool r1 = (a1 == nullptr) ? true : readScalarInt(a1, v1);
            const bool r2 = (a2 == nullptr) ? true : readScalarInt(a2, v2);
            if (r0 && r1 && r2) {
              if (slot.wiring.numInputs == 1) {
                limitI = v0;
              } else if (slot.wiring.numInputs == 2) {
                startI = v0;
                limitI = v1;
              } else {
                startI = v0;
                limitI = v1;
                deltaI = v2;
              }
              if (limitI != startI && deltaI != 0) {
                steps = sd::ops::helpers::rangeLengthInteger(startI, limitI, deltaI);
                isIntMode = true;
                okRange = (steps > 0);
              }
            }
          }
        }
      } else if (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) {
        if (slot.args.numIArgs == 1) {
          limitI = slot.args.iArgs[0];
        } else if (slot.args.numIArgs == 2) {
          startI = slot.args.iArgs[0];
          limitI = slot.args.iArgs[1];
        } else {
          startI = slot.args.iArgs[0];
          limitI = slot.args.iArgs[1];
          deltaI = slot.args.iArgs[2];
        }
        outDt = hasDArg ? slot.args.dArgs[0]
                        : (limitI > DataTypeUtils::max<int>() ? DataType::INT64 : DataType::INT32);
        if ((outDt == DataType::INT64 || outDt == DataType::INT32) && limitI != startI && deltaI != 0) {
          steps = sd::ops::helpers::rangeLengthInteger(startI, limitI, deltaI);
          isIntMode = true;
          okRange = (steps > 0);
        }
      } else if (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) {
        if (slot.args.numTArgs == 1) {
          limitD = slot.args.tArgs[0];
        } else if (slot.args.numTArgs == 2) {
          startD = slot.args.tArgs[0];
          limitD = slot.args.tArgs[1];
        } else {
          startD = slot.args.tArgs[0];
          limitD = slot.args.tArgs[1];
          deltaD = slot.args.tArgs[2];
        }
        outDt = hasDArg ? slot.args.dArgs[0] : static_cast<DataType>(sd::env_defaultFloatDataType());
        if (outDt == DataType::FLOAT32 && std::isfinite(startD) && std::isfinite(limitD) &&
            std::isfinite(deltaD) && limitD != startD && deltaD != 0.0) {
          steps = sd::ops::helpers::rangeLengthFloat(startD, limitD, deltaD);
          isIntMode = false;
          okRange = (steps > 0);
        }
      }
      if (okRange && steps > 0 && steps <= 4194304) {
        const LongType* outShape = ConstantShapeHelper::getInstance().vectorShapeInfo(steps, outDt);
        NDArray* outArr = acquireOwnedMetaOutput(outShape, outDt);
        if (outArr != nullptr && outArr->dataBuffer() != nullptr) {
          if (!isIntMode && outDt == DataType::FLOAT32) {
            float* dst = outArr->bufferAsT<float>();
            const float sf = static_cast<float>(startD);
            const float df = static_cast<float>(deltaD);
            for (LongType i = 0; i < steps; ++i) {
              dst[i] = sd::ops::helpers::rangeElementValue<float>(i, sf, df);
            }
          } else if (isIntMode && outDt == DataType::INT64) {
            LongType* dst = outArr->bufferAsT<LongType>();
            for (LongType i = 0; i < steps; ++i) {
              dst[i] = sd::ops::helpers::rangeElementValue<LongType>(i, startI, deltaI);
            }
          } else if (isIntMode && outDt == DataType::INT32) {
            int32_t* dst = outArr->bufferAsT<int32_t>();
            const int32_t si = static_cast<int32_t>(startI);
            const int32_t di = static_cast<int32_t>(deltaI);
            for (LongType i = 0; i < steps; ++i) {
              dst[i] = sd::ops::helpers::rangeElementValue<int32_t>(i, si, di);
            }
          } else {
            return false;
          }
          outArr->tickWriteHost();
          dirtySlotGenerations[outSi] = currentDirtyGeneration;
          slot.bumpGeneration();
          return true;
        }
      }
    } else if (c0 == 'g' && slot.ident.opName == "gather" && slot.wiring.numInputs == 2 &&
               slot.args.numDArgs == 0 && slot.args.numIArgs <= 1 &&
               (slot.args.numIArgs == 0 ||
                (slot.args.iArgs != nullptr && (slot.args.iArgs[0] == 0 || slot.args.iArgs[0] == -1)))) {
      NDArray* data = resolveInput(0);
      NDArray* idxArr = resolveInput(1);
      if (data != nullptr && idxArr != nullptr && !data->isEmpty() && !idxArr->isEmpty() &&
          data->buffer() != nullptr && idxArr->buffer() != nullptr &&
          data->rankOf() == 1 && (data->lengthOf() <= 1 || data->strideAt(0) == 1) &&
          (data->dataType() == DataType::INT64 || data->dataType() == DataType::INT32) &&
          idxArr->rankOf() <= 1 && idxArr->lengthOf() == 1) {
        LongType idx = 0;
        if (readScalarInt(idxArr, idx)) {
          const LongType len = data->lengthOf();
          if (idx < 0) idx += len;
          if (idx >= 0 && idx < len) {
            const DataType outDt = data->dataType();
            const LongType* outShape = (idxArr->rankOf() == 0)
                                           ? ConstantShapeHelper::getInstance().scalarShapeInfo(outDt)
                                           : ConstantShapeHelper::getInstance().vectorShapeInfo(1, outDt);
            NDArray* outArr = acquireOwnedMetaOutput(outShape, outDt);
            if (outArr != nullptr) {
              if (outDt == DataType::INT64) *outArr->bufferAsT<LongType>() = data->bufferAsT<LongType>()[idx];
              else *outArr->bufferAsT<int32_t>() = data->bufferAsT<int32_t>()[idx];
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          }
        }
      }
    }
  }
  return false;
}

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_TPU)
// Fast inline CPU multi-output split / split_v for dense C-order non-string inputs:
// bypasses Context/ShapeList/calculateOutputShape/KernelSelection and reuses CpuSbsReusePool
// buffers across all split outputs (eliminates 120-240 us/call on Kokoro BiLSTM splits & Piper split_v).
static bool tryExecuteCpuInlineSplitSlot(
    NativeDynamicShapePlan* plan,
    NativeSlot* slots,
    NDArray** outputSlots,
    int totalOutputSlots,
    SlotBufferInfo* slotOwnership,
    sd::graph::Context** contextPool,
    std::vector<uint32_t>& dirtySlotGenerations,
    uint32_t currentDirtyGeneration,
    NDArray** externalArrays,
    int numExt,
    int slotIdx,
    bool updateOwnershipNow) {
  NativeSlot& slot = slots[slotIdx];
  const int numSplits = slot.wiring.numOutputs;
  if (numSplits < 2 || numSplits > 16 || slot.wiring.outputSlotIndices == nullptr ||
      slot.wiring.inputSourceIndices == nullptr || slot.ident.opName.empty() ||
      slot.args.numDArgs != 0 || slot.args.numTArgs != 0) {
    return false;
  }
  if (contextPool != nullptr && contextPool[slotIdx] != nullptr &&
      contextPool[slotIdx]->engine() != samediff::ENGINE_ANY) {
    return false;
  }
  const bool isSplit = (slot.ident.opName == "split");
  const bool isSplitV = (!isSplit && slot.ident.opName == "split_v");
  if (!isSplit && !isSplitV) return false;

  auto resolveInput = [&](int inputOrdinal) -> NDArray* {
    if (inputOrdinal < 0 || inputOrdinal >= slot.wiring.numInputs) return nullptr;
    const int src = slot.wiring.inputSourceIndices[inputOrdinal];
    return (src < 0)
        ? ((-(src + 1) < numExt) ? externalArrays[-(src + 1)] : nullptr)
        : ((src < totalOutputSlots) ? outputSlots[src] : nullptr);
  };
  auto readScalarInt = [](NDArray* arr, LongType& outVal) -> bool {
    if (arr == nullptr || arr->isEmpty() || arr->lengthOf() != 1 || arr->buffer() == nullptr) return false;
    const DataType dt = arr->dataType();
    if (dt == DataType::INT64) { outVal = *arr->bufferAsT<LongType>(); return true; }
    if (dt == DataType::INT32) { outVal = static_cast<LongType>(*arr->bufferAsT<int32_t>()); return true; }
    return false;
  };

  NDArray* in0 = nullptr;
  LongType axis = 0;
  LongType chunkSizes[16];
  if (isSplit) {
    if (slot.args.numIArgs < 1 || slot.args.iArgs == nullptr || slot.args.iArgs[0] != numSplits) {
      return false;
    }
    if (slot.wiring.numInputs == 1) {
      in0 = resolveInput(0);
      if (slot.args.numIArgs >= 2) axis = slot.args.iArgs[1];
    } else if (slot.wiring.numInputs == 2) {
      NDArray* a = resolveInput(0);
      NDArray* b = resolveInput(1);
      if (a == nullptr || b == nullptr) return false;
      if (a->isScalar() && !b->isScalar()) {
        in0 = b;
        if (slot.args.numIArgs == 2) {
          axis = slot.args.iArgs[1];
        } else if (!readScalarInt(a, axis)) {
          return false;
        }
      } else if (b->isScalar() && !a->isScalar()) {
        in0 = a;
        if (slot.args.numIArgs == 2) {
          axis = slot.args.iArgs[1];
        } else if (!readScalarInt(b, axis)) {
          return false;
        }
      } else {
        return false;
      }
    } else {
      return false;
    }
  } else {
    if (slot.wiring.numInputs < 2 || slot.wiring.numInputs > 3) return false;
    in0 = resolveInput(0);
    NDArray* sizesArr = resolveInput(1);
    if (sizesArr == nullptr || sizesArr->isEmpty() || sizesArr->buffer() == nullptr ||
        sizesArr->lengthOf() != numSplits || !shape::isDenseRowMajor(sizesArr->shapeInfo())) {
      return false;
    }
    if (sizesArr->dataType() == DataType::INT64) {
      const LongType* sp = sizesArr->bufferAsT<LongType>();
      for (int e = 0; e < numSplits; ++e) chunkSizes[e] = sp[e];
    } else if (sizesArr->dataType() == DataType::INT32) {
      const int32_t* sp = sizesArr->bufferAsT<int32_t>();
      for (int e = 0; e < numSplits; ++e) chunkSizes[e] = static_cast<LongType>(sp[e]);
    } else {
      return false;
    }
    if (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) {
      axis = slot.args.iArgs[0];
    } else if (slot.wiring.numInputs > 2) {
      if (!readScalarInt(resolveInput(2), axis)) return false;
    }
  }

  if (in0 == nullptr || in0->isEmpty() || in0->dataBuffer() == nullptr ||
      in0->dataBuffer()->primary() == nullptr || in0->hasPaddedBuffer() ||
      DataTypeUtils::isS(in0->dataType())) {
    return false;
  }
  const int xRank = in0->rankOf();
  if (xRank < 1 || xRank > SD_MAX_RANK) {
    return false;
  }
  if (axis < 0) axis += xRank;
  if (axis < 0 || axis >= xRank) return false;
  const bool inDenseC = (xRank <= 1 || in0->ordering() == 'c') && shape::isDenseRowMajor(in0->shapeInfo());
  const bool inTranspose2dF32 =
      (!inDenseC && in0->dataType() == DataType::FLOAT32 && xRank >= 2 && axis == xRank - 2 &&
       in0->stridesOf()[xRank - 2] == 1 && in0->stridesOf()[xRank - 1] >= in0->sizeAt(xRank - 2));
  if (!inDenseC && !inTranspose2dF32) {
    return false;
  }
  const LongType axisLen = in0->sizeAt(axis);
  if (axisLen <= 0) return false;

  if (isSplit) {
    if ((axisLen % numSplits) != 0) return false;
    const LongType cs = axisLen / numSplits;
    for (int e = 0; e < numSplits; ++e) chunkSizes[e] = cs;
  } else {
    LongType sum = 0;
    for (int e = 0; e < numSplits; ++e) {
      if (chunkSizes[e] <= 0) return false;
      sum += chunkSizes[e];
    }
    if (sum != axisLen) return false;
  }

  const DataType dt = in0->dataType();
  const size_t elemSz = in0->sizeOfT();
  if (elemSz == 0) return false;

  int outSis[16];
  for (int e = 0; e < numSplits; ++e) {
    const int osi = slot.wiring.outputSlotIndices[e];
    if (osi < 0 || osi >= totalOutputSlots) return false;
    for (int p = 0; p < e; ++p) {
      if (outSis[p] == osi) return false;
    }
    outSis[e] = osi;
  }

  LongType baseDims[SD_MAX_RANK];
  for (int d = 0; d < xRank; ++d) baseDims[d] = in0->sizeAt(d);

  NDArray* outArrs[16];
  const LongType* wantShapes[16];
  bool newlyCreated[16];
  for (int e = 0; e < numSplits; ++e) {
    outArrs[e] = nullptr;
    wantShapes[e] = nullptr;
    newlyCreated[e] = false;
  }

  auto releaseNewlyCreated = [&]() {
    for (int e = 0; e < numSplits; ++e) {
      if (newlyCreated[e] && outArrs[e] != nullptr) {
        if (tlCpuSbsReusePool != nullptr) {
          tlCpuSbsReusePool->put(outArrs[e]);
        } else {
          delete outArrs[e];
        }
        outArrs[e] = nullptr;
      }
    }
  };

  for (int e = 0; e < numSplits; ++e) {
    LongType dims[SD_MAX_RANK];
    for (int d = 0; d < xRank; ++d) dims[d] = baseDims[d];
    dims[axis] = chunkSizes[e];
    const int osi = outSis[e];
    NDArray* existing = outputSlots[osi];
    bool reuse =
        (existing != nullptr && !existing->isView() && existing->dataBuffer() != nullptr &&
         existing->dataBuffer()->primary() != nullptr && existing->dataType() == dt &&
         !existing->hasPaddedBuffer() && existing->rankOf() == xRank &&
         (xRank <= 1 || existing->ordering() == 'c') &&
         shape::isDenseRowMajor(existing->shapeInfo()) &&
         existing->dataBuffer() != in0->dataBuffer());
    if (reuse && slotOwnership != nullptr) {
      const auto own = slotOwnership[osi].ownership;
      if (own != BufferOwnership::SLOT_OWNED && own != BufferOwnership::WORKSPACE) reuse = false;
    }
    if (reuse) {
      const LongType* exDims = shape::shapeOf(existing->shapeInfo());
      for (int d = 0; d < xRank; ++d) {
        if (exDims[d] != dims[d]) { reuse = false; break; }
      }
    }
    if (existing != nullptr) {
      if (!reuse) { releaseNewlyCreated(); return false; }
      outArrs[e] = existing;
      wantShapes[e] = existing->shapeInfo();
    } else {
      const LongType* ws = ConstantShapeHelper::getInstance().createShapeInfo(dt, 'c', xRank, dims);
      if (ws == nullptr) { releaseNewlyCreated(); return false; }
      NDArray* fresh = takeFromCpuSbsReusePool(ws, dt, false);
      if (fresh == nullptr) {
        fresh = new NDArray(const_cast<LongType*>(ws), true, LaunchContext::defaultContext(), false);
      }
      if (fresh == nullptr || fresh->dataBuffer() == nullptr || fresh->dataBuffer()->primary() == nullptr ||
          fresh->dataBuffer() == in0->dataBuffer()) {
        if (fresh != nullptr) {
          if (tlCpuSbsReusePool != nullptr) tlCpuSbsReusePool->put(fresh);
          else delete fresh;
        }
        releaseNewlyCreated();
        return false;
      }
      outArrs[e] = fresh;
      wantShapes[e] = ws;
      newlyCreated[e] = true;
    }
  }

  for (int e = 0; e < numSplits; ++e) {
    for (int p = 0; p < e; ++p) {
      if (outArrs[e]->dataBuffer() == outArrs[p]->dataBuffer()) {
        releaseNewlyCreated();
        return false;
      }
    }
  }

  (void)updateOwnershipNow;
  if (slot.shapeCache.cachedOutputShapes.size() < static_cast<size_t>(numSplits)) {
    slot.shapeCache.cachedOutputShapes.resize(static_cast<size_t>(numSplits), nullptr);
  }
  for (int e = 0; e < numSplits; ++e) {
    if (newlyCreated[e]) {
      const int osi = outSis[e];
      plan->writeOutputSlot(osi, outArrs[e], "cpu-inline-split-fast");
      slot.shapeCache.cachedOutputShapes[static_cast<size_t>(e)] = wantShapes[e];
      if (contextPool != nullptr && contextPool[slotIdx] != nullptr) {
        contextPool[slotIdx]->setOutputArray(e, outArrs[e]);
      }
      if (slotOwnership != nullptr && outArrs[e]->dataBuffer() != nullptr) {
        resetSlotBufferOwnership(slotOwnership, totalOutputSlots, osi);
        auto& info = slotOwnership[osi];
        info.deviceId = outArrs[e]->dataBuffer()->deviceId();
        info.ownership = BufferOwnership::SLOT_OWNED;
        info.parentSlotIdx = -1;
        info.dataBuffer = outArrs[e]->dataBuffer();
      }
    }
  }

  LongType outer = 1;
  for (int d = 0; d < axis; ++d) outer *= baseDims[d];
  LongType inner = 1;
  for (int d = axis + 1; d < xRank; ++d) inner *= baseDims[d];
  const size_t innerBytes = static_cast<size_t>(inner) * elemSz;
  const size_t rowSrcBytes = static_cast<size_t>(axisLen) * innerBytes;
  size_t chunkBytes[16];
  size_t chunkOffs[16];
  uint8_t* dstPtrs[16];
  size_t offAcc = 0;
  for (int e = 0; e < numSplits; ++e) {
    chunkOffs[e] = offAcc;
    chunkBytes[e] = static_cast<size_t>(chunkSizes[e]) * innerBytes;
    offAcc += chunkBytes[e];
    dstPtrs[e] = static_cast<uint8_t*>(outArrs[e]->bufferWithOffset(0));
  }
  const auto* srcBase = static_cast<const uint8_t*>(in0->bufferWithOffset(0));
  const size_t totalBytes = static_cast<size_t>(outer) * rowSrcBytes;

  if (inTranspose2dF32) {
    const LongType cols = baseDims[xRank - 1];
    const LongType* inStride = in0->stridesOf();
    const LongType tColStride = inStride[xRank - 1];
    const auto* fSrcBase = static_cast<const float*>(in0->bufferWithOffset(0));
    LongType coords[SD_MAX_RANK] = {};
    for (LongType o = 0; o < outer; ++o) {
      LongType outerOff = 0;
      for (int d = 0; d < axis; ++d) outerOff += coords[d] * inStride[d];
      LongType pos = 0;
      for (int e = 0; e < numSplits; ++e) {
        const LongType rows = chunkSizes[e];
        auto* fDst = reinterpret_cast<float*>(dstPtrs[e]) + o * rows * cols;
        sbsTranspose2dSliceF32(fSrcBase + outerOff + pos, fDst, rows, cols, tColStride);
        pos += rows;
      }
      for (int d = axis - 1; d >= 0; --d) {
        if (++coords[d] < baseDims[d]) break;
        coords[d] = 0;
      }
    }
  } else if (outer == 1) {
    if (totalBytes >= 262144u) {
      for (int e = 0; e < numSplits; ++e) {
        const size_t cb = chunkBytes[e];
        const uint8_t* sPtr = srcBase + chunkOffs[e];
        uint8_t* dPtr = dstPtrs[e];
        if (cb >= 262144u) {
          const int maxW = std::min(std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()),
                                    std::max(1, Environment::getInstance().maxMasterThreads()));
          const int nTasks = std::min(maxW, static_cast<int>(cb / 65536u));
          if (nTasks > 1) {
            struct CopyCtx { const uint8_t* s; uint8_t* d; size_t cb; int nTasks; } ctx{sPtr, dPtr, cb, nTasks};
            auto fn = [](int tid, void* raw) {
              const auto* c = static_cast<const CopyCtx*>(raw);
              const size_t b0 = (c->cb * static_cast<size_t>(tid)) / static_cast<size_t>(c->nTasks);
              const size_t b1 = (c->cb * static_cast<size_t>(tid + 1)) / static_cast<size_t>(c->nTasks);
              if (b1 > b0) std::memcpy(c->d + b0, c->s + b0, b1 - b0);
            };
            if (sd::detail::tryRunCpuWideSpinTasks(nTasks, fn, &ctx)) continue;
          }
        }
        std::memcpy(dPtr, sPtr, cb);
      }
    } else {
      for (int e = 0; e < numSplits; ++e) {
        std::memcpy(dstPtrs[e], srcBase + chunkOffs[e], chunkBytes[e]);
      }
    }
  } else {
    auto copyRowRange = [&](LongType o0, LongType o1) {
      for (LongType o = o0; o < o1; ++o) {
        const uint8_t* rowSrc = srcBase + static_cast<size_t>(o) * rowSrcBytes;
        for (int e = 0; e < numSplits; ++e) {
          std::memcpy(dstPtrs[e] + static_cast<size_t>(o) * chunkBytes[e], rowSrc + chunkOffs[e], chunkBytes[e]);
        }
      }
    };
    bool ranPar = false;
    if (outer >= 2 && totalBytes >= 262144u) {
      const int maxW = std::min(std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()),
                                std::max(1, Environment::getInstance().maxMasterThreads()));
      const int nTasks = std::min<int>(maxW, static_cast<int>(std::min<LongType>(outer, 64)));
      if (nTasks > 1) {
        struct SplitRowCtx { decltype(copyRowRange)* fn; LongType outer; int nTasks; } ctx{&copyRowRange, outer, nTasks};
        auto fn = [](int tid, void* raw) {
          const auto* c = static_cast<const SplitRowCtx*>(raw);
          const LongType o0 = (c->outer * tid) / c->nTasks;
          const LongType o1 = (c->outer * (tid + 1)) / c->nTasks;
          if (o1 > o0) (*(c->fn))(o0, o1);
        };
        ranPar = sd::detail::tryRunCpuWideSpinTasks(nTasks, fn, &ctx);
      }
    }
    if (!ranPar) copyRowRange(0, outer);
  }

  for (int e = 0; e < numSplits; ++e) {
    outArrs[e]->tickWriteHost();
    dirtySlotGenerations[outSis[e]] = currentDirtyGeneration;
  }
  slot.bumpGeneration();
  return true;
}

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && NOT_EXCLUDED(OP_lstmLayer)
// Fast inline CPU FP32 bS=1 lstmLayer dispatch: bypasses Context/ShapeList/calculateOutputShape/
// KernelSelection/DelegatedOp wrapper overhead (~65-115 us/call on Kokoro's 12 BiLSTMs) and reuses
// CpuSbsReusePool output buffers across all 1 or 3 outputs (h, optional hL/cL).
static bool tryExecuteCpuInlineLstmSlot(
    NativeDynamicShapePlan* plan,
    NativeSlot* slots,
    NDArray** outputSlots,
    int totalOutputSlots,
    SlotBufferInfo* slotOwnership,
    sd::graph::Context** contextPool,
    std::vector<uint32_t>& dirtySlotGenerations,
    uint32_t currentDirtyGeneration,
    NDArray** externalArrays,
    int numExt,
    int slotIdx,
    bool updateOwnershipNow) {
  NativeSlot& slot = slots[slotIdx];
  const int numOuts = slot.wiring.numOutputs;
  if ((numOuts != 1 && numOuts != 3) || slot.ident.opName != "lstmLayer" ||
      slot.wiring.outputSlotIndices == nullptr || slot.wiring.inputSourceIndices == nullptr ||
      slot.args.numDArgs != 0 || slot.args.numIArgs < 5 || slot.args.iArgs == nullptr ||
      slot.args.numBArgs < 8 || slot.args.bArgs == nullptr ||
      slot.args.numTArgs < 1 || slot.args.tArgs == nullptr) {
    return false;
  }
  if (contextPool != nullptr && contextPool[slotIdx] != nullptr &&
      contextPool[slotIdx]->engine() != samediff::ENGINE_ANY) {
    return false;
  }
  const LongType dataFormat = slot.args.iArgs[0];
  const LongType directionMode = slot.args.iArgs[1];
  const LongType gateAct = slot.args.iArgs[2];
  const LongType cellAct = slot.args.iArgs[3];
  const LongType outAct = slot.args.iArgs[4];
  if ((dataFormat != 0 && dataFormat != 1) || directionMode < 0 || directionMode > 3 ||
      gateAct != 2 || cellAct != 0 || outAct != 0) {
    return false;
  }
  if (slot.args.tArgs[0] != 0.0) return false;  // cellClip != 0
  const bool hasBiases = slot.args.bArgs[0];
  const bool hasSeqLen = slot.args.bArgs[1];
  const bool hasInitH = slot.args.bArgs[2];
  const bool hasInitC = slot.args.bArgs[3];
  const bool hasPH = slot.args.bArgs[4];
  const bool retFullSeq = slot.args.bArgs[5];
  const bool retLastH = slot.args.bArgs[6];
  const bool retLastC = slot.args.bArgs[7];
  if (hasSeqLen || hasPH || !retFullSeq || (retLastH != retLastC) || (hasInitH != hasInitC)) {
    return false;
  }
  const int expectedOuts = retLastH ? 3 : 1;
  if (numOuts != expectedOuts) return false;
  const int expectedIns = 3 + (hasBiases ? 1 : 0) + (hasInitH ? 2 : 0);
  if (slot.wiring.numInputs != expectedIns) return false;

  auto resolveInput = [&](int inputOrdinal) -> NDArray* {
    const int src = slot.wiring.inputSourceIndices[inputOrdinal];
    return (src < 0)
        ? ((-(src + 1) < numExt) ? externalArrays[-(src + 1)] : nullptr)
        : ((src < totalOutputSlots) ? outputSlots[src] : nullptr);
  };
  NDArray* x = resolveInput(0);
  NDArray* Wx = resolveInput(1);
  NDArray* Wr = resolveInput(2);
  int inIdx = 3;
  NDArray* b = hasBiases ? resolveInput(inIdx++) : nullptr;
  NDArray* hI = hasInitH ? resolveInput(inIdx++) : nullptr;
  NDArray* cI = hasInitC ? resolveInput(inIdx++) : nullptr;
  if (x == nullptr || Wx == nullptr || Wr == nullptr ||
      x->isEmpty() || Wx->isEmpty() || Wr->isEmpty() ||
      x->dataType() != DataType::FLOAT32 || Wx->dataType() != DataType::FLOAT32 ||
      Wr->dataType() != DataType::FLOAT32 || x->rankOf() != 3 ||
      x->hasPaddedBuffer() || Wx->hasPaddedBuffer() || Wr->hasPaddedBuffer()) {
    return false;
  }
  if ((b != nullptr && (b->isEmpty() || b->dataType() != DataType::FLOAT32 || b->hasPaddedBuffer())) ||
      (hI != nullptr && (hI->isEmpty() || hI->dataType() != DataType::FLOAT32 || hI->hasPaddedBuffer())) ||
      (cI != nullptr && (cI->isEmpty() || cI->dataType() != DataType::FLOAT32 || cI->hasPaddedBuffer()))) {
    return false;
  }

  const LongType sL = x->sizeAt(static_cast<int>(dataFormat));
  const LongType bS = (dataFormat == 0) ? x->sizeAt(1) : x->sizeAt(0);
  const LongType nIn = x->sizeAt(2);
  if (bS != 1 || sL <= 0 || nIn <= 0) return false;
  const LongType fourOut = Wx->sizeAt(-1);
  if (fourOut <= 0 || (fourOut % 4) != 0) return false;
  const LongType nOut = fourOut / 4;
  if (directionMode < 2) {
    if (Wx->rankOf() != 2 || Wx->sizeAt(0) != nIn || Wr->rankOf() != 2 || Wr->sizeAt(0) != nOut ||
        Wr->sizeAt(1) != fourOut) {
      return false;
    }
    if (b != nullptr && (b->rankOf() != 1 || b->sizeAt(0) != fourOut)) return false;
    if (hI != nullptr && (hI->rankOf() != 2 || hI->sizeAt(0) != bS || hI->sizeAt(1) != nOut)) return false;
    if (cI != nullptr && (cI->rankOf() != 2 || cI->sizeAt(0) != bS || cI->sizeAt(1) != nOut)) return false;
  } else {
    if (Wx->rankOf() != 3 || Wx->sizeAt(0) != 2 || Wx->sizeAt(1) != nIn ||
        Wr->rankOf() != 3 || Wr->sizeAt(0) != 2 || Wr->sizeAt(1) != nOut || Wr->sizeAt(2) != fourOut) {
      return false;
    }
    if (b != nullptr && (b->rankOf() != 2 || b->sizeAt(0) != 2 || b->sizeAt(1) != fourOut)) return false;
    if (hI != nullptr && (hI->rankOf() != 3 || hI->sizeAt(0) != 2 || hI->sizeAt(1) != bS || hI->sizeAt(2) != nOut)) return false;
    if (cI != nullptr && (cI->rankOf() != 3 || cI->sizeAt(0) != 2 || cI->sizeAt(1) != bS || cI->sizeAt(2) != nOut)) return false;
  }

  const LongType hOutC = (directionMode == 3) ? (2 * nOut) : nOut;
  int outRanks[3] = {3, directionMode < 2 ? 2 : 3, directionMode < 2 ? 2 : 3};
  LongType outDims[3][3];
  if (dataFormat == 0) {
    outDims[0][0] = sL; outDims[0][1] = bS; outDims[0][2] = hOutC;
  } else {
    outDims[0][0] = bS; outDims[0][1] = sL; outDims[0][2] = hOutC;
  }
  if (directionMode < 2) {
    outDims[1][0] = bS; outDims[1][1] = nOut; outDims[1][2] = 0;
    outDims[2][0] = bS; outDims[2][1] = nOut; outDims[2][2] = 0;
  } else {
    outDims[1][0] = 2; outDims[1][1] = bS; outDims[1][2] = nOut;
    outDims[2][0] = 2; outDims[2][1] = bS; outDims[2][2] = nOut;
  }

  int outSis[3] = {-1, -1, -1};
  NDArray* outArrs[3] = {nullptr, nullptr, nullptr};
  const LongType* wantShapes[3] = {nullptr, nullptr, nullptr};
  bool newlyCreated[3] = {false, false, false};
  auto releaseNewlyCreated = [&]() {
    for (int e = 0; e < numOuts; ++e) {
      if (newlyCreated[e] && outArrs[e] != nullptr) {
        if (tlCpuSbsReusePool != nullptr) tlCpuSbsReusePool->put(outArrs[e]);
        else delete outArrs[e];
        outArrs[e] = nullptr;
      }
    }
  };
  auto aliasesAnyInput = [&](const DataBuffer* db) -> bool {
    return db == nullptr || db == x->dataBuffer() || db == Wx->dataBuffer() || db == Wr->dataBuffer() ||
           (b != nullptr && db == b->dataBuffer()) ||
           (hI != nullptr && db == hI->dataBuffer()) ||
           (cI != nullptr && db == cI->dataBuffer());
  };

  for (int e = 0; e < numOuts; ++e) {
    const int osi = slot.wiring.outputSlotIndices[e];
    if (osi < 0 || osi >= totalOutputSlots) { releaseNewlyCreated(); return false; }
    outSis[e] = osi;
    NDArray* existing = outputSlots[osi];
    bool reuse =
        (existing != nullptr && !existing->isView() && existing->dataBuffer() != nullptr &&
         existing->dataBuffer()->primary() != nullptr && existing->dataType() == DataType::FLOAT32 &&
         !existing->hasPaddedBuffer() && existing->rankOf() == outRanks[e] &&
         existing->ordering() == 'c' && shape::isDenseRowMajor(existing->shapeInfo()) &&
         !aliasesAnyInput(existing->dataBuffer()));
    if (reuse && slotOwnership != nullptr) {
      const auto own = slotOwnership[osi].ownership;
      if (own != BufferOwnership::SLOT_OWNED && own != BufferOwnership::WORKSPACE) reuse = false;
    }
    if (reuse) {
      for (int d = 0; d < outRanks[e]; ++d) {
        if (existing->sizeAt(d) != outDims[e][d]) { reuse = false; break; }
      }
    }
    if (existing != nullptr) {
      if (!reuse) { releaseNewlyCreated(); return false; }
      outArrs[e] = existing;
      wantShapes[e] = existing->shapeInfo();
    } else {
      const LongType* ws = ConstantShapeHelper::getInstance().createShapeInfo(
          DataType::FLOAT32, 'c', outRanks[e], outDims[e]);
      if (ws == nullptr) { releaseNewlyCreated(); return false; }
      NDArray* fresh = takeFromCpuSbsReusePool(ws, DataType::FLOAT32, false);
      if (fresh == nullptr) {
        fresh = new NDArray(const_cast<LongType*>(ws), true, LaunchContext::defaultContext(), false);
      }
      if (fresh == nullptr || fresh->dataBuffer() == nullptr || fresh->dataBuffer()->primary() == nullptr ||
          aliasesAnyInput(fresh->dataBuffer())) {
        if (fresh != nullptr) {
          if (tlCpuSbsReusePool != nullptr) tlCpuSbsReusePool->put(fresh);
          else delete fresh;
        }
        releaseNewlyCreated();
        return false;
      }
      outArrs[e] = fresh;
      wantShapes[e] = ws;
      newlyCreated[e] = true;
    }
  }
  for (int e = 0; e < numOuts; ++e) {
    for (int p = 0; p < e; ++p) {
      if (outArrs[e]->dataBuffer() == outArrs[p]->dataBuffer()) {
        releaseNewlyCreated();
        return false;
      }
    }
  }

  const bool ran = sd::ops::platforms::tryRunCpuDirectF32LstmB1(
      x, Wx, Wr, b, hI, cI, static_cast<int>(directionMode),
      outArrs[0], (numOuts == 3) ? outArrs[1] : nullptr, (numOuts == 3) ? outArrs[2] : nullptr,
      static_cast<int>(dataFormat));
  if (!ran) {
    releaseNewlyCreated();
    return false;
  }

  (void)updateOwnershipNow;
  if (slot.shapeCache.cachedOutputShapes.size() < static_cast<size_t>(numOuts)) {
    slot.shapeCache.cachedOutputShapes.resize(static_cast<size_t>(numOuts), nullptr);
  }
  for (int e = 0; e < numOuts; ++e) {
    const int osi = outSis[e];
    if (newlyCreated[e]) {
      plan->writeOutputSlot(osi, outArrs[e], "cpu-inline-lstm");
      slot.shapeCache.cachedOutputShapes[e] = wantShapes[e];
      if (contextPool != nullptr && contextPool[slotIdx] != nullptr) {
        contextPool[slotIdx]->setOutputArray(e, outArrs[e]);
      }
      if (slotOwnership != nullptr && outArrs[e]->dataBuffer() != nullptr) {
        resetSlotBufferOwnership(slotOwnership, totalOutputSlots, osi);
        auto& info = slotOwnership[osi];
        info.deviceId = outArrs[e]->dataBuffer()->deviceId();
        info.ownership = BufferOwnership::SLOT_OWNED;
        info.parentSlotIdx = -1;
        info.dataBuffer = outArrs[e]->dataBuffer();
      }
    }
    outArrs[e]->tickWriteHost();
    dirtySlotGenerations[osi] = currentDirtyGeneration;
  }
  slot.bumpGeneration();
  return true;
}
#endif
#endif

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_TPU)
static bool tryExecuteCpuInlineElemFastSlot(
    NativeDynamicShapePlan* plan,
    NativeSlot* slots,
    NDArray** outputSlots,
    int totalOutputSlots,
    SlotBufferInfo* slotOwnership,
    sd::graph::Context** contextPool,
    std::vector<uint32_t>& dirtySlotGenerations,
    uint32_t currentDirtyGeneration,
    NDArray** externalArrays,
    int numExt,
    int slotIdx) {
  NativeSlot& slot = slots[slotIdx];
  if (slot.wiring.numOutputs != 1 || slot.wiring.outputSlotIndices == nullptr ||
      slot.wiring.inputSourceIndices == nullptr || slot.ident.opName.empty()) {
    return false;
  }
  if (contextPool != nullptr && contextPool[slotIdx] != nullptr &&
      contextPool[slotIdx]->engine() != samediff::ENGINE_ANY) {
    return false;
  }
  const int outSi = slot.wiring.outputSlotIndices[0];
  if (outSi < 0 || outSi >= totalOutputSlots) return false;
  const char c0 = slot.ident.opName[0];
  if (c0 != 'a' && c0 != 'b' && c0 != 'c' && c0 != 'C' && c0 != 'm' && c0 != 's' && c0 != 'd' && c0 != 'f' &&
      c0 != 'l' && c0 != 't' && c0 != 'e' && c0 != 'g' && c0 != 'n' && c0 != 'p' && c0 != 'r' && c0 != 'w' &&
      c0 != 'W' && c0 != 'x') {
    return false;
  }

  auto resolveInput = [&](int inputOrdinal) -> NDArray* {
    const int src = slot.wiring.inputSourceIndices[inputOrdinal];
    return (src < 0)
               ? ((-(src + 1) < numExt) ? externalArrays[-(src + 1)] : nullptr)
               : ((src < totalOutputSlots) ? outputSlots[src] : nullptr);
  };

  auto acquireDenseF32OutputLike = [&](NDArray* shapeRef) -> NDArray* {
    if (shapeRef == nullptr || shapeRef->isEmpty() || shapeRef->dataType() != DataType::FLOAT32) {
      return nullptr;
    }
    NDArray* existing = outputSlots[outSi];
    if (existing != nullptr) {
      const bool ownWritable =
          !existing->isView() &&
          (slotOwnership == nullptr ||
           slotOwnership[outSi].ownership == BufferOwnership::SLOT_OWNED ||
           slotOwnership[outSi].ownership == BufferOwnership::WORKSPACE);
      if (ownWritable && !existing->isEmpty() && existing->dataType() == DataType::FLOAT32 &&
          existing->dataBuffer() != nullptr && existing->dataBuffer()->primary() != nullptr &&
          existing->isSameShape(shapeRef) && shape::isDenseRowMajor(existing->shapeInfo())) {
        return existing;
      }
      return nullptr;
    }
    const LongType* wantShape = shapeRef->shapeInfo();
    if (ArrayOptions::isView(wantShape) || shapeRef->offset() != 0 || !shape::isDenseRowMajor(wantShape)) {
      LongType dims[SD_MAX_RANK];
      const int rank = shapeRef->rankOf();
      if (rank < 0 || rank > SD_MAX_RANK) return nullptr;
      for (int d = 0; d < rank; ++d) dims[d] = shapeRef->sizeAt(d);
      wantShape = ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', rank, dims);
    }
    NDArray* fresh = takeFromCpuSbsReusePool(wantShape, DataType::FLOAT32, false);
    if (fresh == nullptr) {
      fresh = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
    }
    plan->writeOutputSlot(outSi, fresh, "cpu-inline-elem-fast");
    if (slotOwnership != nullptr && fresh->dataBuffer() != nullptr) {
      resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
      auto& info = slotOwnership[outSi];
      info.deviceId = fresh->dataBuffer()->deviceId();
      info.ownership = BufferOwnership::SLOT_OWNED;
      info.parentSlotIdx = -1;
      info.dataBuffer = fresh->dataBuffer();
    }
    return fresh;
  };

  auto acquireDenseIntOutputLike = [&](NDArray* shapeRef, DataType dt) -> NDArray* {
    if (shapeRef == nullptr || shapeRef->isEmpty() || shapeRef->dataType() != dt ||
        (dt != DataType::INT64 && dt != DataType::INT32)) {
      return nullptr;
    }
    NDArray* existing = outputSlots[outSi];
    if (existing != nullptr) {
      const bool ownWritable =
          !existing->isView() &&
          (slotOwnership == nullptr ||
           slotOwnership[outSi].ownership == BufferOwnership::SLOT_OWNED ||
           slotOwnership[outSi].ownership == BufferOwnership::WORKSPACE);
      if (ownWritable && !existing->isEmpty() && existing->dataType() == dt &&
          existing->dataBuffer() != nullptr && existing->dataBuffer()->primary() != nullptr &&
          existing->isSameShape(shapeRef) && shape::isDenseRowMajor(existing->shapeInfo())) {
        return existing;
      }
      return nullptr;
    }
    const LongType* wantShape = shapeRef->shapeInfo();
    if (ArrayOptions::isView(wantShape) || shapeRef->offset() != 0 || !shape::isDenseRowMajor(wantShape)) {
      LongType dims[SD_MAX_RANK];
      const int rank = shapeRef->rankOf();
      if (rank < 0 || rank > SD_MAX_RANK) return nullptr;
      for (int d = 0; d < rank; ++d) dims[d] = shapeRef->sizeAt(d);
      wantShape = ConstantShapeHelper::getInstance().createShapeInfo(dt, 'c', rank, dims);
    }
    NDArray* fresh = takeFromCpuSbsReusePool(wantShape, dt, false);
    if (fresh == nullptr) {
      fresh = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
    }
    plan->writeOutputSlot(outSi, fresh, "cpu-inline-elem-fast");
    if (slotOwnership != nullptr && fresh->dataBuffer() != nullptr) {
      resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
      auto& info = slotOwnership[outSi];
      info.deviceId = fresh->dataBuffer()->deviceId();
      info.ownership = BufferOwnership::SLOT_OWNED;
      info.parentSlotIdx = -1;
      info.dataBuffer = fresh->dataBuffer();
    }
    return fresh;
  };

  // Unary dense contiguous FP32 ops: leakyrelu, sin
  if (slot.wiring.numInputs == 1 && slot.args.numIArgs == 0 && slot.args.numDArgs == 0) {
    if (((c0 == 'n' && slot.ident.opName == "not") || (c0 == 'b' && slot.ident.opName == "boolean_not")) &&
        (slot.args.numTArgs == 0 ||
         (slot.args.numTArgs == 1 && slot.args.tArgs != nullptr && slot.args.tArgs[0] == 0.0))) {
      NDArray* in0 = resolveInput(0);
      if (in0 != nullptr && !in0->isEmpty() && in0->dataType() == DataType::BOOL &&
          !in0->hasPaddedBuffer() && in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
          shape::isDenseRowMajor(in0->shapeInfo())) {
        const int rank = in0->rankOf();
        if (rank >= 0 && rank <= SD_MAX_RANK) {
          LongType dims[SD_MAX_RANK];
          for (int d = 0; d < rank; ++d) dims[d] = in0->sizeAt(d);
          NDArray* outArr = outputSlots[outSi];
          if (outArr != nullptr) {
            const bool ownWritable =
                !outArr->isView() &&
                (slotOwnership == nullptr ||
                 slotOwnership[outSi].ownership == BufferOwnership::SLOT_OWNED ||
                 slotOwnership[outSi].ownership == BufferOwnership::WORKSPACE);
            if (!ownWritable || outArr->isEmpty() || outArr->dataType() != DataType::BOOL ||
                outArr->dataBuffer() == nullptr || outArr->dataBuffer()->primary() == nullptr ||
                !outArr->isSameShape(in0) || !shape::isDenseRowMajor(outArr->shapeInfo())) {
              outArr = nullptr;
            }
          } else {
            const LongType* wantShape =
                (rank == 0) ? ConstantShapeHelper::getInstance().scalarShapeInfo(DataType::BOOL)
                            : ConstantShapeHelper::getInstance().createShapeInfo(DataType::BOOL, 'c', rank, dims);
            if (wantShape != nullptr) {
              outArr = takeFromCpuSbsReusePool(wantShape, DataType::BOOL, false);
              if (outArr == nullptr) {
                outArr = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
              }
              plan->writeOutputSlot(outSi, outArr, "cpu-inline-elem-fast");
              if (slot.shapeCache.cachedOutputShapes.empty()) slot.shapeCache.cachedOutputShapes.push_back(wantShape);
              else slot.shapeCache.cachedOutputShapes[0] = wantShape;
              if (contextPool != nullptr && contextPool[slotIdx] != nullptr) contextPool[slotIdx]->setOutputArray(0, outArr);
              if (slotOwnership != nullptr && outArr->dataBuffer() != nullptr) {
                resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
                auto& info = slotOwnership[outSi];
                info.deviceId = outArr->dataBuffer()->deviceId();
                info.ownership = BufferOwnership::SLOT_OWNED;
                info.parentSlotIdx = -1;
                info.dataBuffer = outArr->dataBuffer();
              }
            }
          }
          if (outArr != nullptr && outArr->dataBuffer() != in0->dataBuffer()) {
            const auto* xp = static_cast<const uint8_t*>(in0->bufferWithOffset(0));
            auto* zp = static_cast<uint8_t*>(outArr->bufferWithOffset(0));
            const LongType len = in0->lengthOf();
            PRAGMA_OMP_SIMD
            for (LongType i = 0; i < len; ++i) zp[i] = (xp[i] == 0u) ? 1u : 0u;
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
      return false;
    }
    if (c0 == 'r' && slot.ident.opName == "relu" &&
        (slot.args.numTArgs == 0 || (slot.args.numTArgs == 1 && slot.args.tArgs != nullptr && slot.args.tArgs[0] == 0.0))) {
      NDArray* in0 = resolveInput(0);
      if (in0 != nullptr && !in0->isEmpty() && in0->dataType() == DataType::FLOAT32 &&
          in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
          shape::isDenseRowMajor(in0->shapeInfo())) {
        NDArray* outArr = acquireDenseF32OutputLike(in0);
        if (outArr != nullptr) {
          sbsRunReluF32(static_cast<const float*>(in0->bufferWithOffset(0)),
                        static_cast<float*>(outArr->bufferWithOffset(0)),
                        in0->lengthOf());
          outArr->tickWriteHost();
          dirtySlotGenerations[outSi] = currentDirtyGeneration;
          slot.bumpGeneration();
          return true;
        }
      }
      return false;
    }
    auto prepareUnaryF32Input = [&](NDArray* in0, NDArray*& outArr, const float*& xPtr, float*& zPtr) -> bool {
      if (in0 == nullptr || in0->isEmpty() || in0->dataType() != DataType::FLOAT32 ||
          in0->dataBuffer() == nullptr || in0->dataBuffer()->primary() == nullptr ||
          in0->hasPaddedBuffer() || in0->rankOf() < 0 || in0->rankOf() > SD_MAX_RANK) {
        return false;
      }
      const bool denseC = shape::isDenseRowMajor(in0->shapeInfo());
      if (!denseC && in0->ordering() != 'c') return false;
      outArr = acquireDenseF32OutputLike(in0);
      if (outArr == nullptr) return false;
      zPtr = static_cast<float*>(outArr->bufferWithOffset(0));
      if (denseC) {
        xPtr = static_cast<const float*>(in0->bufferWithOffset(0));
        return true;
      }
      if (outArr->dataBuffer() == in0->dataBuffer()) return false;
      sbsCopyStridedToDenseF32(in0, zPtr);
      xPtr = zPtr;
      return true;
    };
    if (c0 == 'l' && slot.ident.opName == "leakyrelu" &&
        (slot.args.numTArgs == 0 || (slot.args.numTArgs == 1 && slot.args.tArgs != nullptr))) {
      NDArray* in0 = resolveInput(0);
      NDArray* outArr = nullptr;
      const float* xPtr = nullptr;
      float* zPtr = nullptr;
      if (!prepareUnaryF32Input(in0, outArr, xPtr, zPtr)) return false;
      const float alpha = (slot.args.numTArgs >= 1 && slot.args.tArgs != nullptr)
                              ? static_cast<float>(slot.args.tArgs[0])
                              : 0.01f;
      sbsRunLeakyReluF32(xPtr, zPtr, alpha, in0->lengthOf());
      outArr->tickWriteHost();
      dirtySlotGenerations[outSi] = currentDirtyGeneration;
      slot.bumpGeneration();
      return true;
    }
    if (c0 == 's' && slot.ident.opName == "sin" && slot.args.numTArgs == 0) {
      NDArray* in0 = resolveInput(0);
      NDArray* outArr = nullptr;
      const float* xPtr = nullptr;
      float* zPtr = nullptr;
      if (!prepareUnaryF32Input(in0, outArr, xPtr, zPtr)) return false;
      sbsRunSinF32(xPtr, zPtr, in0->lengthOf());
      outArr->tickWriteHost();
      dirtySlotGenerations[outSi] = currentDirtyGeneration;
      slot.bumpGeneration();
      return true;
    }
    if (slot.args.numTArgs == 0) {
      const bool isTanh = (c0 == 't' && slot.ident.opName == "tanh");
      const bool isSigmoid = (c0 == 's' && slot.ident.opName == "sigmoid");
      const bool isExp = (c0 == 'e' && slot.ident.opName == "exp");
      const bool isNeg = (c0 == 'n' && slot.ident.opName == "neg");
      const bool isSqrt = (c0 == 's' && slot.ident.opName == "sqrt");
      const bool isRsqrt = (c0 == 'r' && slot.ident.opName == "rsqrt");
      const bool isSquare = (c0 == 's' && slot.ident.opName == "square");
      const bool isPreciseGelu = (c0 == 'p' && slot.ident.opName == "precise_gelu");
      if (isTanh || isSigmoid || isExp || isNeg || isSqrt || isRsqrt || isSquare || isPreciseGelu) {
        NDArray* in0 = resolveInput(0);
        NDArray* outArr = nullptr;
        const float* xPtr = nullptr;
        float* zPtr = nullptr;
        if (!prepareUnaryF32Input(in0, outArr, xPtr, zPtr)) return false;
        const LongType len = in0->lengthOf();
        if (isTanh) sd::ops::helpers::fusedUnaryTanhF32(xPtr, zPtr, len);
        else if (isSigmoid) sd::ops::helpers::fusedUnarySigmoidF32(xPtr, zPtr, len);
        else if (isExp) sd::ops::helpers::fusedUnaryExpF32(xPtr, zPtr, len);
        else if (isNeg) sd::ops::helpers::fusedUnaryNegF32(xPtr, zPtr, len);
        else if (isSqrt) sd::ops::helpers::fusedUnarySqrtF32(xPtr, zPtr, len);
        else if (isRsqrt) sd::ops::helpers::fusedUnaryRsqrtF32(xPtr, zPtr, len);
        else if (isSquare) sd::ops::helpers::fusedUnarySquareF32(xPtr, zPtr, len);
        else sd::ops::helpers::fusedUnaryPreciseGeluF32(xPtr, zPtr, len);
        outArr->tickWriteHost();
        dirtySlotGenerations[outSi] = currentDirtyGeneration;
        slot.bumpGeneration();
        return true;
      }
    }
    if (slot.args.numTArgs == 2 && slot.args.tArgs != nullptr &&
        (c0 == 'C' || c0 == 'c') &&
        (slot.ident.opName == "ClipByValue" || slot.ident.opName == "clipbyvalue")) {
      NDArray* in0 = resolveInput(0);
      const double loD = slot.args.tArgs[0];
      const double hiD = slot.args.tArgs[1];
      if (in0 != nullptr && !in0->isEmpty() && loD <= hiD &&
          in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
          shape::isDenseRowMajor(in0->shapeInfo())) {
        const DataType dt = in0->dataType();
        if (dt == DataType::FLOAT32) {
          NDArray* outArr = acquireDenseF32OutputLike(in0);
          if (outArr != nullptr) {
            const float lo = static_cast<float>(loD);
            const float hi = static_cast<float>(hiD);
            const auto* xp = static_cast<const float*>(in0->bufferWithOffset(0));
            auto* zp = static_cast<float*>(outArr->bufferWithOffset(0));
            const LongType len = in0->lengthOf();
            for (LongType i = 0; i < len; ++i) {
              const float v = xp[i];
              zp[i] = std::isnan(v) ? v : (v < lo ? lo : (v > hi ? hi : v));
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        } else if (dt == DataType::INT64 || dt == DataType::INT32) {
          NDArray* outArr = acquireDenseIntOutputLike(in0, dt);
          if (outArr != nullptr) {
            const LongType len = in0->lengthOf();
            if (dt == DataType::INT64) {
              const auto lo = static_cast<int64_t>(loD);
              const auto hi = static_cast<int64_t>(hiD);
              const auto* xp = static_cast<const int64_t*>(in0->bufferWithOffset(0));
              auto* zp = static_cast<int64_t*>(outArr->bufferWithOffset(0));
              for (LongType i = 0; i < len; ++i) {
                const int64_t v = xp[i];
                zp[i] = v < lo ? lo : (v > hi ? hi : v);
              }
            } else {
              const auto lo = static_cast<int32_t>(loD);
              const auto hi = static_cast<int32_t>(hiD);
              const auto* xp = static_cast<const int32_t*>(in0->bufferWithOffset(0));
              auto* zp = static_cast<int32_t*>(outArr->bufferWithOffset(0));
              for (LongType i = 0; i < len; ++i) {
                const int32_t v = xp[i];
                zp[i] = v < lo ? lo : (v > hi ? hi : v);
              }
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
    }
  }

  // ONNX 3-input ClipByValue(x, minTensor, maxTensor) inline CPU fast path (Kokoro & Piper duration clamping)
  if (slot.wiring.numInputs == 3 && slot.args.numIArgs == 0 && slot.args.numDArgs == 0 &&
      (c0 == 'C' || c0 == 'c') &&
      (slot.ident.opName == "ClipByValue" || slot.ident.opName == "clipbyvalue")) {
    NDArray* in0 = resolveInput(0);
    NDArray* loArr = resolveInput(1);
    NDArray* hiArr = resolveInput(2);
    if (in0 != nullptr && loArr != nullptr && hiArr != nullptr &&
        !in0->isEmpty() && !loArr->isEmpty() && !hiArr->isEmpty() &&
        in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
        loArr->dataBuffer() != nullptr && loArr->dataBuffer()->primary() != nullptr &&
        hiArr->dataBuffer() != nullptr && hiArr->dataBuffer()->primary() != nullptr &&
        loArr->lengthOf() == 1 && hiArr->lengthOf() == 1 &&
        shape::isDenseRowMajor(in0->shapeInfo())) {
      const DataType dt = in0->dataType();
      if (dt == DataType::FLOAT32 && loArr->dataType() == DataType::FLOAT32 && hiArr->dataType() == DataType::FLOAT32) {
        const float lo = *static_cast<const float*>(loArr->bufferWithOffset(0));
        const float hi = *static_cast<const float*>(hiArr->bufferWithOffset(0));
        if (lo <= hi) {
          NDArray* outArr = acquireDenseF32OutputLike(in0);
          if (outArr != nullptr) {
            const auto* xp = static_cast<const float*>(in0->bufferWithOffset(0));
            auto* zp = static_cast<float*>(outArr->bufferWithOffset(0));
            const LongType len = in0->lengthOf();
            for (LongType i = 0; i < len; ++i) {
              const float v = xp[i];
              zp[i] = std::isnan(v) ? v : (v < lo ? lo : (v > hi ? hi : v));
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      } else if ((dt == DataType::INT64 || dt == DataType::INT32) &&
                 loArr->dataType() == dt && hiArr->dataType() == dt) {
        if (dt == DataType::INT64) {
          const int64_t lo = *static_cast<const int64_t*>(loArr->bufferWithOffset(0));
          const int64_t hi = *static_cast<const int64_t*>(hiArr->bufferWithOffset(0));
          if (lo <= hi) {
            NDArray* outArr = acquireDenseIntOutputLike(in0, dt);
            if (outArr != nullptr) {
              const auto* xp = static_cast<const int64_t*>(in0->bufferWithOffset(0));
              auto* zp = static_cast<int64_t*>(outArr->bufferWithOffset(0));
              const LongType len = in0->lengthOf();
              for (LongType i = 0; i < len; ++i) {
                const int64_t v = xp[i];
                zp[i] = v < lo ? lo : (v > hi ? hi : v);
              }
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          }
        } else {
          const int32_t lo = *static_cast<const int32_t*>(loArr->bufferWithOffset(0));
          const int32_t hi = *static_cast<const int32_t*>(hiArr->bufferWithOffset(0));
          if (lo <= hi) {
            NDArray* outArr = acquireDenseIntOutputLike(in0, dt);
            if (outArr != nullptr) {
              const auto* xp = static_cast<const int32_t*>(in0->bufferWithOffset(0));
              auto* zp = static_cast<int32_t*>(outArr->bufferWithOffset(0));
              const LongType len = in0->lengthOf();
              for (LongType i = 0; i < len; ++i) {
                const int32_t v = xp[i];
                zp[i] = v < lo ? lo : (v > hi ? hi : v);
              }
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          }
        }
      }
    }
  }

  auto acquireDenseF32OutputWithDims = [&](int outRank, const LongType* outDims,
                                           DataType outDt = DataType::FLOAT32) -> NDArray* {
    NDArray* outArr = outputSlots[outSi];
    if (outArr != nullptr) {
      const bool ownWritable =
          !outArr->isView() &&
          (slotOwnership == nullptr ||
           slotOwnership[outSi].ownership == BufferOwnership::SLOT_OWNED ||
           slotOwnership[outSi].ownership == BufferOwnership::WORKSPACE);
      if (!ownWritable || outArr->isEmpty() || outArr->dataType() != outDt ||
          outArr->dataBuffer() == nullptr || outArr->dataBuffer()->primary() == nullptr ||
          outArr->rankOf() != outRank || !shape::isDenseRowMajor(outArr->shapeInfo())) {
        return nullptr;
      }
      for (int d = 0; d < outRank; ++d) {
        if (outArr->sizeAt(d) != outDims[d]) return nullptr;
      }
      return outArr;
    }
    const LongType* wantShape = nullptr;
    if (!slot.shapeCache.cachedOutputShapes.empty()) {
      const LongType* cached = slot.shapeCache.cachedOutputShapes[0];
      if (cached != nullptr && !ArrayOptions::isView(cached) &&
          ArrayOptions::dataType(cached) == outDt && shape::rank(cached) == outRank &&
          (outRank == 0 || (shape::order(cached) == 'c' && shape::isDenseRowMajor(cached)))) {
        bool match = true;
        if (outRank > 0) {
          const LongType* cDims = shape::shapeOf(cached);
          for (int d = 0; d < outRank; ++d) {
            if (cDims[d] != outDims[d]) { match = false; break; }
          }
        }
        if (match) wantShape = cached;
      }
    }
    if (wantShape == nullptr) {
      wantShape = (outRank == 0)
                      ? ConstantShapeHelper::getInstance().scalarShapeInfo(outDt)
                      : ConstantShapeHelper::getInstance().createShapeInfo(
                            outDt, 'c', outRank, const_cast<LongType*>(outDims));
    }
    if (wantShape == nullptr) return nullptr;
    outArr = takeFromCpuSbsReusePool(wantShape, outDt, false);
    if (outArr == nullptr) {
      outArr = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
    }
    plan->writeOutputSlot(outSi, outArr, "cpu-inline-elem-fast");
    if (slot.shapeCache.cachedOutputShapes.empty()) {
      slot.shapeCache.cachedOutputShapes.push_back(wantShape);
    } else {
      slot.shapeCache.cachedOutputShapes[0] = wantShape;
    }
    if (contextPool != nullptr && contextPool[slotIdx] != nullptr) {
      contextPool[slotIdx]->setOutputArray(0, outArr);
    }
    if (slotOwnership != nullptr && outArr->dataBuffer() != nullptr) {
      resetSlotBufferOwnership(slotOwnership, totalOutputSlots, outSi);
      auto& info = slotOwnership[outSi];
      info.deviceId = outArr->dataBuffer()->deviceId();
      info.ownership = BufferOwnership::SLOT_OWNED;
      info.parentSlotIdx = -1;
      info.dataBuffer = outArr->dataBuffer();
    }
    return outArr;
  };

  // Inline dense CPU cast fast path (Kokoro ALBERT & Piper mask/index casts: BOOL/INT32/INT64 <-> FLOAT32/INT32/INT64/BOOL)
  if (c0 == 'c' && slot.ident.opName == "cast" && slot.wiring.numInputs == 1 && slot.args.numTArgs == 0 &&
      slot.args.numIArgs <= 1 && slot.args.numDArgs <= 1 && (slot.args.numIArgs + slot.args.numDArgs) >= 1) {
    DataType targetDt = DataType::INHERIT;
    bool targetOk = true;
    if (slot.args.numIArgs == 1) {
      if (slot.args.iArgs == nullptr || slot.args.iArgs[0] < 0 || slot.args.iArgs[0] > 255) {
        targetOk = false;
      } else {
        targetDt = DataTypeUtils::fromInt(static_cast<int>(slot.args.iArgs[0]));
      }
    }
    if (targetOk && slot.args.numDArgs == 1) {
      if (slot.args.dArgs == nullptr) {
        targetOk = false;
      } else if (slot.args.numIArgs == 1 && targetDt != slot.args.dArgs[0]) {
        targetOk = false;
      } else {
        targetDt = slot.args.dArgs[0];
      }
    }
    NDArray* in0 = targetOk ? resolveInput(0) : nullptr;
    auto isSimpleCastDt = [](DataType d) -> bool {
      return d == DataType::FLOAT32 || d == DataType::INT64 || d == DataType::INT32 || d == DataType::BOOL;
    };
    if (in0 != nullptr && !in0->isEmpty() && !in0->hasPaddedBuffer() &&
        in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
        isSimpleCastDt(in0->dataType()) && isSimpleCastDt(targetDt) &&
        (in0->dataType() != DataType::FLOAT32 || targetDt == DataType::FLOAT32 || targetDt == DataType::BOOL) &&
        shape::isDenseRowMajor(in0->shapeInfo()) &&
        in0->rankOf() >= 1 && in0->rankOf() <= SD_MAX_RANK) {
      const int outRank = in0->rankOf();
      LongType outDims[SD_MAX_RANK];
      for (int d = 0; d < outRank; ++d) outDims[d] = in0->sizeAt(d);
      NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims, targetDt);
      if (outArr != nullptr && outArr->dataBuffer() != in0->dataBuffer()) {
        const void* sp = in0->bufferWithOffset(0);
        void* dp = outArr->bufferWithOffset(0);
        const LongType len = in0->lengthOf();
        const DataType srcDt = in0->dataType();
        if (srcDt == DataType::BOOL) {
          if (targetDt == DataType::FLOAT32) sbsRunCastDense<uint8_t, float>(sp, dp, len);
          else if (targetDt == DataType::INT64) sbsRunCastDense<uint8_t, int64_t>(sp, dp, len);
          else if (targetDt == DataType::INT32) sbsRunCastDense<uint8_t, int32_t>(sp, dp, len);
          else sbsRunCastDense<uint8_t, uint8_t>(sp, dp, len);
        } else if (srcDt == DataType::INT64) {
          if (targetDt == DataType::FLOAT32) sbsRunCastDense<int64_t, float>(sp, dp, len);
          else if (targetDt == DataType::INT64) sbsRunCastDense<int64_t, int64_t>(sp, dp, len);
          else if (targetDt == DataType::INT32) sbsRunCastDense<int64_t, int32_t>(sp, dp, len);
          else sbsRunCastDense<int64_t, uint8_t>(sp, dp, len);
        } else if (srcDt == DataType::INT32) {
          if (targetDt == DataType::FLOAT32) sbsRunCastDense<int32_t, float>(sp, dp, len);
          else if (targetDt == DataType::INT64) sbsRunCastDense<int32_t, int64_t>(sp, dp, len);
          else if (targetDt == DataType::INT32) sbsRunCastDense<int32_t, int32_t>(sp, dp, len);
          else sbsRunCastDense<int32_t, uint8_t>(sp, dp, len);
        } else {
          if (targetDt == DataType::FLOAT32) sbsRunCastDense<float, float>(sp, dp, len);
          else sbsRunCastDense<float, uint8_t>(sp, dp, len);
        }
        outArr->tickWriteHost();
        dirtySlotGenerations[outSi] = currentDirtyGeneration;
        slot.bumpGeneration();
        return true;
      }
    }
  }

  // Inline scalar comparison ops: lessthan_scalar, greaterthan_scalar
  if ((c0 == 'l' || c0 == 'g') && slot.wiring.numInputs == 1 && slot.args.numIArgs == 0 &&
      slot.args.numDArgs == 0 && slot.args.numTArgs == 1 && slot.args.tArgs != nullptr &&
      (slot.ident.opName == "lessthan_scalar" || slot.ident.opName == "greaterthan_scalar")) {
    NDArray* in0 = resolveInput(0);
    if (in0 != nullptr && !in0->isEmpty() && !in0->hasPaddedBuffer() &&
        in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
        shape::isDenseRowMajor(in0->shapeInfo()) &&
        in0->rankOf() >= 1 && in0->rankOf() <= SD_MAX_RANK) {
      const DataType dt = in0->dataType();
      const double svD = slot.args.tArgs[0];
      const bool intExact =
          std::isfinite(svD) && std::trunc(svD) == svD && svD >= -2147483648.0 && svD <= 2147483647.0;
      if (dt == DataType::FLOAT32 || ((dt == DataType::INT64 || dt == DataType::INT32) && intExact)) {
        const int outRank = in0->rankOf();
        LongType outDims[SD_MAX_RANK];
        for (int d = 0; d < outRank; ++d) outDims[d] = in0->sizeAt(d);
        NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims, DataType::BOOL);
        if (outArr != nullptr) {
          const SbsCmpOp cmpOp = (c0 == 'l') ? SbsCmpOp::LT : SbsCmpOp::GT;
          auto* zp = static_cast<uint8_t*>(outArr->bufferWithOffset(0));
          const LongType len = in0->lengthOf();
          if (dt == DataType::FLOAT32) {
            sbsRunCompareF32(static_cast<const float*>(in0->bufferWithOffset(0)), nullptr,
                             static_cast<float>(svD), zp, len, cmpOp, /*mode=*/1);
          } else if (dt == DataType::INT64) {
            sbsRunCompareInt<int64_t>(static_cast<const int64_t*>(in0->bufferWithOffset(0)), nullptr,
                                      static_cast<int64_t>(svD), zp, len, cmpOp, /*mode=*/1);
          } else {
            sbsRunCompareInt<int32_t>(static_cast<const int32_t*>(in0->bufferWithOffset(0)), nullptr,
                                      static_cast<int32_t>(svD), zp, len, cmpOp, /*mode=*/1);
          }
          outArr->tickWriteHost();
          dirtySlotGenerations[outSi] = currentDirtyGeneration;
          slot.bumpGeneration();
          return true;
        }
      }
    }
  }

  // Inline 3-input Where(cond_bool, x, y) fast path (Kokoro STFT phase unwrapping & mask select)
  if ((c0 == 'W' || c0 == 'w') && slot.wiring.numInputs == 3 && slot.args.numIArgs == 0 &&
      slot.args.numTArgs == 0 && slot.args.numDArgs == 0 &&
      (slot.ident.opName == "Where" || slot.ident.opName == "where")) {
    NDArray* cond = resolveInput(0);
    NDArray* x = resolveInput(1);
    NDArray* y = resolveInput(2);
    if (cond != nullptr && x != nullptr && y != nullptr &&
        !cond->isEmpty() && !x->isEmpty() && !y->isEmpty() &&
        !cond->hasPaddedBuffer() && !x->hasPaddedBuffer() && !y->hasPaddedBuffer() &&
        cond->dataBuffer() != nullptr && cond->dataBuffer()->primary() != nullptr &&
        x->dataBuffer() != nullptr && x->dataBuffer()->primary() != nullptr &&
        y->dataBuffer() != nullptr && y->dataBuffer()->primary() != nullptr &&
        cond->dataType() == DataType::BOOL && x->dataType() == y->dataType() &&
        (x->dataType() == DataType::FLOAT32 || x->dataType() == DataType::INT64 || x->dataType() == DataType::INT32) &&
        shape::isDenseRowMajor(cond->shapeInfo()) &&
        shape::isDenseRowMajor(x->shapeInfo()) &&
        shape::isDenseRowMajor(y->shapeInfo()) &&
        cond->rankOf() >= 1 && cond->rankOf() <= SD_MAX_RANK) {
      const bool xSame = cond->isSameShape(x);
      const bool xScalar = !xSame && x->lengthOf() == 1 && x->rankOf() <= cond->rankOf();
      const bool ySame = cond->isSameShape(y);
      const bool yScalar = !ySame && y->lengthOf() == 1 && y->rankOf() <= cond->rankOf();
      if ((xSame || xScalar) && (ySame || yScalar)) {
        const DataType dt = x->dataType();
        const int outRank = cond->rankOf();
        LongType outDims[SD_MAX_RANK];
        for (int d = 0; d < outRank; ++d) outDims[d] = cond->sizeAt(d);
        NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims, dt);
        if (outArr != nullptr && outArr->dataBuffer() != cond->dataBuffer() &&
            outArr->dataBuffer() != x->dataBuffer() && outArr->dataBuffer() != y->dataBuffer()) {
          const auto* cp = static_cast<const uint8_t*>(cond->bufferWithOffset(0));
          const LongType len = cond->lengthOf();
          if (dt == DataType::FLOAT32) {
            const auto* xp = static_cast<const float*>(x->bufferWithOffset(0));
            const auto* yp = static_cast<const float*>(y->bufferWithOffset(0));
            auto* zp = static_cast<float*>(outArr->bufferWithOffset(0));
            sbsRunWhereF32(cp, xp, yp, xScalar ? xp[0] : 0.0f, yScalar ? yp[0] : 0.0f, zp, len, xScalar, yScalar);
          } else if (dt == DataType::INT64) {
            const auto* xp = static_cast<const int64_t*>(x->bufferWithOffset(0));
            const auto* yp = static_cast<const int64_t*>(y->bufferWithOffset(0));
            auto* zp = static_cast<int64_t*>(outArr->bufferWithOffset(0));
            const int64_t xs = xScalar ? xp[0] : 0;
            const int64_t ys = yScalar ? yp[0] : 0;
            for (LongType i = 0; i < len; ++i) zp[i] = (cp[i] != 0) ? (xScalar ? xs : xp[i]) : (yScalar ? ys : yp[i]);
          } else {
            const auto* xp = static_cast<const int32_t*>(x->bufferWithOffset(0));
            const auto* yp = static_cast<const int32_t*>(y->bufferWithOffset(0));
            auto* zp = static_cast<int32_t*>(outArr->bufferWithOffset(0));
            const int32_t xs = xScalar ? xp[0] : 0;
            const int32_t ys = yScalar ? yp[0] : 0;
            for (LongType i = 0; i < len; ++i) zp[i] = (cp[i] != 0) ? (xScalar ? xs : xp[i]) : (yScalar ? ys : yp[i]);
          }
          outArr->tickWriteHost();
          dirtySlotGenerations[outSi] = currentDirtyGeneration;
          slot.bumpGeneration();
          return true;
        }
      }
    }
  }

  // Binary dense / inner-contiguous FP32 (and dense INT64/INT32) ops: add, multiply, subtract, divide
  if (slot.wiring.numInputs == 2 && slot.args.numIArgs == 0 && slot.args.numTArgs == 0 &&
      slot.args.numDArgs == 0) {
    const bool isAdd = (c0 == 'a' && slot.ident.opName == "add");
    const bool isMul = (c0 == 'm' && slot.ident.opName == "multiply");
    const bool isSub = (c0 == 's' && slot.ident.opName == "subtract");
    const bool isDiv = (c0 == 'd' && slot.ident.opName == "divide");
    if (isAdd || isMul || isSub || isDiv) {
      NDArray* x = resolveInput(0);
      NDArray* y = resolveInput(1);
      const bool validPtrs =
          x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
          x->dataBuffer() != nullptr && x->dataBuffer()->primary() != nullptr &&
          y->dataBuffer() != nullptr && y->dataBuffer()->primary() != nullptr &&
          !x->hasPaddedBuffer() && !y->hasPaddedBuffer();
      if (validPtrs && x->dataType() == DataType::FLOAT32 && y->dataType() == DataType::FLOAT32) {
        const bool xDense = shape::isDenseRowMajor(x->shapeInfo());
        const bool yDense = shape::isDenseRowMajor(y->shapeInfo());
        auto hasNonNegStrides = [](NDArray* a) -> bool {
          const int rk = a->rankOf();
          if (rk <= 0) return true;
          const LongType* st = a->stridesOf();
          for (int d = 0; d < rk; ++d) {
            if (st[d] < 0) return false;
          }
          return true;
        };
        if (x->isSameShape(y) && (xDense || hasNonNegStrides(x)) && (yDense || hasNonNegStrides(y))) {
          NDArray* outArr = acquireDenseF32OutputLike(x);
          if (outArr != nullptr) {
            if (isAdd) sd::ops::helpers::fusedAddContiguous(*x, *y, *outArr);
            else if (isMul) sd::ops::helpers::fusedMultiplyContiguous(*x, *y, *outArr);
            else if (isSub) sd::ops::helpers::fusedSubtractContiguous(*x, *y, *outArr);
            else sd::ops::helpers::fusedDivideContiguous(*x, *y, *outArr);
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        } else if ((xDense || hasNonNegStrides(x)) && (yDense || hasNonNegStrides(y))) {
          // Scalar broadcast (rank-0 or all-1 shape of length 1), including strided/transposed full operands.
          if (y->lengthOf() == 1 && y->rankOf() <= x->rankOf()) {
            NDArray* outArr = acquireDenseF32OutputLike(x);
            if (outArr != nullptr) {
              const float sv = *static_cast<const float*>(y->bufferWithOffset(0));
              if (xDense) {
                const SbsScalarBinOp op = isAdd ? SbsScalarBinOp::ADD
                                                : (isMul ? SbsScalarBinOp::MUL
                                                         : (isSub ? SbsScalarBinOp::SUB : SbsScalarBinOp::DIV));
                sbsRunScalarBinOpF32(static_cast<const float*>(x->bufferWithOffset(0)), sv,
                                     static_cast<float*>(outArr->bufferWithOffset(0)), x->lengthOf(), op);
              } else {
                const int opCode = isAdd ? 0 : (isSub ? 1 : (isMul ? 2 : 3));
                sd::ops::helpers::fusedScalarStridedF32(*x, sv, *outArr, opCode, /*swapXY=*/false);
              }
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          } else if (x->lengthOf() == 1 && x->rankOf() <= y->rankOf()) {
            NDArray* outArr = acquireDenseF32OutputLike(y);
            if (outArr != nullptr) {
              const float sv = *static_cast<const float*>(x->bufferWithOffset(0));
              if (yDense) {
                const SbsScalarBinOp op = isAdd ? SbsScalarBinOp::ADD
                                                : (isMul ? SbsScalarBinOp::MUL
                                                         : (isSub ? SbsScalarBinOp::RSUB : SbsScalarBinOp::RDIV));
                sbsRunScalarBinOpF32(static_cast<const float*>(y->bufferWithOffset(0)), sv,
                                     static_cast<float*>(outArr->bufferWithOffset(0)), y->lengthOf(), op);
              } else {
                const int opCode = isAdd ? 0 : (isSub ? 1 : (isMul ? 2 : 3));
                sd::ops::helpers::fusedScalarStridedF32(*y, sv, *outArr, opCode, /*swapXY=*/true);
              }
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          } else if (yDense && x->rankOf() >= 2 && y->rankOf() >= 1 && y->rankOf() <= x->rankOf() &&
                     y->lengthOf() == x->sizeAt(-1) && y->sizeAt(-1) == x->sizeAt(-1)) {
            // 1D-last broadcast: y is dense [1, ..., 1, D] and x is dense or strided/transposed [..., D]
            // (e.g. Piper dp.flows permute(0,2,1) -> multiply(x, x_mask[1,1,256])).
            NDArray* outArr = acquireDenseF32OutputLike(x);
            if (outArr != nullptr) {
              if (isAdd) sd::ops::helpers::fusedAdd1DLast(*x, *y, *outArr);
              else if (isMul) sd::ops::helpers::fusedMultiply1DLast(*x, *y, *outArr);
              else if (isSub) sd::ops::helpers::fusedSubtract1DLast(*x, *y, *outArr);
              else sd::ops::helpers::fusedDivide1DLast(*x, *y, *outArr);
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          } else if (xDense && (isAdd || isMul) && y->rankOf() >= 2 && x->rankOf() >= 1 && x->rankOf() <= y->rankOf() &&
                     x->lengthOf() == y->sizeAt(-1) && x->sizeAt(-1) == y->sizeAt(-1)) {
            // Commutative swapped 1D-last broadcast: x is dense [1, ..., 1, D], y is dense or strided [..., D]
            NDArray* outArr = acquireDenseF32OutputLike(y);
            if (outArr != nullptr) {
              if (isAdd) sd::ops::helpers::fusedAdd1DLast(*y, *x, *outArr);
              else sd::ops::helpers::fusedMultiply1DLast(*y, *x, *outArr);
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          } else {
            // Trailing-1 row-scalar broadcast: x[..., N, D] op y[..., N, 1] (dense OR strided x,
            // e.g. Piper dp.flows/enc_p permute -> multiply & Kokoro AdaIN1d)
            auto matchesRowBroadcast = [](NDArray* full, NDArray* bcast) -> bool {
              const int fRank = full->rankOf();
              const int bRank = bcast->rankOf();
              if (fRank < 2 || bRank < 2 || bRank > fRank) return false;
              if (bcast->sizeAt(-1) != 1) return false;
              const LongType fLast = full->sizeAt(-1);
              if (fLast <= 0) return false;
              const LongType fRows = full->lengthOf() / fLast;
              if (bcast->lengthOf() != fRows) return false;
              const int shift = fRank - bRank;
              for (int d = 0; d < shift; ++d) {
                if (full->sizeAt(d) != 1) return false;
              }
              for (int d = 0; d < bRank - 1; ++d) {
                if (bcast->sizeAt(d) != full->sizeAt(shift + d)) return false;
              }
              return true;
            };
            if (yDense && matchesRowBroadcast(x, y)) {
              NDArray* outArr = acquireDenseF32OutputLike(x);
              if (outArr != nullptr) {
                if (isAdd) sd::ops::helpers::fusedAddRowBroadcast(*x, *y, *outArr);
                else if (isMul) sd::ops::helpers::fusedMultiplyRowBroadcast(*x, *y, *outArr);
                else if (isSub) sd::ops::helpers::fusedSubtractRowBroadcast(*x, *y, *outArr);
                else sd::ops::helpers::fusedDivideRowBroadcast(*x, *y, *outArr);
                outArr->tickWriteHost();
                dirtySlotGenerations[outSi] = currentDirtyGeneration;
                slot.bumpGeneration();
                return true;
              }
            } else if (xDense && (isAdd || isMul) && matchesRowBroadcast(y, x)) {
              NDArray* outArr = acquireDenseF32OutputLike(y);
              if (outArr != nullptr) {
                if (isAdd) sd::ops::helpers::fusedAddRowBroadcast(*y, *x, *outArr);
                else sd::ops::helpers::fusedMultiplyRowBroadcast(*y, *x, *outArr);
                outArr->tickWriteHost();
                dirtySlotGenerations[outSi] = currentDirtyGeneration;
                slot.bumpGeneration();
                return true;
              }
            } else {
              // General right-aligned NumPy broadcast (e.g. Piper dp.flows/enc_p multi-axis or
              // permuted mask multiply [B,C,T]*[B,1,T], outer-product [...,M,1]*[...,1,N]):
              // runs AVX2/NEON zero-futex spin-pool broadcast directly with pooled output.
              const int xRank = x->rankOf();
              const int yRank = y->rankOf();
              const int outRank = std::max(xRank, yRank);
              if (outRank >= 1 && outRank <= SD_MAX_RANK) {
                LongType outDims[SD_MAX_RANK];
                bool bcastOk = true;
                const int xPad = outRank - xRank;
                const int yPad = outRank - yRank;
                for (int d = 0; d < outRank; ++d) {
                  const LongType xd = (d < xPad) ? 1 : x->sizeAt(d - xPad);
                  const LongType yd = (d < yPad) ? 1 : y->sizeAt(d - yPad);
                  if (xd == yd) {
                    outDims[d] = xd;
                  } else if (xd == 1) {
                    outDims[d] = yd;
                  } else if (yd == 1) {
                    outDims[d] = xd;
                  } else {
                    bcastOk = false;
                    break;
                  }
                  if (outDims[d] <= 0) {
                    bcastOk = false;
                    break;
                  }
                }
                if (bcastOk) {
                  NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims);
                  if (outArr != nullptr &&
                      x->dataBuffer() != outArr->dataBuffer() && y->dataBuffer() != outArr->dataBuffer()) {
                    const bool ok =
                        isAdd ? sd::ops::helpers::tryFusedAddBroadcastGeneral(*x, *y, *outArr)
                              : (isMul ? sd::ops::helpers::tryFusedMultiplyBroadcastGeneral(*x, *y, *outArr)
                                       : (isSub ? sd::ops::helpers::tryFusedSubtractBroadcastGeneral(*x, *y, *outArr)
                                                : sd::ops::helpers::tryFusedDivideBroadcastGeneral(*x, *y, *outArr)));
                    if (ok) {
                      outArr->tickWriteHost();
                      dirtySlotGenerations[outSi] = currentDirtyGeneration;
                      slot.bumpGeneration();
                      return true;
                    }
                  }
                }
              }
            }
          }
        }
      } else if (validPtrs && !isDiv && x->dataType() == y->dataType() &&
                 (x->dataType() == DataType::INT64 || x->dataType() == DataType::INT32) &&
                 shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo())) {
        const DataType dt = x->dataType();
        const bool sameShape = x->isSameShape(y);
        const bool yScalar = !sameShape && y->lengthOf() == 1 && y->rankOf() <= x->rankOf();
        const bool xScalar = !sameShape && !yScalar && x->lengthOf() == 1 && x->rankOf() <= y->rankOf();
        if (sameShape || yScalar || xScalar) {
          NDArray* shapeRef = xScalar ? y : x;
          NDArray* outArr = acquireDenseIntOutputLike(shapeRef, dt);
          if (outArr != nullptr) {
            const LongType len = shapeRef->lengthOf();
            if (dt == DataType::INT64) {
              const auto* xp = static_cast<const int64_t*>(x->bufferWithOffset(0));
              const auto* yp = static_cast<const int64_t*>(y->bufferWithOffset(0));
              auto* zp = static_cast<int64_t*>(outArr->bufferWithOffset(0));
              if (sameShape) {
                if (isAdd) { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] + yp[i]; }
                else if (isMul) { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] * yp[i]; }
                else { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] - yp[i]; }
              } else if (yScalar) {
                const int64_t sv = yp[0];
                if (isAdd) { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] + sv; }
                else if (isMul) { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] * sv; }
                else { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] - sv; }
              } else {
                const int64_t sv = xp[0];
                if (isAdd) { for (LongType i = 0; i < len; ++i) zp[i] = sv + yp[i]; }
                else if (isMul) { for (LongType i = 0; i < len; ++i) zp[i] = sv * yp[i]; }
                else { for (LongType i = 0; i < len; ++i) zp[i] = sv - yp[i]; }
              }
            } else {
              const auto* xp = static_cast<const int32_t*>(x->bufferWithOffset(0));
              const auto* yp = static_cast<const int32_t*>(y->bufferWithOffset(0));
              auto* zp = static_cast<int32_t*>(outArr->bufferWithOffset(0));
              if (sameShape) {
                if (isAdd) { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] + yp[i]; }
                else if (isMul) { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] * yp[i]; }
                else { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] - yp[i]; }
              } else if (yScalar) {
                const int32_t sv = yp[0];
                if (isAdd) { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] + sv; }
                else if (isMul) { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] * sv; }
                else { for (LongType i = 0; i < len; ++i) zp[i] = xp[i] - sv; }
              } else {
                const int32_t sv = xp[0];
                if (isAdd) { for (LongType i = 0; i < len; ++i) zp[i] = sv + yp[i]; }
                else if (isMul) { for (LongType i = 0; i < len; ++i) zp[i] = sv * yp[i]; }
                else { for (LongType i = 0; i < len; ++i) zp[i] = sv - yp[i]; }
              }
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
    } else if (c0 == 'b' || c0 == 'e' || c0 == 'n' || c0 == 'g' || c0 == 'l') {
      SbsCmpOp cmpOp = SbsCmpOp::EQ;
      SbsBoolBinOp boolOp = SbsBoolBinOp::AND;
      bool matchedCmp = false;
      bool matchedBoolLogic = false;
      if (c0 == 'n' && slot.ident.opName == "not_equals") { cmpOp = SbsCmpOp::NE; matchedCmp = true; }
      else if (c0 == 'e' && slot.ident.opName == "equals") { cmpOp = SbsCmpOp::EQ; matchedCmp = true; }
      else if (c0 == 'g' && slot.ident.opName == "greater") { cmpOp = SbsCmpOp::GT; matchedCmp = true; }
      else if (c0 == 'l' && slot.ident.opName == "less") { cmpOp = SbsCmpOp::LT; matchedCmp = true; }
      else if (c0 == 'g' && slot.ident.opName == "greater_equal") { cmpOp = SbsCmpOp::GE; matchedCmp = true; }
      else if (c0 == 'l' && slot.ident.opName == "less_equal") { cmpOp = SbsCmpOp::LE; matchedCmp = true; }
      else if (c0 == 'b' && slot.ident.opName == "boolean_and") { boolOp = SbsBoolBinOp::AND; matchedBoolLogic = true; }
      else if (c0 == 'b' && slot.ident.opName == "boolean_or") { boolOp = SbsBoolBinOp::OR; matchedBoolLogic = true; }
      else if (c0 == 'b' && slot.ident.opName == "boolean_xor") { boolOp = SbsBoolBinOp::XOR; matchedBoolLogic = true; }
      if (matchedCmp || matchedBoolLogic) {
        NDArray* x = resolveInput(0);
        NDArray* y = resolveInput(1);
        const bool dtOk =
            x != nullptr && y != nullptr && x->dataType() == y->dataType() &&
            (matchedBoolLogic
                 ? (x->dataType() == DataType::BOOL)
                 : (x->dataType() == DataType::FLOAT32 || x->dataType() == DataType::INT64 ||
                    x->dataType() == DataType::INT32 || x->dataType() == DataType::BOOL));
        if (dtOk && !x->isEmpty() && !y->isEmpty() &&
            x->dataBuffer() != nullptr && x->dataBuffer()->primary() != nullptr &&
            y->dataBuffer() != nullptr && y->dataBuffer()->primary() != nullptr &&
            !x->hasPaddedBuffer() && !y->hasPaddedBuffer() &&
            shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo())) {
          const DataType dt = x->dataType();
          const bool sameShape = x->isSameShape(y);
          const bool yScalar = !sameShape && y->lengthOf() == 1 && y->rankOf() <= x->rankOf();
          const bool xScalar = !sameShape && !yScalar && x->lengthOf() == 1 && x->rankOf() <= y->rankOf();
          if (sameShape || yScalar || xScalar) {
            NDArray* shapeRef = xScalar ? y : x;
            const int outRank = shapeRef->rankOf();
            if (outRank >= 1 && outRank <= SD_MAX_RANK) {
              LongType outDims[SD_MAX_RANK];
              for (int d = 0; d < outRank; ++d) outDims[d] = shapeRef->sizeAt(d);
              NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims, DataType::BOOL);
              if (outArr != nullptr) {
                const int mode = sameShape ? 0 : (yScalar ? 1 : 2);
                const LongType len = shapeRef->lengthOf();
                auto* zp = static_cast<uint8_t*>(outArr->bufferWithOffset(0));
                if (matchedBoolLogic || dt == DataType::BOOL) {
                  const SbsBoolBinOp bop = matchedBoolLogic ? boolOp : sbsCmpOpToBoolBinOp(cmpOp);
                  const auto* xp = static_cast<const uint8_t*>(x->bufferWithOffset(0));
                  const auto* yp = static_cast<const uint8_t*>(y->bufferWithOffset(0));
                  const uint8_t sv = (mode == 1) ? yp[0] : ((mode == 2) ? xp[0] : 0u);
                  sbsRunBoolBinOp(xp, yp, sv, zp, len, bop, mode);
                } else if (dt == DataType::FLOAT32) {
                  const auto* xp = static_cast<const float*>(x->bufferWithOffset(0));
                  const auto* yp = static_cast<const float*>(y->bufferWithOffset(0));
                  const float sv = (mode == 1) ? yp[0] : ((mode == 2) ? xp[0] : 0.0f);
                  sbsRunCompareF32(xp, yp, sv, zp, len, cmpOp, mode);
                } else if (dt == DataType::INT64) {
                  const auto* xp = static_cast<const int64_t*>(x->bufferWithOffset(0));
                  const auto* yp = static_cast<const int64_t*>(y->bufferWithOffset(0));
                  const int64_t sv = (mode == 1) ? yp[0] : ((mode == 2) ? xp[0] : 0);
                  sbsRunCompareInt<int64_t>(xp, yp, sv, zp, len, cmpOp, mode);
                } else {
                  const auto* xp = static_cast<const int32_t*>(x->bufferWithOffset(0));
                  const auto* yp = static_cast<const int32_t*>(y->bufferWithOffset(0));
                  const int32_t sv = (mode == 1) ? yp[0] : ((mode == 2) ? xp[0] : 0);
                  sbsRunCompareInt<int32_t>(xp, yp, sv, zp, len, cmpOp, mode);
                }
                outArr->tickWriteHost();
                dirtySlotGenerations[outSi] = currentDirtyGeneration;
                slot.bumpGeneration();
                return true;
              }
            }
          } else {
            // General right-aligned dense NumPy broadcast (e.g. Kokoro [N,1] < [1,T], [1,T] >= [N,1], [B,1,T] & [B,N,T]).
            const int xRank = x->rankOf();
            const int yRank = y->rankOf();
            const int outRank = std::max(xRank, yRank);
            if (outRank >= 1 && outRank <= SD_MAX_RANK) {
              LongType outDims[SD_MAX_RANK];
              LongType xBcastStrides[SD_MAX_RANK];
              LongType yBcastStrides[SD_MAX_RANK];
              bool bcastOk = true;
              const int xPad = outRank - xRank;
              const int yPad = outRank - yRank;
              LongType xRunStride = 1;
              LongType yRunStride = 1;
              for (int d = outRank - 1; d >= 0; --d) {
                const LongType xd = (d < xPad) ? 1 : x->sizeAt(d - xPad);
                const LongType yd = (d < yPad) ? 1 : y->sizeAt(d - yPad);
                if (xd == yd) {
                  outDims[d] = xd;
                } else if (xd == 1) {
                  outDims[d] = yd;
                } else if (yd == 1) {
                  outDims[d] = xd;
                } else {
                  bcastOk = false;
                  break;
                }
                if (outDims[d] <= 0) {
                  bcastOk = false;
                  break;
                }
                xBcastStrides[d] = (xd > 1) ? xRunStride : 0;
                yBcastStrides[d] = (yd > 1) ? yRunStride : 0;
                xRunStride *= xd;
                yRunStride *= yd;
              }
              if (bcastOk) {
                NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims, DataType::BOOL);
                if (outArr != nullptr &&
                    x->dataBuffer() != outArr->dataBuffer() && y->dataBuffer() != outArr->dataBuffer()) {
                  sbsRunCompareOrBoolBroadcastRows(
                      x->bufferWithOffset(0), y->bufferWithOffset(0),
                      static_cast<uint8_t*>(outArr->bufferWithOffset(0)),
                      dt, matchedBoolLogic, boolOp, cmpOp, outRank, outDims, xBcastStrides, yBcastStrides);
                  outArr->tickWriteHost();
                  dirtySlotGenerations[outSi] = currentDirtyGeneration;
                  slot.bumpGeneration();
                  return true;
                }
              }
            }
          }
        }
      }
    } else if (c0 == 'f' && (slot.ident.opName == "floordiv" || slot.ident.opName == "floormod")) {
      // Exact inline CPU floordiv / floormod (Piper Duration Predictor spline unraveling):
      // invokes simdOps::FloorDiv / simdOps::FloorMod directly so zero-divisor, negative, NaN,
      // inf, and INT_MIN/-1 semantics stay bit-identical to generic floordiv.cpp / floormod.cpp.
      const bool isFDiv = (slot.ident.opName == "floordiv");
      NDArray* x = resolveInput(0);
      NDArray* y = resolveInput(1);
      if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
          x->dataType() == y->dataType() &&
          (x->dataType() == DataType::INT64 || x->dataType() == DataType::INT32 ||
           x->dataType() == DataType::FLOAT32) &&
          x->dataBuffer() != nullptr && x->dataBuffer()->primary() != nullptr &&
          y->dataBuffer() != nullptr && y->dataBuffer()->primary() != nullptr &&
          !x->hasPaddedBuffer() && !y->hasPaddedBuffer() &&
          shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo())) {
        const DataType dt = x->dataType();
        const bool sameShape = x->isSameShape(y);
        const bool yScalar = !sameShape && y->lengthOf() == 1 && y->rankOf() <= x->rankOf();
        const bool xScalar = !sameShape && !yScalar && x->lengthOf() == 1 && x->rankOf() <= y->rankOf();
        if (sameShape || yScalar || xScalar) {
          NDArray* shapeRef = xScalar ? y : x;
          NDArray* outArr = (dt == DataType::FLOAT32) ? acquireDenseF32OutputLike(shapeRef)
                                                      : acquireDenseIntOutputLike(shapeRef, dt);
          if (outArr != nullptr) {
            const LongType len = shapeRef->lengthOf();
            auto runFloorBin = [&]<typename T>() {
              const T* xp = static_cast<const T*>(x->bufferWithOffset(0));
              const T* yp = static_cast<const T*>(y->bufferWithOffset(0));
              T* zp = static_cast<T*>(outArr->bufferWithOffset(0));
              if (sameShape) {
                if (isFDiv) {
                  for (LongType i = 0; i < len; ++i) zp[i] = simdOps::FloorDiv<T, T, T>::op(xp[i], yp[i]);
                } else {
                  for (LongType i = 0; i < len; ++i) zp[i] = simdOps::FloorMod<T, T, T>::op(xp[i], yp[i]);
                }
              } else if (yScalar) {
                const T sv = yp[0];
                if (isFDiv) {
                  for (LongType i = 0; i < len; ++i) zp[i] = simdOps::FloorDiv<T, T, T>::op(xp[i], sv);
                } else {
                  for (LongType i = 0; i < len; ++i) zp[i] = simdOps::FloorMod<T, T, T>::op(xp[i], sv);
                }
              } else {
                const T sv = xp[0];
                if (isFDiv) {
                  for (LongType i = 0; i < len; ++i) zp[i] = simdOps::FloorDiv<T, T, T>::op(sv, yp[i]);
                } else {
                  for (LongType i = 0; i < len; ++i) zp[i] = simdOps::FloorMod<T, T, T>::op(sv, yp[i]);
                }
              }
            };
            if (dt == DataType::INT64) runFloorBin.template operator()<int64_t>();
            else if (dt == DataType::INT32) runFloorBin.template operator()<int32_t>();
            else runFloorBin.template operator()<float>();
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
    }
  }

  // Inline CPU dense reduce_sum (FLOAT32 / INT64 / INT32; full-array or single-axis):
  // exact left-to-right summation matching reduce_sum.cpp without Context/ShapeList/TadPack overhead.
  if (c0 == 'r' && slot.ident.opName == "reduce_sum" &&
      (slot.wiring.numInputs == 1 || slot.wiring.numInputs == 2) && slot.args.numDArgs == 0) {
    NDArray* in0 = resolveInput(0);
    if (in0 != nullptr && !in0->isEmpty() && in0->lengthOf() > 0 && in0->rankOf() >= 1 &&
        in0->rankOf() <= SD_MAX_RANK && !in0->hasPaddedBuffer() &&
        in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
        (in0->dataType() == DataType::FLOAT32 || in0->dataType() == DataType::INT64 ||
         in0->dataType() == DataType::INT32) &&
        (in0->rankOf() == 1 || in0->ordering() == 'c') && shape::isDenseRowMajor(in0->shapeInfo())) {
      const int inRank = in0->rankOf();
      bool keepDims = false;
      if (slot.args.numBArgs > 0 && slot.args.bArgs != nullptr) keepDims = slot.args.bArgs[0];
      else if (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) keepDims = (slot.args.tArgs[0] != 0.0);

      bool axesOk = false;
      bool fullReduce = false;
      int singleAxis = -1;
      if (slot.wiring.numInputs == 2) {
        NDArray* axArr = resolveInput(1);
        if (axArr != nullptr && !axArr->hasPaddedBuffer()) {
          if (axArr->isEmpty() || axArr->lengthOf() == 0) {
            fullReduce = true;
            axesOk = true;
          } else if (axArr->lengthOf() == 1 && axArr->dataBuffer() != nullptr &&
                     axArr->dataBuffer()->primary() != nullptr &&
                     (axArr->dataType() == DataType::INT64 || axArr->dataType() == DataType::INT32)) {
            LongType ax = (axArr->dataType() == DataType::INT64)
                              ? *static_cast<const int64_t*>(axArr->bufferWithOffset(0))
                              : static_cast<LongType>(*static_cast<const int32_t*>(axArr->bufferWithOffset(0)));
            if (ax < 0) ax += inRank;
            if (ax >= 0 && ax < inRank) {
              singleAxis = static_cast<int>(ax);
              axesOk = true;
            }
          }
        }
      } else {
        if (slot.args.numIArgs == 0) {
          fullReduce = true;
          axesOk = true;
        } else if (slot.args.numIArgs == 1 && slot.args.iArgs != nullptr) {
          LongType ax = slot.args.iArgs[0];
          if (ax < 0) ax += inRank;
          if (ax >= 0 && ax < inRank) {
            singleAxis = static_cast<int>(ax);
            axesOk = true;
          }
        }
      }

      if (axesOk) {
        const DataType dt = in0->dataType();
        int outRank = 0;
        LongType outDims[SD_MAX_RANK];
        if (fullReduce) {
          if (keepDims) {
            outRank = inRank;
            for (int d = 0; d < inRank; ++d) outDims[d] = 1;
          } else {
            outRank = 0;
          }
        } else {
          if (keepDims) {
            outRank = inRank;
            for (int d = 0; d < inRank; ++d) outDims[d] = (d == singleAxis) ? 1 : in0->sizeAt(d);
          } else {
            outRank = inRank - 1;
            int od = 0;
            for (int d = 0; d < inRank; ++d) {
              if (d != singleAxis) outDims[od++] = in0->sizeAt(d);
            }
          }
        }
        NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims, dt);
        if (outArr != nullptr && outArr->dataBuffer() != nullptr &&
            outArr->dataBuffer()->primary() != nullptr &&
            outArr->dataBuffer() != in0->dataBuffer()) {
          auto runReduceSum = [&]<typename T>() {
            const T* xPtr = static_cast<const T*>(in0->bufferWithOffset(0));
            T* zPtr = static_cast<T*>(outArr->bufferWithOffset(0));
            if (fullReduce || (inRank == 1 && singleAxis == 0)) {
              const LongType len = in0->lengthOf();
              T acc = static_cast<T>(0);
              for (LongType i = 0; i < len; ++i) acc += xPtr[i];
              zPtr[0] = acc;
            } else if (singleAxis == inRank - 1) {
              const LongType rowLen = in0->sizeAt(inRank - 1);
              const LongType numRows = in0->lengthOf() / rowLen;
              for (LongType r = 0; r < numRows; ++r) {
                const T* row = xPtr + r * rowLen;
                T acc = static_cast<T>(0);
                for (LongType i = 0; i < rowLen; ++i) acc += row[i];
                zPtr[r] = acc;
              }
            } else {
              LongType outer = 1;
              for (int d = 0; d < singleAxis; ++d) outer *= in0->sizeAt(d);
              const LongType axisLen = in0->sizeAt(singleAxis);
              LongType inner = 1;
              for (int d = singleAxis + 1; d < inRank; ++d) inner *= in0->sizeAt(d);
              for (LongType o = 0; o < outer; ++o) {
                const T* sBase = xPtr + o * axisLen * inner;
                T* dRow = zPtr + o * inner;
                std::memcpy(dRow, sBase, static_cast<size_t>(inner) * sizeof(T));
                for (LongType k = 1; k < axisLen; ++k) {
                  const T* sRow = sBase + k * inner;
                  for (LongType j = 0; j < inner; ++j) dRow[j] += sRow[j];
                }
              }
            }
          };
          if (dt == DataType::FLOAT32) runReduceSum.template operator()<float>();
          else if (dt == DataType::INT64) runReduceSum.template operator()<int64_t>();
          else runReduceSum.template operator()<int32_t>();
          outArr->tickWriteHost();
          dirtySlotGenerations[outSi] = currentDirtyGeneration;
          slot.bumpGeneration();
          return true;
        }
      }
    }
  }

  // Inline CPU dense cumsum / cumprod (FLOAT32 / INT64 / INT32; full-array or single-axis):
  // exact left-to-right (or reverse) prefix scan matching cumsum.cpp / cumprod.cpp without
  // Context/ShapeList/TadPack overhead (Kokoro seg=[1570-1597] cumsum & Piper DP cumprod).
  if (c0 == 'c' && (slot.ident.opName == "cumsum" || slot.ident.opName == "cumprod") &&
      (slot.wiring.numInputs == 1 || slot.wiring.numInputs == 2) &&
      slot.args.numDArgs == 0 && slot.args.numTArgs == 0 &&
      slot.args.numIArgs >= 2 && slot.args.iArgs != nullptr) {
    const bool isSum = (slot.ident.opName == "cumsum");
    const bool exclusive = (slot.args.iArgs[0] == 1);
    const bool reverse = (slot.args.iArgs[1] == 1);
    NDArray* in0 = resolveInput(0);
    if (in0 != nullptr && !in0->isEmpty() && in0->lengthOf() > 0 && in0->rankOf() >= 1 &&
        in0->rankOf() <= SD_MAX_RANK && !in0->hasPaddedBuffer() &&
        in0->dataBuffer() != nullptr && in0->dataBuffer()->primary() != nullptr &&
        (in0->dataType() == DataType::FLOAT32 || in0->dataType() == DataType::INT64 ||
         in0->dataType() == DataType::INT32) &&
        (in0->rankOf() == 1 || in0->ordering() == 'c') && shape::isDenseRowMajor(in0->shapeInfo())) {
      const int inRank = in0->rankOf();
      bool axesOk = false;
      bool fullScan = false;
      int singleAxis = -1;
      if (slot.wiring.numInputs == 1 && slot.args.numIArgs == 2) {
        fullScan = true;
        axesOk = true;
      } else if (slot.wiring.numInputs == 1 && slot.args.numIArgs == 3) {
        LongType ax = slot.args.iArgs[2];
        if (ax < 0) ax += inRank;
        if (ax >= 0 && ax < inRank) { singleAxis = static_cast<int>(ax); axesOk = true; }
      } else if (slot.wiring.numInputs == 2) {
        NDArray* axArr = resolveInput(1);
        if (axArr != nullptr && !axArr->isEmpty() && axArr->lengthOf() == 1 &&
            !axArr->hasPaddedBuffer() && axArr->dataBuffer() != nullptr &&
            axArr->dataBuffer()->primary() != nullptr &&
            (axArr->dataType() == DataType::INT64 || axArr->dataType() == DataType::INT32)) {
          LongType ax = (axArr->dataType() == DataType::INT64)
                            ? *static_cast<const int64_t*>(axArr->bufferWithOffset(0))
                            : static_cast<LongType>(*static_cast<const int32_t*>(axArr->bufferWithOffset(0)));
          if (ax < 0) ax += inRank;
          if (ax >= 0 && ax < inRank) { singleAxis = static_cast<int>(ax); axesOk = true; }
        }
      }
      if (axesOk) {
        const DataType dt = in0->dataType();
        NDArray* outArr = (dt == DataType::FLOAT32) ? acquireDenseF32OutputLike(in0)
                                                    : acquireDenseIntOutputLike(in0, dt);
        if (outArr != nullptr && outArr->dataBuffer() != nullptr &&
            outArr->dataBuffer()->primary() != nullptr && outArr->dataBuffer() != in0->dataBuffer()) {
          auto runPrefix = [&]<typename T>() {
            const T* xPtr = static_cast<const T*>(in0->bufferWithOffset(0));
            T* zPtr = static_cast<T*>(outArr->bufferWithOffset(0));
            const T ident = isSum ? static_cast<T>(0) : static_cast<T>(1);
            auto scanContig = [&](const T* src, T* dst, LongType len) {
              T acc = ident;
              if (!reverse) {
                for (LongType i = 0; i < len; ++i) {
                  if (exclusive) {
                    dst[i] = acc;
                    acc = isSum ? (acc + src[i]) : (acc * src[i]);
                  } else {
                    acc = isSum ? (acc + src[i]) : (acc * src[i]);
                    dst[i] = acc;
                  }
                }
              } else {
                for (LongType i = len - 1; i >= 0; --i) {
                  if (exclusive) {
                    dst[i] = acc;
                    acc = isSum ? (acc + src[i]) : (acc * src[i]);
                  } else {
                    acc = isSum ? (acc + src[i]) : (acc * src[i]);
                    dst[i] = acc;
                  }
                }
              }
            };
            if (fullScan || (inRank == 1 && singleAxis == 0)) {
              scanContig(xPtr, zPtr, in0->lengthOf());
            } else if (singleAxis == inRank - 1) {
              const LongType rowLen = in0->sizeAt(inRank - 1);
              const LongType numRows = in0->lengthOf() / rowLen;
              for (LongType r = 0; r < numRows; ++r) {
                scanContig(xPtr + r * rowLen, zPtr + r * rowLen, rowLen);
              }
            } else {
              LongType outer = 1;
              for (int d = 0; d < singleAxis; ++d) outer *= in0->sizeAt(d);
              const LongType axisLen = in0->sizeAt(singleAxis);
              LongType inner = 1;
              for (int d = singleAxis + 1; d < inRank; ++d) inner *= in0->sizeAt(d);
              for (LongType o = 0; o < outer; ++o) {
                const T* sBase = xPtr + o * axisLen * inner;
                T* dBase = zPtr + o * axisLen * inner;
                if (!reverse) {
                  if (exclusive) {
                    for (LongType j = 0; j < inner; ++j) dBase[j] = ident;
                    for (LongType k = 1; k < axisLen; ++k) {
                      const T* prevD = dBase + (k - 1) * inner;
                      const T* prevS = sBase + (k - 1) * inner;
                      T* curD = dBase + k * inner;
                      for (LongType j = 0; j < inner; ++j) {
                        curD[j] = isSum ? (prevD[j] + prevS[j]) : (prevD[j] * prevS[j]);
                      }
                    }
                  } else {
                    std::memcpy(dBase, sBase, static_cast<size_t>(inner) * sizeof(T));
                    for (LongType k = 1; k < axisLen; ++k) {
                      const T* prevD = dBase + (k - 1) * inner;
                      const T* curS = sBase + k * inner;
                      T* curD = dBase + k * inner;
                      for (LongType j = 0; j < inner; ++j) {
                        curD[j] = isSum ? (prevD[j] + curS[j]) : (prevD[j] * curS[j]);
                      }
                    }
                  }
                } else {
                  if (exclusive) {
                    T* lastD = dBase + (axisLen - 1) * inner;
                    for (LongType j = 0; j < inner; ++j) lastD[j] = ident;
                    for (LongType k = axisLen - 2; k >= 0; --k) {
                      const T* nextD = dBase + (k + 1) * inner;
                      const T* nextS = sBase + (k + 1) * inner;
                      T* curD = dBase + k * inner;
                      for (LongType j = 0; j < inner; ++j) {
                        curD[j] = isSum ? (nextD[j] + nextS[j]) : (nextD[j] * nextS[j]);
                      }
                    }
                  } else {
                    std::memcpy(dBase + (axisLen - 1) * inner, sBase + (axisLen - 1) * inner,
                                static_cast<size_t>(inner) * sizeof(T));
                    for (LongType k = axisLen - 2; k >= 0; --k) {
                      const T* nextD = dBase + (k + 1) * inner;
                      const T* curS = sBase + k * inner;
                      T* curD = dBase + k * inner;
                      for (LongType j = 0; j < inner; ++j) {
                        curD[j] = isSum ? (nextD[j] + curS[j]) : (nextD[j] * curS[j]);
                      }
                    }
                  }
                }
              }
            }
          };
          if (dt == DataType::FLOAT32) runPrefix.template operator()<float>();
          else if (dt == DataType::INT64) runPrefix.template operator()<int64_t>();
          else runPrefix.template operator()<int32_t>();
          outArr->tickWriteHost();
          dirtySlotGenerations[outSi] = currentDirtyGeneration;
          slot.bumpGeneration();
          return true;
        }
      }
    }
  }

#if NOT_EXCLUDED(OP_matmul)
  // Direct CPU FP32 2D/3D/4D matmul fast path (e.g. Piper 24x encoder attention matmuls):
  // bypasses Context/ShapeList/KernelSelection/DelegatedOp contractPresentation copies (which were
  // copying 1 MB permuted/broadcast operands via scalar dup, adding 316-773 us overhead per call on
  // top of 38-103 us spin_sgemm!) while supporting reclaimed outputSlots[outSi] == nullptr via CpuSbsReusePool.
  if (c0 == 'm' && slot.wiring.numInputs == 2 && slot.args.numDArgs == 0 &&
      slot.ident.opName == "matmul" &&
      (contextPool == nullptr || contextPool[slotIdx] == nullptr ||
       contextPool[slotIdx]->engine() == samediff::ENGINE_ANY)) {
    const LongType matmulArith =
        (slot.args.numIArgs > 3 && slot.args.iArgs != nullptr) ? slot.args.iArgs[3] : 0;
    const bool transX = (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr && slot.args.iArgs[0] != 0);
    const bool transY = (slot.args.numIArgs > 1 && slot.args.iArgs != nullptr && slot.args.iArgs[1] != 0);
    const bool transZ = (slot.args.numIArgs > 2 && slot.args.iArgs != nullptr && slot.args.iArgs[2] != 0);
    const bool defaultT =
        (slot.args.numTArgs == 0 || slot.args.tArgs == nullptr) ||
        ((slot.args.numTArgs <= 0 || slot.args.tArgs[0] == 1.0) &&
         (slot.args.numTArgs <= 1 || slot.args.tArgs[1] == 0.0));
    if (!transX && !transZ && matmulArith == 0 && defaultT) {
      NDArray* x = resolveInput(0);
      NDArray* y = resolveInput(1);
      if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
          x->dataBuffer() != nullptr && x->dataBuffer()->primary() != nullptr &&
          y->dataBuffer() != nullptr && y->dataBuffer()->primary() != nullptr &&
          x->dataType() == DataType::FLOAT32 && y->dataType() == DataType::FLOAT32 &&
          !x->hasPaddedBuffer() && !y->hasPaddedBuffer()) {
        const int xRank = x->rankOf();
        const int yRank = y->rankOf();
        const int outRank = std::max(xRank, yRank);
        if (xRank >= 2 && yRank >= 2 && outRank <= 4) {
          const LongType M = x->sizeAt(xRank - 2);
          const LongType K = x->sizeAt(xRank - 1);
          const LongType yK = transY ? y->sizeAt(yRank - 1) : y->sizeAt(yRank - 2);
          const LongType N = transY ? y->sizeAt(yRank - 2) : y->sizeAt(yRank - 1);
          bool dimsOk = (M > 0 && K > 0 && N > 0 && K == yK);
          LongType outDims[4] = {1, 1, 1, 1};
          const int batchRank = outRank - 2;
          const int xBatchOff = batchRank - (xRank - 2);
          const int yBatchOff = batchRank - (yRank - 2);
          for (int d = 0; dimsOk && d < batchRank; ++d) {
            const LongType dx = (d < xBatchOff) ? 1 : x->sizeAt(d - xBatchOff);
            const LongType dy = (d < yBatchOff) ? 1 : y->sizeAt(d - yBatchOff);
            if (dx <= 0 || dy <= 0 || (dx != dy && dx != 1 && dy != 1)) {
              dimsOk = false;
            } else {
              outDims[d] = std::max(dx, dy);
            }
          }
          if (dimsOk) {
            outDims[outRank - 2] = M;
            outDims[outRank - 1] = N;
            NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims);
            if (outArr != nullptr && outArr->dataBuffer() != nullptr && outArr->dataBuffer()->primary() != nullptr &&
                x->dataBuffer() != outArr->dataBuffer() && y->dataBuffer() != outArr->dataBuffer()) {
              MmulHelper::matmul(x, y, outArr, false, transY, 1.0, 0.0);
              outArr->tickWriteHost();
              dirtySlotGenerations[outSi] = currentDirtyGeneration;
              slot.bumpGeneration();
              return true;
            }
          }
        }
      }
    }
  }
#endif

#if NOT_EXCLUDED(OP_xw_plus_b)
  // General CPU FP32 xw_plus_b fast path for ANY M >= 1 (Kokoro's 73 M=1 AdaIN projections +
  // 72 M=15..81 ALBERT linear layers + LLM decode/prefill): runs MmulHelper::matmul's 2D-tiled
  // spin-pool SGEMM + fused 1D bias add directly with reclaimed CpuSbsReusePool outputs.
  if (c0 == 'x' && slot.wiring.numInputs == 3 && slot.args.numDArgs == 0 && slot.args.numTArgs == 0 &&
      slot.ident.opName == "xw_plus_b" &&
      (contextPool == nullptr || contextPool[slotIdx] == nullptr ||
       contextPool[slotIdx]->engine() == samediff::ENGINE_ANY)) {
    const bool aTrans = (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr && slot.args.iArgs[0] != 0);
    const bool bTrans = (slot.args.numIArgs > 1 && slot.args.iArgs != nullptr && slot.args.iArgs[1] != 0);
    const bool cTrans = (slot.args.numIArgs > 2 && slot.args.iArgs != nullptr && slot.args.iArgs[2] != 0);
    if (!aTrans && !cTrans) {
      NDArray* x = resolveInput(0);
      NDArray* w = resolveInput(1);
      NDArray* b = resolveInput(2);
      if (x != nullptr && w != nullptr && b != nullptr &&
          !x->isEmpty() && !w->isEmpty() && !b->isEmpty() &&
          x->dataBuffer() != nullptr && x->dataBuffer()->primary() != nullptr &&
          w->dataBuffer() != nullptr && w->dataBuffer()->primary() != nullptr &&
          b->dataBuffer() != nullptr && b->dataBuffer()->primary() != nullptr &&
          x->dataType() == DataType::FLOAT32 && w->dataType() == DataType::FLOAT32 &&
          b->dataType() == DataType::FLOAT32 && w->rankOf() == 2 &&
          !x->hasPaddedBuffer() && !w->hasPaddedBuffer() && !b->hasPaddedBuffer()) {
        const LongType wK = bTrans ? w->sizeAt(1) : w->sizeAt(0);
        const LongType N = bTrans ? w->sizeAt(0) : w->sizeAt(1);
        const bool biasOk = (b->lengthOf() == N && shape::isDenseRowMajor(b->shapeInfo()));
        const int xRank = x->rankOf();
        const bool isRank2 = (xRank == 2 && x->sizeAt(0) >= 1 && x->sizeAt(1) == wK);
        const bool isRank3 = (xRank == 3 && x->sizeAt(0) >= 1 && x->sizeAt(1) >= 1 && x->sizeAt(2) == wK);
        if (biasOk && wK > 0 && N > 0 && (isRank2 || isRank3)) {
          const int outRank = xRank;
          LongType outDims[3] = {x->sizeAt(0), isRank2 ? N : x->sizeAt(1), N};
          NDArray* outArr = acquireDenseF32OutputWithDims(outRank, outDims);
          if (outArr != nullptr && outArr->dataBuffer() != nullptr && outArr->dataBuffer()->primary() != nullptr &&
              x->dataBuffer() != outArr->dataBuffer() && w->dataBuffer() != outArr->dataBuffer() &&
              b->dataBuffer() != outArr->dataBuffer()) {
            if (!sd::detail::tryRunCpuSpinMatmulBiasF32(x, w, b, outArr, bTrans)) {
              MmulHelper::matmul(x, w, outArr, false, bTrans, 1.0, 0.0);
              const LongType totalRows = outArr->lengthOf() / N;
              if (totalRows == 1) {
                float* zPtr = static_cast<float*>(outArr->bufferWithOffset(0));
                const float* bPtr = static_cast<const float*>(b->bufferWithOffset(0));
                PRAGMA_OMP_SIMD
                for (LongType j = 0; j < N; ++j) {
                  zPtr[j] += bPtr[j];
                }
              } else {
                sd::ops::helpers::fusedAdd1DLast(*outArr, *b, *outArr);
              }
            }
            outArr->tickWriteHost();
            dirtySlotGenerations[outSi] = currentDirtyGeneration;
            slot.bumpGeneration();
            return true;
          }
        }
      }
    }
  }
#endif

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && NOT_EXCLUDED(OP_conv1d)
  // Standalone CPU FP32 NCW conv1d fast path (Kokoro ~50+ & Piper ~60+ unfused conv1d slots):
  // bypasses Context/ShapeList/conv1d->conv2d 4D reshape/KernelSelection wrapper (+40-125 us/call)
  // and invokes tryRunOneDnnFast1dConvWithEpilogueF32 directly with CpuSbsReusePool output.
  if (c0 == 'c' && (slot.wiring.numInputs == 2 || slot.wiring.numInputs == 3) &&
      slot.args.numIArgs >= 5 && slot.args.iArgs != nullptr &&
      slot.args.numTArgs == 0 && slot.args.numDArgs == 0 &&
      slot.ident.opName == "conv1d") {
    const LongType paddingMode = slot.args.iArgs[4];
    const bool isNCW = (slot.args.numIArgs > 5 ? slot.args.iArgs[5] : 1) == 0;
    const int wFormat = static_cast<int>(slot.args.numIArgs > 6 ? slot.args.iArgs[6] : 0);
    if ((paddingMode == 0 || paddingMode == 1) && isNCW && wFormat >= 0 && wFormat <= 2) {
      NDArray* x = resolveInput(0);
      NDArray* w = resolveInput(1);
      NDArray* b = (slot.wiring.numInputs == 3) ? resolveInput(2) : nullptr;
      if (x != nullptr && w != nullptr && !x->isEmpty() && !w->isEmpty() &&
          x->dataBuffer() != nullptr && x->dataBuffer()->primary() != nullptr &&
          w->dataBuffer() != nullptr && w->dataBuffer()->primary() != nullptr &&
          x->dataType() == DataType::FLOAT32 && w->dataType() == DataType::FLOAT32 &&
          !x->hasPaddedBuffer() && !w->hasPaddedBuffer() &&
          x->rankOf() == 3 && w->rankOf() == 3 &&
          (b == nullptr || (!b->isEmpty() && b->dataType() == DataType::FLOAT32 &&
                            b->dataBuffer() != nullptr && b->dataBuffer()->primary() != nullptr &&
                            !b->hasPaddedBuffer() && shape::isDenseRowMajor(b->shapeInfo())))) {
        const int kwAxis = (wFormat == 0) ? 0 : (wFormat == 1 ? 2 : 1);
        const int icAxis = (wFormat == 0) ? 1 : (wFormat == 1 ? 1 : 2);
        const int ocAxis = (wFormat == 0) ? 2 : 0;
        LongType kW = slot.args.iArgs[0];
        if (kW <= 0) kW = w->sizeAt(kwAxis);
        const LongType sW = slot.args.iArgs[1];
        LongType pW = slot.args.iArgs[2];
        const LongType dW = slot.args.iArgs[3];
        const LongType bS = x->sizeAt(0);
        const LongType iC = x->sizeAt(1);
        const LongType iW = x->sizeAt(2);
        const LongType oC = w->sizeAt(ocAxis);
        if (kW > 0 && sW >= 1 && dW >= 1 && bS >= 1 && iC >= 1 && iW >= 1 && oC >= 1 &&
            w->sizeAt(icAxis) == iC && w->sizeAt(kwAxis) == kW &&
            (b == nullptr || b->lengthOf() == oC)) {
          const LongType kEff = (kW - 1) * dW + 1;
          LongType oW = 0;
          bool padOk = false;
          if (paddingMode == 0) {
            if (pW >= 0 && iW + 2 * pW >= kEff) {
              oW = (iW + 2 * pW - kEff) / sW + 1;
              padOk = (oW > 0);
            }
          } else {
            oW = (iW + sW - 1) / sW;
            const LongType totalPad = std::max<LongType>(0, (oW - 1) * sW + kEff - iW);
            if ((totalPad & 1) == 0 && oW > 0) {
              pW = totalPad / 2;
              padOk = true;
            }
          }
          const bool kernelEligible =
              padOk &&
              (kW == 1 ? (sW == 1 && dW == 1 && pW == 0 && iW == oW)
                       : (kW >= 2 && kW <= 15 && oW >= 8 && iC <= 2048 && oC <= 2048));
          const bool xDenseC = shape::isDenseRowMajor(x->shapeInfo());
          const bool xDenseNwcView =
              !xDenseC && (iC == 1 || x->strideAt(1) == 1) && (iW == 1 || x->strideAt(2) == iC) &&
              (bS == 1 || x->strideAt(0) == iC * iW);
          if (kernelEligible && (xDenseC || xDenseNwcView)) {
            const LongType outDims[3] = {bS, oC, oW};
            NDArray* outArr = acquireDenseF32OutputWithDims(3, outDims);
            if (outArr != nullptr && outArr->dataBuffer() != nullptr && outArr->dataBuffer()->primary() != nullptr &&
                x->dataBuffer() != outArr->dataBuffer() && w->dataBuffer() != outArr->dataBuffer() &&
                (b == nullptr || b->dataBuffer() != outArr->dataBuffer())) {
              if (sd::ops::platforms::tryRunOneDnnFast1dConvWithEpilogueF32(
                      x, w, b, /*residual=*/nullptr, outArr, kW, sW, pW, dW,
                      /*channelsFirst=*/true, wFormat, /*applyLeakyRelu=*/false, 0.0f,
                      /*applyInputLeakyRelu=*/false, 0.0f)) {
                outArr->tickWriteHost();
                dirtySlotGenerations[outSi] = currentDirtyGeneration;
                slot.bumpGeneration();
                return true;
              }
            }
          }
        }
      }
    }
  }
#endif

#if NOT_EXCLUDED(OP_depthwise_conv2d)
  // Standalone CPU FP32 NCHW & NHWC-1D depthwise_conv2d fast path (Kokoro NCHW + Piper 18+ DDSConv
  // NHWC 1D depthwise convs): bypasses Context/ShapeList/ALLOCATE/KernelSelection (+50-70 us/call)
  // and invokes our direct AVX2/NEON spin-pool depthwise kernel with CpuSbsReusePool output.
  if (c0 == 'd' && (slot.wiring.numInputs == 2 || slot.wiring.numInputs == 3) &&
      slot.args.numIArgs >= 9 && slot.args.iArgs != nullptr &&
      slot.args.numTArgs == 0 && slot.args.numDArgs == 0 &&
      slot.ident.opName == "depthwise_conv2d") {
    const int paddingMode = static_cast<int>(slot.args.iArgs[8]);
    const int isNCHW = (slot.args.numIArgs > 9) ? (slot.args.iArgs[9] == 0 ? 1 : 0) : 1;
    const int wFormat = (slot.args.numIArgs > 10) ? static_cast<int>(slot.args.iArgs[10]) : 0;
    if (paddingMode >= 0 && paddingMode <= 2 && wFormat >= 0 && wFormat <= 2 &&
        (isNCHW || wFormat == 0)) {
      NDArray* x = resolveInput(0);
      NDArray* w = resolveInput(1);
      NDArray* b = (slot.wiring.numInputs == 3) ? resolveInput(2) : nullptr;
      if (x != nullptr && w != nullptr && !x->isEmpty() && !w->isEmpty() &&
          x->dataBuffer() != nullptr && x->dataBuffer()->primary() != nullptr &&
          w->dataBuffer() != nullptr && w->dataBuffer()->primary() != nullptr &&
          x->dataType() == DataType::FLOAT32 && w->dataType() == DataType::FLOAT32 &&
          !x->hasPaddedBuffer() && !w->hasPaddedBuffer() &&
          x->rankOf() == 4 && w->rankOf() == 4 &&
          w->ordering() == 'c' && shape::isDenseRowMajor(w->shapeInfo()) &&
          (b == nullptr || (!b->isEmpty() && b->dataType() == DataType::FLOAT32 &&
                            b->dataBuffer() != nullptr && b->dataBuffer()->primary() != nullptr &&
                            !b->hasPaddedBuffer() && b->ordering() == 'c' && shape::isDenseRowMajor(b->shapeInfo())))) {
        const int khAxis = (wFormat == 0) ? 0 : (wFormat == 1 ? 2 : 1);
        const int kwAxis = (wFormat == 0) ? 1 : (wFormat == 1 ? 3 : 2);
        const int icAxis = (wFormat == 0) ? 2 : (wFormat == 1 ? 1 : 3);
        const int mcAxis = (wFormat == 0) ? 3 : 0;
        LongType kH = slot.args.iArgs[0];
        LongType kW = slot.args.iArgs[1];
        if (kH <= 0) kH = w->sizeAt(khAxis);
        if (kW <= 0) kW = w->sizeAt(kwAxis);
        const LongType sH = slot.args.iArgs[2];
        const LongType sW = slot.args.iArgs[3];
        const LongType pH = slot.args.iArgs[4];
        const LongType pW = slot.args.iArgs[5];
        const LongType dH = slot.args.iArgs[6];
        const LongType dW = slot.args.iArgs[7];
        const LongType bS = x->sizeAt(0);
        const LongType iC = isNCHW ? x->sizeAt(1) : x->sizeAt(3);
        const LongType iH = isNCHW ? x->sizeAt(2) : x->sizeAt(1);
        const LongType iW = isNCHW ? x->sizeAt(3) : x->sizeAt(2);
        const LongType mC = w->sizeAt(mcAxis);
        const LongType oC = iC * mC;
        const bool xDenseC = (x->ordering() == 'c' && shape::isDenseRowMajor(x->shapeInfo()));
        const bool xLayoutOk =
            isNCHW ? xDenseC
                   : (kH == 1 && iH == 1 && sH == 1 && mC == 1 &&
                      (xDenseC || ((iW == 1 || x->strideAt(2) == 1) && (iC == 1 || x->strideAt(3) == iW) &&
                                   (bS == 1 || x->strideAt(0) == iC * iW))));
        if (xLayoutOk && kH > 0 && kW > 0 && sH >= 1 && sW >= 1 && dH >= 1 && dW >= 1 &&
            bS >= 1 && iC >= 1 && iH >= 1 && iW >= 1 && mC >= 1 &&
            w->sizeAt(khAxis) == kH && w->sizeAt(kwAxis) == kW && w->sizeAt(icAxis) == iC &&
            (b == nullptr || (b->rankOf() <= 2 && b->lengthOf() == oC))) {
          LongType oH = 0, oW = 0;
          bool geomOk = false;
          if (paddingMode == 0) {
            const LongType eKH = (kH - 1) * dH + 1;
            const LongType eKW = (kW - 1) * dW + 1;
            if (pH >= 0 && pW >= 0 && iH + 2 * pH >= eKH && iW + 2 * pW >= eKW) {
              oH = (iH + 2 * pH - eKH) / sH + 1;
              oW = (iW + 2 * pW - eKW) / sW + 1;
              geomOk = (oH > 0 && oW > 0);
            }
          } else {
            oH = (iH + sH - 1) / sH;
            oW = (iW + sW - 1) / sW;
            geomOk = (oH > 0 && oW > 0);
          }
          if (geomOk && (isNCHW || (oH == 1 && (paddingMode != 0 || pH == 0)))) {
            const LongType outDims[4] = {bS, isNCHW ? oC : oH, isNCHW ? oH : oW, isNCHW ? oW : oC};
            NDArray* outArr = acquireDenseF32OutputWithDims(4, outDims);
            if (outArr != nullptr && outArr->dataBuffer() != nullptr && outArr->dataBuffer()->primary() != nullptr &&
                x->dataBuffer() != outArr->dataBuffer() && w->dataBuffer() != outArr->dataBuffer() &&
                (b == nullptr || b->dataBuffer() != outArr->dataBuffer())) {
              if (sd::ops::helpers::tryRunCpuDirectDepthwiseConv2dF32(
                      x, w, b, outArr, kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, isNCHW, wFormat)) {
                outArr->tickWriteHost();
                dirtySlotGenerations[outSi] = currentDirtyGeneration;
                slot.bumpGeneration();
                return true;
              }
            }
          }
        }
      }
    }
  }
#endif
#if NOT_EXCLUDED(OP_concat)
  // Inline CPU concat fast path: bypasses Context/ShapeList/CustomOp overhead and reuses
  // CpuSbsReusePool output while delegating directly to the multi-threaded byte-chunk / view-slice
  // helpers::concat path.
  if (c0 == 'c' && slot.wiring.numInputs >= 2 && slot.args.numTArgs == 0 && slot.args.numDArgs == 0 &&
      slot.ident.opName == "concat") {
    const bool axisInLastArr = (slot.args.numBArgs > 0 && slot.args.bArgs != nullptr && slot.args.bArgs[0]);
    const int numArrIn = axisInLastArr ? (slot.wiring.numInputs - 1) : slot.wiring.numInputs;
    LongType rawAxis = 0;
    bool haveAxis = false;
    if (axisInLastArr && numArrIn >= 2) {
      NDArray* axArr = resolveInput(numArrIn);
      if (axArr != nullptr && !axArr->isEmpty() && axArr->lengthOf() == 1 && axArr->buffer() != nullptr) {
        if (axArr->dataType() == DataType::INT64) {
          rawAxis = *static_cast<const int64_t*>(axArr->bufferWithOffset(0));
          haveAxis = true;
        } else if (axArr->dataType() == DataType::INT32) {
          rawAxis = *static_cast<const int32_t*>(axArr->bufferWithOffset(0));
          haveAxis = true;
        }
      }
    } else if (!axisInLastArr && numArrIn >= 2 && slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr) {
      rawAxis = slot.args.iArgs[0];
      haveAxis = true;
    }
    if (haveAxis) {
      NDArray* first = resolveInput(0);
      if (first != nullptr && !first->isEmpty() && first->lengthOf() > 0 && first->rankOf() >= 1 &&
          first->rankOf() <= SD_MAX_RANK && first->dataBuffer() != nullptr &&
          first->dataBuffer()->primary() != nullptr && !DataTypeUtils::isS(first->dataType())) {
        const DataType dt = first->dataType();
        const int rank = first->rankOf();
        LongType axis = rawAxis < 0 ? (rawAxis + rank) : rawAxis;
        if (axis >= 0 && axis < rank) {
          LongType outDims[SD_MAX_RANK];
          for (int d = 0; d < rank; ++d) outDims[d] = first->sizeAt(d);
          std::vector<NDArray*> inArrs;
          inArrs.reserve(static_cast<size_t>(numArrIn));
          inArrs.push_back(first);
          bool allOk = true;
          for (int k = 1; k < numArrIn; ++k) {
            NDArray* ak = resolveInput(k);
            if (ak == nullptr || ak->isEmpty() || ak->lengthOf() <= 0 || ak->dataType() != dt ||
                ak->rankOf() != rank || ak->dataBuffer() == nullptr || ak->dataBuffer()->primary() == nullptr) {
              allOk = false;
              break;
            }
            for (int d = 0; d < rank; ++d) {
              if (d == axis) continue;
              if (ak->sizeAt(d) != outDims[d]) { allOk = false; break; }
            }
            if (!allOk) break;
            outDims[axis] += ak->sizeAt(axis);
            inArrs.push_back(ak);
          }
          if (allOk) {
            NDArray* outArr = acquireDenseF32OutputWithDims(rank, outDims, dt);
            if (outArr != nullptr && outArr->dataBuffer() != nullptr && outArr->dataBuffer()->primary() != nullptr) {
              bool aliased = false;
              for (NDArray* ak : inArrs) {
                if (ak->dataBuffer() == outArr->dataBuffer()) { aliased = true; break; }
              }
              if (!aliased) {
                sd::ops::helpers::concat(LaunchContext::defaultContext(), inArrs, *outArr, static_cast<int>(axis));
                outArr->tickWriteHost();
                dirtySlotGenerations[outSi] = currentDirtyGeneration;
                slot.bumpGeneration();
                return true;
              }
            }
          }
        }
      }
    }
  }
#endif
  return false;
}
#endif
#endif

#ifdef SD_CUDA
void probePhaseCompileOutputs(NDArray** outputs, const int* slots, int count,
                              void* stream, int execCount, const char* boundary);
#endif

// Backend-facing adapter for GraphBackend::DynamicOutputResizer (ADR-0144).
// Only constructed for a segment whose resolvedGraphBackendPolicy sets
// supportsDataDependentExtents (OpenVinoGraphBackend and TritonGraphBackend,
// see each backend's planningPolicy()); every other backend/segment keeps calling the existing
// executeSegment() overload and never sees this class. Forwards to the
// plan's own resizeDynamicOutputSlotForBackend(), which is the only place
// allowed to resize/reallocate outputSlots_ entries.
class PlanDynamicOutputResizer final : public DynamicOutputResizer {
 public:
  explicit PlanDynamicOutputResizer(NativeDynamicShapePlan* plan) : plan_(plan) {}

  NDArray* resizeDynamicOutputSlot(int slotIdx, const LongType* newShapeInfo) override {
    return plan_->resizeDynamicOutputSlotForBackend(slotIdx, newShapeInfo);
  }

 private:
  NativeDynamicShapePlan* plan_;
};

static void scanAllSlotsForCorruption(
    NDArray** outputSlots, int totalOutputSlots,
    const char* checkpoint, int execCount) {
  for (int i = 0; i < totalOutputSlots; i++) {
    if (outputSlots[i] == nullptr) continue;
    auto* sib = outputSlots[i]->shapeInfoConstBuffer();
    if (sib == nullptr) continue;
    uintptr_t sibAddr = reinterpret_cast<uintptr_t>(sib);
    if (sibAddr % alignof(ConstantShapeBuffer) != 0) {
      DSP_DIAG(MEMORY,
               "CORRUPTION_SCAN_HIT: checkpoint=%s slot=%d arr=%p "
               "_shapeInfoBuffer=%p alignOffset=%zu execCount=%d",
               checkpoint, i, (void*)outputSlots[i], (void*)sib,
               static_cast<size_t>(sibAddr % alignof(ConstantShapeBuffer)),
               execCount);
      return;
    }
  }
}

namespace {
// OP_SANITY is a parity diagnostic, not a finiteness sampler. Fully hash typical
// activation/state tensors while retaining a cap for multi-hundred-megabyte
// parameter tables such as the tied embedding/output projection.
static constexpr LongType kOpSanityMaxScannedValues = 524288;

// Status enum string helper — delegates to shared dsp::dspStatusName in DspPhaseUtils.h.
const char* statusName_seg(Status status) {
  return dsp::dspStatusName(status);
}

void recordFailureDetailIfMissing(Status status, const std::string& detail) {
  auto* launchContext = LaunchContext::defaultContext();
  auto* errorReference =
      launchContext != nullptr ? launchContext->errorReference() : nullptr;
  if (errorReference == nullptr) return;
  const char* existing = errorReference->errorMessage();
  if (existing == nullptr || existing[0] == '\0') {
    errorReference->setErrorMessage(detail);
  }
  errorReference->setErrorCode(static_cast<int>(status));
}

struct OpSanitySummary {
  uint64_t valueHash = 0xcbf29ce484222325ULL;
  LongType scannedCount = 0;
  LongType finiteCount = 0;
  LongType nanCount = 0;
  LongType infCount = 0;
  double minimum = std::numeric_limits<double>::infinity();
  double maximum = -std::numeric_limits<double>::infinity();
  double sum = 0.0;
  double sumCompensation = 0.0;
  double l1 = 0.0;
  double l1Compensation = 0.0;
  double samples[4] = {};
  int sampleCount = 0;
};

static void addCompensated(double value, double* sum, double* compensation) {
  const double adjusted = value - *compensation;
  const double next = *sum + adjusted;
  *compensation = (next - *sum) - adjusted;
  *sum = next;
}

template <typename T>
static void hashSanityValue(T value, double numeric, OpSanitySummary* summary) {
  if constexpr (std::is_same<T, bool>::value) {
    summary->valueHash ^= static_cast<uint8_t>(value ? 1 : 0);
    summary->valueHash *= 0x100000001b3ULL;
  } else if constexpr (std::is_integral<T>::value) {
    using UnsignedT = typename std::make_unsigned<T>::type;
    const UnsignedT bits = static_cast<UnsignedT>(value);
    for (size_t shift = 0; shift < sizeof(UnsignedT) * 8; shift += 8) {
      summary->valueHash ^= static_cast<uint8_t>((bits >> shift) & static_cast<UnsignedT>(0xffU));
      summary->valueHash *= 0x100000001b3ULL;
    }
  } else {
    uint64_t canonicalBits = 0;
    std::memcpy(&canonicalBits, &numeric, sizeof(canonicalBits));
    for (int shift = 0; shift < 64; shift += 8) {
      summary->valueHash ^= static_cast<uint8_t>((canonicalBits >> shift) & 0xffU);
      summary->valueHash *= 0x100000001b3ULL;
    }
  }
}

static std::string formatSanitySamples(const double* values, int count) {
  std::string result = "[";
  for (int index = 0; index < count; ++index) {
    if (index > 0) result += ",";
    char value[32];
    snprintf(value, sizeof(value), "%.9g", values[index]);
    result += value;
  }
  result += "]";
  return result;
}

template <typename T>
void summarizeLogicalArray(NDArray* array, OpSanitySummary* summary) {
  if (array == nullptr || summary == nullptr || array->lengthOf() <= 0) return;
  const bool denseC = array->ordering() == 'c' &&
      shape::strideDescendingCAscendingF(array->shapeInfo());
  const T* buffer = reinterpret_cast<const T*>(array->buffer());
  const LongType length = array->lengthOf();
  const LongType scanCount = std::min(length, kOpSanityMaxScannedValues);
  summary->scannedCount = scanCount;
  LongType sampleOrdinals[4] = {};
  int samplePositionCount = 0;
  const LongType candidates[4] = {
      0, scanCount / 3, scanCount - 1 - scanCount / 3, scanCount - 1};
  for (int candidate = 0; candidate < 4; ++candidate) {
    if (candidate == 0 || candidates[candidate] != sampleOrdinals[samplePositionCount - 1]) {
      sampleOrdinals[samplePositionCount++] = candidates[candidate];
    }
  }
  const int rank = array->rankOf();
  const LongType scanSpan = scanCount - 1;
  const LongType logicalSpan = length - 1;

  for (LongType scanOrdinal = 0; scanOrdinal < scanCount; ++scanOrdinal) {
    LongType logicalIndex = scanOrdinal;
    if (scanCount < length && scanSpan > 0) {
      // Evenly cover the complete logical array without multiplying two large
      // dimensions. The remainder term is bounded by the configured scan cap.
      logicalIndex = (logicalSpan / scanSpan) * scanOrdinal +
          ((logicalSpan % scanSpan) * scanOrdinal) / scanSpan;
    }
    LongType offset = logicalIndex;
    if (!denseC) {
      LongType remaining = logicalIndex;
      offset = 0;
      for (int axis = rank - 1; axis >= 0; --axis) {
        const LongType dimension = array->sizeAt(axis);
        const LongType coordinate = dimension > 0 ? remaining % dimension : 0;
        remaining = dimension > 0 ? remaining / dimension : 0;
        offset += coordinate * array->strideAt(axis);
      }
    }
    const T value = buffer[offset];
    const double numeric = static_cast<double>(value);
    hashSanityValue(value, numeric, summary);

    if (std::isnan(numeric)) {
      summary->nanCount++;
    } else if (std::isinf(numeric)) {
      summary->infCount++;
    } else {
      summary->finiteCount++;
      summary->minimum = std::min(summary->minimum, numeric);
      summary->maximum = std::max(summary->maximum, numeric);
      addCompensated(numeric, &summary->sum, &summary->sumCompensation);
      addCompensated(std::abs(numeric), &summary->l1, &summary->l1Compensation);
    }
    for (int sample = 0; sample < samplePositionCount; ++sample) {
      if (scanOrdinal == sampleOrdinals[sample]) {
        summary->samples[sample] = numeric;
        summary->sampleCount = std::max(summary->sampleCount, sample + 1);
      }
    }
  }
}

static bool summarizeByDataType(NDArray* output, OpSanitySummary* summary) {
  switch (output->dataType()) {
    case DataType::BOOL: summarizeLogicalArray<bool>(output, summary); return true;
    case DataType::INT8: summarizeLogicalArray<SignedChar>(output, summary); return true;
    case DataType::INT16: summarizeLogicalArray<Int16Type>(output, summary); return true;
    case DataType::INT32: summarizeLogicalArray<Int32Type>(output, summary); return true;
    case DataType::INT64: summarizeLogicalArray<LongType>(output, summary); return true;
    case DataType::UINT8: summarizeLogicalArray<UnsignedChar>(output, summary); return true;
    case DataType::UINT16: summarizeLogicalArray<UInt16Type>(output, summary); return true;
    case DataType::UINT32: summarizeLogicalArray<UInt32Type>(output, summary); return true;
    case DataType::UINT64: summarizeLogicalArray<UInt64Type>(output, summary); return true;
    case DataType::QINT8: summarizeLogicalArray<SignedChar>(output, summary); return true;
    case DataType::QINT16: summarizeLogicalArray<Int16Type>(output, summary); return true;
    case DataType::HALF: summarizeLogicalArray<float16>(output, summary); return true;
    case DataType::BFLOAT16: summarizeLogicalArray<bfloat16>(output, summary); return true;
    case DataType::FLOAT32: summarizeLogicalArray<float>(output, summary); return true;
    case DataType::DOUBLE: summarizeLogicalArray<double>(output, summary); return true;
    case DataType::FLOAT8: summarizeLogicalArray<float8>(output, summary); return true;
    case DataType::FLOAT8_E5M2: summarizeLogicalArray<float8_e5m2>(output, summary); return true;
    default: return false;
  }
}

static bool opSanityEnabled(int execCount) {
  auto& diagnostics = DspDiagnostics::getInstance();
  return Environment::getInstance().dsp().diagnosticsNativeDump() &&
      diagnostics.isEnabled(DSP_DIAG_VERIFY) &&
      diagnostics.withinExecLimit(execCount);
}

static void recordOpSanity(const char* backend, int segmentId, int stepIdx,
                           int outputOrdinal, int outputSlot, const char* opName,
                           NDArray* output, int execCount, bool captureActive) {
  if (!opSanityEnabled(execCount)) return;
  auto& diagnostics = DspDiagnostics::getInstance();
  if (output == nullptr) {
    diagnostics.recordEvent(
        DSP_DIAG_VERIFY, stepIdx, segmentId, -1, opName, 0,
        "OP_SANITY backend=%s exec=%d output=%d slot=%d state=null",
        backend, execCount, outputOrdinal, outputSlot);
    return;
  }
  bool metadataOnly = captureActive;
#if defined(SD_CUDA) || defined(SD_VULKAN)
  // Device-backed diagnostics stay asynchronous. CPU and Android host backends
  // provide the comparable value records used by this mode.
  metadataOnly = true;
#endif
  if (metadataOnly) {
    DataBuffer* dataBuffer = output->dataBuffer();
    const bool dataBufferValid = dataBuffer != nullptr && dataBuffer->isValid();
    diagnostics.recordEvent(
        DSP_DIAG_VERIFY, stepIdx, segmentId, -1, opName, 0,
        "OP_SANITY backend=%s exec=%d output=%d slot=%d state=capture-skip "
        "dtype=%s shape=%s len=%lld arr=%p db=%p primary=%p special=%p offset=%lld",
        backend, execCount, outputOrdinal, outputSlot,
        DataTypeUtils::asString(output->dataType()).c_str(),
        dspShapeStr(output).c_str(), static_cast<long long>(output->lengthOf()),
        (void*)output, (void*)dataBuffer,
        dataBufferValid ? dataBuffer->primary() : nullptr,
        dataBufferValid ? dataBuffer->special() : nullptr,
        static_cast<long long>(output->offset()));
    return;
  }

  if (output->lengthOf() > 0 &&
      (output->dataBuffer() == nullptr || output->buffer() == nullptr)) {
    diagnostics.recordEvent(
        DSP_DIAG_VERIFY, stepIdx, segmentId, -1, opName, 0,
        "OP_SANITY backend=%s exec=%d output=%d slot=%d state=invalid-buffer "
        "dtype=%s shape=%s len=%lld",
        backend, execCount, outputOrdinal, outputSlot,
        DataTypeUtils::asString(output->dataType()).c_str(),
        dspShapeStr(output).c_str(), static_cast<long long>(output->lengthOf()));
    return;
  }

  output->forceSyncToHost();
  OpSanitySummary summary;
  if (!summarizeByDataType(output, &summary)) {
    diagnostics.recordEvent(
        DSP_DIAG_VERIFY, stepIdx, segmentId, -1, opName, 0,
        "OP_SANITY backend=%s exec=%d output=%d slot=%d state=unsupported-dtype "
        "dtype=%s shape=%s len=%lld",
        backend, execCount, outputOrdinal, outputSlot,
        DataTypeUtils::asString(output->dataType()).c_str(),
        dspShapeStr(output).c_str(), static_cast<long long>(output->lengthOf()));
    return;
  }
  const double mean = summary.finiteCount > 0
      ? summary.sum / static_cast<double>(summary.finiteCount)
      : std::numeric_limits<double>::quiet_NaN();
  const bool completeScan = summary.scannedCount == output->lengthOf();
  const std::string samples = formatSanitySamples(summary.samples, summary.sampleCount);
  DataBuffer* dataBuffer = output->dataBuffer();
  const bool dataBufferValid = dataBuffer != nullptr && dataBuffer->isValid();
  diagnostics.recordEvent(
      DSP_DIAG_VERIFY, stepIdx, segmentId, -1, opName, 0,
      "OP_SANITY backend=%s exec=%d output=%d slot=%d dtype=%s shape=%s "
      "len=%lld scanned=%lld coverage=%s hash=0x%016llx "
      "finite=%lld nan=%lld inf=%lld "
      "min=%.9g max=%.9g mean=%.9g l1=%.9g samples=%s "
      "arr=%p db=%p primary=%p special=%p offset=%lld",
      backend, execCount, outputOrdinal, outputSlot,
      DataTypeUtils::asString(output->dataType()).c_str(),
      dspShapeStr(output).c_str(), static_cast<long long>(output->lengthOf()),
      static_cast<long long>(summary.scannedCount),
      completeScan ? "full" : "sampled",
      static_cast<unsigned long long>(summary.valueHash),
      static_cast<long long>(summary.finiteCount),
      static_cast<long long>(summary.nanCount),
      static_cast<long long>(summary.infCount),
      summary.minimum, summary.maximum, mean, summary.l1, samples.c_str(),
      (void*)output, (void*)dataBuffer,
      dataBufferValid ? dataBuffer->primary() : nullptr,
      dataBufferValid ? dataBuffer->special() : nullptr,
      static_cast<long long>(output->offset()));
}

static void recordSlotOpSanity(
    const char* backend, int segmentId, int stepIdx,
    const NativeSlot* slots, NDArray** outputSlots,
    int totalOutputSlots, int execCount, bool captureActive,
    bool outputsDead = false) {
  const auto& slot = slots[stepIdx];
  for (int output = 0; output < slot.wiring.numOutputs; ++output) {
    const int outputSlot = slot.wiring.outputSlotIndices[output];
    if (outputsDead) {
      if (opSanityEnabled(execCount)) {
        DspDiagnostics::getInstance().recordEvent(
            DSP_DIAG_VERIFY, stepIdx, segmentId, -1,
            slot.ident.opName.c_str(), 0,
            "OP_SANITY backend=%s exec=%d output=%d slot=%d state=dead",
            backend, execCount, output, outputSlot);
      }
      continue;
    }
    NDArray* value = outputSlot >= 0 && outputSlot < totalOutputSlots
        ? outputSlots[outputSlot]
        : nullptr;
    recordOpSanity(
        backend, segmentId, stepIdx, output, outputSlot,
        slot.ident.opName.c_str(), value, execCount, captureActive);
  }
}

static void recordGdrInputSanity(
    const char* backend, int segmentId, int stepIdx,
    const NativeSlot* slots, NDArray** outputSlots, int totalOutputSlots,
    NDArray** externalArrays, int numExternalArrays,
    const std::vector<std::string>& externalInputNames,
    int execCount, bool captureActive) {
  if (!opSanityEnabled(execCount) || captureActive || slots == nullptr ||
      slots[stepIdx].ident.opName != "gated_delta_rule") {
    return;
  }

  const auto& slot = slots[stepIdx];
  auto& diagnostics = DspDiagnostics::getInstance();
  for (int input = 0; input < slot.wiring.numInputs; ++input) {
    const int sourceIndex = slot.wiring.inputSourceIndices[input];
    NDArray* value = nullptr;
    std::string source;
    if (sourceIndex >= 0) {
      source = "slot:" + std::to_string(sourceIndex);
      if (outputSlots != nullptr && sourceIndex < totalOutputSlots) {
        value = outputSlots[sourceIndex];
      }
    } else {
      const int externalIndex = -(sourceIndex + 1);
      source = "ext:" + std::to_string(externalIndex);
      if (externalIndex >= 0 &&
          externalIndex < static_cast<int>(externalInputNames.size())) {
        source += ":" + externalInputNames[externalIndex];
      }
      if (externalArrays != nullptr && externalIndex >= 0 &&
          externalIndex < numExternalArrays) {
        value = externalArrays[externalIndex];
      }
    }

    if (value == nullptr) {
      diagnostics.recordEvent(
          DSP_DIAG_VERIFY, stepIdx, segmentId, -1, slot.ident.opName.c_str(), 0,
          "GDR_INPUT_SANITY backend=%s exec=%d input=%d source=%s state=null",
          backend, execCount, input, source.c_str());
      continue;
    }

#if defined(SD_CUDA) || defined(SD_VULKAN)
    diagnostics.recordEvent(
        DSP_DIAG_VERIFY, stepIdx, segmentId, -1, slot.ident.opName.c_str(), 0,
        "GDR_INPUT_SANITY backend=%s exec=%d input=%d source=%s "
        "state=device-metadata dtype=%s shape=%s offset=%lld len=%lld",
        backend, execCount, input, source.c_str(),
        DataTypeUtils::asString(value->dataType()).c_str(),
        dspShapeStr(value).c_str(), static_cast<long long>(value->offset()),
        static_cast<long long>(value->lengthOf()));
    continue;
#endif

    if (value->lengthOf() > 0 &&
        (value->dataBuffer() == nullptr || value->buffer() == nullptr)) {
      diagnostics.recordEvent(
          DSP_DIAG_VERIFY, stepIdx, segmentId, -1, slot.ident.opName.c_str(), 0,
          "GDR_INPUT_SANITY backend=%s exec=%d input=%d source=%s "
          "state=invalid-buffer dtype=%s shape=%s len=%lld",
          backend, execCount, input, source.c_str(),
          DataTypeUtils::asString(value->dataType()).c_str(),
          dspShapeStr(value).c_str(), static_cast<long long>(value->lengthOf()));
      continue;
    }

    value->forceSyncToHost();
    OpSanitySummary summary;
    if (!summarizeByDataType(value, &summary)) {
      diagnostics.recordEvent(
          DSP_DIAG_VERIFY, stepIdx, segmentId, -1, slot.ident.opName.c_str(), 0,
          "GDR_INPUT_SANITY backend=%s exec=%d input=%d source=%s "
          "state=unsupported-dtype dtype=%s shape=%s",
          backend, execCount, input, source.c_str(),
          DataTypeUtils::asString(value->dataType()).c_str(),
          dspShapeStr(value).c_str());
      continue;
    }

    std::string strides = "[";
    for (int axis = 0; axis < value->rankOf(); ++axis) {
      if (axis > 0) strides += ",";
      strides += std::to_string(value->strideAt(axis));
    }
    strides += "]";
    const double mean = summary.finiteCount > 0
        ? summary.sum / static_cast<double>(summary.finiteCount)
        : std::numeric_limits<double>::quiet_NaN();
    const std::string samples = formatSanitySamples(summary.samples, summary.sampleCount);
    DataBuffer* dataBuffer = value->dataBuffer();
    const bool dataBufferValid = dataBuffer != nullptr && dataBuffer->isValid();
    diagnostics.recordEvent(
        DSP_DIAG_VERIFY, stepIdx, segmentId, -1, slot.ident.opName.c_str(), 0,
        "GDR_INPUT_SANITY backend=%s exec=%d input=%d source=%s dtype=%s "
        "shape=%s strides=%s offset=%lld len=%lld hash=0x%016llx "
        "min=%.9g max=%.9g mean=%.9g l1=%.9g samples=%s "
        "arr=%p db=%p primary=%p special=%p",
        backend, execCount, input, source.c_str(),
        DataTypeUtils::asString(value->dataType()).c_str(),
        dspShapeStr(value).c_str(), strides.c_str(),
        static_cast<long long>(value->offset()),
        static_cast<long long>(value->lengthOf()),
        static_cast<unsigned long long>(summary.valueHash),
        summary.minimum, summary.maximum, mean, summary.l1, samples.c_str(),
        (void*)value, (void*)dataBuffer,
        dataBufferValid ? dataBuffer->primary() : nullptr,
        dataBufferValid ? dataBuffer->special() : nullptr);
  }
}

static bool outputLeavesSegment(const NativeSlot* slots, int numSlots,
                                int segmentEnd, int outputSlot,
                                const int* requestedOutputs,
                                int numRequestedOutputs) {
  for (int requested = 0; requested < numRequestedOutputs; ++requested) {
    if (requestedOutputs != nullptr && requestedOutputs[requested] == outputSlot) return true;
  }
  for (int consumer = segmentEnd + 1; consumer < numSlots; ++consumer) {
    const auto& slot = slots[consumer];
    for (int input = 0; input < slot.wiring.numInputs; ++input) {
      if (slot.wiring.inputSourceIndices[input] == outputSlot) return true;
    }
  }
  return false;
}

static void recordSegmentBoundaryOpSanity(
    const char* backend, const GraphSegment& segment,
    const NativeSlot* slots, int numSlots,
    NDArray** outputSlots, int totalOutputSlots,
    const int* requestedOutputs, int numRequestedOutputs,
    int execCount) {
  if (!opSanityEnabled(execCount)) return;
  std::unordered_set<int> recordedOutputs;
  for (int step = segment.def.startSlot; step <= segment.def.endSlot; ++step) {
    const auto& slot = slots[step];
    for (int output = 0; output < slot.wiring.numOutputs; ++output) {
      const int outputSlot = slot.wiring.outputSlotIndices[output];
      const bool terminalOutput = step == segment.def.endSlot;
      if (!terminalOutput && !outputLeavesSegment(
              slots, numSlots, segment.def.endSlot, outputSlot,
              requestedOutputs, numRequestedOutputs)) {
        continue;
      }
      if (outputSlot < 0 || outputSlot >= totalOutputSlots ||
          !recordedOutputs.insert(outputSlot).second) {
        continue;
      }
      recordOpSanity(
          backend, segment.def.startSlot, step, output, outputSlot,
          slot.ident.opName.c_str(), outputSlots[outputSlot], execCount,
          dspGetGraphCaptureStream() != nullptr);
    }
  }
}

static void appendSlotInputExceptionContext(std::string& msg,
                                            const NativeSlot& slot,
                                            const NativeSlot* slots,
                                            int numSlots,
                                            NDArray** outputSlots,
                                            int totalOutputSlots,
                                            NDArray** externalArrays,
                                            int numExt) {
  msg += " | inputContext=[";
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    if (i > 0) msg += "; ";
    int srcIdx = slot.wiring.inputSourceIndices[i];
    NDArray* input = nullptr;
    const char* sourceKind = "unknown";
    int resolvedIdx = -1;
    int producerStep = -1;
    const char* producerOp = "?";

    if (srcIdx >= 0) {
      sourceKind = "slot";
      resolvedIdx = srcIdx;
      if (srcIdx < totalOutputSlots && outputSlots != nullptr) {
        input = outputSlots[srcIdx];
      }
      if (slots != nullptr) {
        for (int p = 0; p < numSlots; p++) {
          const auto& producer = slots[p];
          for (int o = 0; o < producer.wiring.numOutputs; o++) {
            if (producer.wiring.outputSlotIndices[o] == srcIdx) {
              producerStep = p;
              producerOp = producer.ident.opName.c_str();
              break;
            }
          }
          if (producerStep >= 0) break;
        }
      }
    } else {
      sourceKind = "ext";
      resolvedIdx = -(srcIdx + 1);
      if (resolvedIdx >= 0 && resolvedIdx < numExt && externalArrays != nullptr) {
        input = externalArrays[resolvedIdx];
      }
    }

    char buf[512];
    auto* shapeBuffer = input != nullptr ? input->shapeInfoConstBuffer() : nullptr;
    uintptr_t shapeBufferAddr = reinterpret_cast<uintptr_t>(shapeBuffer);
    size_t shapeBufferAlign = shapeBuffer != nullptr
        ? static_cast<size_t>(shapeBufferAddr % alignof(ConstantShapeBuffer))
        : 0;
    DataBuffer* db = nullptr;
    if (input != nullptr) {
      try {
        db = input->dataBuffer();
      } catch (...) {
        db = nullptr;
      }
    }
    snprintf(buf, sizeof(buf),
             "input[%d] src=%s[%d] producerStep=%d producerOp=%s arr=%p "
             "shapeBuf=%p shapeBufAlignOff=%zu db=%p",
             i, sourceKind, resolvedIdx, producerStep, producerOp,
             (void*)input, (void*)shapeBuffer, shapeBufferAlign, (void*)db);
    msg += buf;
  }
  msg += "]";
}

// Per-thread structural cache for computeSegmentShapeKey() and sealed-segment
// dispatch. Static segment topology (cross-segment sources, declared control
// slots, host-shaped slots, identity slots, and the static op-header FNV-1a
// prefix hash) depends only on immutable plan/segment structure + runtimeValueGeneration,
// so caching it avoids rebuilding 1500+ element hash sets and 3000+ temporary
// compilation-arg vectors on every steady-state replay token while producing a
// bit-for-bit identical shape key.
struct SegmentShapeControlRef {
  int slotIdx;
  int inputIdx;
  int srcIdx;
};

struct SegmentLiveHostControlRef {
  int slotIdx;
  int inputIdx;
  int srcIdx;
  bool isValueDep;
  bool isHostReadback;
  bool isControl;
};

struct SegmentTopologyCacheKey {
  const NativeDynamicShapePlan* plan = nullptr;
  int startSlot = 0;
  int endSlot = 0;

  bool operator==(const SegmentTopologyCacheKey& o) const {
    return plan == o.plan && startSlot == o.startSlot && endSlot == o.endSlot;
  }
};

struct SegmentTopologyCacheKeyHash {
  size_t operator()(const SegmentTopologyCacheKey& k) const noexcept {
    uint64_t h = reinterpret_cast<uintptr_t>(k.plan);
    h ^= static_cast<uint64_t>(k.startSlot) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(k.endSlot) * 0xbf58476d1ce4e5b9ULL;
    return static_cast<size_t>(h ^ (h >> 32));
  }
};

struct SegmentTopologyCacheEntry {
  const NativeSlot* slotsPtr = nullptr;
  int numSlots = 0;
  int totalOutputSlots = 0;
  const int* requestedOutputSlotIndicesPtr = nullptr;
  int numRequestedOutputs = 0;
  bool isCapturable = false;
  uint64_t structuralSig = 0;

  bool prefixHashValid = false;
  uint64_t prefixRuntimeValueGen = 0;
  uint64_t staticPrefixHash = 0;

  bool hasLiveHostControlSlots = false;
  std::vector<int> crossBoundarySources;  // negative => extIdx = -(src+1), >=0 => outputSlot
  std::vector<SegmentShapeControlRef> shapeControlRefs;
  std::vector<SegmentLiveHostControlRef> liveHostControlRefs;
  std::vector<int> hostShapedSlots;
  std::vector<int> identitySlots;

  // Cached static wiring for buildFunctionalReplayPointerSnapshot() and per-segment
  // SOURCE_VARIABLE detection in executeSegmentEmulatedReplay(): avoids allocating
  // O(numExt) scratch vectors and sorting per-segment indices 182x per decode token.
  bool funcSnapshotWiringValid = false;
  bool funcSnapshotFrozenDone = false;
  bool funcSnapshotHasVariableExt = false;
  std::vector<std::pair<int, int>> funcExtBindings;  // (externalIndex, sourceType)
  std::vector<int> funcCrossSegIndices;
  std::vector<int> funcProducedOutputIndices;

  // Dynamic-shape drift stabilization state (CPU GEM_AUTO and Vulkan GEM_AUTO/GEM_VULKAN).
  int driftConsecutiveUnreplayed = 0;
  bool driftWaitingForRepeat = false;
  LongType driftPendingShapeKey = 0;
};

#if (defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_TPU)) || defined(SD_VULKAN)
static constexpr int kDynamicShapeDriftStabilizeThreshold = 1;

static inline bool canStabilizeDynamicShapeDrift(
    GraphExecutionMode mode,
    bool hasDynamicSegmentBoundaries,
    const GraphBackendRequest& request,
    const std::vector<std::string>& backendPriority,
    const GraphSegment& seg) {
  if (!hasDynamicSegmentBoundaries) return false;
#if defined(SD_VULKAN)
  if (mode != GraphExecutionMode::GEM_AUTO && mode != GraphExecutionMode::GEM_VULKAN) return false;
#else
  if (mode != GraphExecutionMode::GEM_AUTO) return false;
#endif
  if (request.explicitSegmentOverride) return false;
  if (!backendPriority.empty()) return false;
  if (sd::coverage::ledgerEnabled()) return false;
  auto& routing = sd::config::RoutingPolicy::getInstance();
  if (routing.hasRules(sd::config::RoutingLevel::DSP_GRAPH_LANE) ||
      routing.hasRules(sd::config::RoutingLevel::DSP_LANE_ROUTE)) {
    return false;
  }
  if (seg.exec.executionCount <= 0) return false;
  return true;
}
#endif

uint64_t computeSegmentStructuralSig(
    const NativeSlot* slots, int startSlot, int endSlot, int numSlots,
    int totalOutputSlots, const int* reqSlots, int numReq, bool isCapturable) {
  uint64_t h = dsp::FNV1A64_OFFSET_BASIS;
  dsp::fnv1aMixValue(h, static_cast<uint64_t>(startSlot));
  dsp::fnv1aMixValue(h, static_cast<uint64_t>(endSlot));
  dsp::fnv1aMixValue(h, static_cast<uint64_t>(numSlots));
  dsp::fnv1aMixValue(h, static_cast<uint64_t>(totalOutputSlots));
  dsp::fnv1aMixValue(h, static_cast<uint64_t>(numReq));
  dsp::fnv1aMixValue(h, static_cast<uint64_t>(isCapturable ? 1 : 0));
  if (slots != nullptr && startSlot >= 0 && endSlot >= startSlot && endSlot < numSlots) {
    dsp::fnv1aMixValue(h, static_cast<uint64_t>(slots[startSlot].ident.opHash));
    dsp::fnv1aMixValue(h, static_cast<uint64_t>(slots[endSlot].ident.opHash));
    dsp::fnv1aMixValue(h, static_cast<uint64_t>(slots[startSlot + (endSlot - startSlot) / 2].ident.opHash));
  }
  if (reqSlots != nullptr && numReq > 0) {
    for (int i = 0; i < numReq; ++i) {
      dsp::fnv1aMixValue(h, static_cast<uint64_t>(reqSlots[i]));
    }
  }
  return h;
}

SegmentTopologyCacheEntry& getSegmentTopologyCacheEntry(
    const NativeDynamicShapePlan* plan, const GraphSegment& seg,
    NativeSlot* slots, int numSlots, int totalOutputSlots,
    const int* reqSlots, int numReq) {
  static thread_local std::unordered_map<
      SegmentTopologyCacheKey, SegmentTopologyCacheEntry, SegmentTopologyCacheKeyHash>
      tl_cache;
  const SegmentTopologyCacheKey cacheKey{plan, seg.def.startSlot, seg.def.endSlot};
  const uint64_t sig = computeSegmentStructuralSig(
      slots, seg.def.startSlot, seg.def.endSlot, numSlots,
      totalOutputSlots, reqSlots, numReq, seg.def.isCapturable);
  // Look up before applying the cap so a hit on an already-cached segment never
  // clears tl_cache and invalidates live references on the current call stack.
  auto it = tl_cache.find(cacheKey);
  if (it == tl_cache.end() && tl_cache.size() >= 4096) {
    tl_cache.clear();
  }
  SegmentTopologyCacheEntry& entry = (it != tl_cache.end()) ? it->second : tl_cache[cacheKey];
  if (entry.slotsPtr == slots && entry.numSlots == numSlots &&
      entry.totalOutputSlots == totalOutputSlots &&
      entry.requestedOutputSlotIndicesPtr == reqSlots &&
      entry.numRequestedOutputs == numReq &&
      entry.isCapturable == seg.def.isCapturable &&
      entry.structuralSig == sig) {
    return entry;
  }

  entry = SegmentTopologyCacheEntry{};
  entry.slotsPtr = slots;
  entry.numSlots = numSlots;
  entry.totalOutputSlots = totalOutputSlots;
  entry.requestedOutputSlotIndicesPtr = reqSlots;
  entry.numRequestedOutputs = numReq;
  entry.isCapturable = seg.def.isCapturable;
  entry.structuralSig = sig;

  std::unordered_set<int> segOutputSlots;
  segOutputSlots.reserve(static_cast<size_t>(std::max(0, seg.def.endSlot - seg.def.startSlot + 1)) * 2);
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
    const NativeSlot& slot = slots[s];
    for (int o = 0; o < slot.wiring.numOutputs; ++o) {
      const int outIdx = slot.wiring.outputSlotIndices[o];
      if (outIdx >= 0) segOutputSlots.insert(outIdx);
    }
  }

  for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
    NativeSlot& slot = slots[s];
    const bool isValueDep = slot.flags.outputShapeDependsOnInputValues;
    const bool isHostReadback = slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK);
    if (isValueDep || isHostReadback) entry.hasLiveHostControlSlots = true;
    if (slot.isIdentityOp() && slot.wiring.numInputs == 1 && slot.wiring.numOutputs >= 1) {
      entry.identitySlots.push_back(s);
    }
    if (seg.def.isCapturable && kernelspec::hostShapesDataDependentExtent(slot)) {
      entry.hostShapedSlots.push_back(s);
    }
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      const int srcIdx = slot.wiring.inputSourceIndices[i];
      const bool isCrossInternal = (srcIdx >= 0 && segOutputSlots.find(srcIdx) == segOutputSlots.end());
      if (srcIdx < 0 || isCrossInternal) {
        entry.crossBoundarySources.push_back(srcIdx);
      }
      if (seg.def.isCapturable) {
        if (srcIdx < 0) {
          if (dsp::isExternalShapeControlInput(slot, i)) {
            entry.shapeControlRefs.push_back({s, i, srcIdx});
          }
        } else if (isCrossInternal) {
          entry.shapeControlRefs.push_back({s, i, srcIdx});
        }
      }
      const auto* opDesc = slot.ident.op ? slot.ident.op->getOpDescriptor() : nullptr;
      const bool isControlInput = opDesc != nullptr &&
          opDesc->inputRole(i, slot.wiring.numInputs, slot.args.numIArgs, slot.args.bArgs, slot.args.numBArgs) ==
              sd::ops::InputRole::CONTROL;
      if ((isValueDep || isHostReadback || isControlInput) && isCrossInternal && srcIdx < totalOutputSlots) {
        entry.liveHostControlRefs.push_back({s, i, srcIdx, isValueDep, isHostReadback, isControlInput});
      }
    }
  }
  return entry;
}

struct PrecomputedShapeKeyHint {
  const NativeDynamicShapePlan* plan = nullptr;
  const GraphSegment* seg = nullptr;
  LongType key = 0;
  bool valid = false;
};

PrecomputedShapeKeyHint& tlPrecomputedShapeKeyHint() {
  static thread_local PrecomputedShapeKeyHint hint;
  return hint;
}

struct ScopedPrecomputedShapeKeyHint {
  PrecomputedShapeKeyHint prev;
  ScopedPrecomputedShapeKeyHint(const NativeDynamicShapePlan* plan, const GraphSegment* seg, LongType key)
      : prev(tlPrecomputedShapeKeyHint()) {
    tlPrecomputedShapeKeyHint() = {plan, seg, key, true};
  }
  ~ScopedPrecomputedShapeKeyHint() { tlPrecomputedShapeKeyHint() = prev; }
};

}  // namespace

// ─── Segment shape key computation ──────────────────────────────────────────

LongType NativeDynamicShapePlan::computeSegmentShapeKey(
    GraphSegment& seg, NDArray** externalInputs, int numExt) {

  // ── Frozen fast path: reuse cached key if shapes can't change ──
  // This is the AUTHORITATIVE cache check — applies to ALL callers
  // (phaseCompile, executeSegmentWithGpuGraph, executeSegmentWithSpecificBackend, etc.)
  // hasValueDepOps must also disqualify the fast path: a segment containing a
  // value-dependent-shape op (affine_grid's size, range's limit, ...) can set a
  // DIFFERENT extent on every call even though no cross-segment producer's output
  // extent changed (hasDynamicBoundaryInputs stays false for a plan-external
  // control). Short-circuiting here before mixArraySignature/the declared
  // shape-value-control mixing below ever runs returns the FIRST call's stale
  // key forever, so a later call with new control values silently replays the
  // old compiled extent (e.g. affine_grid's [N,H,W,2] from the first H/W instead
  // of the current one). See the design intent already documented at
  // buildSegments()'s "hasValueDepOps forces recomputation even when frozen".
  const bool directBackendNeedsLiveLayoutKey =
      seg.resolvedGraphBackendPolicy.artifactKind ==
          GraphBackendArtifactKind::DIRECT_COMPILED;
  if (!planLifecycle_.isSlotBySlot() && seg.exec.cachedShapeKey != 0 &&
      !seg.def.hasDynamicBoundaryInputs &&
      !seg.def.hasValueDepOps &&
      !directBackendNeedsLiveLayoutKey) {
    return seg.exec.cachedShapeKey;
  }

  // Requested outputs are part of compiled-kernel semantics: a value consumed
  // only inside a fused segment still has to be materialized when the caller
  // asks for it. Mix the sorted unique slot set into every shape-key variant so
  // process-wide backend caches cannot reuse a final-only kernel for a plan that
  // also requests a fused intermediate.
  auto mixRequestedOutputSet = [this](uint64_t& hash) {
    std::vector<int> requestedSlots;
    if (requestedOutputSlotIndices_ != nullptr && numRequestedOutputs_ > 0) {
      requestedSlots.reserve(static_cast<size_t>(numRequestedOutputs_));
      for (int i = 0; i < numRequestedOutputs_; i++) {
        int slot = requestedOutputSlotIndices_[i];
        if (slot >= 0) requestedSlots.push_back(slot);
      }
    }
    std::sort(requestedSlots.begin(), requestedSlots.end());
    requestedSlots.erase(std::unique(requestedSlots.begin(), requestedSlots.end()),
                         requestedSlots.end());
    dsp::fnv1aMixValue(hash, uint64_t{0x52514f5554505554ULL});  // "RQOUTPUT"
    dsp::fnv1aMixValue(hash, static_cast<uint64_t>(requestedSlots.size()));
    for (int slot : requestedSlots) {
      dsp::fnv1aMixValue(hash, static_cast<uint64_t>(slot));
    }
  };

  // ADR-0144: a host-shaped data-dependent extent (segment_sum/prod/max/min/mean: one past
  // the last id) is baked into a compiled segment program, yet the ids' values are neither
  // an array signature nor a declared shape control, so two calls with equal id counts and
  // different last ids used to share one key and reuse a program built for the other
  // extent. Mix the exact shape growDataDependentOutputs sizes each such output to: the
  // op's own shape function over this call's live inputs
  // (kernelspec::hostShapedOutputShapeInfo). A segment with no such slot mixes nothing.
  // `mixValue` is the caller's own mixer, so the standard and the range-based key both
  // identify the extent. Only a capturable segment keys it, like the declared controls
  // below: a non-capturable segment runs its slots live, where each shape function reads
  // the current ids. The shape function reads the ids on the host through the buffer's own
  // coherence path (e<T>() -> syncToPrimary), exactly as the shape pre-pass and the
  // launch-time resize (growDataDependentOutputs) read them: ids whose only current copy is
  // on the device are brought to the host there. The one read that cannot be served is one
  // syncToPrimary skips (a stream mid-capture, or DSP replay), which it counts in
  // tl_staleHostReadSkips; such a read would key a stale extent, so it fails closed.
  SegmentTopologyCacheEntry& topo = getSegmentTopologyCacheEntry(
      this, seg, slots_, numSlots_, totalOutputSlots_,
      requestedOutputSlotIndices_, numRequestedOutputs_);

  auto mixHostShapedExtents = [&](auto&& mixValue) {
    if (!seg.def.isCapturable || topo.hostShapedSlots.empty()) return;
    for (int s : topo.hostShapedSlots) {
      NativeSlot& slot = slots_[s];
      std::vector<NDArray*> inputs(static_cast<size_t>(slot.wiring.numInputs), nullptr);
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        const int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < 0) {
          const int extIdx = -(srcIdx + 1);
          if (externalInputs != nullptr && extIdx < numExt) inputs[static_cast<size_t>(i)] = externalInputs[extIdx];
        } else if (srcIdx < totalOutputSlots_) {
          inputs[static_cast<size_t>(i)] = outputSlots_[srcIdx];
        }
      }
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        std::string reason;
        const long long staleHostReadsBefore = tl_staleHostReadSkips;
        const LongType* info = kernelspec::hostShapedOutputShapeInfo(slot, inputs, {}, o, reason);
        if (tl_staleHostReadSkips != staleHostReadsBefore) {
          DSP_THROW(SHAPE,
                    "seg[%d-%d] slot %d (%s) output %d: the values that size its extent were read with the "
                    "device->host copy skipped (a stream mid-capture or DSP replay, replay=%d), so the "
                    "segment key would identify a stale extent; the key must be computed outside capture "
                    "and replay",
                    seg.def.startSlot, seg.def.endSlot, s, slot.ident.opName.c_str(), o,
                    tl_dspReplayActive ? 1 : 0);
        }
        if (info == nullptr) {
          DSP_THROW(SHAPE,
                    "seg[%d-%d] slot %d (%s) output %d: its host-shaped extent is unresolved (%s); "
                    "the segment key cannot identify the extent the program is built at",
                    seg.def.startSlot, seg.def.endSlot, s, slot.ident.opName.c_str(), o, reason.c_str());
        }
        const LongType rank = shape::rank(info);
        mixValue(static_cast<LongType>(0x4444455854454e54LL));  // "DDEXTENT"
        mixValue(static_cast<LongType>(s));
        mixValue(static_cast<LongType>(o));
        mixValue(rank);
        for (LongType d = 0; d < rank; d++) mixValue(info[d + 1]);
      }
    }
  };

  // ── Symbolic shape range path ──────────────────────────────────────────
  // When enabled, collect cross-segment inputs, feed them to the shape
  // profiler, and (after warmup) use range-based hashing that ignores
  // dynamic dimensions.
  if (!seg.def.hasDynamicBoundaryInputs &&
      seg.exec.symbolicShapeEnabled && seg.exec.symbolicRangeData != nullptr) {
    auto* profile = static_cast<SegmentShapeProfile*>(seg.exec.symbolicRangeData);

    // Collect cross-segment input arrays (same logic as standard path below)
    std::unordered_set<int> segOutputSlots;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      NativeSlot& slot = slots_[s];
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        segOutputSlots.insert(slot.wiring.outputSlotIndices[i]);
      }
    }

    std::vector<NDArray*> crossInputs;
    // crossInputBindings[i] is crossInputs[i]'s plan binding id (ArgMapping::sourceIndex encoding:
    // an external input -(index + 1), an output slot its index), which a backend's baked-extent
    // record is mapped onto (GraphBackend::bakedExtents).
    std::vector<int> crossInputBindings;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      NativeSlot& slot = slots_[s];
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < 0) {
          int extIdx = -(srcIdx + 1);
          if (extIdx < numExt && externalInputs[extIdx] != nullptr) {
            crossInputs.push_back(externalInputs[extIdx]);
            crossInputBindings.push_back(srcIdx);
          }
        } else if (srcIdx >= 0 && segOutputSlots.find(srcIdx) == segOutputSlots.end()) {
          if (srcIdx < totalOutputSlots_ && outputSlots_[srcIdx] != nullptr) {
            crossInputs.push_back(outputSlots_[srcIdx]);
            crossInputBindings.push_back(srcIdx);
          }
        }
      }
    }

    // Record observations during warmup.
    // When planLifecycle_.isShapesFrozen(), shapes are constant — force warmup complete immediately
    // by recording one observation (sufficient for frozen shapes) and skip waiting
    // for the normal 2-observation warmup cycle.
    if (!isWarmupComplete(profile)) {
      recordObservedShapes(profile, crossInputs.data(),
                           static_cast<int>(crossInputs.size()));
      if (!planLifecycle_.isSlotBySlot() && !isWarmupComplete(profile)) {
        // Frozen shapes won't change, so one observation is enough.
        // Record again to satisfy the 2-step warmup requirement immediately.
        recordObservedShapes(profile, crossInputs.data(),
                             static_cast<int>(crossInputs.size()));
        DSP_DIAG(COMPILE, "SymbolicShapes: seg[%d-%d] fast-completed warmup (shapesFrozen)",
                 seg.def.startSlot, seg.def.endSlot);
      } else {
        DSP_DIAG(COMPILE, "SymbolicShapes: seg[%d-%d] observation %d/%d",
                 seg.def.startSlot, seg.def.endSlot,
                 getObservationCount(profile), getWarmupSteps(profile));
      }
    }

    // After warmup, use the range-based key only when some dimension actually
    // varied. All-static ranges hash the same facts as the standard key below,
    // and switching schemes then would read as drift on unchanged shapes and
    // force a slot-by-slot rebuild warmup plus a recompile.
    if (isWarmupComplete(profile) && !hasDynamicDimension(profile)) {
      DSP_DIAG(COMPILE, "SymbolicShapes: seg[%d-%d] warmup saw no dynamic dimension; "
               "keeping the standard shape key",
               seg.def.startSlot, seg.def.endSlot);
    } else if (isWarmupComplete(profile)) {
      // ADR-0194 / ruling 952fb945: the extents the segment's compiled artifact bakes stay in
      // the key; every backend's default declaration is every extent (GraphBackend::bakedExtents).
      // A segment with no resolved backend has no compiled artifact, so nothing is baked: none()
      // states that fact (it is not the test-only collapse stub). It must hold (ruling 0cec4ac6): a
      // segment that kept an artifact without a resolved backend would key it as unbaked, so it
      // fails closed.
      if (seg.resolvedGraphBackend == nullptr &&
          (seg.compiledGraphBackendArtifact != nullptr || seg.compiledGraphBackendArtifactOwner != nullptr)) {
        DSP_DIAG(VERIFY,
                 "SymbolicShapes: seg[%d-%d] baked-extent none() for a segment that holds a compiled "
                 "artifact (owner=%p artifact=%p)",
                 seg.def.startSlot, seg.def.endSlot, static_cast<void*>(seg.compiledGraphBackendArtifactOwner),
                 seg.compiledGraphBackendArtifact.get());
        THROW_EXCEPTION("NativeDynamicShapePlan: a segment without a resolved graph backend holds a compiled "
                        "artifact, so its baked extents are unknown");
      }
      const BakedExtentDeclaration baked = seg.resolvedGraphBackend != nullptr
                                               ? seg.resolvedGraphBackend->bakedExtents(seg, crossInputBindings)
                                               : BakedExtentDeclaration::none();
      LongType rangeKey = computeRangeBasedShapeKey(
          profile, crossInputs.data(), static_cast<int>(crossInputs.size()),
          seg.def.startSlot, seg.def.endSlot, &baked);

      // Mix op names, iArgs, and tArgs into the range-based key so different
      // plans with the same input shapes but different ops produce unique keys
      // in singleton backend caches (OpenVINO, OneDNN Graph). v2-cache-fix.
      uint64_t rangeKeyU64 = static_cast<uint64_t>(rangeKey);
      auto mixRange = [&rangeKeyU64](LongType val) {
        dsp::fnv1aMixValue(rangeKeyU64, static_cast<uint64_t>(val));
      };
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        NativeSlot& slot = slots_[s];
        mixRange(slot.ident.opHash);
        // Wiring, as in the standard path below: operand order is semantics.
        mixRange(static_cast<LongType>(slot.wiring.numInputs));
        for (int i = 0; i < slot.wiring.numInputs; ++i) {
          mixRange(static_cast<LongType>(slot.wiring.inputSourceIndices[i]));
        }
        mixRange(static_cast<LongType>(slot.wiring.numOutputs));
        for (int i = 0; i < slot.wiring.numOutputs; ++i) {
          mixRange(static_cast<LongType>(slot.wiring.outputSlotIndices[i]));
        }
        // ADR-0194: the IArgs' compilation classes, never their runtime values -- the same
        // projection every backend's binding check applies (kernelspec::slotCompilationIArgs).
        const std::vector<LongType> compilationIArgs = kernelspec::slotCompilationIArgs(
            slots_, s, numSlots_, outputSlots_, totalOutputSlots_, externalInputs, numExt);
        mixRange(static_cast<LongType>(compilationIArgs.size()));
        for (const LongType value : compilationIArgs) mixRange(value);
        // ADR-0194 BOUND_WORDS: the tArgs through the same projection (kernelspec::slotCompilationTArgs).
        const std::vector<double> compilationTArgs = kernelspec::slotCompilationTArgs(
            slots_, s, numSlots_, outputSlots_, totalOutputSlots_, externalInputs, numExt);
        mixRange(static_cast<LongType>(compilationTArgs.size()));
        for (const double value : compilationTArgs) {
          LongType bits = 0;
          static_assert(sizeof(bits) == sizeof(double),
                        "LongType must preserve a double argument bit pattern");
          std::memcpy(&bits, &value, sizeof(bits));
          mixRange(bits);
        }
        mixRange(static_cast<LongType>(slot.args.numBArgs));
        for (int a = 0; a < slot.args.numBArgs; ++a) {
          mixRange(slot.args.bArgs[a] ? 1 : 0);
        }
        mixRange(static_cast<LongType>(slot.args.numDArgs));
        for (int a = 0; a < slot.args.numDArgs; ++a) {
          mixRange(static_cast<LongType>(slot.args.dArgs[a]));
        }
        mixRange(static_cast<LongType>(slot.args.numSArgs));
        for (int a = 0; a < slot.args.numSArgs; ++a) {
          for (char character : slot.args.sArgs[a]) {
            mixRange(static_cast<unsigned char>(character));
          }
          mixRange(0xFF);
        }
      }
      for (NDArray* input : crossInputs) {
        if (input == nullptr) continue;
        mixRange(static_cast<LongType>(input->dataType()));
        mixRange(static_cast<LongType>(input->rankOf()));
        mixRange(static_cast<LongType>(input->ordering()));
        for (int dimension = 0; dimension < input->rankOf(); ++dimension) {
          // A stride on a singleton dimension is not observable: that index is
          // always zero. Normalize it so canonical placeholder staging does not
          // invalidate a kernel compiled from an equivalent caller layout.
          mixRange(input->sizeAt(dimension) <= 1 ? 0 : input->strideAt(dimension));
        }
      }
      mixHostShapedExtents(mixRange);
      mixRequestedOutputSet(rangeKeyU64);

      DSP_DIAG(COMPILE, "SymbolicShapes: seg[%d-%d] using range-based key=%lld (with-op-mix)",
               seg.def.startSlot, seg.def.endSlot, static_cast<long long>(rangeKeyU64));
      // NOTE: Do NOT set seg.exec.cachedShapeKey here. cachedShapeKey must only be
      // written after a successful compile+execute in executeSegmentWithSpecificBackend().
      // Writing it here causes the cascade to skip compilation for fallback backends
      // when the first backend fails (cachedShapeKey != 0 → needsCompile = false).
      return static_cast<LongType>(rangeKeyU64);
    }
    // Fall through to standard path during warmup
  }

  // ── Standard FNV-1a path ───────────────────────────────────────────────
  uint64_t key = dsp::FNV1A64_OFFSET_BASIS;
  auto mix = [&key](LongType val) {
    dsp::fnv1aMixValue(key, static_cast<uint64_t>(val));
  };

  // Hash the exact array layout contract used by compiled backends.
  auto mixArraySignature = [&](NDArray* arr) {
    if (arr == nullptr) return;

    const LongType* si = arr->shapeInfo();
    LongType rank = shape::rank(si);
    mix(rank);
    for (int d = 0; d < rank; d++) {
      mix(si[d + 1]);
      // Singleton-dimension strides are semantically irrelevant and can be
      // canonicalized by staging without changing the tensor layout.
      mix(si[d + 1] <= 1 ? 0 : arr->strideAt(d));
    }
    mix(static_cast<LongType>(arr->lengthOf()));
    mix(static_cast<LongType>(arr->dataType()));
    mix(static_cast<LongType>(arr->ordering()));
  };

  if (topo.prefixHashValid && topo.prefixRuntimeValueGen == seg.exec.runtimeValueGeneration) {
    key = topo.staticPrefixHash;
  } else {
    mix(seg.def.startSlot);
    mix(seg.def.endSlot);
    mixRequestedOutputSet(key);

    // Mix op names so different plans with same slot indices + shapes don't collide
    // in singleton backend caches (e.g. OpenVINO, OneDNN Graph)
    bool allRulesValid = true;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      NativeSlot& slot = slots_[s];
      mix(slot.ident.opHash);
      // Wiring is part of segment identity: sub(t, e) and sub(e, t) over equal
      // shapes must not share a process-wide kernel whose binding order is baked.
      mix(static_cast<LongType>(slot.wiring.numInputs));
      for (int i = 0; i < slot.wiring.numInputs; ++i) {
        mix(static_cast<LongType>(slot.wiring.inputSourceIndices[i]));
      }
      mix(static_cast<LongType>(slot.wiring.numOutputs));
      for (int i = 0; i < slot.wiring.numOutputs; ++i) {
        mix(static_cast<LongType>(slot.wiring.outputSlotIndices[i]));
      }
      // iArg values that shape the program (reshape target shape, axis indices) stay in the key; a
      // runtime-value IArg (sampling seed, generated offset, SHAPE_TABLE size -- ADR-0126/ADR-0194)
      // enters as its compilation class only: the projection every backend's binding check applies
      // (kernelspec::slotCompilationIArgs). Its value reaches the kernel as a runtime operand.
      const std::vector<LongType> compilationIArgs = kernelspec::slotCompilationIArgs(
          slots_, s, numSlots_, outputSlots_, totalOutputSlots_, externalInputs, numExt);
      mix(static_cast<LongType>(compilationIArgs.size()));
      for (const LongType value : compilationIArgs) mix(value);
      // ADR-0194 BOUND_WORDS: a bound tArg read as a runtime word enters as its ordinal (slotCompilationTArgs).
      const std::vector<double> compilationTArgs = kernelspec::slotCompilationTArgs(
          slots_, s, numSlots_, outputSlots_, totalOutputSlots_, externalInputs, numExt);
      mix(static_cast<LongType>(compilationTArgs.size()));
      for (const double value : compilationTArgs) {
        LongType bits = 0;
        static_assert(sizeof(bits) == sizeof(double),
                      "LongType must preserve a double argument bit pattern");
        std::memcpy(&bits, &value, sizeof(bits));
        mix(bits);
      }
      if (!slot.slotPhase.compilationIArgRuleValid) allRulesValid = false;
      mix(static_cast<LongType>(slot.args.numBArgs));
      for (int a = 0; a < slot.args.numBArgs; ++a) {
        mix(slot.args.bArgs[a] ? 1 : 0);
      }
      mix(static_cast<LongType>(slot.args.numDArgs));
      for (int a = 0; a < slot.args.numDArgs; ++a) {
        mix(static_cast<LongType>(slot.args.dArgs[a]));
      }
      mix(static_cast<LongType>(slot.args.numSArgs));
      for (int a = 0; a < slot.args.numSArgs; ++a) {
        for (char character : slot.args.sArgs[a]) {
          mix(static_cast<unsigned char>(character));
        }
        mix(0xFF);
      }
    }
    if (allRulesValid) {
      topo.staticPrefixHash = key;
      topo.prefixRuntimeValueGen = seg.exec.runtimeValueGeneration;
      topo.prefixHashValid = true;
    }
  }

  for (int srcIdx : topo.crossBoundarySources) {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      if (extIdx < numExt && externalInputs[extIdx] != nullptr) {
        mixArraySignature(externalInputs[extIdx]);
      }
    } else if (srcIdx < totalOutputSlots_ && outputSlots_[srcIdx] != nullptr) {
      mixArraySignature(outputSlots_[srcIdx]);
    }
  }

  // Segment identity is shape/layout based, plus the values of declared shape
  // controls (external placeholders/constants and cross-segment producers).
  // Uses the precomputed slot/input list in exact (slot, input) order.
  for (const SegmentShapeControlRef& ref : topo.shapeControlRefs) {
    NativeSlot& slot = slots_[ref.slotIdx];
    const int i = ref.inputIdx;
    const int srcIdx = ref.srcIdx;
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      if (extIdx >= numExt || externalInputs[extIdx] == nullptr) continue;
      if (!dsp::isShapeValueControlInput(slot, i, externalInputs[extIdx])) continue;
      const bool recorded = extIdx < static_cast<int>(lastExternalInputRecords_.size()) &&
                            lastExternalInputRecords_[extIdx].valuesRecorded;
      if (!recorded) {
        DSP_THROW(SHAPE,
                  "seg[%d-%d] slot %d (%s) input %d reads external input %d as a shape "
                  "control, but its values were not readable on the host at execute entry; "
                  "the segment key cannot identify the extent it sets",
                  seg.def.startSlot, seg.def.endSlot, ref.slotIdx, slot.ident.opName.c_str(), i, extIdx);
      }
      const std::vector<double>& values = lastExternalInputRecords_[extIdx].values;
      mix(static_cast<LongType>(extIdx));
      mix(static_cast<LongType>(values.size()));
      for (double value : values) {
        LongType bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        mix(bits);
      }
      continue;
    }

    NDArray* produced = srcIdx < totalOutputSlots_ ? outputSlots_[srcIdx] : nullptr;
    if (!dsp::isShapeValueControlInput(slot, i, produced)) continue;
    const LongType length = produced->lengthOf();
    std::vector<NDArray*> hostReads{produced};
    NDArray::preparePrimaryUse({}, hostReads);
    mix(static_cast<LongType>(srcIdx));
    mix(static_cast<LongType>(length));
    for (LongType j = 0; j < length; j++) {
      LongType bits = 0;
      if (produced->dataType() == BOOL) {
        bits = static_cast<LongType>(produced->e<bool>(j));
      } else if (DataTypeUtils::isR(produced->dataType())) {
        const double floatVal = produced->e<double>(j);
        std::memcpy(&bits, &floatVal, sizeof(bits));
      } else {
        bits = produced->e<LongType>(j);
      }
      mix(bits);
    }
    NDArray::registerPrimaryUse({}, hostReads);
  }

  // ADR-0144: the extent a host-shaped data-dependent output is sized to (see
  // mixHostShapedExtents above). Mixed after the declared controls so a segment
  // without such a slot keeps its previous key exactly.
  mixHostShapedExtents(mix);

  // NOTE: Do NOT set seg.exec.cachedShapeKey here. It must only be written after
  // a successful compile+execute in executeSegmentWithSpecificBackend() (line ~681).
  // Writing it here causes the cascade to skip compilation for fallback backends.
  return key;
}

// ─── Compiled graph-backend catalog and resolution ──────────────────────────

// THE graph-backend catalog: the one place that says which backends an artifact registers.
// getGraphBackendCandidates() builds a plan's candidate chain from these rows, and
// compiledInGraphBackendNames() (GraphBackendNames.cpp) returns their names for ADR-0167 rule
// validation and CoreConfig::compiledInGraphBackends(), so the two can never disagree. Row order
// is the resolver's stable tie-break (it sorts by resolutionPriority()); keep it.
//
// Host artifacts register the CPU backends under their own HAVE_* guards plus Triton CPU (when
// triton-cpu is built). CUDA registers Triton GPU, NVRTC and PTX Template. Vulkan registers its
// own lowering lane (VulkanGraphBackend), none of the CPU or CUDA backends. TPU and Hexagon are
// independent artifacts of their own guards. The Triton/NVRTC/PTX
// instances come from the per-artifact accessors in DspDeviceDispatch.h; getGraphBackendCandidates()
// verifies both directions (a row whose accessor yields nothing, an accessor yielding an unlisted
// backend) so those accessors and this table cannot drift apart silently.
std::vector<GraphBackendCatalogEntry> graphBackendCatalogEntries() {
  std::vector<GraphBackendCatalogEntry> entries;
#if !defined(SD_VULKAN) && !defined(SD_CUDA)
#if HAVE_MLX
  entries.push_back({"MLX Apple Silicon", []() -> GraphBackend* { return &MlxGraphBackend::getInstance(); }, false});
#endif
#if HAVE_OPENVINO
  entries.push_back({"OpenVINO", []() -> GraphBackend* { return &OpenVinoGraphBackend::getInstance(); }, false});
#endif
#if HAVE_ONEDNN
  entries.push_back({"OneDNN Graph", []() -> GraphBackend* { return &OneDnnGraphBackend::getInstance(); }, false});
#endif
#if HAVE_ARMCOMPUTE
  entries.push_back({"ARM ACL", []() -> GraphBackend* { return &AclGraphBackend::getInstance(); }, false});
#endif
#if HAVE_NNAPI
  entries.push_back({"Android NNAPI", []() -> GraphBackend* { return &NnapiGraphBackend::getInstance(); }, false});
#endif
#if HAVE_MLIR
  // Explicit-priority-only: never an implicit tier of the default chain.
#if defined(__ANDROID__) || (defined(__linux__) && defined(__aarch64__))
  entries.push_back({"ARM MLIR CPU", []() -> GraphBackend* { return &ArmHybridGraphBackend::getInstance(); }, true});
#endif
  entries.push_back({"MLIR CPU JIT", []() -> GraphBackend* { return &MlirCpuGraphBackend::getInstance(); }, true});
#endif
#endif
#if defined(SD_CUDA)
#if HAVE_TRITON
  entries.push_back({"Triton GPU", &dspGetTritonBackend, false});
#endif
  entries.push_back({"NVRTC", &dspGetNvrtcBackend, false});
  entries.push_back({"PTX Template", &dspGetPtxBackend, false});
#elif !defined(SD_VULKAN)
#if HAVE_TRITON && defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
  // The Level Zero chip runs the Triton GPU backend on its Intel target (ADR-0193).
  entries.push_back({"Triton GPU", &dspGetTritonBackend, false});
#elif HAVE_TRITON && HAVE_TRITON_CPU
  entries.push_back({"Triton CPU", &dspGetTritonBackend, false});
#endif
#endif
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  entries.push_back({"Vulkan", []() -> GraphBackend* { return &VulkanGraphBackend::getInstance(); }, false});
#endif
#ifdef SD_TPU
  entries.push_back({"TPU StableHLO", []() -> GraphBackend* { return &TpuGraphBackend::getInstance(); }, false});
#endif
#ifdef HAVE_HEXAGON_MLIR
  entries.push_back({"Hexagon MLIR", []() -> GraphBackend* { return &HexagonGraphBackend::getInstance(); }, false});
#endif
  return entries;
}

GraphBackendRequest NativeDynamicShapePlan::makeGraphBackendRequest() const {
  GraphBackendRequest request{
      graphExecutionMode_,
      runtimeCompilationAllowed_,
      runtimeArtifactDirectory_,
      deviceCompilationCacheDirectory_,
      deviceCompilationCacheModelKey_,
      artifactOutputDirectory_};
  // ADR-0141 case-4: thread the plan's live-recorded external-input shapes into
  // every admission call through this one helper (buildSegments(),
  // resegmentForFreeze(), and every per-segment compile/execute dispatch in
  // NativeDynamicShapePlan_segments.cpp/_gpubackend.cu/_cuda.cu/vulkan that
  // calls makeGraphBackendRequest()). lastExternalInputRecords_ is filled by
  // recordExternalInputs(), called from execute() and precompilePlan() before
  // either reaches buildSegments/resegmentForFreeze; it is still empty at plan
  // construction time and for setShapesFrozen(true) on a brand-new plan or a
  // released one (releaseGpuIntermediates) before its next execute() --
  // buildSegments() records that as provisional
  // (segmentsAdmittedWithoutSources_) rather than a final decline.
  //
  // This is a PURE READ of lastExternalInputShapeInfoPtrs_: the vector is no
  // longer mutable and is rebuilt in exactly one place, recordExternalInputs()
  // (NativeDynamicShapePlan.cpp), immediately after it fills
  // lastExternalInputRecords_ for that call, on the same thread and under the
  // same caller discipline that makes that record-write safe. The one other
  // writer of the records, releaseGpuIntermediates(), clears this table with
  // them, since it points into their shapeInfo copies. This function
  // used to rebuild the table itself despite being const (via a `mutable`
  // member); every admission call site above reaches this function with no
  // lock of its own, so two concurrent callers racing the old rebuild-on-read
  // could see one thread's reallocation invalidate a pointer another thread's
  // in-flight GraphBackendRequest still referenced. Reading the already-built
  // table here removes that race without adding a lock.
  //
  // This MUST NOT be lastExternalInputs_: that array is caller-owned and only
  // guaranteed live during the execute() that recorded it, while admission can
  // run between executes. lastExternalInputRecords_[i].shapeInfo is an owned
  // copy that stays valid regardless of the caller's array lifetime, so the
  // request carries pointers into those owned buffers instead.
  //
  // Internal (slot-to-slot) operands are deliberately NOT threaded through the
  // request: slots[s].shapeCache.cachedOutputShapes already covers them safely
  // between executes, whereas outputSlots_ entries can be released or recycled
  // between executes.
  const size_t numRecords = lastExternalInputShapeInfoPtrs_.size();
  request.externalInputShapeInfos = numRecords > 0 ? lastExternalInputShapeInfoPtrs_.data() : nullptr;
  request.numExternalInputShapeInfos = static_cast<int>(numRecords);
  request.externalInputOffsets =
      (numRecords > 0 && lastExternalInputOffsets_.size() == numRecords) ? lastExternalInputOffsets_.data() : nullptr;
  // recordExternalInputs rebuilds both value tables with the shape-info table.
  const bool valuesRecorded = lastExternalInputValuePtrs_.size() == numRecords &&
                              lastExternalInputValueCounts_.size() == numRecords && numRecords > 0;
  request.externalInputValues = valuesRecorded ? lastExternalInputValuePtrs_.data() : nullptr;
  request.externalInputValueCounts = valuesRecorded ? lastExternalInputValueCounts_.data() : nullptr;
  // Central range admission (kernelspec/RowDispatch.cpp's
  // kernelLaneSegmentRejection) decides a range's internal edges from the
  // consumers in slots_[0, numSlots_) and the requested outputs.
  request.totalSlots = numSlots_;
  request.requestedOutputSlotIndices = requestedOutputSlotIndices_;
  request.numRequestedOutputs = numRequestedOutputs_;
  return request;
}

const std::vector<GraphBackend*>& NativeDynamicShapePlan::getGraphBackendCandidates() {
  // A transiently empty resolution (backends not yet registered/available when
  // the first caller arrives, e.g. during early lifecycle callbacks) must NOT
  // be memoized as the answer for the plan's lifetime: every later compile
  // dispatch would silently skip compilation while the seal-time resolver
  // still admits those backends by category, producing the fail-closed
  // "cannot seal with N unresolved GRAPH_BACKEND segment(s)" error at seal.
  // Retry resolution while the memoized list is empty only for that reason: an
  // empty answer is cached when no catalog backend resolves the plan's
  // execution mode at all (see below), since nothing can change it until
  // setGraphExecutionMode()/setBackendPriority() reset the memo.
  if (graphBackendCandidatesBuilt_) {
    // setRuntimeCompilationAllowed() / setRuntimeArtifactDirectory() can be called
    // after an early getGraphBackendCandidates() memoized candidates (e.g. jitMode=off
    // toggling runtimeCompilationAllowed_ from true->false after plan construction).
    // Verify cached candidates are still resolvable under the current policy, and
    // re-resolve an empty memo if compilation or a runtime artifact directory became active.
    const GraphBackendRequest currentReq = makeGraphBackendRequest();
    bool cacheStillValid = true;
    if (!graphBackendCandidates_.empty()) {
      for (const GraphBackend* candidate : graphBackendCandidates_) {
        if (candidate == nullptr || !candidate->isResolvable(currentReq)) {
          cacheStillValid = false;
          break;
        }
      }
    } else if (graphExecutionMode_ != GraphExecutionMode::GEM_SLOT_BY_SLOT &&
               (runtimeCompilationAllowed_ || !runtimeArtifactDirectory_.empty()) &&
               !graphBackendCatalogEntries().empty()) {
      cacheStillValid = false;
    }
    if (cacheStillValid) {
      return graphBackendCandidates_;
    }
    graphBackendCandidatesBuilt_ = false;
    graphBackendCandidates_.clear();
  }

  // The catalog comes from graphBackendCatalogEntries() -- the one table that also yields
  // compiledInGraphBackendNames() (ADR-0167 rule validation, CoreConfig::compiledInGraphBackends()).
  // Each row is checked against the backend it constructs, so the name list and this chain cannot
  // disagree: a row whose accessor yields no backend, or a backend whose name() is not the row's
  // name, is a build/catalog defect and throws here instead of validating rules against a
  // backend set the plan never resolves.
  std::vector<GraphBackend*> catalog;
  for (const GraphBackendCatalogEntry& entry : graphBackendCatalogEntries()) {
    // MLIR CPU backends are not an implicit third compiler tier. Production
    // x86 and ARM chains end in explicit functional replay after their two
    // target backends. Keep MLIR available only through an explicit priority
    // request until it has a dedicated execution mode.
    if (entry.explicitPriorityOnly &&
        std::find(backendPriority_.begin(), backendPriority_.end(), entry.name) == backendPriority_.end()) {
      continue;
    }
    GraphBackend* backend = entry.instance();
    if (backend == nullptr) {
      THROW_EXCEPTION((std::string("graph backend catalog row '") + entry.name +
                       "' is compiled in (it is in compiledInGraphBackendNames()) but its accessor returned no "
                       "backend; the catalog table and the backend's own compile guard disagree")
                          .c_str());
    }
    if (std::strcmp(backend->name(), entry.name) != 0) {
      THROW_EXCEPTION((std::string("graph backend catalog row '") + entry.name + "' constructed a backend whose name() is '" +
                       backend->name() + "'; the catalog table and the backend class disagree")
                          .c_str());
    }
    catalog.push_back(backend);
  }
  // The reverse direction of the same check: the per-artifact device accessors (DspDeviceDispatch.h)
  // are the only other place that decides whether Triton/NVRTC/PTX exist. One that yields a backend
  // the table does not list would be resolvable by a plan but invisible to rule validation.
  for (GraphBackend* provided : {dspGetTritonBackend(), dspGetNvrtcBackend(), dspGetPtxBackend()}) {
    if (provided != nullptr && std::find(catalog.begin(), catalog.end(), provided) == catalog.end()) {
      THROW_EXCEPTION((std::string("graph backend '") + provided->name() +
                       "' is provided by the artifact's device dispatch accessors but is missing from the graph "
                       "backend catalog table (graphBackendCatalogEntries())")
                          .c_str());
    }
  }

  const GraphBackendRequest request = makeGraphBackendRequest();
  graphBackendCandidates_ = GraphBackendResolver::resolve(request, catalog);

  if (graphBackendCandidates_.empty()) {
    // Definitive: no catalog backend resolves this execution mode (e.g.
    // SLOT_BY_SLOT, or an artifact whose catalog is empty). isResolvable() is
    // a pure function of request.executionMode for every backend, and the mode
    // and priority setters reset this memo, so the empty answer cannot change
    // for this plan. Re-resolving it here cost two catalog builds plus every
    // backend's availability probe on each execution (the resolved planning
    // and execution policies both call this function).
    const bool anyBackendResolvesMode =
        std::any_of(catalog.begin(), catalog.end(),
                    [&request](const GraphBackend* backend) { return backend->isResolvable(request); });
    if (!anyBackendResolvesMode) {
      graphBackendCandidatesBuilt_ = true;
      DSP_DIAG(BACKEND,
               "graph backend resolver: mode=%d catalog=%d candidates=0 (no backend resolves this mode; memoized)",
               static_cast<int>(graphExecutionMode_), static_cast<int>(catalog.size()));
      return graphBackendCandidates_;
    }
    // Transient: a backend resolves this mode but none is available right
    // now (initialization ordering, device not ready yet). Leave the
    // memoization flag unset so the next caller retries instead of inheriting
    // a permanently empty list.
    DSP_DIAG(
        BACKEND,
        "graph backend resolver: mode=%d catalog=%d candidates=0 (transient "
        "empty resolution - will retry on next caller; no memoization)",
        static_cast<int>(graphExecutionMode_), static_cast<int>(catalog.size()));
    return graphBackendCandidates_;
  }
  graphBackendCandidatesBuilt_ = true;

  // Apply the plan-local priority override after capability/mode resolution.
  // Backends named in the override come first in the requested order; all
  // remaining candidates retain the resolver's stable priority order.
  if (!backendPriority_.empty() && graphBackendCandidates_.size() > 1) {
    auto overrideRank = [this](const GraphBackend* backend) {
      const auto found = std::find(
          backendPriority_.begin(), backendPriority_.end(), backend->name());
      return found == backendPriority_.end()
                 ? backendPriority_.size()
                 : static_cast<size_t>(found - backendPriority_.begin());
    };
    std::stable_sort(
        graphBackendCandidates_.begin(), graphBackendCandidates_.end(),
        [&overrideRank](const GraphBackend* left, const GraphBackend* right) {
          return overrideRank(left) < overrideRank(right);
        });
  }

  DSP_DIAG(BACKEND,
           "graph backend resolver: mode=%d catalog=%d candidates=%d",
           static_cast<int>(graphExecutionMode_), static_cast<int>(catalog.size()),
           static_cast<int>(graphBackendCandidates_.size()));
  for (size_t i = 0; i < graphBackendCandidates_.size(); ++i) {
    GraphBackend* backend = graphBackendCandidates_[i];
    DSP_DIAG(BACKEND,
             "  candidate[%d]=%s priority=%d",
             static_cast<int>(i), backend->name(),
             backend->resolutionPriority(request));
  }

  return graphBackendCandidates_;
}

std::vector<GraphBackend*> NativeDynamicShapePlan::segmentGraphBackendCandidates(
    const GraphSegment& seg) {
  const auto& chain = getGraphBackendCandidates();
  if (seg.def.backendOverride.empty()) {
    std::vector<GraphBackend*> ranked = chain;
    // GEM_AUTO ranking hook (ADR-0142), centralized here so every lowerSegment
    // call site that gets its candidates through segmentGraphBackendCandidates()
    // shares the same ranking: segDispatchCompile()
    // (NativeDynamicShapePlan_gpubackend.cpp), the CUDA precompile/recompile
    // path (NativeDynamicShapePlan_cuda.cu ~1441), and the seal-time compile
    // path (NativeDynamicShapePlan.cpp ~7246). Applied only for GEM_AUTO, and
    // only after getGraphBackendCandidates()'s backendPriority_ override sort
    // (above, inside `chain`), so an explicit plan-local priority request is
    // never silently undone by the cost-model ranking. A per-segment
    // backendOverride pin (the `pinned` branch below) is a different,
    // stronger override than backendPriority_ and bypasses ranking entirely,
    // the same way it bypasses the profitability floor in
    // GraphBackendCostModel::clearsProfitabilityFloor.
    //
    // ADR-0167 per-op routing policy: applied first, before the rankForAuto
    // cost-model hook below, and only when the caller did not already set a
    // stronger, explicit per-segment backendOverride (the `pinned` branch
    // below) -- that pin always wins. buildSegments()'s own
    // routingPolicyBoundary guarantees every slot in [startSlot, endSlot]
    // resolves the identical rule (or no rule at all), so the first slot is
    // exactly representative of the whole segment. Running this ahead of
    // rankForAuto -- rather than after it -- means a future Stage 2 cost
    // model (see below) only ever reorders the candidates a rule already
    // allowed; the policy takes precedence over any cost ranking, never the
    // reverse.
    if (seg.def.startSlot <= seg.def.endSlot) {
      ranked = sd::graph::applyGraphLaneRoutingPolicy(
          slots_[seg.def.startSlot],
          sd::graph::representativeOutputDtype(slots_[seg.def.startSlot], outputSlots_, totalOutputSlots_), ranked);
    }
    // Stage 1: GraphBackendCostModel::rankForAuto() is a no-op, so this
    // leaves `ranked` byte-for-byte identical to its input. Placing the hook
    // here (operating on the per-call copy `ranked`, not the memoized
    // getGraphBackendCandidates() cache) is deliberate: Stage 2's per-segment,
    // per-dtype scoring needs `seg` (segment size, operand dtypes) which only
    // this function has -- see GraphBackendCostModel.h and the stage-2
    // validation plan in ADR-0142. It runs after the ADR-0167 policy filter
    // above, not before, so it never reintroduces a candidate a rule
    // excluded.
    const GraphBackendRequest request = makeSegmentGraphBackendRequest(seg);
    if (request.executionMode == GraphExecutionMode::GEM_AUTO) {
      GraphBackendCostModel::rankForAuto(request, ranked);
    }
    return ranked;
  }
  std::vector<GraphBackend*> pinned;
  for (GraphBackend* backend : chain) {
    if (seg.def.backendOverride == backend->name()) pinned.push_back(backend);
  }
  return pinned;
}

GraphBackendRequest NativeDynamicShapePlan::makeSegmentGraphBackendRequest(
    const GraphSegment& seg) const {
  GraphBackendRequest request = makeGraphBackendRequest();
  // ADR-0167: a segment governed by a nd4j.dsp.opBackendPriority rule that excludes `native` is pinned
  // exactly like a caller-pinned override. The rule is exclusive, so there is no competing native
  // execution for a profitability floor to lose to (capabilityOnly below) and no resolver tier may
  // absorb a listed backend's rejection (explicit replay / DEVICE_REPLAY / a backend the rule does not
  // list): every consumer of explicitSegmentOverride already fails such a segment closed.
  // buildSegments()'s routingPolicyBoundary makes the first slot's rule representative of the segment.
  const bool policyPinned =
      seg.def.startSlot <= seg.def.endSlot &&
      sd::graph::graphLaneRoutingPin(
          slots_[seg.def.startSlot],
          sd::graph::representativeOutputDtype(slots_[seg.def.startSlot], outputSlots_, totalOutputSlots_))
          .pinned;
  request.explicitSegmentOverride = !seg.def.backendOverride.empty() || policyPinned;
  // ADR-0142's floor exists to pick a winner among COMPETING executions; it
  // is not a fact about what a single backend can run. A per-segment pin
  // (explicitSegmentOverride) already clears it for exactly that reason --
  // there is no competitor to lose to. A strict-compilation mode
  // (ModeContract::requiresCompilation: every segment is placed on the graph
  // lane, never left to native slot execution) whose isResolvable() narrowed
  // the candidate chain to one backend selects that backend just as
  // explicitly, so a lone op's floor-driven decline would fail the whole plan
  // for no profitability benefit. AUTO keeps the floor: native slot
  // execution is its competitor even with one graph candidate.
  // graphBackendCandidates_ is read, not recomputed: every caller resolves the
  // plan's candidate chain (getGraphBackendCandidates()/
  // segmentGraphBackendCandidates()) before building a segment request; an
  // unbuilt cache leaves the condition false.
  const bool strictSingleBackend = ModeContract::forMode(graphExecutionMode_).requiresCompilation &&
                                   graphBackendCandidatesBuilt_ && graphBackendCandidates_.size() == 1;
  request.capabilityOnly = request.explicitSegmentOverride || strictSingleBackend;
  // Segments with value-dependent shapes, host-readback inputs, or data-dependent output extents
  // need live output slots during admission/precompile/re-admission (e.g. repeat with computed
  // counts from an upstream segment), matching setSegmentBackendOverride and CPU precompile.
  // Only attach outputSlots_ once at least one output slot is actually populated: before first
  // execution outputSlots_ is an all-null array, and setting liveOutputSlots non-null unnecessarily
  // splits gBuildSegmentsMemo's prefixId between main_ms (liveOutputSlots==nullptr) and place_ms.
  if (outputSlots_ != nullptr && totalOutputSlots_ > 0 && slots_ != nullptr &&
      seg.def.startSlot >= 0 && seg.def.endSlot < numSlots_) {
    bool needsLive = false;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
      const NativeSlot& slot = slots_[s];
      if (slot.flags.outputShapeDependsOnInputValues || slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK) ||
          slot.hasDynamicOutputSize()) {
        needsLive = true;
        break;
      }
    }
    if (needsLive) {
      bool anySegSlotPopulated = false;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && !anySegSlotPopulated; ++s) {
        const auto& w = slots_[s].wiring;
        if (w.inputSourceIndices != nullptr) {
          for (int i = 0; i < w.numInputs; ++i) {
            const int src = w.inputSourceIndices[i];
            if (src >= 0 && src < totalOutputSlots_ && outputSlots_[src] != nullptr) {
              anySegSlotPopulated = true;
              break;
            }
          }
        }
        if (!anySegSlotPopulated && w.outputSlotIndices != nullptr) {
          for (int o = 0; o < w.numOutputs; ++o) {
            const int flat = w.outputSlotIndices[o];
            if (flat >= 0 && flat < totalOutputSlots_ && outputSlots_[flat] != nullptr) {
              anySegSlotPopulated = true;
              break;
            }
          }
        }
      }
      if (anySegSlotPopulated) {
        request.liveOutputSlots = outputSlots_;
        request.numLiveOutputSlots = totalOutputSlots_;
      }
    }
  }
  return request;
}

GraphBackendPlanningPolicy
NativeDynamicShapePlan::getResolvedGraphBackendPlanningPolicy() {
  const GraphBackendRequest request = makeGraphBackendRequest();
  const auto& candidates = getGraphBackendCandidates();
  return GraphBackendResolver::aggregatePlanningPolicy(request, candidates);
}

GraphBackendExecutionPolicy
NativeDynamicShapePlan::getResolvedGraphBackendExecutionPolicy() {
  const GraphBackendRequest request = makeGraphBackendRequest();
  const auto& candidates = getGraphBackendCandidates();
  return GraphBackendResolver::aggregateExecutionPolicy(request, candidates);
}

// ─── Segment execution: generic graph backend cascade ─────────────────────

namespace {
// Slot op names for a segment's range, for failure-detail messages below.
// "describeSlotRangeOps" deliberately mirrors the display-guard used
// elsewhere in this file (slot.ident.opName.empty() ? "?" : ...) rather than
// inventing a new convention.
std::string describeSlotRangeOps(NativeSlot* slots, int start, int end) {
  std::string out;
  for (int i = start; i <= end; i++) {
    if (i != start) out += ",";
    const std::string& opName = slots[i].ident.opName;
    out += opName.empty() ? "?" : opName;
  }
  return out;
}

// The rejected slots of a lowering attempt and each backend's reason.
std::string describeRejectedLowering(const std::vector<CompilationAuditEntry>& audit) {
  std::string out;
  for (const auto& entry : audit) {
    if (entry.wasCompiled || entry.isNativeHandled) continue;
    if (!out.empty()) out += "; ";
    out += "slot " + std::to_string(entry.slotIndex) + " " + entry.opName + ": " + entry.reason;
  }
  return out.empty() ? "no per-slot reason recorded" : out;
}

// ─── Intra-segment shape-value control admission (repeat counts et al.) ─────
//
// A compiled segment bakes its output layouts (and, for direct artifacts, the
// compiled program itself) from metadata known BEFORE the segment runs. A
// value-dependent slot (repeat with a tensor `counts` input, dynamic reshape,
// tensor-driven tile) whose shape-value control operand is produced by an op
// INSIDE the same candidate segment has no such metadata: any value the
// compiled artifact would bake comes from the previous execution, and the
// first execution has none at all. Reading the operand at key-build time is
// not an alternative — that is a device→host copy on the replay path and a
// stale read when the producer is internal — so the segment must never be
// sealed as a compiled range. buildSegments() splits ranges like any other
// capability boundary (the producer and the consumer cannot share a range);
// this predicate is the admission-side guard that keeps such a range out of
// the compiled cascade entirely, with a named reason, should topology ever
// present one (loop restarts, override pins, or a resegment merge).
//
// The decision uses ONLY row/wiring metadata: the operand index, whether the
// descriptor declares that input a shape-value control, and whether the
// producer step falls inside the candidate range. No runtime values, no
// arrays, no host reads — safe to evaluate on every call.
struct IntraSegmentShapeControlViolation {
  int slot = -1;
  int input = -1;
  int producerStep = -1;
};

IntraSegmentShapeControlViolation findIntraSegmentShapeControlProducer(
    const NativeSlot* slots, int numSlots, int totalOutputSlots, int startSlot, int endSlot) {
  // Fast check without allocating: if no intra-range shape-value control exists at all, return immediately.
  int rawInput = -1;
  int rawProducer = -1;
  const int rawConsumer = dsp::firstIntraRangeShapeControlConsumer(
      slots, startSlot, endSlot, &rawInput, &rawProducer, nullptr);
  if (rawConsumer < 0) return IntraSegmentShapeControlViolation{};
  // Filter out pure shape-and-constant-only derivations (e.g. shape_of -> gather -> stack -> reshape),
  // matching buildSegments()'s single-authority liveness check.
  const std::vector<uint8_t> liveValueOutputs =
      dsp::computeLiveValueOutputSlots(slots, numSlots, totalOutputSlots);
  int liveInput = -1;
  int liveProducer = -1;
  const int liveConsumer = dsp::firstIntraRangeShapeControlConsumer(
      slots, startSlot, endSlot, &liveInput, &liveProducer, &liveValueOutputs);
  if (liveConsumer < 0) return IntraSegmentShapeControlViolation{};
  return IntraSegmentShapeControlViolation{liveConsumer, liveInput, liveProducer};
}

// Why a segment's candidate chain (segmentGraphBackendCandidates) is empty, in the order the chain is built:
//   (a) no graph backend is compiled into this artifact;
//   (b) none of the compiled-in backends resolves the plan's execution mode (an explicit-priority-only row the plan's
//       backend priority does not name is listed as such: it is never a candidate);
//   (c) a backend resolves the mode but isAvailable() is false;
//   otherwise the plan has candidates and this segment's backend pin, or its ADR-0167 routing rule, removed every one.
// Observe-only: it reads the catalog rows getGraphBackendCandidates() already instantiated (an explicit-priority-only
// row is not instantiated, as there) and each backend's isResolvable / isAvailable, the answers the resolver read. It
// makes no device call, synchronizes nothing and changes no state. (c) names no per-backend cause: GraphBackend has no
// cause channel yet (ADR-0201 Decision 7 item 8).
std::string describeEmptyGraphBackendChainImpl(const GraphBackendRequest& request,
                                               const std::vector<std::string>& backendPriority,
                                               const std::vector<GraphBackend*>& planCandidates,
                                               const std::string& segmentPin) {
  const auto join = [](const std::vector<std::string>& names) {
    std::string joined;
    for (const std::string& name : names) {
      if (!joined.empty()) joined += ", ";
      joined += name;
    }
    return joined;
  };
  const std::vector<GraphBackendCatalogEntry> entries = graphBackendCatalogEntries();
  if (entries.empty()) return "no graph backend is compiled into this artifact";
  std::vector<std::string> compiledIn;
  std::vector<std::string> priorityOnly;
  std::vector<std::string> resolving;
  std::vector<std::string> unavailable;
  for (const GraphBackendCatalogEntry& entry : entries) {
    compiledIn.emplace_back(entry.name);
    if (entry.explicitPriorityOnly &&
        std::find(backendPriority.begin(), backendPriority.end(), entry.name) == backendPriority.end()) {
      priorityOnly.emplace_back(entry.name);
      continue;
    }
    GraphBackend* backend = entry.instance();
    if (backend == nullptr || !backend->isResolvable(request)) continue;
    resolving.emplace_back(entry.name);
    if (!backend->isAvailable()) unavailable.push_back(std::string(entry.name) + ": isAvailable() is false");
  }
  std::string cause = "compiled in: [" + join(compiledIn) + "]";
  if (!priorityOnly.empty())
    cause += "; a candidate only when the plan's backend priority names it: [" + join(priorityOnly) + "]";
  if (resolving.empty())
    return cause + "; none of the compiled-in backends resolves mode=" +
           std::to_string(static_cast<int>(request.executionMode));
  if (!unavailable.empty()) cause += "; resolvable but unavailable: [" + join(unavailable) + "]";
  if (planCandidates.empty()) return cause;
  std::vector<std::string> planned;
  for (const GraphBackend* backend : planCandidates) planned.emplace_back(backend->name());
  cause += "; plan candidates [" + join(planned) + "] were all removed for this segment by ";
  cause += segmentPin.empty() ? std::string("its ADR-0167 routing rule (nd4j.dsp.opBackendPriority)")
                              : "its backend pin '" + segmentPin + "'";
  return cause;
}
}  // namespace

std::string NativeDynamicShapePlan::describeEmptyGraphBackendChain(
    const GraphBackendRequest& request, const std::vector<GraphBackend*>& planCandidates,
    const std::string& segmentPin) const {
  return describeEmptyGraphBackendChainImpl(request, backendPriority_, planCandidates, segmentPin);
}

DspExecutionResult NativeDynamicShapePlan::executeSegmentWithGraphBackend(
    GraphSegment& seg, NDArray** externalArrays, int numExt, void* stream) {
  DSP_REQUIRE_PLAN_PHASE_AT_LEAST(PlanPhase::SLOT_BY_SLOT, "executeSegmentWithGraphBackend");

  // Resolution/admission failures have one backend-neutral contract:
  // return control to the platform dispatcher, which owns the replay fallback.
  // Every early-return below also calls recordPlanFailureIfMissing() with the
  // slot range, op name(s) and backend reason: without it, the only detail
  // that survives up to InferenceSession is the phase-level fallback message
  // ("... without a slot or backend failure detail"), which is itself the
  // defect -- the GPU graph-backend cascade already records a specific
  // detail via setGpuBackendFailureDetail(); this is the CPU-side analog.
  if (seg.exec.compilationFailed || seg.exec.noFusibleOps) {
    DSP_DIAG(BACKEND,
             "graph backend cascade unavailable for seg[%d-%d]: failed=%d notFusible=%d",
             seg.def.startSlot, seg.def.endSlot,
             static_cast<int>(seg.exec.compilationFailed),
             static_cast<int>(seg.exec.noFusibleOps));
    recordPlanFailureIfMissing(
        Status::KERNEL_FAILURE,
        "graph backend cascade unavailable for segment [" +
            std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "] ops=[" +
            describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) +
            "]: compilationFailed=" +
            (seg.exec.compilationFailed ? "true" : "false") +
            " noFusibleOps=" + (seg.exec.noFusibleOps ? "true" : "false") +
            " (segment was previously rejected; no backend can compile this range)");
    return Status::KERNEL_FAILURE;
  }

  // Resolve the concrete segment once through the shared admission gate.
  // A sticky backend remains preferred, but fallback order stays resolver-owned.
  // Cascade through resolver-ordered candidates.
  const auto chain = segmentGraphBackendCandidates(seg);
  if (chain.empty()) {
    const std::string cause = describeEmptyGraphBackendChain(
        makeSegmentGraphBackendRequest(seg), getGraphBackendCandidates(), seg.def.backendOverride);
    DSP_DIAG(BACKEND,
             "graph backend resolver produced no candidates for mode=%d seg[%d-%d]: %s",
             static_cast<int>(graphExecutionMode_), seg.def.startSlot,
             seg.def.endSlot, cause.c_str());
    recordPlanFailureIfMissing(
        Status::KERNEL_FAILURE,
        "graph backend resolver produced no candidates for mode=" +
            std::to_string(static_cast<int>(graphExecutionMode_)) +
            " segment [" + std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "] ops=[" +
            describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) + "]: " + cause);
    return Status::KERNEL_FAILURE;
  }

  // Sync cross-segment device-current shape-value controls before computeSegmentShapeKey(),
  // and defer non-shape-value CONTROL / HOST_READBACK syncs until admission actually runs
  // (a sealed segment whose shape key matches reads its control buffers directly on device
  // without stalling the GPU pipeline).
  // Re-fetch the topology entry inside the lambda rather than capturing a reference across
  // intervening getSegmentTopologyCacheEntry / computeSegmentShapeKey calls that may clear tl_cache.
  auto syncLiveHostControlRefs = [&](bool shapeValueOnly) -> Status {
    const SegmentTopologyCacheEntry& topo = getSegmentTopologyCacheEntry(
        this, seg, slots_, numSlots_, totalOutputSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    if (topo.liveHostControlRefs.empty()) return Status::OK;
    void* controlSyncStream = dspGetExecutionStream();
    if (controlSyncStream == nullptr) controlSyncStream = dspStreamPtrToValue(stream);
    if (dspStreamIsCapturing(controlSyncStream)) return Status::OK;
    std::vector<NDArray*> pendingControls;
    for (const SegmentLiveHostControlRef& ref : topo.liveHostControlRefs) {
      const NativeSlot& slot = slots_[ref.slotIdx];
      NDArray* produced = outputSlots_[ref.srcIdx];
      if (produced == nullptr) continue;
      const bool isShapeVal = ref.isValueDep && dsp::isShapeValueControlInput(slot, ref.inputIdx, produced);
      const bool needsSync = shapeValueOnly
          ? isShapeVal
          : (isShapeVal ||
             (ref.isControl && produced->lengthOf() <= (LongType{1} << 16)) ||
             (ref.isHostReadback && produced->lengthOf() <= (LongType{1} << 16) &&
              kernelspec::constantSourceAdmissionReason(slots_, ref.slotIdx, ref.inputIdx).empty()));
      if (!needsSync) continue;
      auto* buf = produced->dataBuffer();
      if (buf != nullptr && !buf->isClosed() && buf->isSpecialActual() && !buf->isPrimaryActual()) {
        pendingControls.push_back(produced);
      }
    }
    if (!pendingControls.empty()) {
      if (controlSyncStream != nullptr) {
        noteHostWait();
        if (!dspSynchronizeStream(controlSyncStream)) {
          recordPlanFailureIfMissing(
              Status::KERNEL_FAILURE,
              "segment [" + std::to_string(seg.def.startSlot) + "-" +
                  std::to_string(seg.def.endSlot) +
                  "] failed to synchronize stream before shape-control host read");
          return Status::KERNEL_FAILURE;
        }
      }
      NDArray::preparePrimaryUse({}, pendingControls);
    }
    return Status::OK;
  };
  {
    const Status shapeCtrlSyncStatus = syncLiveHostControlRefs(/*shapeValueOnly=*/true);
    if (shapeCtrlSyncStatus != Status::OK) return shapeCtrlSyncStatus;
  }

  // Admission is checked before warmup so a rejected large or unsupported
  // segment cannot trigger hidden slot-by-slot execution just to discover that
  // no backend can compile it.
  GraphBackendRequest request = makeSegmentGraphBackendRequest(seg);
  if (outputSlots_ != nullptr && totalOutputSlots_ > 0) {
    request.liveOutputSlots = outputSlots_;
    request.numLiveOutputSlots = totalOutputSlots_;
  }
#if (defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_TPU)) || defined(SD_VULKAN)
  if (seg.exec.executionCount == 0) {
    SegmentTopologyCacheEntry& segTopo = getSegmentTopologyCacheEntry(
        this, seg, slots_, numSlots_, totalOutputSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    segTopo.driftConsecutiveUnreplayed = 0;
    segTopo.driftWaitingForRepeat = false;
    segTopo.driftPendingShapeKey = 0;
  } else if (canStabilizeDynamicShapeDrift(
                 graphExecutionMode_, hasDynamicSegmentBoundaries_,
                 request, backendPriority_, seg)) {
    SegmentTopologyCacheEntry& segTopo = getSegmentTopologyCacheEntry(
        this, seg, slots_, numSlots_, totalOutputSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    if (segTopo.driftWaitingForRepeat) {
      if (outputSlots_ != nullptr) {
        const int firstOutputSlot = dsp::firstSegmentOutputSlot(
            slots_, numSlots_, seg.def.startSlot, seg.def.endSlot, totalOutputSlots_);
        if (firstOutputSlot >= 0 && outputSlots_[firstOutputSlot] != nullptr) {
          refreshStaleViewWrappersInSegment(seg, externalArrays, numExt);
        }
      }
      for (int refreshSlotIdx : segTopo.identitySlots) {
        NativeSlot& refreshSlot = slots_[refreshSlotIdx];
        const int refreshSrcIdx = refreshSlot.wiring.inputSourceIndices[0];
        NDArray* refreshInput =
            planSourceArray(refreshSrcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
        if (refreshInput == nullptr) continue;
        for (int oi = 0; oi < refreshSlot.wiring.numOutputs; ++oi) {
          const int refreshOutSi = refreshSlot.wiring.outputSlotIndices[oi];
          if (refreshOutSi < 0 || refreshOutSi >= totalOutputSlots_) continue;
          if (outputSlots_[refreshOutSi] == refreshInput) continue;
          writeOutputSlot(refreshOutSi, refreshInput, "identity-alias");
        }
      }
      const LongType liveShapeKey = computeSegmentShapeKey(seg, externalArrays, numExt);
      SegmentTopologyCacheEntry& driftTopo = getSegmentTopologyCacheEntry(
          this, seg, slots_, numSlots_, totalOutputSlots_,
          requestedOutputSlotIndices_, numRequestedOutputs_);
      if (liveShapeKey != 0 && liveShapeKey == driftTopo.driftPendingShapeKey) {
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_STABILIZED: seg[%d-%d] shapeKey=%lld repeated — resuming compilation",
                 seg.def.startSlot, seg.def.endSlot, static_cast<long long>(liveShapeKey));
        driftTopo.driftWaitingForRepeat = false;
        driftTopo.driftConsecutiveUnreplayed = 0;
        driftTopo.driftPendingShapeKey = 0;
      } else {
        platformResetGapCaches();
        platformResetBatchD2D();
        Status warmupStatus = Status::OK;
        {
#if defined(SD_VULKAN)
          SyncOverride driftSyncGuard(*this, "vulkan_dynamic_drift_deferred_sbs");
#endif
          ShapeChangeWarmupGuard warmupGuard(*this, seg.def.startSlot, seg.def.endSlot);
          warmupStatus = executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
        }
        if (warmupStatus != Status::OK) return warmupStatus;
        if (seg.exec.segPhase.needsWarmup()) {
          SegmentLifecycle::markWarmupDone(seg.exec);
        }
        resetBuildSegmentsLiveMemoEntries();
        const LongType pendingKey = computeSegmentShapeKey(seg, externalArrays, numExt);
        SegmentTopologyCacheEntry& postDriftTopo = getSegmentTopologyCacheEntry(
            this, seg, slots_, numSlots_, totalOutputSlots_,
            requestedOutputSlotIndices_, numRequestedOutputs_);
        postDriftTopo.driftPendingShapeKey = pendingKey;
        seg.def.shapeKeyState.recordComputed(postDriftTopo.driftPendingShapeKey);
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_DEFERRED: seg[%d-%d] shapeKey=%lld (drifts=%d) — "
                 "deferred speculative compile until shape repeats",
                 seg.def.startSlot, seg.def.endSlot,
                 static_cast<long long>(postDriftTopo.driftPendingShapeKey),
                 postDriftTopo.driftConsecutiveUnreplayed);
        return DspExecutionResult(Status::OK, false, true);
      }
    }
  }
#endif
  // Steady-state sealed replay fast path: when the segment is already sealed on
  // a ready artifact, shapes have not drifted, and neither DispatchEpoch (routing
  // policy, numerics permissions, helper config) nor execution mode changed since
  // admission succeeded, dispatch directly to the resolved backend without
  // re-running per-slot KernelSpec admission across all slots on every replay.
  const uint64_t currentDispatchFingerprint =
      sd::config::DispatchEpoch::getInstance().fingerprint();
  if (seg.exec.segPhase.isSealed() &&
      seg.resolvedGraphBackend != nullptr &&
      seg.resolvedDispatchFingerprint != 0 &&
      seg.resolvedDispatchFingerprint == currentDispatchFingerprint &&
      seg.resolvedExecutionMode == graphExecutionMode_ &&
      seg.def.shapeKeyState.compiledShapeKey != 0 &&
      std::find(chain.begin(), chain.end(), seg.resolvedGraphBackend) != chain.end() &&
      seg.resolvedGraphBackend->isAvailable() &&
      seg.resolvedGraphBackend->isResolvable(request)) {
    bool ddeSafeForFastPath = true;
    if (seg.def.rangeHasDataDependentExtent) {
      ddeSafeForFastPath = seg.resolvedGraphBackend->planningPolicy(request).supportsDataDependentExtents &&
                           outputSlots_ != nullptr && totalOutputSlots_ > 0;
      for (int s = seg.def.startSlot; ddeSafeForFastPath && s <= seg.def.endSlot; ++s) {
        const auto& cachedShapes = slots_[s].shapeCache.cachedOutputShapes;
        for (int o = 0; o < slots_[s].wiring.numOutputs; ++o) {
          const int outIdx = slots_[s].wiring.outputSlotIndices[o];
          if (outIdx < 0 || outIdx >= totalOutputSlots_) continue;
          NDArray* outArr = outputSlots_[outIdx];
          if (outArr == nullptr || static_cast<size_t>(o) >= cachedShapes.size() || cachedShapes[o] == nullptr ||
              ArrayOptions::dataType(outArr->shapeInfo()) != ArrayOptions::dataType(cachedShapes[o]) ||
              !shape::shapeEquals(outArr->shapeInfo(), cachedShapes[o])) {
            ddeSafeForFastPath = false;
            break;
          }
        }
      }
    }
    const bool artifactReady =
        ddeSafeForFastPath &&
        ((seg.resolvedGraphBackendPolicy.artifactKind == GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE &&
          seg.exec.replayHandle && seg.exec.replayHandle->isReady()) ||
         (seg.resolvedGraphBackendPolicy.artifactKind == GraphBackendArtifactKind::DIRECT_COMPILED &&
          seg.compiledGraphBackendArtifactOwner == seg.resolvedGraphBackend &&
          seg.compiledGraphBackendArtifact != nullptr));
    if (artifactReady) {
      const LongType liveShapeKey = computeSegmentShapeKey(seg, externalArrays, numExt);
      if (liveShapeKey == seg.def.shapeKeyState.compiledShapeKey) {
        ScopedPrecomputedShapeKeyHint shapeKeyHint(this, &seg, liveShapeKey);
        DspExecutionResult fastResult = executeSegmentWithSpecificBackend(
            seg, seg.resolvedGraphBackend, externalArrays, numExt, stream,
            /*invocationAlreadySatisfiedByWarmup=*/false);
        if (fastResult.ok() || !fastResult.preExecutionRejection()) {
          return fastResult;
        }
        seg.resolvedDispatchFingerprint = 0;
      }
    }
  }
  // Sealed fast path missed: sync any remaining non-shape-value CONTROL and
  // HOST_READBACK inputs before admission calls describeSlot -> readHostValues.
  {
    const Status ctrlSyncStatus = syncLiveHostControlRefs(/*shapeValueOnly=*/false);
    if (ctrlSyncStatus != Status::OK) return ctrlSyncStatus;
  }
  // ADR-0144: thread the persisted, backend-neutral fact through so a
  // candidate that has NOT opted into supportsDataDependentExtents is
  // correctly excluded here too, not only at the earlier
  // graphBackendAdmitsSegment() admission gate. Every ordinary (non
  // data-dependent) segment keeps passing false here exactly as before.
  // Short-circuit to the first admitting candidate; only probe lower-priority
  // fallback candidates if the first candidate returns a retryable pre-execution
  // rejection inside the cascade loop below.
  GraphBackend* const initialPreferredBackend = seg.resolvedGraphBackend;
  std::vector<GraphBackend*> admitted;
  bool sealedDriftRefresh = false;
  if (seg.exec.segPhase.isSealed() && seg.resolvedGraphBackend != nullptr &&
      std::find(chain.begin(), chain.end(), seg.resolvedGraphBackend) != chain.end()) {
    const LongType liveShapeKey = computeSegmentShapeKey(seg, externalArrays, numExt);
    const LongType compiledShapeKey = seg.def.shapeKeyState.compiledShapeKey;
    if (compiledShapeKey != 0 && liveShapeKey != 0 && liveShapeKey != compiledShapeKey) {
      // Boundary input extents (or declared shape-control values) have drifted
      // from the key this sealed segment was compiled for, so recorded output
      // extents are stale by definition. Running admission / probeEmission on
      // an inconsistent (live input, stale output) pair can produce false
      // declines or invalid reshape probes (e.g. empty [] -> stale [16]).
      // Hand the committed backend straight to executeSegmentWithSpecificBackend,
      // which runs a shape-change warmup first and then re-admits + lowers on
      // the refreshed live extents.
      DSP_DIAG(BACKEND,
               "cascade: seg[%d-%d] sealed boundary shape drifted "
               "(liveShapeKey=%lld compiledShapeKey=%lld) -> refresh shapes then re-admit via committed backend",
               seg.def.startSlot, seg.def.endSlot, static_cast<long long>(liveShapeKey),
               static_cast<long long>(compiledShapeKey));
      admitted.assign(1, seg.resolvedGraphBackend);
      sealedDriftRefresh = true;
    }
  }
  if (!sealedDriftRefresh) {
    if (GraphBackend* firstAdmitted = GraphBackendResolver::resolveFirstAdmitted(
            request, chain, slots_, seg.def.startSlot, seg.def.endSlot,
            initialPreferredBackend, seg.def.rangeHasDataDependentExtent)) {
      admitted.push_back(firstAdmitted);
    }
  }
  bool expandedAllAdmitted = admitted.empty();
  // ADR-0144: central admission describes a range from recorded output
  // extents, and a data-dependent output (or a downstream segment consuming a
  // data-dependent output whose shape prepass deferred it to launch via
  // markResolvedAtLaunch) has none until an execution has produced it. A
  // never-executed range in that state, offered to a candidate whose policy
  // sizes data-dependent extents, is not declined yet: the first-call warmup
  // below records the extents, and admission is decided again then. A range no
  // candidate could take either way is declined here, before any warmup runs.
  const bool prePassDeferredExtents =
      !shapePrePassComplete_ && !seg.def.rangeHasDataDependentExtent;
  bool rangeAwaitsRecorded = dsp::rangeAwaitsRecordedExtents(
      slots_, outputSlots_, totalOutputSlots_, seg.def.startSlot, seg.def.endSlot);
  if (!rangeAwaitsRecorded && !shapePrePassComplete_) {
    for (int s = seg.def.startSlot; s <= seg.def.endSlot && !rangeAwaitsRecorded; ++s) {
      for (int i = 0; i < slots_[s].wiring.numInputs; ++i) {
        const int src = slots_[s].wiring.inputSourceIndices[i];
        if (src >= 0 && src < totalOutputSlots_ && outputSlots_[src] == nullptr) {
          rangeAwaitsRecorded = true;
          break;
        }
      }
    }
  }
  const bool admissionAwaitsExtents =
      admitted.empty() && seg.exec.executionCount == 0 &&
      rangeAwaitsRecorded &&
      (prePassDeferredExtents ||
       ((seg.def.rangeHasDataDependentExtent || seg.def.hasDynamicBoundaryInputs) &&
        std::any_of(chain.begin(), chain.end(), [&request](GraphBackend* candidate) {
          return candidate != nullptr && candidate->planningPolicy(request).supportsDataDependentExtents;
        })));
  // A segment rebuilt after freeze (shapeKeyState.neverCompiled() with executionCount > 0)
  // behind a dynamic boundary can still hold stale outputSlots_ extents from the prior call
  // while its boundary input already carries this call's live extent. Refresh its extents
  // via slot-by-slot warmup before rejecting admission on the stale (live-in, stale-out) pair.
  const bool unprovenDynamicRefresh =
      admitted.empty() && !admissionAwaitsExtents &&
      seg.def.hasDynamicBoundaryInputs &&
      seg.def.shapeKeyState.neverCompiled() &&
      seg.exec.executionCount > 0 &&
      std::any_of(chain.begin(), chain.end(), [&request](GraphBackend* candidate) {
        return candidate != nullptr && candidate->isAvailable() &&
               candidate->isResolvable(request) &&
               candidate->planningPolicy(request).supportsDataDependentExtents;
      });
  auto rejectUnadmitted = [&]() -> DspExecutionResult {
    std::string tried;
    for (size_t i = 0; i < chain.size(); i++) {
      if (i != 0) tried += ",";
      tried += (chain[i] != nullptr ? chain[i]->name() : "?");
    }
    std::string reasons = GraphBackendResolver::segmentRejection(
        request, chain, slots_, seg.def.startSlot, seg.def.endSlot,
        seg.def.rangeHasDataDependentExtent);
    // ADR-0144 / ADR-0168: the lane's own TYPED verdict for why it declined, next to the
    // prose above. A deferred segment is admitted again on recorded extents after its
    // warmup; when that declines, the failure must say which RouteCause the lane
    // answered (kernelspec/RouteVerdict.h), not only that nothing admitted it. This is
    // the same central admission the prose came from (laneSegmentAdmission is
    // GraphBackend::laneSegmentRejection with its inputs), read for its typed answer.
    std::string typedVerdicts;
    for (GraphBackend* candidate : chain) {
      if (candidate == nullptr || !candidate->isAvailable() || !candidate->isResolvable(request)) continue;
      const char* engine = candidate->kernelLaneEngine();
      if (engine == nullptr || *engine == '\0') continue;
      std::string entry;
      try {
        const ErrorContextProbeGuard callerError;
        const LaneSegmentAdmission admission = laneSegmentAdmission(
            *candidate, request, slots_, seg.def.startSlot, seg.def.endSlot, request.totalSlots);
        if (admission.admitted()) continue;
        kernelspec::RouteVerdict verdict;
        int verdictSlot = -1;
        const int memberCount = static_cast<int>(admission.members.size());
        if (memberCount > 0) {
          // The planner's own member question (admitSlotMemberOnRegisteredLane): a native region the slot cannot
          // build is the typed decline it reports.
          const kernelspec::RouteVerdict member = admitSlotMemberOnRegisteredLane(
              engine, admission.members.back(), slots_[seg.def.startSlot + memberCount - 1]);
          if (!member.admitted()) {
            verdict = member;
            verdictSlot = seg.def.startSlot + memberCount - 1;
          } else if (memberCount == seg.def.endSlot - seg.def.startSlot + 1) {
            verdict = kernelspec::admitRangeOnRegisteredLane(engine, admission.members, admission.published);
          }
        }
        const bool typed = !verdict.admitted();
        const char* cause = typed ? kernelspec::routeCauseName(verdict.cause()) : "UNTYPED_PROSE";
        const std::string reasonText = typed ? verdict.text() : admission.rejection;
        entry = std::string("cause=") + cause + " reason=" + reasonText + " lane=" + candidate->name() +
                " slot=" +
                (verdictSlot >= 0 ? std::to_string(verdictSlot)
                                  : std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot)) +
                " op=" +
                (verdictSlot >= 0 ? slots_[verdictSlot].ident.opName
                                  : describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot));
      } catch (const std::exception& e) {
        entry = std::string("cause=UNTYPED_PROSE reason=typed admission threw: ") + e.what() +
                " lane=" + candidate->name();
      }
      if (!typedVerdicts.empty()) typedVerdicts += "; ";
      typedVerdicts += entry;
    }
    DSP_DIAG(FALLBACK,
             "cascade: seg[%d-%d] admission rejected (executionCount=%d awaitedExtents=%d): typed=[%s]",
             seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount, admissionAwaitsExtents ? 1 : 0,
             typedVerdicts.empty() ? "no KernelSpec lane declined centrally; see reasons" : typedVerdicts.c_str());
    if (!typedVerdicts.empty()) reasons += " typed=[" + typedVerdicts + "]";
    // A sealed segment owns a compiled, executable artifact published by a
    // backend that admitted this range at compile time. A mid-plan policy or
    // profitability change that flips the re-admission answer must not
    // retroactively demote it: SEALED is terminal (only invalidateForRebuild
    // leaves it), sealNonCapture() asserts BUILDING, and markNotFusible here
    // would both abort (assertion) and permanently disable a valid artifact in
    // favor of sticky native slot-by-slot. The post-seal contract this file
    // already enforces for shape-value control inputs applies unchanged: a
    // sealed segment fails THIS execution without touching phase. The failure
    // detail names the rejection so the policy change is diagnosable.
    if (seg.exec.segPhase.isSealed()) {
      DSP_DIAG(BACKEND,
               "cascade: seg[%d-%d] declined post-seal: admission re-check admitted no backend "
               "(tried=[%s] reasons=%s); failing this execution without touching the sealed artifact",
               seg.def.startSlot, seg.def.endSlot, tried.c_str(), reasons.c_str());
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          "graph backend cascade: no backend admitted sealed segment [" +
              std::to_string(seg.def.startSlot) + "-" +
              std::to_string(seg.def.endSlot) + "] ops=[" +
              describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) +
              "] tried=[" + tried + "] for mode=" +
              std::to_string(static_cast<int>(graphExecutionMode_)) + ": " + reasons);
      return Status::KERNEL_FAILURE;
    }
    if (graphExecutionMode_ == GraphExecutionMode::GEM_PORTABLE_REPLAY &&
        ModeContract::forMode(graphExecutionMode_).allowsFallback) {
      seg.resetGraphBackend();
      seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY;
      SegmentLifecycle::prepareFunctionalReplayHandoff(
          seg.exec, seg.def.startSlot, seg.def.endSlot);
      DSP_DIAG(BACKEND,
               "cascade: PORTABLE_REPLAY admission declined seg[%d-%d]; ownership -> explicit replay (%s)",
               seg.def.startSlot, seg.def.endSlot, reasons.c_str());
      return executeSegmentEmulatedReplay(seg, externalArrays, numExt, stream);
    }
    SegmentLifecycle::markNotFusible(seg.exec, "cascade_admission_rejected",
                                     seg.def.startSlot, seg.def.endSlot);
    DSP_DIAG(BACKEND,
             "cascade: no backend admitted seg[%d-%d]; requesting explicit replay",
             seg.def.startSlot, seg.def.endSlot);
    recordPlanFailureIfMissing(
        Status::KERNEL_FAILURE,
        "graph backend cascade: no backend admitted segment [" +
            std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "] ops=[" +
            describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) +
            "] tried=[" + tried + "] for mode=" +
            std::to_string(static_cast<int>(graphExecutionMode_)) + ": " +
            reasons);
    return Status::KERNEL_FAILURE;
  };
  // A sealed segment's re-admission above reads each output slot's RECORDED
  // extent, which is the previous call's. When this call's boundary shape key
  // (input extents plus declared shape-control values such as a placeholder
  // concat axis) has drifted from the key the artifact was compiled for, that
  // record is stale by definition: every backend can decline with a layout
  // mismatch between live inputs and the stale output. The shape refresh runs
  // later, in executeSegmentWithSpecificBackend (one shape-change warmup, then
  // lowerSegment re-admits on the refreshed shapes and fails closed if no
  // backend takes them). So a decline made on stale extents must not fail the
  // call here: hand the committed backend to that path. A non-drifted sealed
  // segment keeps the existing decline and failure unchanged.
  if (!sealedDriftRefresh && admitted.empty() && !admissionAwaitsExtents && seg.exec.segPhase.isSealed() &&
      seg.resolvedGraphBackend != nullptr &&
      std::find(chain.begin(), chain.end(), seg.resolvedGraphBackend) != chain.end()) {
    const LongType liveShapeKey = computeSegmentShapeKey(seg, externalArrays, numExt);
    const LongType compiledShapeKey = seg.def.shapeKeyState.compiledShapeKey;
    // Same predicate as ShapeKeyState::hasDrifted(), evaluated on the live key
    // without recording it: executeSegmentWithSpecificBackend owns recordComputed.
    const bool drifted = compiledShapeKey != 0 && liveShapeKey != 0 && liveShapeKey != compiledShapeKey;
    DSP_DIAG(BACKEND,
             "cascade: seg[%d-%d] sealed admission declined on recorded extents; "
             "liveShapeKey=%lld compiledShapeKey=%lld drifted=%d -> %s",
             seg.def.startSlot, seg.def.endSlot, static_cast<long long>(liveShapeKey),
             static_cast<long long>(compiledShapeKey), drifted ? 1 : 0,
             drifted ? "refresh shapes then re-admit on live extents via the committed backend"
                     : "fail closed (shapes unchanged)");
    if (drifted) {
      admitted.assign(1, seg.resolvedGraphBackend);
      sealedDriftRefresh = true;
    }
  }
  if (admitted.empty() && !admissionAwaitsExtents && !unprovenDynamicRefresh) return rejectUnadmitted();

  // ADR-0167 observability: "which backend won and why" per segment. The
  // structured, test-queryable form of this same answer is
  // getSegmentCompilationAudit()'s "executedByBackend"/"routingPolicyRule"
  // JSON fields; this is the real-time log line for interactive debugging.
  if (DSP_DIAG_ENABLED(BACKEND)) {
    const std::string rule = seg.def.startSlot <= seg.def.endSlot
        ? sd::graph::graphLaneRoutingPolicyRuleOrDefault(
              slots_[seg.def.startSlot],
              sd::graph::representativeOutputDtype(slots_[seg.def.startSlot], outputSlots_, totalOutputSlots_))
        : "DEFAULT";
    DSP_DIAG(BACKEND, "seg[%d-%d] backend=%s routingPolicyRule=%s", seg.def.startSlot, seg.def.endSlot,
             seg.resolvedGraphBackend != nullptr ? seg.resolvedGraphBackend->name() : "?", rule.c_str());
  }

  // ── Intra-segment shape-value control guard (repeat counts et al.) ──────
  // A value-dependent slot whose declared shape-value control operand (e.g.
  // repeat's tensor `counts` input) is produced by an op inside THIS segment
  // must never be sealed as a compiled range: the compiled artifact would bake
  // either nothing (first call) or the previous call's counts, because no
  // metadata exists before the segment runs. Counts must come from outside
  // (external input or an earlier segment) for the segment to seal. Checked
  // after admission and before warmup for the same reason admission is: a
  // rejected range must not run hidden slot-by-slot execution just to reach a
  // later compile that cannot be correct. Decline with a named reason (the
  // offending slot, input ordinal and producer step) instead of sealing.
  const auto intraShapeControl =
      findIntraSegmentShapeControlProducer(slots_, numSlots_, totalOutputSlots_,
                                           seg.def.startSlot, seg.def.endSlot);
  if (intraShapeControl.slot >= 0) {
    // Defense in depth for plans whose segments were sealed before the control's
    // producer resolved (the producer lookup needs shape pre-pass state that only
    // exists after the first execution): an already-sealed segment cannot be
    // marked not-fusible -- its phase contract forbids re-terminalizing, and
    // marking a SEALED segment here asserted (percentileAll SIGABRT, handoff
    // 22:25 block). The compiled artifact is invalid either way (it baked the
    // first call's control value), so both paths must fail the execution; the
    // difference is only that a BUILDING segment records the sticky NOT_FUSIBLE
    // verdict while a sealed one fails this execution without touching phase.
    if (seg.exec.segPhase.isSealed()) {
      DSP_DIAG(BACKEND,
               "cascade: seg[%d-%d] declined post-seal: slot %d (%s) shape-value control input %d is "
               "produced by step %d inside the segment; the sealed artifact is invalid and the "
               "execution fails cleanly (segment phase %s is terminal, markNotFusible not applicable)",
               seg.def.startSlot, seg.def.endSlot, intraShapeControl.slot,
               slots_[intraShapeControl.slot].ident.opName.empty()
                   ? "?"
                   : slots_[intraShapeControl.slot].ident.opName.c_str(),
               intraShapeControl.input, intraShapeControl.producerStep,
               seg.exec.segPhase.displayName());
    } else {
      SegmentLifecycle::markNotFusible(
          seg.exec, "intra_segment_shape_value_control", seg.def.startSlot, seg.def.endSlot);
    }
    DSP_DIAG(BACKEND,
             "cascade: seg[%d-%d] declined: slot %d (%s) shape-value control input %d is "
             "produced by step %d inside the segment (counts must come from outside)",
             seg.def.startSlot, seg.def.endSlot, intraShapeControl.slot,
             slots_[intraShapeControl.slot].ident.opName.empty()
                 ? "?"
                 : slots_[intraShapeControl.slot].ident.opName.c_str(),
             intraShapeControl.input, intraShapeControl.producerStep);
    recordPlanFailureIfMissing(
        Status::KERNEL_FAILURE,
        "graph backend cascade declined segment [" +
            std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "] ops=[" +
            describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) +
            "]: slot " + std::to_string(intraShapeControl.slot) + " (" +
            (slots_[intraShapeControl.slot].ident.opName.empty()
                 ? std::string("?")
                 : slots_[intraShapeControl.slot].ident.opName) +
            ") reads a shape-value control from input " +
            std::to_string(intraShapeControl.input) +
            " produced by step " + std::to_string(intraShapeControl.producerStep) +
            " inside the same segment (repeat-style counts must come from an "
            "external input or an earlier segment)");
    return Status::KERNEL_FAILURE;
  }

  // Some compiled backends need values from one complete, internally consistent
  // functional execution before any segment is lowered. Do not compile and run
  // early segments while later calibration tensors are still being produced: that
  // both contaminates calibration and retains a throwaway model-sized artifact set
  // that must be rebuilt after freeze. The plan-level compile phase owns lowering.
  const auto cascadePlanningPolicy =
      GraphBackendResolver::aggregatePlanningPolicy(request, chain);
  // The plan-level predicate deliberately treats REPLAYING as frozen. Checking
  // PlanLifecycle::isShapesFrozen() directly would become false again after the
  // SHAPES_FROZEN -> REPLAYING transition and would incorrectly run provisional
  // host calibration forever instead of the committed graph backend.
  if (cascadePlanningPolicy.deferCompilationUntilPlanFreeze &&
      !isShapesFrozen()) {
    if (!cascadePlanningPolicy.requiresPrecommitFunctionalWarmup) {
      DSP_DIAG(COMPILE,
               "GRAPH_BACKEND_PRECOMMIT_REJECTED seg[%d-%d] deferred compilation "
               "has no explicit functional-warmup contract",
               seg.def.startSlot, seg.def.endSlot);
      return DspExecutionResult(Status::BAD_GRAPH, false, false);
    }
    ++seg.exec.precommitFunctionalWarmupCount;
    DSP_DIAG(BACKEND,
             "PRECOMMIT_FUNCTIONAL_WARMUP seg[%d-%d] count=%d "
             "owner=provisional backend=calibration",
             seg.def.startSlot, seg.def.endSlot,
             seg.exec.precommitFunctionalWarmupCount);
    auto warmupStatus =
        executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
    DSP_DIAG(
        EXECUTE,
        "GRAPH_BACKEND_FUNCTIONAL_WARMUP seg[%d-%d] status=%s (%d) "
        "executionCount=%d compile=deferred_until_plan_freeze",
        seg.def.startSlot, seg.def.endSlot, statusName_seg(warmupStatus),
        static_cast<int>(warmupStatus),
        seg.exec.executionCount);
    if (warmupStatus == Status::OK && seg.exec.segPhase.needsWarmup()) {
      SegmentLifecycle::markWarmupDone(seg.exec);
    }
    return warmupStatus;
  }

  // Warmup must happen before any backend tries to compile (needs output shapes)
  bool warmedUpThisCall = false;
  if (seg.exec.executionCount == 0 || unprovenDynamicRefresh) {
    Status warmupStatus = Status::OK;
    if (unprovenDynamicRefresh) {
      ShapeChangeWarmupGuard warmupGuard(*this, seg.def.startSlot, seg.def.endSlot);
      warmupStatus = executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
    } else {
      warmupStatus = executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
    }
    DSP_DIAG(EXECUTE, "executeSegmentWithGraphBackend: warmup %s for seg[%d-%d], executionCount→%d",
             warmupStatus == Status::OK ? "OK" : "FAILED",
             seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount);
    if (warmupStatus != Status::OK) {
      return warmupStatus;
    }
    if (seg.exec.segPhase.needsWarmup()) {
      SegmentLifecycle::markWarmupDone(seg.exec);
    }
    resetBuildSegmentsLiveMemoEntries();
    warmedUpThisCall = true;
  }

  // The warmup recorded the output extents the first admission lacked
  // (admissionAwaitsExtents / unprovenDynamicRefresh above): decide admission again from them.
  if (admissionAwaitsExtents || unprovenDynamicRefresh) {
    admitted.clear();
    if (GraphBackend* firstAdmitted = GraphBackendResolver::resolveFirstAdmitted(
            request, chain, slots_, seg.def.startSlot, seg.def.endSlot,
            seg.resolvedGraphBackend, seg.def.rangeHasDataDependentExtent)) {
      admitted.push_back(firstAdmitted);
    }
    expandedAllAdmitted = admitted.empty();
    if (admitted.empty()) return rejectUnadmitted();
  }

  // Portable replay promises a FunctionalReplay handoff for zero-device-work
  // (identity/view-only) segments, matching CUDA's empty-graph handoff while
  // keeping buildSegments()'s materialized segment count intact and never
  // violating ADR-0141 by rejecting after backend admission.
  if (graphExecutionMode_ == GraphExecutionMode::GEM_PORTABLE_REPLAY &&
      ModeContract::forMode(graphExecutionMode_).allowsFallback &&
      !request.explicitSegmentOverride && !seg.exec.segPhase.isSealed()) {
    bool hasDeviceWork = false;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
      if (slotRecordsDeviceWork(slots_[s])) {
        hasDeviceWork = true;
        break;
      }
    }
    if (!hasDeviceWork) {
      seg.resetGraphBackend();
      seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY;
      SegmentLifecycle::prepareFunctionalReplayHandoff(
          seg.exec, seg.def.startSlot, seg.def.endSlot);
      DSP_DIAG(BACKEND,
               "cascade: PORTABLE_REPLAY zero-device-work seg[%d-%d]; ownership -> explicit replay",
               seg.def.startSlot, seg.def.endSlot);
      if (warmedUpThisCall) {
        return DspExecutionResult(Status::OK, false, true);
      }
      return executeSegmentEmulatedReplay(seg, externalArrays, numExt, stream);
    }
  }

  // Try each admitted backend in shared resolver order.
  for (size_t i = 0; i < admitted.size(); i++) {
    GraphBackend* backend = admitted[i];
    const char* backendName = backend->name();
    const bool hadCommittedDirectArtifact =
        backend == seg.resolvedGraphBackend &&
        seg.resolvedGraphBackendPolicy.artifactKind ==
            GraphBackendArtifactKind::DIRECT_COMPILED &&
        seg.compiledGraphBackendArtifactOwner == backend &&
        seg.compiledGraphBackendArtifact != nullptr;
    const LongType attemptedArtifactShapeKey = hadCommittedDirectArtifact
        ? seg.compiledGraphBackendArtifactShapeKey : 0;

    // Attempt lower + validate + execute with this backend. warmedUpThisCall
    // tells it whether THIS call already ran the first-call slot-by-slot
    // warmup above (executionCount was 0 on entry) so it defers execution
    // of a freshly-compiled artifact to the next call instead of re-applying
    // the segment's effects a second time in the same invocation.
    // The error message before this attempt. A pre-execution rejection the cascade retries below restores it: a
    // backend may name its rejection there (OneDnnGraphBackend's rejectBoundary), and that text must not outlive the
    // retry, where a later failure (recordPlanFailureIfMissing keeps an existing message) would surface it as its own.
    sd::ErrorReference* attemptErrors = sd::LaunchContext::defaultContext()->errorReference();
    const char* messageBeforeAttempt = attemptErrors->errorMessage();
    const std::string attemptMessage = messageBeforeAttempt == nullptr ? std::string() : std::string(messageBeforeAttempt);
    DspExecutionResult result = executeSegmentWithSpecificBackend(
        seg, backend, externalArrays, numExt, stream, warmedUpThisCall);
    if (result.ok()) {
      // Cache backend identity and its exact lifecycle policy atomically.
      seg.setResolvedGraphBackend(backend, request);
      if (seg.exec.segPhase.isSealed()) {
        seg.resolvedDispatchFingerprint = currentDispatchFingerprint;
        seg.resolvedExecutionMode = graphExecutionMode_;
      }
      DSP_DIAG(BACKEND,
               "cascade: seg[%d-%d] resolved to backend=%s "
               "(admitted position %d/%d)",
               seg.def.startSlot, seg.def.endSlot, backendName,
               static_cast<int>(i) + 1, static_cast<int>(admitted.size()));
      return result;
    }

    // Once a direct artifact is committed, the resolver no longer owns a
    // candidate choice. A descriptor, calibration, or execution rejection is
    // terminal even when it occurs before the device API starts: compiling a
    // different backend during REPLAYING would violate ownership and could
    // silently change numerical semantics mid-session.
    const bool committedDirectArtifactAfterAttempt =
        backend == seg.resolvedGraphBackend &&
        seg.resolvedGraphBackendPolicy.artifactKind ==
            GraphBackendArtifactKind::DIRECT_COMPILED &&
        seg.compiledGraphBackendArtifactOwner == backend &&
        seg.compiledGraphBackendArtifact != nullptr &&
        seg.compiledGraphBackendArtifactShapeKey ==
            seg.def.shapeKeyState.lastComputedKey;
    const bool attemptedArtifactMatchesCurrentShape =
        attemptedArtifactShapeKey != 0 &&
        attemptedArtifactShapeKey == seg.def.shapeKeyState.lastComputedKey;
    if (attemptedArtifactMatchesCurrentShape ||
        committedDirectArtifactAfterAttempt) {
      DSP_DIAG(BACKEND,
               "COMMITTED_GRAPH_BACKEND_FAILURE seg[%d-%d] backend=%s "
               "status=%s (%d) terminal=1",
               seg.def.startSlot, seg.def.endSlot, backendName,
               statusName_seg(result.status),
               static_cast<int>(result.status));
      // Terminal, so the failure names the segment and backend; a reason the backend published wins.
      recordFailureDetailIfMissing(
          result.status,
          std::string("graph backend ") + backendName + " returned " + statusName_seg(result.status) + " (" +
              std::to_string(static_cast<int>(result.status)) + ") for its committed artifact of segment [" +
              std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) + "] ops=[" +
              describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) + "] in phase " +
              seg.exec.displayPhaseName() +
              "; a committed artifact is never handed to another backend, and the backend published no "
              "lower-level detail");
      return DspExecutionResult(result.status, true, false);
    }

    if (hadCommittedDirectArtifact &&
        attemptedArtifactShapeKey != seg.def.shapeKeyState.lastComputedKey) {
      DSP_DIAG(BACKEND,
               "STALE_GRAPH_BACKEND_ARTIFACT_REJECTED seg[%d-%d] backend=%s "
               "artifactKey=%lld currentKey=%lld terminal=0",
               seg.def.startSlot, seg.def.endSlot, backendName,
               static_cast<long long>(attemptedArtifactShapeKey),
               static_cast<long long>(seg.def.shapeKeyState.lastComputedKey));
    }

    if (!result.preExecutionRejection()) {
      DSP_DIAG(BACKEND,
               "cascade: backend=%s execution failed for seg[%d-%d] "
               "(status=%s (%d)); post-start failover is forbidden",
               backendName, seg.def.startSlot, seg.def.endSlot,
               statusName_seg(result.status),
               static_cast<int>(result.status));
      // executeSegmentWithSpecificBackend records a post-start failure except a BAD_GRAPH (its native-slot executor's
      // recorder failures): terminal either way, so the failure names the segment and backend.
      recordFailureDetailIfMissing(
          result.status,
          std::string("graph backend ") + backendName + " returned " + statusName_seg(result.status) + " (" +
              std::to_string(static_cast<int>(result.status)) + ") after starting segment [" +
              std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) + "] ops=[" +
              describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) + "] in phase " +
              seg.exec.displayPhaseName() + "; post-start failover is forbidden");
      return result;
    }
    // A retryable pre-execution rejection: the text it may have published is not this execution's failure.
    attemptErrors->setErrorMessage(attemptMessage);

    // The sealed-drift handoff must fail closed on a declined lowering. The
    // specific-backend path leaves SEALED when it refreshes drifted shapes, so
    // reaching here still SEALED means no refresh ran and nothing may demote
    // the artifact (markFailed / replay handoff below are not applicable).
    if (sealedDriftRefresh && seg.exec.segPhase.isSealed()) {
      DSP_DIAG(BACKEND,
               "cascade: seg[%d-%d] backend=%s declined lowering on drifted shapes while sealed; "
               "failing this execution without touching the sealed artifact",
               seg.def.startSlot, seg.def.endSlot, backendName);
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          "graph backend cascade: sealed segment [" + std::to_string(seg.def.startSlot) + "-" +
              std::to_string(seg.def.endSlot) + "] ops=[" +
              describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) +
              "] shapes drifted and backend " + backendName +
              " declined the concrete lowering: " + describeRejectedLowering(lastCompilationAudit_));
      return DspExecutionResult(Status::KERNEL_FAILURE, false, result.invocationSatisfiedByWarmup);
    }

    DSP_DIAG(BACKEND,
             "cascade: backend=%s rejected lowering for seg[%d-%d], "
             "status=%s (%d); trying next admitted backend",
             backendName, seg.def.startSlot, seg.def.endSlot,
             statusName_seg(result.status),
             static_cast<int>(result.status));
    // The rejected attempt may have applied this invocation through its own
    // shape-change warmup. From here on the invocation is satisfied: the next
    // candidate compiles without executing, and the explicit-replay handoff
    // below returns without running the segment a second time.
    warmedUpThisCall = warmedUpThisCall || result.invocationSatisfiedByWarmup;
    if (!expandedAllAdmitted && !sealedDriftRefresh) {
      auto allAdmitted = GraphBackendResolver::resolveSegment(
          request, chain, slots_, seg.def.startSlot, seg.def.endSlot,
          initialPreferredBackend, seg.def.rangeHasDataDependentExtent);
      for (GraphBackend* candidate : allAdmitted) {
        if (candidate != backend) admitted.push_back(candidate);
      }
      expandedAllAdmitted = true;
    }
    seg.resetGraphBackend();
    // compilationFailed is managed by lifecycle — no raw reset needed here.
    // The markFailed() call below handles the terminal case; individual backend
    // failures don't set compilationFailed since the cascade continues.
  }

  // At least one candidate admitted the metadata but every concrete lowering
  // rejected its dtype/layout/argument contract. AUTO/ARM hybrid own an explicit
  // third tier, selected here before any backend execution starts. A segment
  // override pins its backend, so the resolver has no tier to hand it to: the
  // rejection is terminal.
  if (request.explicitSegmentOverride) {
    SegmentLifecycle::markFailed(seg.exec, "override_backend_rejected_lowering",
                                 seg.def.startSlot, seg.def.endSlot);
    // The pin is either the caller's segment override or an ADR-0167 routing-policy rule; name which.
    const std::string pinLabel =
        !seg.def.backendOverride.empty()
            ? "backend override '" + seg.def.backendOverride + "'"
            : "nd4j.dsp.opBackendPriority rule '" +
                  sd::graph::graphLaneRoutingSegmentPinRule(
                      slots_[seg.def.startSlot],
                      sd::graph::representativeOutputDtype(slots_[seg.def.startSlot], outputSlots_,
                                                           totalOutputSlots_)) +
                  "'";
    const std::string detail =
        "segment [" + std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) + "] ops=[" +
        describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) + "] " + pinLabel +
        " rejected the concrete lowering: " + describeRejectedLowering(lastCompilationAudit_);
    recordFailureDetailIfMissing(Status::KERNEL_FAILURE, detail);
    // Not DSP_THROW_SEG: its fixed 512-byte buffer would truncate the per-slot reasons that follow the
    // rule, and the C ABI republishes the exception text as the error message.
    DSP_DIAG_SEG(COMPILE, seg.def.startSlot, "%s", detail.c_str());
    THROW_EXCEPTION(detail.c_str());
  }
  if (ModeContract::forMode(graphExecutionMode_).allowsFallback) {
    seg.resetGraphBackend();
    seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY;
    SegmentLifecycle::prepareFunctionalReplayHandoff(
        seg.exec, seg.def.startSlot, seg.def.endSlot);
    DSP_DIAG(BACKEND,
             "cascade: concrete lowering rejected seg[%d-%d]; ownership -> explicit replay",
             seg.def.startSlot, seg.def.endSlot);
    if (warmedUpThisCall) {
      return DspExecutionResult(Status::OK, false, true);
    }
    return executeSegmentEmulatedReplay(
        seg, externalArrays, numExt, stream);
  }

  SegmentLifecycle::markFailed(seg.exec, "cascade_all_backends_failed",
                               seg.def.startSlot, seg.def.endSlot);
  DSP_DIAG(COMPILE,
           "graph backend cascade: all %d candidates failed lowering seg[%d-%d]",
           static_cast<int>(admitted.size()), seg.def.startSlot,
           seg.def.endSlot);
  recordFailureDetailIfMissing(
      Status::KERNEL_FAILURE,
      "graph backend lowering failed for segment [" +
          std::to_string(seg.def.startSlot) + "-" +
          std::to_string(seg.def.endSlot) + "] ops=[" +
          describeSlotRangeOps(slots_, seg.def.startSlot, seg.def.endSlot) +
          "]: every admitted backend rejected the concrete dtype/layout/argument contract; last rejection: " +
          describeRejectedLowering(lastCompilationAudit_));
  return Status::KERNEL_FAILURE;
}

// ─── Execute segment with a specific backend (shared logic) ─────────────────

DspExecutionResult NativeDynamicShapePlan::executeSegmentWithSpecificBackend(
    GraphSegment& seg, GraphBackend* backend, NDArray** externalArrays, int numExt,
    void* stream, bool invocationAlreadySatisfiedByWarmup) {
  DSP_REQUIRE_PLAN_PHASE_AT_LEAST(PlanPhase::SLOT_BY_SLOT, "executeSegmentWithSpecificBackend");

  const char* backendName = backend->name();

  // ── View wrapper refresh (GRAPH_BACKEND segments) ───────────────────────
  // View-producer slots (permute, reshape, slice, ...) wrap an external
  // input's DataBuffer. executeSegmentEmulatedReplay already calls
  // refreshStaleViewWrappersInSegment() for exactly this reason before every
  // EMULATED_REPLAY dispatch, but a segment resolved to a compiled
  // GraphBackend never goes through that function again once compiled — it
  // comes straight here, straight into backend->executeSegment(), on every
  // subsequent call. Without this refresh, a view op whose input is a
  // placeholder/constant external array can leave outputSlots_ aliasing a
  // prior call's now-stale wrapper, which a backend that re-resolves
  // outputSlots[outIdx] fresh each call (e.g. OpenVinoGraphBackend) then
  // reads as a null/freed buffer. Reproduced by
  // DspSlotLifecycleAuditTest's permuteOverConstant/reshapeOverConstant/
  // bgeEncoder fixtures ("OpenVINO output has a null host buffer").
  //
  // MUST run before computeSegmentShapeKey() below, mirroring
  // executeSegmentEmulatedReplay's own ordering ("Refresh stale view
  // wrappers BEFORE any key computation or slot execution"): the shape key
  // and the compile-vs-reuse decision must see THIS call's real shape, not
  // a stale wrapper's shape. Refreshing only right before backend dispatch
  // (after the key/compile decision already ran) let a segment compile
  // against a stale shape and then receive a different-shaped buffer at
  // execute time — surfacing as OpenVINO
  // "Check 'backward_compatible_check || in_out_elements_equal' failed" /
  // "set_output_tensor failed" shape-mismatch errors instead of a crash.
  int refreshedViews = 0;
  {
    const int firstOutputSlot = dsp::firstSegmentOutputSlot(
        slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
        totalOutputSlots_);
    const bool hasPopulatedSlots = (outputSlots_ != nullptr && firstOutputSlot >= 0 &&
        outputSlots_[firstOutputSlot] != nullptr);
    if (hasPopulatedSlots) {
      refreshedViews = refreshStaleViewWrappersInSegment(seg, externalArrays, numExt);
    }
  }

  bool identityAliasChanged = false;
  {
    const SegmentTopologyCacheEntry& segTopo = getSegmentTopologyCacheEntry(
        this, seg, slots_, numSlots_, totalOutputSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    for (int refreshSlotIdx : segTopo.identitySlots) {
      NativeSlot& refreshSlot = slots_[refreshSlotIdx];
      const int refreshSrcIdx = refreshSlot.wiring.inputSourceIndices[0];
      NDArray* refreshInput =
          planSourceArray(refreshSrcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      if (refreshInput == nullptr) continue;
      for (int oi = 0; oi < refreshSlot.wiring.numOutputs; oi++) {
        const int refreshOutSi = refreshSlot.wiring.outputSlotIndices[oi];
        if (refreshOutSi < 0 || refreshOutSi >= totalOutputSlots_) continue;
        if (outputSlots_[refreshOutSi] == refreshInput) continue;  // already current
        DSP_DIAG(MEMORY,
                 "executeSegmentWithSpecificBackend: refreshing stale identity-alias "
                 "output slot %d before backend=%s dispatch (seg[%d-%d])",
                 refreshOutSi, backendName, seg.def.startSlot, seg.def.endSlot);
        writeOutputSlot(refreshOutSi, refreshInput, "identity-alias");
        identityAliasChanged = true;
      }
    }
  }

  GraphBackendRequest request = makeSegmentGraphBackendRequest(seg);
  if (outputSlots_ != nullptr && totalOutputSlots_ > 0) {
    request.liveOutputSlots = outputSlots_;
    request.numLiveOutputSlots = totalOutputSlots_;
  }

  // ── Shape key: detect if segment needs recompilation ──
  // Frozen + cached key: reuse (shapes can't change). Otherwise: compute and cache.
  // NOTE: cachedShapeKey is only set AFTER successful compilation (below), not here.
  // Setting it before compile would cause the cascade to skip compilation for the
  // next backend when the first backend fails (the key would be non-zero but no
  // compiled segment exists in the next backend's cache).
  const PrecomputedShapeKeyHint& shapeKeyHint = tlPrecomputedShapeKeyHint();
  LongType segShapeKey =
      (shapeKeyHint.valid && shapeKeyHint.plan == this && shapeKeyHint.seg == &seg &&
       refreshedViews == 0 && !identityAliasChanged)
          ? shapeKeyHint.key
          : computeSegmentShapeKey(seg, externalArrays, numExt);
  seg.def.shapeKeyState.recordComputed(segShapeKey);
#if (defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_TPU)) || defined(SD_VULKAN)
  if (canStabilizeDynamicShapeDrift(
          graphExecutionMode_, hasDynamicSegmentBoundaries_,
          request, backendPriority_, seg)) {
    SegmentTopologyCacheEntry& segTopo = getSegmentTopologyCacheEntry(
        this, seg, slots_, numSlots_, totalOutputSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    if (segTopo.driftWaitingForRepeat) {
      if (segShapeKey != 0 && segShapeKey == segTopo.driftPendingShapeKey) {
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_STABILIZED: seg[%d-%d] shapeKey=%lld repeated — resuming compilation",
                 seg.def.startSlot, seg.def.endSlot, static_cast<long long>(segShapeKey));
        segTopo.driftWaitingForRepeat = false;
        segTopo.driftConsecutiveUnreplayed = 0;
        segTopo.driftPendingShapeKey = 0;
      } else {
        platformResetGapCaches();
        platformResetBatchD2D();
        Status warmupStatus = Status::OK;
        {
#if defined(SD_VULKAN)
          SyncOverride driftSyncGuard(*this, "vulkan_dynamic_drift_deferred_sbs");
#endif
          ShapeChangeWarmupGuard warmupGuard(*this, seg.def.startSlot, seg.def.endSlot);
          warmupStatus = executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
        }
        if (warmupStatus != Status::OK) return warmupStatus;
        if (seg.exec.segPhase.needsWarmup()) {
          SegmentLifecycle::markWarmupDone(seg.exec);
        }
        resetBuildSegmentsLiveMemoEntries();
        const LongType pendingKey = computeSegmentShapeKey(seg, externalArrays, numExt);
        SegmentTopologyCacheEntry& postDriftTopo = getSegmentTopologyCacheEntry(
            this, seg, slots_, numSlots_, totalOutputSlots_,
            requestedOutputSlotIndices_, numRequestedOutputs_);
        postDriftTopo.driftPendingShapeKey = pendingKey;
        seg.def.shapeKeyState.recordComputed(postDriftTopo.driftPendingShapeKey);
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_DEFERRED: seg[%d-%d] shapeKey=%lld (drifts=%d) — "
                 "deferred speculative compile until shape repeats",
                 seg.def.startSlot, seg.def.endSlot,
                 static_cast<long long>(postDriftTopo.driftPendingShapeKey),
                 postDriftTopo.driftConsecutiveUnreplayed);
        return DspExecutionResult(Status::OK, false, true);
      }
    }
  }
#endif
  const bool backendIdentityChanged = seg.resolvedGraphBackend != backend;
  bool needsCompile = seg.exec.segPhase.needsCompile() ||
                      seg.def.shapeKeyState.hasDrifted() ||
                      backendIdentityChanged;
  // A segment rebuilt after its last compile (phaseFreeze rebuilds segments_)
  // starts with no compiled key, so hasDrifted() cannot fire -- yet outputSlots_
  // still hold the extents of the call that last produced them. Behind a
  // dynamic boundary (an external shape control such as range's limit, or a
  // dynamic cross-segment input) those extents need not be this call's:
  // compiling over them bakes the previous extent. Unless this invocation
  // already warmed the segment, re-prove them by the same slot-by-slot warmup
  // a drift runs.
  const bool unprovenDynamicExtents = seg.def.hasDynamicBoundaryInputs &&
                                      seg.def.shapeKeyState.neverCompiled() &&
                                      seg.exec.executionCount > 0 &&
                                      !invocationAlreadySatisfiedByWarmup;
  const bool isRecompileDueToShapeChange =
      seg.def.shapeKeyState.hasDrifted() || unprovenDynamicExtents;
  // The one-application-per-invocation contract has two independent sources:
  // the caller already ran this invocation's slot-by-slot warmup before
  // reaching here (first-call warmup, executeSegmentWithGraphBackend's
  // warmedUpThisCall), or a shape drift detected below forces an internal
  // warmup. Either way, compiling/auditing in THIS call is safe, but
  // executing the compiled artifact is not — it would re-apply the
  // segment's RNG/in-place/scatter effects a second time in the same call.
  bool invocationSatisfiedByWarmup = invocationAlreadySatisfiedByWarmup;
  const char* warmupSatisfiedReason =
      invocationAlreadySatisfiedByWarmup ? "first_call_warmup" : nullptr;

  // ── Phase guard: compilation must not happen during REPLAYING ────────────
  if (needsCompile && planLifecycle_.isReplaying() && !isRecompileDueToShapeChange) {
    DSP_DIAG(COMPILE,
             "ERROR: CPU backend compilation triggered during REPLAYING phase for seg[%d-%d] "
             "(executionCount=%d, planPhase=%s). Demoting plan phase.",
             seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
             planLifecycle_.displayName());
    REQUIRE_TRUE(false, 0,
                 "DSP phase contract violation: CPU compilation during REPLAYING phase "
                 "for seg[%d-%d].", seg.def.startSlot, seg.def.endSlot);
    demotePlanPhase(PlanPhase::SHAPES_FROZEN,
                    "CPU compilation triggered during REPLAYING phase");
  }

  const uint64_t previousCompiledShapeKey = seg.def.shapeKeyState.compiledShapeKey;
  const bool hadRealShapeDrift = seg.def.shapeKeyState.hasDrifted();

  if (isRecompileDueToShapeChange) {
    DSP_SEG_EVENT(seg, RECOMPILE_TRIGGERED,
                  "dynamic boundary shape changed; refreshing segment before backend compile");
    SegmentLifecycle::invalidateSegmentCaptures(this, seg, "cpu_shape_change");
    platformResetGapCaches();
    platformResetBatchD2D();
#if defined(SD_VULKAN)
    SyncOverride driftWarmupSyncGuard(*this, "vulkan_shape_change_warmup");
#endif
    ShapeChangeWarmupGuard warmupGuard(*this, seg.def.startSlot, seg.def.endSlot);
    Status warmupStatus = executeSegmentSlotBySlot(
        seg, externalArrays, numExt, stream);
    if (warmupStatus != Status::OK) return warmupStatus;
    SegmentLifecycle::markWarmupDone(seg.exec);
    resetBuildSegmentsLiveMemoEntries();
    invocationSatisfiedByWarmup = true;
    warmupSatisfiedReason = "shape_change_warmup";
    segShapeKey = computeSegmentShapeKey(seg, externalArrays, numExt);
    seg.def.shapeKeyState.recordComputed(segShapeKey);
    needsCompile = true;
#if (defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_TPU)) || defined(SD_VULKAN)
    if (hadRealShapeDrift) {
      // A compiled segment's boundary shape key actually changed between executions:
      // promote the runtime truth onto the plan/segment flags even when pre-freeze
      // static analysis missed a transitive shape producer across segment boundaries.
      seg.def.hasDynamicBoundaryInputs = true;
      hasDynamicSegmentBoundaries_ = true;
    }
    if (hadRealShapeDrift &&
        canStabilizeDynamicShapeDrift(
            graphExecutionMode_, hasDynamicSegmentBoundaries_,
            request, backendPriority_, seg)) {
      SegmentTopologyCacheEntry& segTopo = getSegmentTopologyCacheEntry(
          this, seg, slots_, numSlots_, totalOutputSlots_,
          requestedOutputSlotIndices_, numRequestedOutputs_);
      ++segTopo.driftConsecutiveUnreplayed;
      if (segTopo.driftConsecutiveUnreplayed >= kDynamicShapeDriftStabilizeThreshold) {
        segTopo.driftWaitingForRepeat = true;
        segTopo.driftPendingShapeKey = segShapeKey;
        if (planLifecycle_.isReplaying()) {
          planLifecycle_.unseal();
        }
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_STABILIZE_ENTER: seg[%d-%d] consecutiveUnreplayedDrifts=%d "
                 "pendingShapeKey=%lld — deferring recompile until shape repeats",
                 seg.def.startSlot, seg.def.endSlot,
                 segTopo.driftConsecutiveUnreplayed,
                 static_cast<long long>(segShapeKey));
        return DspExecutionResult(Status::OK, false, true);
      }
    }
#endif
  }

  if (needsCompile) {
    DSP_DIAG_SEG(COMPILE, seg.def.startSlot,
                 "seg[%d-%d] needs compile: %s (execCount=%d shapeKey=%lld->%lld backend=%s)",
                 seg.def.startSlot, seg.def.endSlot,
                 isRecompileDueToShapeChange ? "shape-key-changed" :
                 (backendIdentityChanged ? "backend-identity-missing-or-changed" :
                 (seg.exec.executionCount == 1 ? "first-compile" : "shape-key-changed")),
                 seg.exec.executionCount,
                 static_cast<long long>(previousCompiledShapeKey),
                 static_cast<long long>(segShapeKey),
                 backendName);
  }
  if (needsCompile) {
    const auto lowering = GraphBackendResolver::lowerSegment(
        request, std::vector<GraphBackend*>{backend}, backend, seg, slots_,
        seg.def.startSlot, seg.def.endSlot, externalArrays, numExt,
        outputSlots_, totalOutputSlots_, segShapeKey, numSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    if (!lowering.succeeded()) {
      if (!lowering.attempts.empty()) {
        lastCompilationAudit_ = lowering.attempts.back().audit;
      }
      if (lowering.prerequisiteBlocked()) {
        const std::string message =
            std::string("graph backend compilation prerequisite missing for ") +
            lowering.prerequisiteBlockedBackend->name() + " seg[" +
            std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "]: " +
            lowering.prerequisiteFailureReason;
        sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
            message.c_str());
        DSP_DIAG(COMPILE,
                 "GRAPH_BACKEND_PREREQUISITE_BLOCKED backend=%s seg[%d-%d] "
                 "reason=%s terminal=1",
                 lowering.prerequisiteBlockedBackend->name(),
                 seg.def.startSlot, seg.def.endSlot,
                 lowering.prerequisiteFailureReason.c_str());
        return Status::KERNEL_FAILURE;
      }
      DSP_DIAG(
          COMPILE,
          "executeSegmentWithSpecificBackend: backend=%s lowering failed "
          "for seg[%d-%d]",
          backendName, seg.def.startSlot, seg.def.endSlot);
      // The shape-change warmup above may already have applied this
      // invocation. Report it with the rejection so the caller neither runs
      // another candidate's artifact nor the explicit-replay tier on top.
      return DspExecutionResult(Status::BAD_GRAPH, false, invocationSatisfiedByWarmup);
    }
    backend = lowering.backend;
    backendName = backend->name();
    seg.setResolvedGraphBackend(backend, request);
    seg.compilationAudit = lowering.attempts.back().audit;
    lastCompilationAudit_ = seg.compilationAudit;
  }

  if (needsCompile) {
    const auto& audit = seg.compilationAudit;
    lastCompilationAudit_ = audit;
    // The one coverage rule both graph-lane dispatch paths apply
    // (RoutingPolicySegmentHelpers.h), including the pinned-EMIT rule: a
    // pinned slot the lane admits must not run natively.
    const SegmentCompilationCoverage coverage = segmentCompilationCoverage(
        audit, *backend, request, slots_, seg.def.startSlot, seg.def.endSlot);
    if (!coverage.failure.empty()) {
      SegmentLifecycle::markFailed(seg.exec, "validation_ops_not_covered",
                                   seg.def.startSlot, seg.def.endSlot);
      DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                    "%s VALIDATION FAILURE: segment [%d-%d] has %d ops not covered by backend (%s). "
                    "Fix the backend to compile or natively handle all ops — silent fallback is not permitted.",
                    backendName, seg.def.startSlot, seg.def.endSlot, coverage.failed,
                    coverage.failure.c_str());
    } else {
      DSP_DIAG_SEG(COMPILE, seg.def.startSlot,
                   "%s VALIDATION OK: seg[%d-%d] all %d ops covered "
                   "(compiled=%d nativeHandled=%d)",
                   backendName, seg.def.startSlot, seg.def.endSlot, (int)audit.size(),
                   coverage.compiled, coverage.nativeHandled);
    }
  }

  // Only update compiledShapeKey when compilation actually occurred.
  // Without this guard, a no-compile reuse call overwrites compiledShapeKey with
  // the current segShapeKey even though the backend's compiled artifacts were
  // produced for a DIFFERENT key. In the CPU cascade (OneDNN → OpenVINO), the
  // second backend reads compiledShapeKey via neverCompiled() / hasDrifted() —
  // an unconditional write here masks compile failures from the first backend.
  if (needsCompile) {
    seg.def.shapeKeyState.markCompiled(segShapeKey);
  }
  if (seg.resolvedGraphBackendPolicy.artifactKind ==
          GraphBackendArtifactKind::DIRECT_COMPILED &&
      (seg.compiledGraphBackendArtifactOwner != backend ||
       seg.compiledGraphBackendArtifactShapeKey != segShapeKey ||
       !seg.compiledGraphBackendArtifact)) {
    DSP_DIAG(COMPILE,
             "executeSegmentWithSpecificBackend: backend=%s accepted seg[%d-%d] "
             "without publishing its segment-owned direct artifact",
             backendName, seg.def.startSlot, seg.def.endSlot);
    // Same contract as the lowering rejection above: a shape-change warmup
    // that already applied this invocation travels with the rejection.
    return DspExecutionResult(Status::BAD_GRAPH, false, invocationSatisfiedByWarmup);
  }

  // A warmup already produced this invocation's stateful output — either the
  // caller's first-call slot-by-slot warmup (executeSegmentWithGraphBackend,
  // executionCount was 0 on entry) or the shape-drift warmup above. The
  // replacement/initial artifact is compiled and audited above, but executing
  // it now would apply in-place/scatter/accumulation/RNG effects a second
  // time in the same invocation. Publish the compiled lifecycle state and
  // defer execution/capture to the next call.
  if (invocationSatisfiedByWarmup) {
    if (!seg.exec.segPhase.isSealed()) {
      // ADR-0141: a sealed segment never binds a written input that partially overlaps one of its outputs.
      sd::graph::requireSegmentWrittenInputsDisjoint(slots_, seg.def.startSlot, seg.def.endSlot, externalArrays, numExt,
                                                     outputSlots_, totalOutputSlots_, "warmup-satisfied seal");
      if (seg.resolvedGraphBackendPolicy.artifactKind ==
              GraphBackendArtifactKind::DIRECT_COMPILED &&
          seg.compiledGraphBackendArtifactOwner == backend &&
          seg.compiledGraphBackendArtifactShapeKey == segShapeKey &&
          seg.compiledGraphBackendArtifact) {
        SegmentLifecycle::markDirectGraphBackendCompiled(
            seg.exec, backendName, segShapeKey,
            seg.def.startSlot, seg.def.endSlot);
      } else if (seg.resolvedGraphBackendPolicy.artifactKind ==
                     GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE &&
                 seg.exec.replayHandle && seg.exec.replayHandle->isReady()) {
        SegmentLifecycle::markBackendReplayHandleSealed(
            seg.exec, backendName, segShapeKey,
            seg.def.startSlot, seg.def.endSlot);
      } else if (seg.exec.segPhase.needsCompile()) {
        SegmentLifecycle::markCompiled(seg.exec, backendName, segShapeKey);
      }
    }
    DSP_DIAG(EXECUTE,
             "WARMUP_OUTPUT_COMMITTED: seg[%d-%d] key=%lld reason=%s — "
             "compiled execution deferred to next invocation",
             seg.def.startSlot, seg.def.endSlot,
             static_cast<long long>(segShapeKey),
             warmupSatisfiedReason ? warmupSatisfiedReason : "unknown");
    return DspExecutionResult(Status::OK, false, true);
  }

  // tl_graphExecutionActive must NOT be set here — it is a CUDA-graph-capture
  // guard that suppresses frees and skips syncs. This function drives non-capture
  // paths (CPU backends, Triton warmup). Capture manages the flag internally.
  DSP_DIAG(EXECUTE, "PRE-EXECUTE: seg[%d-%d] backend=%s shapeKey=%lld",
           seg.def.startSlot, seg.def.endSlot, backendName, (long long)segShapeKey);

  bool nativeExecutionStarted = false;
#if !defined(SD_VULKAN)
  // NativeSlotExecutor callback — shared by OneDNN and OpenVINO backends.
  // Uses persistent GraphSegments per native range so FunctionalReplayHandle
  // accumulates and CPU_FROZEN_REPLAY fires after the first call.
  auto nativeSlotCallback = [this, &externalArrays, numExt, &stream, &backendName,
                             &nativeExecutionStarted]
      (int nativeStart, int nativeEnd) -> Status {
    // The backend calls this from inside executeSegment, possibly after its
    // compiled islands already wrote outputs. Every status returned from here
    // on, including the recorder failures below, is a post-start failure and
    // never a pre-execution rejection another backend may retry.
    nativeExecutionStarted = true;
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    // Steady-state CPU frozen fast dispatch: once executeCount_ >= 1 and shapes are
    // frozen (every fast branch validates live buffers, shapes, and strides before
    // dispatching, falling back to executeSlot on any mismatch), dispatch eligible
    // native slots directly without per-slot nativeRangeSegments_ map lookup or
    // executeSegmentSlotBySlot / DspThreadState setup overhead.
    if (executeCount_ >= 1 && planLifecycle_.isInFrozenOrReplayState() &&
        syncOverrideDepth_ <= 0 && !shapeOnlyMode_ && !hasControlFlow_ &&
        !dspStreamIsCapturing(dspGetExecutionStream())) {
      const bool allowMetadataBypass =
          !sd::coverage::ledgerEnabled() && !graph::OpTimingTracker::getInstance().isEnabled();
#if !defined(SD_TPU)
      const bool allowDirectCpuDecodeOps =
          allowMetadataBypass &&
          !sd::ops::platforms::KernelSelectionEnvironment::hasForcedEngine() &&
          !sd::ops::platforms::KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) &&
          !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
          !sd::kernelspec::anyEpilogueOffered();
#endif
      bool allFastHandled = true;
      for (int s = nativeStart; s <= nativeEnd; ++s) {
        NativeSlot& slot = slots_[s];
        // Mirror executeSegmentSlotBySlot outer frozen-state skips so frozen
        // constants and fused chain tails are never re-executed here.
        if (slot.frozenConstantSlot()) {
          if (slot.deadFrozenIntermediate) continue;
          bool allPopulated = true;
          for (int o = 0; o < slot.wiring.numOutputs; ++o) {
            const int si = slot.wiring.outputSlotIndices[o];
            if (si >= 0 && si < totalOutputSlots_) {
              NDArray* arr = outputSlots_[si];
              if (arr == nullptr || arr->dataBuffer() == nullptr ||
                  (!arr->isEmpty() && arr->dataBuffer()->primary() == nullptr &&
                   arr->dataBuffer()->special() == nullptr)) {
                allPopulated = false;
                break;
              }
            }
          }
          if (allPopulated) continue;
        }
        if (slot.fusedChain.isFusedChainTail) continue;

        const bool replayDynViewOp =
            slot.hasDynamicOutputSize() &&
            (slot.ident.opName == "strided_slice" || slot.ident.opName == "create" ||
             slot.ident.opName == "reshape" || slot.ident.opName == "reshape_no_copy" ||
             slot.ident.opName == "range" || slot.ident.opName == "gather" ||
             slot.ident.opName == "pad");
        const bool slotMetaBase =
            allowMetadataBypass && (!slot.hasDynamicOutputSize() || replayDynViewOp || slot.ident.opName == "split_v") &&
            !slot.frozenConstantSlot() && !slot.isListOp() && !slot.isIdentityOp() &&
            !slot.needsPrezero() && !slot.fusedChain.isFusedChainHead &&
            !slot.fusedChain.isFusedChainTail && slot.flags.ltEpilogueType == 0 &&
            slot.cf.controlFlowType == CF_NONE &&
            (slot.wiring.numOutputs >= 1 && slot.wiring.numOutputs <= 16) &&
            !slot.ident.opName.empty();
        if (slotMetaBase) {
          auto resolveSlotInput = [&](int inputOrdinal) -> NDArray* {
            const int src = slot.wiring.inputSourceIndices[inputOrdinal];
            return (src < 0)
                ? ((-(src + 1) < numExt) ? externalArrays[-(src + 1)] : nullptr)
                : ((src < totalOutputSlots_) ? outputSlots_[src] : nullptr);
          };
          auto isNativeFloatDt = [](DataType dt) -> bool {
            return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16 ||
                   dt == DataType::DOUBLE;
          };
          const int outSi = slot.wiring.outputSlotIndices[0];
          NDArray* outArr = (outSi >= 0 && outSi < totalOutputSlots_) ? outputSlots_[outSi] : nullptr;
          const char c0 = slot.ident.opName[0];
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
          if (slot.wiring.numOutputs == 1 &&
              (!slot.hasDynamicOutputSize() || replayDynViewOp) &&
              tryExecuteCpuInlineViewOrMetaSlot(
                  this, slots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
                  protectedWeightBuffers_, dirtySlotGenerations_, currentDirtyGeneration_,
                  externalArrays, numExt, s, /*updateOwnershipNow=*/true)) {
            continue;
          }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_TPU)
          if (allowDirectCpuDecodeOps && slot.wiring.numOutputs >= 2 &&
              (!slot.hasDynamicOutputSize() || slot.ident.opName == "split_v") &&
              tryExecuteCpuInlineSplitSlot(
                  this, slots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
                  dirtySlotGenerations_, currentDirtyGeneration_, externalArrays, numExt, s,
                  /*updateOwnershipNow=*/true)) {
            continue;
          }
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && NOT_EXCLUDED(OP_lstmLayer)
          if (allowDirectCpuDecodeOps && !slot.hasDynamicOutputSize() &&
              (slot.wiring.numOutputs == 1 || slot.wiring.numOutputs == 3) &&
              c0 == 'l' && slot.ident.opName == "lstmLayer" &&
              tryExecuteCpuInlineLstmSlot(
                  this, slots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
                  dirtySlotGenerations_, currentDirtyGeneration_, externalArrays, numExt, s,
                  /*updateOwnershipNow=*/true)) {
            continue;
          }
#endif
          if (allowDirectCpuDecodeOps && !slot.hasDynamicOutputSize() && slot.wiring.numOutputs == 1 &&
              tryExecuteCpuInlineElemFastSlot(
                  this, slots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
                  dirtySlotGenerations_, currentDirtyGeneration_, externalArrays, numExt, s)) {
            continue;
          }
#endif
#endif
          if (slot.hasDynamicOutputSize()) {
            // Dynamic-output view op missed inline view path; fall through to executeSlot.
          } else if (outArr != nullptr && slot.wiring.numOutputs == 1) {
#if !defined(SD_TPU) && NOT_EXCLUDED(OP_matmul)
            if (c0 == 'm' && allowDirectCpuDecodeOps && slot.wiring.numInputs == 2 &&
                slot.args.numDArgs == 0 && slot.ident.opName == "matmul" &&
                (contextPool_[s] == nullptr || contextPool_[s]->engine() == samediff::ENGINE_ANY)) {
              const bool defaultI =
                  (slot.args.numIArgs == 0 || slot.args.iArgs == nullptr) ||
                  ((slot.args.numIArgs <= 0 || slot.args.iArgs[0] == 0) &&
                   (slot.args.numIArgs <= 2 || slot.args.iArgs[2] == 0) &&
                   (slot.args.numIArgs <= 3 || slot.args.iArgs[3] == 0));
              const bool defaultT =
                  (slot.args.numTArgs == 0 || slot.args.tArgs == nullptr) ||
                  ((slot.args.numTArgs <= 0 || slot.args.tArgs[0] == 1.0) &&
                   (slot.args.numTArgs <= 1 || slot.args.tArgs[1] == 0.0));
              if (defaultI && defaultT) {
                NDArray* x = resolveSlotInput(0);
                NDArray* y = resolveSlotInput(1);
                if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() && !outArr->isEmpty() &&
                    x->dataType() == DataType::FLOAT32 && y->dataType() == DataType::FLOAT32 &&
                    outArr->dataType() == DataType::FLOAT32 &&
                    x->buffer() != outArr->buffer() && y->buffer() != outArr->buffer()) {
                  const bool transY =
                      (slot.args.numIArgs > 1 && slot.args.iArgs != nullptr && slot.args.iArgs[1] != 0);
                  const int xRank = x->rankOf();
                  const int yRank = y->rankOf();
                  const int zRank = outArr->rankOf();
                  bool dimsOk = false;
                  if (xRank == 3 && (yRank == 2 || (yRank == 3 && y->sizeAt(0) == 1)) && zRank == 3 &&
                      x->sizeAt(0) == 1 && outArr->sizeAt(0) == 1 &&
                      x->sizeAt(1) >= 1 && outArr->sizeAt(1) == x->sizeAt(1)) {
                    const int yRowAxis = (yRank == 3) ? 1 : 0;
                    const int yColAxis = (yRank == 3) ? 2 : 1;
                    const LongType K = x->sizeAt(2);
                    const LongType yK = transY ? y->sizeAt(yColAxis) : y->sizeAt(yRowAxis);
                    const LongType N = transY ? y->sizeAt(yRowAxis) : y->sizeAt(yColAxis);
                    dimsOk = (K > 0 && N > 0 && K == yK && outArr->sizeAt(2) == N);
                  } else if (xRank == 2 && yRank == 2 && zRank == 2 &&
                             x->sizeAt(0) >= 1 && outArr->sizeAt(0) == x->sizeAt(0)) {
                    const LongType K = x->sizeAt(1);
                    const LongType yK = transY ? y->sizeAt(1) : y->sizeAt(0);
                    const LongType N = transY ? y->sizeAt(0) : y->sizeAt(1);
                    dimsOk = (K > 0 && N > 0 && K == yK && outArr->sizeAt(1) == N);
                  } else if (xRank == 4 && yRank == 4 && zRank == 4 &&
                             x->sizeAt(0) == y->sizeAt(0) && x->sizeAt(0) == outArr->sizeAt(0) &&
                             x->sizeAt(1) == y->sizeAt(1) && x->sizeAt(1) == outArr->sizeAt(1) &&
                             x->sizeAt(2) >= 1 && outArr->sizeAt(2) == x->sizeAt(2)) {
                    const LongType K = x->sizeAt(3);
                    const LongType yK = transY ? y->sizeAt(3) : y->sizeAt(2);
                    const LongType N = transY ? y->sizeAt(2) : y->sizeAt(3);
                    dimsOk = (K > 0 && N > 0 && K == yK && outArr->sizeAt(3) == N);
                  }
                  if (dimsOk) {
                    MmulHelper::matmul(x, y, outArr, false, transY, 1.0, 0.0);
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    continue;
                  }
                }
              }
            }
#endif
#if !defined(SD_TPU) && NOT_EXCLUDED(OP_xw_plus_b)
            if (c0 == 'x' && allowDirectCpuDecodeOps && slot.wiring.numInputs == 3 &&
                slot.ident.opName == "xw_plus_b" &&
                (contextPool_[s] == nullptr || contextPool_[s]->engine() == samediff::ENGINE_ANY)) {
              const bool aTrans = (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr && slot.args.iArgs[0] != 0);
              const bool bTrans = (slot.args.numIArgs > 1 && slot.args.iArgs != nullptr && slot.args.iArgs[1] != 0);
              const bool cTrans = (slot.args.numIArgs > 2 && slot.args.iArgs != nullptr && slot.args.iArgs[2] != 0);
              if (!aTrans && !cTrans) {
                NDArray* x = resolveSlotInput(0);
                NDArray* w = resolveSlotInput(1);
                NDArray* b = resolveSlotInput(2);
                if (x != nullptr && w != nullptr && b != nullptr &&
                    !x->isEmpty() && !w->isEmpty() && !b->isEmpty() && !outArr->isEmpty() &&
                    x->dataType() == DataType::FLOAT32 && w->dataType() == DataType::FLOAT32 &&
                    b->dataType() == DataType::FLOAT32 && outArr->dataType() == DataType::FLOAT32 &&
                    x->buffer() != outArr->buffer() && w->buffer() != outArr->buffer() &&
                    b->buffer() != outArr->buffer() &&
                    w->rankOf() == 2 && shape::isDenseRowMajor(outArr->shapeInfo())) {
                  const LongType wK = bTrans ? w->sizeAt(1) : w->sizeAt(0);
                  const LongType N = bTrans ? w->sizeAt(0) : w->sizeAt(1);
                  const bool biasOk =
                      (b->rankOf() == 1 && b->sizeAt(0) == N && (N <= 1 || b->strideAt(0) == 1));
                  bool dimsOk = false;
                  if (biasOk && wK > 0 && N > 0) {
                    if (x->rankOf() == 2 && outArr->rankOf() == 2 &&
                        x->sizeAt(0) >= 1 && x->sizeAt(0) == outArr->sizeAt(0) &&
                        x->sizeAt(1) == wK && outArr->sizeAt(1) == N) {
                      dimsOk = true;
                    } else if (x->rankOf() == 3 && outArr->rankOf() == 3 &&
                               x->sizeAt(0) == 1 && outArr->sizeAt(0) == 1 &&
                               x->sizeAt(1) >= 1 && x->sizeAt(1) == outArr->sizeAt(1) &&
                               x->sizeAt(2) == wK && outArr->sizeAt(2) == N) {
                      dimsOk = true;
                    }
                  }
                  if (dimsOk) {
                    MmulHelper::matmul(x, w, outArr, false, bTrans, 1.0, 0.0);
                    sd::ops::helpers::fusedAdd1DLast(*outArr, *b, *outArr);
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    continue;
                  }
                }
              }
            }
#endif
            if ((c0 == 'e' || c0 == 'p' || c0 == 's') && slot.isViewCapableOp() && slot.shapeCacheValid() &&
                !slot.shapeCache.cachedOutputShapes.empty() &&
                slot.shapeCache.cachedOutputShapes[0] != nullptr &&
                slot.wiring.numInputs == 1) {
              NDArray* in0Arr = resolveSlotInput(0);
              if (in0Arr != nullptr && in0Arr->dataBuffer() != nullptr &&
                  outArr->dataBuffer() == in0Arr->dataBuffer() &&
                  outArr->offset() == in0Arr->offset() &&
                  outArr->lengthOf() == in0Arr->lengthOf() &&
                  outArr->dataType() == in0Arr->dataType() &&
                  shape::equalsStrict(outArr->shapeInfo(), slot.shapeCache.cachedOutputShapes[0])) {
                bool viewVerified = false;
                if (c0 == 'e' && slot.ident.opName == "expand_dims" &&
                    slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr) {
                  const int inRank = in0Arr->rankOf();
                  const int outRank = outArr->rankOf();
                  LongType axis = slot.args.iArgs[0];
                  if (axis < 0) axis += outRank;
                  if (outRank == inRank + 1 && axis >= 0 && axis < outRank &&
                      outArr->sizeAt(static_cast<int>(axis)) == 1) {
                    viewVerified = true;
                    for (int id = 0, od = 0; id < inRank; ++id, ++od) {
                      if (od == static_cast<int>(axis)) ++od;
                      if (outArr->sizeAt(od) != in0Arr->sizeAt(id) ||
                          (in0Arr->sizeAt(id) > 1 && outArr->strideAt(od) != in0Arr->strideAt(id))) {
                        viewVerified = false;
                        break;
                      }
                    }
                  }
                } else if (c0 == 'p' && slot.ident.opName == "permute" &&
                           slot.args.numIArgs == in0Arr->rankOf() && slot.args.iArgs != nullptr) {
                  const int rank = in0Arr->rankOf();
                  if (outArr->rankOf() == rank && rank > 0 && rank <= SD_MAX_RANK) {
                    uint32_t seenMask = 0;
                    viewVerified = true;
                    for (int d = 0; d < rank; ++d) {
                      LongType p = slot.args.iArgs[d];
                      if (p < 0) p += rank;
                      if (p < 0 || p >= rank || (seenMask & (1u << p)) != 0 ||
                          outArr->sizeAt(d) != in0Arr->sizeAt(static_cast<int>(p)) ||
                          (in0Arr->sizeAt(static_cast<int>(p)) > 1 &&
                           outArr->strideAt(d) != in0Arr->strideAt(static_cast<int>(p)))) {
                        viewVerified = false;
                        break;
                      }
                      seenMask |= (1u << p);
                    }
                  }
                } else if (c0 == 's' && slot.ident.opName == "squeeze") {
                  const int inRank = in0Arr->rankOf();
                  const int outRank = outArr->rankOf();
                  if (outRank <= inRank && inRank <= SD_MAX_RANK) {
                    uint32_t squeezeMask = 0;
                    bool maskOk = true;
                    if (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) {
                      for (int k = 0; k < slot.args.numIArgs; ++k) {
                        LongType ax = slot.args.iArgs[k];
                        if (ax < 0) ax += inRank;
                        if (ax < 0 || ax >= inRank || in0Arr->sizeAt(static_cast<int>(ax)) != 1) {
                          maskOk = false;
                          break;
                        }
                        squeezeMask |= (1u << ax);
                      }
                    } else {
                      for (int d = 0; d < inRank; ++d) {
                        if (in0Arr->sizeAt(d) == 1) squeezeMask |= (1u << d);
                      }
                    }
                    if (maskOk) {
                      int od = 0;
                      viewVerified = true;
                      for (int id = 0; id < inRank; ++id) {
                        if ((squeezeMask & (1u << id)) != 0) continue;
                        if (od >= outRank || outArr->sizeAt(od) != in0Arr->sizeAt(id) ||
                            (in0Arr->sizeAt(id) > 1 && outArr->strideAt(od) != in0Arr->strideAt(id))) {
                          viewVerified = false;
                          break;
                        }
                        ++od;
                      }
                      if (od != outRank) viewVerified = false;
                    }
                  }
                }
                if (viewVerified) {
                  dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                  slot.bumpGeneration();
                  continue;
                }
              }
            }
            if (c0 == 'r' && slot.isViewCapableOp() && slot.shapeCacheValid() &&
                !slot.shapeCache.cachedOutputShapes.empty() &&
                slot.shapeCache.cachedOutputShapes[0] != nullptr &&
                slot.wiring.numInputs >= 1 &&
                (slot.ident.opName == "reshape" || slot.ident.opName == "reshape_no_copy")) {
              NDArray* in0Arr = resolveSlotInput(0);
              if (in0Arr != nullptr && in0Arr->dataBuffer() != nullptr &&
                  outArr->dataBuffer() == in0Arr->dataBuffer() &&
                  outArr->offset() == in0Arr->offset() &&
                  outArr->lengthOf() == in0Arr->lengthOf() &&
                  shape::equalsStrict(outArr->shapeInfo(), slot.shapeCache.cachedOutputShapes[0])) {
                bool shapeMatches = true;
                if (slot.wiring.numInputs >= 2) {
                  NDArray* shapeArr = resolveSlotInput(1);
                  const int outRank = outArr->rankOf();
                  if (shapeArr == nullptr || shapeArr->isEmpty() || shapeArr->buffer() == nullptr ||
                      shapeArr->rankOf() > 1 || shapeArr->lengthOf() != outRank ||
                      (shapeArr->rankOf() == 1 && shapeArr->strideAt(0) != 1) ||
                      (shapeArr->dataType() != DataType::INT64 && shapeArr->dataType() != DataType::INT32)) {
                    shapeMatches = false;
                  } else {
                    int negOnes = 0;
                    const bool isI64 = (shapeArr->dataType() == DataType::INT64);
                    const LongType* p64 = isI64 ? shapeArr->bufferAsT<LongType>() : nullptr;
                    const int32_t* p32 = isI64 ? nullptr : shapeArr->bufferAsT<int32_t>();
                    const bool allowZero = (slot.args.numBArgs > 0 && slot.args.bArgs != nullptr && slot.args.bArgs[0]);
                    for (int d = 0; d < outRank; ++d) {
                      const LongType req = isI64 ? p64[d] : static_cast<LongType>(p32[d]);
                      if (req == -1) {
                        if (++negOnes > 1) {
                          shapeMatches = false;
                          break;
                        }
                      } else if (req == 0 && !allowZero && d < in0Arr->rankOf() &&
                                 in0Arr->sizeAt(d) == outArr->sizeAt(d)) {
                        // ONNX copy-dim-0 semantics match cached output dimension
                      } else if (req <= 0 || req != outArr->sizeAt(d)) {
                        shapeMatches = false;
                        break;
                      }
                    }
                  }
                }
                if (shapeMatches) {
                  dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                  slot.bumpGeneration();
                  continue;
                }
              }
#if NOT_EXCLUDED(OP_rms_norm)
            } else if (c0 == 'r' && slot.ident.opName == "rms_norm" &&
                       (slot.wiring.numInputs == 1 || slot.wiring.numInputs == 2)) {
              NDArray* in0 = resolveSlotInput(0);
              NDArray* gamma = (slot.wiring.numInputs == 2) ? resolveSlotInput(1) : nullptr;
              const double eps = (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 1e-5f;
              if (in0 != nullptr && !in0->isEmpty() && in0->rankOf() >= 1 &&
                  isNativeFloatDt(in0->dataType()) && outArr->dataType() == in0->dataType() &&
                  outArr->isSameShape(in0) && eps >= 0.0 && std::isfinite(eps) &&
                  (slot.wiring.numInputs == 1 ||
                   (gamma != nullptr && !gamma->isEmpty() && isNativeFloatDt(gamma->dataType()) &&
                    gamma->rankOf() == 1 && gamma->sizeAt(0) == in0->sizeAt(-1)))) {
                sd::ops::helpers::rmsNorm(LaunchContext::defaultContext(), in0, gamma, outArr, eps);
                outArr->tickWriteHost();
                dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                slot.bumpGeneration();
                continue;
              }
#endif
#if NOT_EXCLUDED(OP_fused_layer_norm)
            } else if (c0 == 'f' && slot.ident.opName == "fused_layer_norm" &&
                       (slot.wiring.numInputs == 2 || slot.wiring.numInputs == 3)) {
              NDArray* in0 = resolveSlotInput(0);
              NDArray* gain = resolveSlotInput(1);
              NDArray* bias = (slot.wiring.numInputs == 3) ? resolveSlotInput(2) : nullptr;
              const double eps = (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 1e-5;
              if (in0 != nullptr && gain != nullptr && !in0->isEmpty() && !gain->isEmpty() &&
                  in0->rankOf() >= 1 && isNativeFloatDt(in0->dataType()) &&
                  outArr->dataType() == in0->dataType() && outArr->isSameShape(in0) &&
                  isNativeFloatDt(gain->dataType()) && gain->rankOf() == 1 && gain->sizeAt(0) == in0->sizeAt(-1) &&
                  eps >= 0.0 && std::isfinite(eps) &&
                  (slot.wiring.numInputs == 2 ||
                   (bias != nullptr && !bias->isEmpty() && isNativeFloatDt(bias->dataType()) &&
                    bias->rankOf() == 1 && bias->sizeAt(0) == in0->sizeAt(-1)))) {
                const std::vector<LongType> axis = {in0->rankOf() - 1};
                sd::ops::helpers::layerNorm(in0, gain, bias, outArr, axis, eps,
                                            sd::ops::helpers::LayerNormValue::FUSED, LaunchContext::defaultContext());
                outArr->tickWriteHost();
                dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                slot.bumpGeneration();
                continue;
              }
#endif
#if NOT_EXCLUDED(OP_fused_rope)
            } else if (c0 == 'f' && slot.ident.opName == "fused_rope" &&
                       (slot.wiring.numInputs == 2 || slot.wiring.numInputs == 3)) {
              NDArray* in0 = resolveSlotInput(0);
              if (in0 != nullptr && !in0->isEmpty() && (in0->rankOf() == 3 || in0->rankOf() == 4) &&
                  isNativeFloatDt(in0->dataType()) && outArr->dataType() == in0->dataType() &&
                  outArr->isSameShape(in0)) {
                const int ropeType =
                    (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) ? static_cast<int>(slot.args.iArgs[0]) : 0;
                const int rotaryDims =
                    (slot.args.numIArgs > 2 && slot.args.iArgs != nullptr) ? static_cast<int>(slot.args.iArgs[2]) : 0;
                if (slot.wiring.numInputs == 2) {
                  NDArray* posArr = resolveSlotInput(1);
                  if (posArr != nullptr && !posArr->isEmpty() && (posArr->rankOf() == 0 || posArr->isScalar()) &&
                      (posArr->dataType() == DataType::INT64 || posArr->dataType() == DataType::INT32)) {
                    const double freqBase =
                        (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 10000.0;
                    const double freqScale =
                        (slot.args.numTArgs > 1 && slot.args.tArgs != nullptr) ? slot.args.tArgs[1] : 1.0;
                    sd::ops::helpers::fusedRoPE(in0, outArr, posArr, freqBase, freqScale, ropeType,
                                                LaunchContext::defaultContext(), rotaryDims);
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    continue;
                  }
                } else if (slot.wiring.numInputs == 3) {
                  NDArray* cosArr = resolveSlotInput(1);
                  NDArray* sinArr = resolveSlotInput(2);
                  if (cosArr != nullptr && sinArr != nullptr && !cosArr->isEmpty() && !sinArr->isEmpty() &&
                      isNativeFloatDt(cosArr->dataType()) && isNativeFloatDt(sinArr->dataType()) &&
                      cosArr->rankOf() >= 2 && cosArr->rankOf() <= 4 && sinArr->isSameShape(cosArr) &&
                      cosArr->sizeAt(cosArr->rankOf() == 2 ? 0 : 1) >= in0->sizeAt(1) &&
                      cosArr->sizeAt(cosArr->rankOf() - 1) >= in0->sizeAt(in0->rankOf() - 1) / 2 &&
                      (cosArr->rankOf() == 2 || cosArr->sizeAt(0) >= in0->sizeAt(0))) {
                    sd::ops::helpers::fusedRoPECached(in0, cosArr, sinArr, outArr, ropeType,
                                                      LaunchContext::defaultContext());
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    continue;
                  }
                }
              }
#endif
            } else if ((c0 == 's' || c0 == 'g') && !outArr->isEmpty() && outArr->buffer() != nullptr &&
                       (outArr->dataType() == DataType::INT64 || outArr->dataType() == DataType::INT32)) {
              const DataType outDt = outArr->dataType();
              if (slot.ident.opName == "shape_of" && slot.wiring.numInputs == 1) {
                NDArray* in0 = resolveSlotInput(0);
                if (in0 != nullptr) {
                  const int rank = in0->rankOf();
                  if (rank > 0 && outArr->rankOf() == 1 && outArr->lengthOf() == rank &&
                      outArr->strideAt(0) == 1) {
                    if (outDt == DataType::INT64) {
                      LongType* dst = outArr->bufferAsT<LongType>();
                      for (int d = 0; d < rank; ++d) dst[d] = in0->sizeAt(d);
                    } else {
                      int32_t* dst = outArr->bufferAsT<int32_t>();
                      for (int d = 0; d < rank; ++d) dst[d] = static_cast<int32_t>(in0->sizeAt(d));
                    }
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    continue;
                  }
                }
              } else if (slot.ident.opName == "size_at" && slot.wiring.numInputs == 1 &&
                         slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr && outArr->lengthOf() == 1) {
                NDArray* in0 = resolveSlotInput(0);
                if (in0 != nullptr) {
                  const int rank = in0->rankOf();
                  LongType dim = slot.args.iArgs[0];
                  if (dim < 0) dim += rank;
                  if (dim >= 0 && dim < rank) {
                    const LongType sz = in0->sizeAt(static_cast<int>(dim));
                    if (outDt == DataType::INT64) {
                      *outArr->bufferAsT<LongType>() = sz;
                    } else {
                      *outArr->bufferAsT<int32_t>() = static_cast<int32_t>(sz);
                    }
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    continue;
                  }
                }
              } else if (slot.ident.opName == "stack" && slot.wiring.numInputs >= 1 &&
                         slot.wiring.numInputs <= 8 && outArr->rankOf() >= 1 && outArr->rankOf() <= 3 &&
                         outArr->lengthOf() == slot.wiring.numInputs &&
                         shape::isDenseRowMajor(outArr->shapeInfo())) {
                const int outRank = outArr->rankOf();
                LongType axis = (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) ? slot.args.iArgs[0] : 0;
                if (axis < 0) axis += outRank;
                if (axis >= 0 && axis < outRank &&
                    outArr->sizeAt(static_cast<int>(axis)) == slot.wiring.numInputs) {
                  NDArray* inPtrs[8];
                  bool allOk = true;
                  const int expectedInRank = outRank - 1;
                  for (int k = 0; k < slot.wiring.numInputs; ++k) {
                    NDArray* ink = resolveSlotInput(k);
                    if (ink == nullptr || ink->isEmpty() || ink->buffer() == nullptr ||
                        !(ink->rankOf() == expectedInRank || (expectedInRank <= 1 && ink->rankOf() <= 1)) ||
                        ink->lengthOf() != 1 || ink->dataType() != outDt) {
                      allOk = false;
                      break;
                    }
                    inPtrs[k] = ink;
                  }
                  if (allOk) {
                    if (outDt == DataType::INT64) {
                      LongType* dst = outArr->bufferAsT<LongType>();
                      for (int k = 0; k < slot.wiring.numInputs; ++k) dst[k] = *inPtrs[k]->bufferAsT<LongType>();
                    } else {
                      int32_t* dst = outArr->bufferAsT<int32_t>();
                      for (int k = 0; k < slot.wiring.numInputs; ++k) dst[k] = *inPtrs[k]->bufferAsT<int32_t>();
                    }
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    continue;
                  }
                }
              } else if (slot.ident.opName == "gather" && slot.wiring.numInputs == 2 &&
                         outArr->lengthOf() == 1 && slot.args.numIArgs <= 1 &&
                         (slot.args.numIArgs == 0 ||
                          (slot.args.iArgs != nullptr && (slot.args.iArgs[0] == 0 || slot.args.iArgs[0] == -1)))) {
                NDArray* data = resolveSlotInput(0);
                NDArray* idxArr = resolveSlotInput(1);
                if (data != nullptr && idxArr != nullptr && !data->isEmpty() && !idxArr->isEmpty() &&
                    data->buffer() != nullptr && idxArr->buffer() != nullptr &&
                    data->rankOf() == 1 && data->strideAt(0) == 1 && data->dataType() == outDt &&
                    idxArr->lengthOf() == 1 && outArr->rankOf() == idxArr->rankOf() &&
                    (idxArr->dataType() == DataType::INT64 || idxArr->dataType() == DataType::INT32)) {
                  LongType idx = (idxArr->dataType() == DataType::INT64)
                                     ? *idxArr->bufferAsT<LongType>()
                                     : static_cast<LongType>(*idxArr->bufferAsT<int32_t>());
                  const LongType len = data->lengthOf();
                  if (idx < 0) idx += len;
                  if (idx >= 0 && idx < len) {
                    if (outDt == DataType::INT64) {
                      *outArr->bufferAsT<LongType>() = data->bufferAsT<LongType>()[idx];
                    } else {
                      *outArr->bufferAsT<int32_t>() = data->bufferAsT<int32_t>()[idx];
                    }
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    continue;
                  }
                }
              }
            }
          }
#if NOT_EXCLUDED(OP_skip_rms_norm)
          if (outArr != nullptr && c0 == 's' && slot.wiring.numOutputs <= 2 &&
              slot.ident.opName == "skip_rms_norm" &&
              (slot.wiring.numInputs == 3 || slot.wiring.numInputs == 4)) {
            const bool wantsHidden = (slot.args.numBArgs > 0 && slot.args.bArgs != nullptr && slot.args.bArgs[0]);
            const int hidSi = (slot.wiring.numOutputs == 2) ? slot.wiring.outputSlotIndices[1] : -1;
            NDArray* hiddenOut =
                (hidSi >= 0 && hidSi < totalOutputSlots_) ? outputSlots_[hidSi] : nullptr;
            if (!wantsHidden || hiddenOut != nullptr) {
              NDArray* in0 = resolveSlotInput(0);
              NDArray* skip = resolveSlotInput(1);
              NDArray* gamma = resolveSlotInput(2);
              NDArray* bias = (slot.wiring.numInputs == 4) ? resolveSlotInput(3) : nullptr;
              const double eps = (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 1e-5f;
              if (in0 != nullptr && skip != nullptr && gamma != nullptr &&
                  !in0->isEmpty() && !skip->isEmpty() && !gamma->isEmpty() &&
                  in0->rankOf() >= 1 && isNativeFloatDt(in0->dataType()) &&
                  skip->dataType() == in0->dataType() && skip->isSameShape(in0) &&
                  isNativeFloatDt(gamma->dataType()) && gamma->rankOf() == 1 &&
                  gamma->sizeAt(0) == in0->sizeAt(-1) &&
                  outArr->dataType() == in0->dataType() && outArr->isSameShape(in0) &&
                  (slot.wiring.numInputs == 3 ||
                   (bias != nullptr && !bias->isEmpty() && bias->dataType() == in0->dataType() &&
                    bias->rankOf() == 1 && bias->sizeAt(0) == in0->sizeAt(-1))) &&
                  (slot.wiring.numOutputs == 1 ||
                   (hiddenOut != nullptr && hiddenOut->dataType() == in0->dataType() &&
                    hiddenOut->isSameShape(in0))) &&
                  eps >= 0.0 && std::isfinite(eps)) {
                sd::ops::helpers::skipRmsNorm(LaunchContext::defaultContext(), in0, skip, gamma, bias,
                                              outArr, hiddenOut, eps);
                outArr->tickWriteHost();
                dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                if (hiddenOut != nullptr) {
                  hiddenOut->tickWriteHost();
                  dirtySlotGenerations_[hidSi] = currentDirtyGeneration_;
                }
                slot.bumpGeneration();
                continue;
              }
            }
          }
#endif
#if !defined(SD_TPU) && NOT_EXCLUDED(OP_onnx_multi_head_attention)
          if (outArr != nullptr && c0 == 'o' && allowDirectCpuDecodeOps &&
              slot.wiring.numInputs >= 7 && slot.args.numIArgs >= 2 && slot.args.iArgs != nullptr &&
              slot.ident.opName == "onnx_multi_head_attention" &&
              (contextPool_[s] == nullptr || contextPool_[s]->engine() == samediff::ENGINE_ANY)) {
            bool extraOutputsEmpty = true;
            for (int o = 1; o < slot.wiring.numOutputs; ++o) {
              const int esi = slot.wiring.outputSlotIndices[o];
              NDArray* eo = (esi >= 0 && esi < totalOutputSlots_) ? outputSlots_[esi] : nullptr;
              if (eo != nullptr && !eo->isEmpty()) {
                extraOutputsEmpty = false;
                break;
              }
            }
            if (extraOutputsEmpty) {
              NDArray* query = resolveSlotInput(0);
              NDArray* key = resolveSlotInput(1);
              NDArray* value = resolveSlotInput(2);
              NDArray* attnBias = resolveSlotInput(3);
              NDArray* pastKey = resolveSlotInput(4);
              NDArray* pastValue = resolveSlotInput(5);
              NDArray* cachePosInput = resolveSlotInput(6);
              NDArray* ropeCosInput = slot.wiring.numInputs > 7 ? resolveSlotInput(7) : nullptr;
              NDArray* ropeSinInput = slot.wiring.numInputs > 8 ? resolveSlotInput(8) : nullptr;
              const bool hasFusedRope =
                  (ropeCosInput != nullptr && !ropeCosInput->isEmpty() && ropeCosInput->rankOf() > 0) ||
                  (ropeSinInput != nullptr && !ropeSinInput->isEmpty() && ropeSinInput->rankOf() > 0);
              if (attnBias != nullptr && (attnBias->isEmpty() || attnBias->rankOf() == 0)) attnBias = nullptr;
              if (!hasFusedRope && query != nullptr && key != nullptr && value != nullptr &&
                  !query->isEmpty() && !key->isEmpty() && !value->isEmpty() && !outArr->isEmpty() &&
                  sd::ops::helpers::onnxMhaPastPresent(pastKey) &&
                  sd::ops::helpers::onnxMhaPastPresent(pastValue) &&
                  sd::ops::helpers::onnxMhaCachePositionUsable(cachePosInput) &&
                  sd::graph::dspBufferConst(cachePosInput) != nullptr &&
                  query->dataType() == DataType::FLOAT32 && key->dataType() == DataType::FLOAT32 &&
                  value->dataType() == DataType::FLOAT32 && pastKey->dataType() == DataType::FLOAT32 &&
                  pastValue->dataType() == DataType::FLOAT32 && outArr->dataType() == DataType::FLOAT32 &&
                  (attnBias == nullptr || attnBias->dataType() == DataType::FLOAT32) &&
                  query->rankOf() == 3 && key->rankOf() == 3 && value->rankOf() == 3 &&
                  pastKey->rankOf() == 4 && pastValue->rankOf() == 4 && outArr->rankOf() == 3 &&
                  query->sizeAt(1) == 1 && key->sizeAt(1) == 1 && value->sizeAt(1) == 1) {
                LongType hostPosition = 0;
                if (sd::readHostActualScalarAsLong(cachePosInput, &hostPosition)) {
                  const sd::ops::helpers::KvWindowPair windows =
                      sd::ops::helpers::describeOnnxMhaKvWindows(key, value, pastKey, pastValue);
                  const LongType numHeads = slot.args.iArgs[0];
                  const LongType batch = query->sizeAt(0);
                  const LongType hidden = query->sizeAt(2);
                  if (windows.key.admits(hostPosition) && windows.value.admits(hostPosition) &&
                      numHeads > 0 && hidden > 0 && hidden % numHeads == 0 &&
                      key->sizeAt(0) == batch && value->sizeAt(0) == batch) {
                    const LongType headDim = hidden / numHeads;
                    const LongType kvHidden = key->sizeAt(2);
                    if (headDim > 0 && kvHidden > 0 && kvHidden % headDim == 0) {
                      const LongType numKvHeads = kvHidden / headDim;
                      if (numKvHeads > 0 && numHeads % numKvHeads == 0 && value->sizeAt(2) % numKvHeads == 0) {
                        const LongType valueDim = value->sizeAt(2) / numKvHeads;
                        double scale = (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 0.0;
                        if (scale <= 0.0) {
                          scale = 1.0 / std::sqrt(static_cast<double>(headDim));
                        }
                        if (sd::detail::tryCpuOnnxMhaInPlaceDecode(query, key, value, pastKey, pastValue, outArr,
                                                                   attnBias, &hostPosition, numHeads, numKvHeads,
                                                                   headDim, valueDim, scale)) {
                          outArr->tickWriteHost();
                          pastKey->tickWriteHost();
                          pastValue->tickWriteHost();
                          dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                          const int pkSrc = slot.wiring.inputSourceIndices[4];
                          if (pkSrc >= 0 && pkSrc < totalOutputSlots_) {
                            dirtySlotGenerations_[pkSrc] = currentDirtyGeneration_;
                          }
                          const int pvSrc = slot.wiring.inputSourceIndices[5];
                          if (pvSrc >= 0 && pvSrc < totalOutputSlots_) {
                            dirtySlotGenerations_[pvSrc] = currentDirtyGeneration_;
                          }
                          slot.bumpGeneration();
                          continue;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
#endif
        }
#if NOT_EXCLUDED(OP_causal_conv1d_with_prefix) || NOT_EXCLUDED(OP_gated_delta_rule_with_prefix)
        if (allowMetadataBypass && !slot.hasDynamicOutputSize() && !slot.frozenConstantSlot() &&
            !slot.isListOp() && !slot.isIdentityOp() && !slot.fusedChain.isFusedChainHead &&
            !slot.fusedChain.isFusedChainTail && slot.flags.ltEpilogueType == 0 &&
            slot.cf.controlFlowType == CF_NONE && slot.wiring.numOutputs == 3 &&
            !slot.ident.opName.empty()) {
          auto resolveSlotInput3 = [&](int inputOrdinal) -> NDArray* {
            const int src = slot.wiring.inputSourceIndices[inputOrdinal];
            return (src < 0)
                ? ((-(src + 1) < numExt) ? externalArrays[-(src + 1)] : nullptr)
                : ((src < totalOutputSlots_) ? outputSlots_[src] : nullptr);
          };
          auto isNativeFloatDt3 = [](DataType dt) -> bool {
            return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16 ||
                   dt == DataType::DOUBLE;
          };
          const int outSi0 = slot.wiring.outputSlotIndices[0];
          const int outSi1 = slot.wiring.outputSlotIndices[1];
          const int outSi2 = slot.wiring.outputSlotIndices[2];
          NDArray* out0 = (outSi0 >= 0 && outSi0 < totalOutputSlots_) ? outputSlots_[outSi0] : nullptr;
          NDArray* out1 = (outSi1 >= 0 && outSi1 < totalOutputSlots_) ? outputSlots_[outSi1] : nullptr;
          NDArray* out2 = (outSi2 >= 0 && outSi2 < totalOutputSlots_) ? outputSlots_[outSi2] : nullptr;
          if (out0 != nullptr && out1 != nullptr && out2 != nullptr) {
#if NOT_EXCLUDED(OP_causal_conv1d_with_prefix)
            if (slot.ident.opName == "causal_conv1d_with_prefix" && slot.wiring.numInputs >= 3 &&
                slot.wiring.numInputs <= 5) {
              NDArray* x = resolveSlotInput3(0);
              NDArray* w = resolveSlotInput3(1);
              NDArray* bias = nullptr;
              NDArray* stateIn = nullptr;
              NDArray* actualLen = nullptr;
              bool inputsOk = (x != nullptr && w != nullptr && !x->isEmpty() && !w->isEmpty() &&
                               x->rankOf() == 3 && w->rankOf() == 2 &&
                               isNativeFloatDt3(x->dataType()) && isNativeFloatDt3(w->dataType()));
              for (int k = 2; inputsOk && k < slot.wiring.numInputs; ++k) {
                NDArray* ink = resolveSlotInput3(k);
                if (ink == nullptr || ink->isEmpty()) { inputsOk = false; break; }
                const int rk = ink->rankOf();
                if (rk == 0) {
                  if (actualLen != nullptr) { inputsOk = false; break; }
                  actualLen = ink;
                } else if (rk == 1) {
                  if (bias != nullptr) { inputsOk = false; break; }
                  bias = ink;
                } else if (rk >= 2) {
                  if (stateIn != nullptr) { inputsOk = false; break; }
                  stateIn = ink;
                } else {
                  inputsOk = false;
                  break;
                }
              }
              if (inputsOk && actualLen != nullptr && actualLen->dataType() == DataType::INT64 &&
                  actualLen->buffer() != nullptr &&
                  (bias == nullptr || (bias->dataType() == x->dataType() && bias->sizeAt(0) == x->sizeAt(2))) &&
                  (stateIn == nullptr || isNativeFloatDt3(stateIn->dataType()))) {
                const DataType stateDt = stateIn != nullptr ? stateIn->dataType() : x->dataType();
                const LongType L = x->sizeAt(1);
                const LongType rawLen = *actualLen->bufferAsT<LongType>();
                const LongType effLen = rawLen < 0 ? 0 : (rawLen > L ? L : rawLen);
                // Safe to skip prezeroSegmentOutputs iff every slot of prefixOut is overwritten (effLen >= W).
                const bool prefixElided = kernelspec::elidedOutputPlaceholder(out2);
                const bool out0DtOk =
                    (out0->dataType() == x->dataType()) ||
                    (out0->dataType() == DataType::FLOAT32 &&
                     (x->dataType() == DataType::HALF || x->dataType() == DataType::BFLOAT16));
                if ((prefixElided || effLen >= out2->sizeAt(0)) &&
                    out0DtOk && out0->isSameShape(x) &&
                    out1->dataType() == stateDt && out1->rankOf() == 3 &&
                    (prefixElided ||
                     (out2->dataType() == stateDt && out2->rankOf() == 4 &&
                      out2->sizeAt(1) == x->sizeAt(0) && out2->sizeAt(2) == x->sizeAt(2) &&
                      out2->sizeAt(3) == out1->sizeAt(2)))) {
                  const int activation =
                      (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr && slot.args.iArgs[0] == 1) ? 1 : 0;
                  const int wFormat =
                      (slot.args.numIArgs > 1 && slot.args.iArgs != nullptr && slot.args.iArgs[1] != 0) ? 1 : 0;
                  sd::ops::helpers::causalConv1dWithPrefix(LaunchContext::defaultContext(), x, w, bias, stateIn,
                                                           actualLen, out0, out1, prefixElided ? nullptr : out2,
                                                           activation, wFormat);
                  out0->tickWriteHost();
                  out1->tickWriteHost();
                  if (!prefixElided) out2->tickWriteHost();
                  dirtySlotGenerations_[outSi0] = currentDirtyGeneration_;
                  dirtySlotGenerations_[outSi1] = currentDirtyGeneration_;
                  if (!prefixElided) dirtySlotGenerations_[outSi2] = currentDirtyGeneration_;
                  slot.bumpGeneration();
                  continue;
                }
              }
            }
#endif
#if NOT_EXCLUDED(OP_gated_delta_rule_with_prefix)
            if (!slot.needsPrezero() && slot.ident.opName == "gated_delta_rule_with_prefix" &&
                slot.wiring.numInputs >= 6 && slot.wiring.numInputs <= 8 &&
                (slot.args.numIArgs <= 1 || slot.args.iArgs == nullptr || slot.args.iArgs[1] == 0) &&
                (slot.args.numIArgs <= 2 || slot.args.iArgs == nullptr || slot.args.iArgs[2] == 0)) {
              NDArray* Q = resolveSlotInput3(0);
              NDArray* K = resolveSlotInput3(1);
              NDArray* V = resolveSlotInput3(2);
              NDArray* beta = resolveSlotInput3(3);
              NDArray* gate = resolveSlotInput3(4);
              const bool hasCommitFlag =
                  (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr && slot.args.iArgs[0] == 1);
              const int stateInputsEnd = hasCommitFlag ? (slot.wiring.numInputs - 1) : slot.wiring.numInputs;
              NDArray* commitFlag = hasCommitFlag ? resolveSlotInput3(slot.wiring.numInputs - 1) : nullptr;
              NDArray* stateIn = nullptr;
              NDArray* actualLen = nullptr;
              bool inputsOk = (Q != nullptr && K != nullptr && V != nullptr && beta != nullptr && gate != nullptr &&
                               !Q->isEmpty() && !K->isEmpty() && !V->isEmpty() && !beta->isEmpty() && !gate->isEmpty());
              for (int k = 5; inputsOk && k < stateInputsEnd; ++k) {
                NDArray* ink = resolveSlotInput3(k);
                if (ink == nullptr || ink->isEmpty()) { inputsOk = false; break; }
                if (ink->rankOf() == 0) {
                  if (actualLen != nullptr) { inputsOk = false; break; }
                  actualLen = ink;
                } else {
                  if (stateIn != nullptr) { inputsOk = false; break; }
                  stateIn = ink;
                }
              }
              if (inputsOk && actualLen != nullptr && actualLen->dataType() == DataType::INT64 &&
                  (!hasCommitFlag || (commitFlag != nullptr && stateIn != nullptr &&
                                      commitFlag->rankOf() == 0 && commitFlag->dataType() == DataType::INT32))) {
                const DataType dt = Q->dataType();
                const bool prefixElided = kernelspec::elidedOutputPlaceholder(out2);
                if (isNativeFloatDt3(dt) && K->dataType() == dt && V->dataType() == dt &&
                    beta->dataType() == dt && gate->dataType() == dt &&
                    (stateIn == nullptr || stateIn->dataType() == dt) &&
                    out0->dataType() == dt && out1->dataType() == dt &&
                    (prefixElided || out2->dataType() == dt) &&
                    Q->rankOf() == 4 && V->rankOf() == 4 && K->isSameShape(Q) &&
                    V->sizeAt(0) == Q->sizeAt(0) && V->sizeAt(1) == Q->sizeAt(1) &&
                    Q->sizeAt(2) > 0 && V->sizeAt(2) % Q->sizeAt(2) == 0 &&
                    beta->rankOf() == 3 && gate->rankOf() == 3 &&
                    beta->sizeAt(2) == V->sizeAt(2) && gate->sizeAt(2) == V->sizeAt(2) &&
                    (stateIn == nullptr ||
                     (stateIn->rankOf() == 4 && stateIn->sizeAt(0) == Q->sizeAt(0) &&
                      stateIn->sizeAt(1) == V->sizeAt(2) && stateIn->sizeAt(2) == Q->sizeAt(3) &&
                      stateIn->sizeAt(3) == V->sizeAt(3))) &&
                    (prefixElided ||
                     (out2->rankOf() == 5 && out2->sizeAt(1) == Q->sizeAt(0) && out2->sizeAt(2) == V->sizeAt(2) &&
                      out2->sizeAt(3) == Q->sizeAt(3) && out2->sizeAt(4) == V->sizeAt(3)))) {
                  sd::ops::helpers::gatedDeltaRuleWithPrefix(LaunchContext::defaultContext(), Q, K, V, beta, gate,
                                                             stateIn, actualLen, out0, out1,
                                                             prefixElided ? nullptr : out2, commitFlag);
                  out0->tickWriteHost();
                  out1->tickWriteHost();
                  if (!prefixElided) out2->tickWriteHost();
                  dirtySlotGenerations_[outSi0] = currentDirtyGeneration_;
                  dirtySlotGenerations_[outSi1] = currentDirtyGeneration_;
                  if (!prefixElided) dirtySlotGenerations_[outSi2] = currentDirtyGeneration_;
                  slot.bumpGeneration();
                  continue;
                }
              }
            }
#endif
          }
        }
#endif

        const bool slotEligibleBase =
            !slot.flags.isDynamicShape && !slot.hasDynamicOutputSize() &&
            !slot.frozenConstantSlot() && !slot.isListOp() && !slot.isIdentityOp() &&
            !slot.fusedChain.isFusedChainHead &&
            !slot.fusedChain.isFusedChainTail && slot.flags.ltEpilogueType == 0 &&
            slot.cf.controlFlowType == CF_NONE;
        if (slotEligibleBase && !slot.hasValueDependentShape() && slot.slotPhase.isSealed()) {
          if (slot.needsPrezero()) {
            GraphSegment zeroSeg;
            zeroSeg.def.startSlot = s;
            zeroSeg.def.endSlot = s;
            prezeroSegmentOutputs(zeroSeg, stream);
          }
          Status fastSt = executeSlotGapFast(s, externalArrays, numExt);
          if (fastSt != Status::OK) return fastSt;
          continue;
        }
        // Non-eligible slot: run full executeSegmentSlotBySlot for just this slot
        if (nativeStart == nativeEnd) {
          allFastHandled = false;
          break;
        }
        auto subKey = nativeRangeKey(s, s);
        auto& subSeg = nativeRangeSegments_[subKey];
        if (subSeg.exec.executionCount == 0) {
          subSeg.def.startSlot = s;
          subSeg.def.endSlot = s;
          subSeg.def.isCapturable = slot.isCapturable();
          subSeg.def.isFunctionalReplayEligible = slot.isFunctionalReplayable() && !hasControlFlow_;
          subSeg.exec.executionCount = 1;
        }
        Status subSt = executeSegmentSlotBySlot(subSeg, externalArrays, numExt, stream);
        if (subSt != Status::OK) return subSt;
      }
      if (allFastHandled) return Status::OK;
    }
#endif
    auto key = nativeRangeKey(nativeStart, nativeEnd);
    auto& nativeSeg = nativeRangeSegments_[key];
    if (nativeSeg.exec.executionCount == 0) {
      nativeSeg.def.startSlot = nativeStart;
      nativeSeg.def.endSlot   = nativeEnd;
      bool capturable = true;
      bool functionalReplayable = true;
      for (int s = nativeStart; s <= nativeEnd; s++) {
        if (!slots_[s].isCapturable()) capturable = false;
        if (!slots_[s].isFunctionalReplayable()) functionalReplayable = false;
      }
      nativeSeg.def.isCapturable = capturable;
      // The functional recorder re-executes each slot live, so host-readback
      // slots keep it; only device capture excludes them.
      nativeSeg.def.isFunctionalReplayEligible = functionalReplayable && !hasControlFlow_;
      nativeSeg.exec.executionCount = 1;
    }

    FunctionalReplayHandle* functionalHandle = nullptr;
    if (nativeSeg.def.isFunctionalReplayEligible && !hasControlFlow_ &&
        !(nativeSeg.exec.replayHandle != nullptr && nativeSeg.exec.replayHandle->isReady())) {
      functionalHandle =
          dynamic_cast<FunctionalReplayHandle*>(nativeSeg.exec.replayHandle.get());
      if (functionalHandle == nullptr) {
        nativeSeg.exec.replayHandle = GraphReplayFactory::createFunctional();
        functionalHandle =
            dynamic_cast<FunctionalReplayHandle*>(nativeSeg.exec.replayHandle.get());
      }
      if (functionalHandle == nullptr) {
        DSP_DIAG(EXECUTE,
                 "%s NativeSlotExecutor: functional recorder unavailable for range [%d-%d]",
                 backendName, nativeStart, nativeEnd);
        nativeSeg.exec.replayHandle.reset();
        return Status::BAD_GRAPH;
      }
      if (!functionalHandle->hasReplayProgram()) {
        if (functionalHandle->getState() != ReplayState::EMPTY) {
          functionalHandle->abortCapture();
        }
        if (!functionalHandle->beginCapture(nullptr)) {
          DSP_DIAG(EXECUTE,
                   "%s NativeSlotExecutor: failed to begin functional capture for range [%d-%d]",
                   backendName, nativeStart, nativeEnd);
          nativeSeg.exec.replayHandle.reset();
          return Status::BAD_GRAPH;
        }
        DSP_DIAG(EXECUTE,
                 "%s NativeSlotExecutor: began functional capture for range [%d-%d]",
                 backendName, nativeStart, nativeEnd);
      }
    }

    Status status = Status::OK;
    try {
      status = executeSegmentSlotBySlot(
          nativeSeg, externalArrays, numExt, stream);
    } catch (...) {
      if (functionalHandle != nullptr &&
          functionalHandle->getState() == ReplayState::CAPTURING) {
        functionalHandle->abortCapture();
      }
      nativeSeg.exec.replayHandle.reset();
      throw;
    }

    if (status != Status::OK) {
      if (functionalHandle != nullptr &&
          functionalHandle->getState() == ReplayState::CAPTURING) {
        functionalHandle->abortCapture();
      }
      nativeSeg.exec.replayHandle.reset();
      return status;
    }

    if (functionalHandle != nullptr &&
        functionalHandle->getState() == ReplayState::CAPTURING) {
      if (!functionalHandle->endCapture(nullptr) ||
          !functionalHandle->finalize()) {
        functionalHandle->abortCapture();
        nativeSeg.exec.replayHandle.reset();
        DSP_DIAG(EXECUTE,
                 "%s NativeSlotExecutor: failed to finalize functional capture for range [%d-%d]",
                 backendName, nativeStart, nativeEnd);
        return Status::BAD_GRAPH;
      }
      DSP_DIAG(EXECUTE,
               "%s NativeSlotExecutor: functional capture finalized for range [%d-%d] commands=%d",
               backendName, nativeStart, nativeEnd,
               functionalHandle->getRecordedOpCount());
    }
    return status;
  };

  // Mixed lowered/native execution is a GraphBackend capability. The plan
  // offers the callback through the common interface and never inspects the
  // concrete implementation.
  backend->setNativeSlotExecutor(nativeSlotCallback);
#endif

  // ADR-0145 runtime guards, the one authority for every backend on every
  // build. This function is the dispatch path that every GRAPH_BACKEND
  // segment's compiled backend->executeSegment() call goes through. Callers:
  //   - executeSegmentWithGraphBackend (this file);
  //   - the CPU frozen fast path (cpu/NativeDynamicShapePlan_cuda_stubs.cpp).
  // Backends checked here:
  //   - CPU: CPU-MLIR, Hexagon, MLX, OpenVINO, oneDNN, ACL, NNAPI and TPU.
  //     None of them has a capture/replay lane that could skip this point.
  //   - Triton/NVRTC/PTX eager dispatch. This includes data-dependent-extent
  //     segments (ADR-0144), which never enter CUDA-graph replay.
  // The replay lanes (compositeReplay, replayMonolithicGraph) call the same
  // check themselves, because a replay never re-enters executeSegment.
  // It checks three families against this call's own values:
  //   - gather/scatter checkIndices guards (and segment ids) whose operand is
  //     an EXTERNAL_INPUT or a FROZEN_CONSTANT;
  //   - the KV in-place attention ops' cache position, held to the writers'
  //     whole-window rule;
  //   - matrix_band_part tensor-bound guards.
  // A host-actual violation returns BAD_PARAMS, through the launch context's
  // error reference, before the compiled kernel runs. A device-resident
  // operand is not read on the host: the consuming kernel's device record
  // reports it. externalArrays is this call's own raw parameter; the check
  // makes no coherence call, so it introduces no sync. The three slot lists
  // are empty for almost every segment, so the common case costs nothing.
  {
    const Status guardStatus =
        checkExternalInputRuntimeGuardsForReplay(seg, externalArrays, numExt);
    if (guardStatus != Status::OK) return DspExecutionResult(guardStatus);
  }

  // A backend admitted over a range containing a data-dependent output extent
  // (where_np/NonZero-style ops, see ADR-0144) reports the real shape back
  // through DynamicOutputResizer instead of the plan pre-sizing the slot.
  // Every other segment/backend is unaffected: the resizer is only
  // constructed when the resolved policy opts in, and the plain
  // request-based overload (unchanged) still runs otherwise.
  Status status;
#if HAVE_OPENVINO && !defined(SD_CUDA) && !defined(SD_VULKAN)
  struct OpenVinoVarFlagsGuard {
    const std::vector<bool>* prev = nullptr;
    explicit OpenVinoVarFlagsGuard(const std::vector<bool>* flags)
        : prev(OpenVinoGraphBackend::setCurrentPlanExternalVariableFlags(flags)) {}
    ~OpenVinoVarFlagsGuard() {
      OpenVinoGraphBackend::setCurrentPlanExternalVariableFlags(prev);
    }
  } openVinoVarFlagsGuard(&externalInputIsVariable_);
#endif
  if (seg.resolvedGraphBackendPolicy.supportsDataDependentExtents) {
    PlanDynamicOutputResizer dynamicOutputResizer(this);
#if defined(SD_CUDA) && HAVE_TRITON
    // ADR-0144 widened Triton admission to data-dependent-extent segments
    // (TritonGraphBackend::planningPolicy().supportsDataDependentExtents).
    // This call reaches TritonGraphBackend::executeSegment() directly,
    // bypassing segDispatchCaptureOrDirect -- the only OTHER place that
    // installs TritonGraphBackend's thread-local orderedRangeExecutor_
    // (NativeDynamicShapePlan_gpubackend.cu). Without installing it here
    // too, any native gap between/after this segment's compiled Triton
    // sub-kernels fails closed with "ordered range executor is missing"
    // (status 50) even though this backend was admitted to run this exact
    // range -- an admission/build mismatch, not a real runtime condition
    // (CompactionKernelStagesParityTest: where/where_np/unique/counts/
    // nanCounts/listdiff, every form with a data-dependent output). Install
    // the SAME executor buildTritonOrderedRangeExecutor() constructs for
    // the capture/direct dispatch path, so admission and build can never
    // drift apart again. Installing it unconditionally here (not gated on
    // `backend` actually being TritonGraphBackend) is safe: the thread-local
    // lives on TritonGraphBackend and no other backend's executeSegment()
    // ever reads it; a non-Triton backend's call below just leaves it
    // unused and the guard clears it again on scope exit.
    struct DdTritonOrderedRangeGuard {
      bool active = false;
      ~DdTritonOrderedRangeGuard() {
        if (active) TritonGraphBackend::clearOrderedRangeExecutor();
      }
    } ddTritonOrderedRangeGuard;
    TritonGraphBackend::setOrderedRangeExecutor(
        buildTritonOrderedRangeExecutor(seg, externalArrays, numExt, stream));
    ddTritonOrderedRangeGuard.active = true;
#endif
    status = backend->executeSegment(
        request, seg, slots_, externalArrays, numExt, outputSlots_,
        totalOutputSlots_, stream, &dynamicOutputResizer);
  } else {
    status = backend->executeSegment(
        request, seg, slots_, externalArrays, numExt, outputSlots_,
        totalOutputSlots_, stream);
  }
  // GraphBackend contract: BAD_GRAPH is a pre-execution rejection. Any status
  // after work starts must be reported as a non-BAD_GRAPH failure so the
  // resolver never retries after partial execution.
  const bool executionStarted = nativeExecutionStarted || status != Status::BAD_GRAPH;

#if !defined(SD_VULKAN)
  backend->clearNativeSlotExecutor();
#endif

  DSP_DIAG(EXECUTE, "POST-EXECUTE: seg[%d-%d] backend=%s status=%s (%d)",
           seg.def.startSlot, seg.def.endSlot, backendName,
           statusName_seg(status), static_cast<int>(status));

  DSP_DIAG(EXECUTE, "executeSegmentWithSpecificBackend: exec%d seg[%d-%d]: backend=%s status=%s (%d)",
            seg.exec.executionCount, seg.def.startSlot, seg.def.endSlot, backendName,
            statusName_seg(status), static_cast<int>(status));

  if (status != Status::OK && status != Status::BAD_GRAPH) {
    recordFailureDetailIfMissing(
        status,
        std::string("graph backend ") + backendName + " returned " +
            statusName_seg(status) + " (" +
            std::to_string(static_cast<int>(status)) + ") after starting segment [" +
            std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "] in phase " +
            seg.exec.displayPhaseName() +
            "; the backend did not publish a lower-level failure detail");
  }

  if (status == Status::OK) {
#if (defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_TPU)) || defined(SD_VULKAN)
    SegmentTopologyCacheEntry& segTopo = getSegmentTopologyCacheEntry(
        this, seg, slots_, numSlots_, totalOutputSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    segTopo.driftConsecutiveUnreplayed = 0;
    segTopo.driftWaitingForRepeat = false;
    segTopo.driftPendingShapeKey = 0;
#endif
    // Publish backend identity on every successful path, including a sticky
    // backend selected by the outer cascade. A direct graph backend's compiled
    // artifact is its steady-state executable; it reaches SEALED without being
    // mislabeled as, or wrapped in, a platform replay handle.
    seg.setResolvedGraphBackend(backend, request);
    recordBackendExecution(seg);
    // ADR-0141: a sealed segment never binds a written input that partially overlaps one of its outputs.
    if (!seg.exec.segPhase.isSealed())
      sd::graph::requireSegmentWrittenInputsDisjoint(slots_, seg.def.startSlot, seg.def.endSlot, externalArrays, numExt,
                                                     outputSlots_, totalOutputSlots_, "post-execute seal");
    if (seg.resolvedGraphBackendPolicy.artifactKind ==
            GraphBackendArtifactKind::DIRECT_COMPILED &&
        seg.compiledGraphBackendArtifactOwner == backend &&
        seg.compiledGraphBackendArtifactShapeKey == segShapeKey &&
        seg.compiledGraphBackendArtifact && !seg.exec.segPhase.isSealed()) {
      SegmentLifecycle::markDirectGraphBackendCompiled(
          seg.exec, backendName, segShapeKey,
          seg.def.startSlot, seg.def.endSlot);
    } else if (seg.resolvedGraphBackendPolicy.artifactKind ==
                   GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE &&
               seg.exec.replayHandle && seg.exec.replayHandle->isReady() &&
               !seg.exec.segPhase.isSealed()) {
      SegmentLifecycle::markBackendReplayHandleSealed(
          seg.exec, backendName, segShapeKey,
          seg.def.startSlot, seg.def.endSlot);
    } else if ((seg.resolvedGraphBackendPolicy.artifactKind ==
                    GraphBackendArtifactKind::PLATFORM_REPLAY_REQUIRED ||
                seg.resolvedGraphBackendPolicy.artifactKind ==
                    GraphBackendArtifactKind::UNSPECIFIED) &&
               (seg.exec.segPhase.needsWarmup() || seg.exec.segPhase.needsCompile())) {
      // The backend's compiled artifact just executed, so the segment is past
      // compile whichever path produced the artifact (this call's lowering or
      // the plan's outer precompile, which lowers without touching the
      // lifecycle). An artifact of these kinds never seals here: CAPTURING is
      // its compiled steady state until a platform capture commits one
      // (segmentIsCompiledSteadyState), the same transition the
      // warmup-committed branch above publishes. A range the platform never
      // captures (a data-dependent extent, ADR-0144) executes here on every
      // call, so without this it stayed in BUILDING:WARMUP with no
      // compiledByBackend: its own audit could not attest the backend that
      // ran it.
      if (seg.exec.segPhase.needsWarmup()) SegmentLifecycle::markWarmupDone(seg.exec);
      SegmentLifecycle::markCompiled(seg.exec, backendName, segShapeKey);
    }
    // Cache the shape key only after successful compile+execute so the cascade
    // doesn't skip compilation for the next backend when the current one fails.
    if (!planLifecycle_.isSlotBySlot()) {
      seg.exec.cachedShapeKey = segShapeKey;
    }
    seg.exec.executionCount++;
    if (seg.exec.outcome == SegmentExecOutcome::GRAPH_REPLAY) {
      totalGraphReplays_++;
    } else if (seg.exec.outcome == SegmentExecOutcome::DIRECT_COMPILED &&
               dsp::segmentHasReadyDirectArtifact(seg)) {
      // A direct-compiled GraphBackend artifact (OneDnn/OpenVino on CPU, for
      // example) has no platform replay handle, but every call here already
      // dispatched through the backend's compiled artifact instead of falling
      // back to slot-by-slot execution — the same role GRAPH_REPLAY plays for
      // a replay-handle backend. Count it so totalGraphReplays_ (and
      // DspPlanAssertions.assertTotalGraphReplaysAtLeast) reflect "skipped
      // slot-by-slot dispatch" for every GraphBackend artifact kind, matching
      // the EMULATED_REPLAY path below, which increments this same counter
      // for its own sealed steady state.
      totalGraphReplays_++;
    }

    // ── Segment boundary validation (warmup only, backend path) ──────────
    if (executeCount_ < 4 &&
        seg.resolvedGraphBackendPolicy.materializesAllFrameworkSlots) {
      char segErr[512] = {};
      int segInvalid = validateSlotRange(
          slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
          outputSlots_, totalOutputSlots_,
          executeCount_, planLifecycle_.toLegacyCode(),
          segErr, sizeof(segErr),
          hasControlFlow_ ? slotIsDead_ : nullptr, hasControlFlow_ ? slotIsDeadSize_ : 0);
      if (segInvalid > 0) {
        DSP_THROW(MEMORY,
                 "SEGMENT_BOUNDARY_INVALID: %d invalid array(s) at end of seg[%d-%d] "
                 "(backend=%s, segExecCount=%d): %s",
                 segInvalid, seg.def.startSlot, seg.def.endSlot,
                 backendName, seg.exec.executionCount, segErr);
      }
    } else if (executeCount_ < 4) {
      DSP_DIAG(VERIFY,
               "SEGMENT_BOUNDARY_VALIDATION: backend=%s seg[%d-%d] owns "
               "validation of materialized boundary tensors",
               backendName, seg.def.startSlot, seg.def.endSlot);
    }
    recordSegmentBoundaryOpSanity(
        backendName, seg, slots_, numSlots_, outputSlots_, totalOutputSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_, diagnosticExecuteCount());
  }

  return DspExecutionResult(status, executionStarted, false);
}

// ─── Native range segment invalidation ───────────────────────────────────────
//
// When an outer segment is invalidated via invalidateForRebuild, any
// nativeRangeSegments_ entries whose slot range falls within that segment must
// also be cleared.  Otherwise the FunctionalReplayHandle captured by the
// NativeSlotExecutor lambda holds executable slot indices recorded against the
// OLD slot array state and will be replayed with stale data on the next token.
//
// This function is called from DspSegmentLifecycle::invalidateForRebuild.

void NativeDynamicShapePlan::clearNativeRangeSegmentsForSlotRange(int startSlot, int endSlot) {
  if (nativeRangeSegments_.empty()) return;
  // Collect keys to erase (can't modify map while iterating it).
  std::vector<uint64_t> toErase;
  for (auto& kv : nativeRangeSegments_) {
    int nStart = static_cast<int>(kv.first >> 32);
    int nEnd   = static_cast<int>(kv.first & 0xFFFFFFFFu);
    // Overlap: native range is inside or spans the outer segment range.
    if (nStart <= endSlot && nEnd >= startSlot) {
      // Release the replay handle before erasing so resources are freed.
      platformCleanupSegmentForRebuild(kv.second);
      toErase.push_back(kv.first);
    }
  }
  for (auto key : toErase) {
    nativeRangeSegments_.erase(key);
  }
  if (!toErase.empty()) {
    DSP_DIAG(EXECUTE,
             "clearNativeRangeSegmentsForSlotRange: cleared %d native range entry(s) "
             "for seg[%d-%d]",
             static_cast<int>(toErase.size()), startSlot, endSlot);
  }
}

// ─── Segment execution: slot-by-slot ─────────────────────────────────────────

// ─── Control flow helpers ────────────────────────────────────────────────────

namespace {

// Resolve an input for a control flow slot
inline NDArray* resolveCfInput(NativeSlot& slot, int inputIdx,
                               NDArray** outputSlots, int totalOutputSlots,
                               NDArray** externalInputs, int numExt) {
  if (inputIdx < 0 || inputIdx >= slot.wiring.numInputs) return nullptr;
  int srcIdx = slot.wiring.inputSourceIndices[inputIdx];
  return planSourceArray(srcIdx, externalInputs, numExt, outputSlots, totalOutputSlots);
}

// Check if any input from an output slot is dead.
// In TF-style control flow, if ANY input comes from a dead Switch branch,
// the op is on that dead branch and must be skipped entirely.
// External inputs (srcIdx < 0) don't participate in dead propagation.
inline bool anyInputDead(NativeSlot& slot, bool* slotIsDead, int slotIsDeadSize) {
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    int srcIdx = slot.wiring.inputSourceIndices[i];
    if (srcIdx >= 0 && srcIdx < slotIsDeadSize && slotIsDead[srcIdx]) {
      return true;
    }
  }
  return false;
}

// Mark all outputs of a slot as dead
inline void markOutputsDead(NativeSlot& slot, bool* slotIsDead, int slotIsDeadSize) {
  for (int i = 0; i < slot.wiring.numOutputs; i++) {
    int si = slot.wiring.outputSlotIndices[i];
    if (si >= 0 && si < slotIsDeadSize) slotIsDead[si] = true;
  }
}

// Forward input[0] to all outputs (identity operation for Enter/Exit/LoopCond/NextIteration)
inline void forwardInput(NativeDynamicShapePlan* plan, NativeSlot& slot, NDArray** outputSlots,
                         int totalOutputSlots, NDArray** externalInputs, int numExt,
                         const char* tag) {
  NDArray* input = resolveCfInput(slot, 0, outputSlots, totalOutputSlots, externalInputs, numExt);
  for (int i = 0; i < slot.wiring.numOutputs; i++) {
    int si = slot.wiring.outputSlotIndices[i];
    if (si >= 0 && si < totalOutputSlots) {
      plan->writeOutputSlot(si, input, tag);
    }
  }
}

// Verify helper: log control flow slot output mutations
inline void verifyCfSlotWrite(int stepIdx, const char* cfType, const char* opName,
                               NDArray** outputSlots, int* outputSlotIndices,
                               int numOutputs, int totalOutputSlots) {
  if (!Environment::getInstance().tritonVerifyKernels()) return;
  for (int i = 0; i < numOutputs; i++) {
    int si = outputSlotIndices[i];
    if (si < 0 || si >= totalOutputSlots) continue;
    NDArray* out = outputSlots[si];
    if (out == nullptr) {
      DSP_DIAG(VERIFY, "SLOT_WRITE slot=%d tag=CF_FORWARD cf=%s op=%s (nullptr/dead)", si, cfType, opName);
    } else {
      DSP_DIAG(VERIFY, "SLOT_WRITE slot=%d tag=CF_FORWARD cf=%s op=%s dtype=%s len=%lld addr=%p",
                si, cfType, opName,
                DataTypeUtils::asString(out->dataType()).c_str(),
                (long long)out->lengthOf(), DSP_BUF(out));
    }
  }
}

}  // namespace

namespace dsp {
struct WarmupAncestorsTable {
  const NativeDynamicShapePlan* plan = nullptr;
  int numSlots = 0;
  int wordsPerSlot = 0;
  std::vector<uint64_t> bits;
};
WarmupAncestorsTable* swapActiveWarmupAncestors(WarmupAncestorsTable* next);
}  // namespace dsp

struct WarmupAncestorsScopeGuard {
  dsp::WarmupAncestorsTable table;
  dsp::WarmupAncestorsTable* prev = nullptr;
  bool active = false;

  WarmupAncestorsScopeGuard(const NativeDynamicShapePlan* plan, const NativeSlot* slots, int numSlots,
                            const int* producerStep, int totalOutputSlots, bool enable) {
    if (!enable || plan == nullptr || slots == nullptr || numSlots <= 0 || producerStep == nullptr ||
        totalOutputSlots <= 0) {
      return;
    }
    const int wps = (numSlots + 63) >> 6;
    table.plan = plan;
    table.numSlots = numSlots;
    table.wordsPerSlot = wps;
    table.bits.assign(static_cast<size_t>(numSlots) * static_cast<size_t>(wps), 0ULL);
    for (int step = 0; step < numSlots; ++step) {
      uint64_t* dst = table.bits.data() + static_cast<size_t>(step) * static_cast<size_t>(wps);
      const auto& slot = slots[step];
      for (int i = 0; i < slot.wiring.numInputs; ++i) {
        const int si = slot.wiring.inputSourceIndices[i];
        if (si < 0 || si >= totalOutputSlots) continue;
        const int producer = producerStep[si];
        if (producer < 0) continue;
        if (producer >= step) {
          // Non-topological edge (e.g. loop back-edge): abort fast table and fall back to exact DFS.
          table.bits.clear();
          return;
        }
        const int pWord = producer >> 6;
        dst[pWord] |= (1ULL << (producer & 63));
        const uint64_t* src = table.bits.data() + static_cast<size_t>(producer) * static_cast<size_t>(wps);
        for (int w = 0; w <= pWord; ++w) {
          dst[w] |= src[w];
        }
      }
    }
    prev = dsp::swapActiveWarmupAncestors(&table);
    active = true;
  }

  ~WarmupAncestorsScopeGuard() {
    if (active) dsp::swapActiveWarmupAncestors(prev);
  }
};

Status NativeDynamicShapePlan::executeSegmentSlotBySlot(
    GraphSegment& seg, NDArray** externalArrays, int numExt, void* stream) {
  DSP_REQUIRE_PLAN_PHASE_AT_LEAST(PlanPhase::SLOT_BY_SLOT, "executeSegmentSlotBySlot");
  DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
               "executeSegmentSlotBySlot: ENTER seg[%d-%d] size=%d execCount=%d capturable=%d compilationFailed=%d",
               seg.def.startSlot, seg.def.endSlot, seg.def.endSlot - seg.def.startSlot + 1,
               seg.exec.executionCount, seg.def.isCapturable ? 1 : 0, seg.exec.compilationFailed ? 1 : 0);

  // Corruption scan at segment entry — detect pre-existing corruption from
  // prior segment, writeOutputSlot, or refreshStaleViewWrappers.
  if (sd::Environment::getInstance().isDebug()) {
    char segLabel[256];
    snprintf(segLabel, sizeof(segLabel),
             "SEGMENT_ENTRY_seg%d-%d", seg.def.startSlot, seg.def.endSlot);
    scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
        segLabel, executeCount_);
  }

  // Slot-by-slot execution zeros each slot immediately before that slot runs.
  // Segment-wide prezero is unsafe after freeze-time segment merging: a merged
  // segment can contain hundreds of ops, and zeroing every future output at
  // segment entry can clobber buffers still visible through earlier views.

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  // Dynamic intermediate reclamation nulls outputSlots_[si] and deletes or
  // LIFO-pools uncolored buffers after last use. For capturable EMULATED_REPLAY
  // segments once a replay-capable plan freezes shapes (SHAPES_FROZEN or REPLAYING),
  // cross-segment input/output addresses MUST stay stable so
  // computeSegmentInputAddrKeyPortable + !needsArgRefresh() converge to REPLAYING
  // and REPLAYING segment outputs stay visible. Rather than disabling reclamation
  // globally (which leaks 550+ MB on dynamic non-capturable vocoder segments like
  // Piper), pin cross-segment inputs/outputs of capturable EMULATED_REPLAY segments
  // in CpuReclaimPlanCache while still reclaiming strictly-internal uncolored
  // intermediates and all non-capturable dynamic segment intermediates.
  const bool hasActiveGraphBackends = !getGraphBackendCandidates().empty();
  const bool planTargetsReplay =
      graphExecutionMode_ != GraphExecutionMode::GEM_SLOT_BY_SLOT &&
      graphExecutionMode_ != GraphExecutionMode::GEM_SHAPE_INFERENCE_ONLY;
  const bool pinEmulatedCrossSegForReplay =
      (runtimeCompilationAllowed_ || hasActiveGraphBackends) &&
      planTargetsReplay && planLifecycle_.isInFrozenOrReplayState();
  const bool cpuAllowsDynamicReclaim =
      numLoopRegions_ == 0 &&
      ((graphExecutionMode_ == GraphExecutionMode::GEM_SLOT_BY_SLOT && planLifecycle_.isSlotBySlot()) ||
       (!runtimeCompilationAllowed_ && !hasActiveGraphBackends) ||
       (executeCount_ == 0 && !hasActiveGraphBackends) ||
       (executeCount_ >= 1 && !seg.def.isCapturable) ||
       (!planLifecycle_.isReplaying() && executeCount_ >= 1 &&
        (seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND ||
         seg.exec.compilationFailed)));
  bool reclaimCpuIntermediates = cpuAllowsDynamicReclaim;
  CpuSbsReusePoolGuard cpuSbsReusePoolGuard(reclaimCpuIntermediates);
  CpuReclaimPlanCache* planCachePtr = nullptr;
  CpuExecReclaimState* execStatePtr = nullptr;
  if (reclaimCpuIntermediates) {
    uint64_t segSig = 1469598103934665603ULL;
    for (const auto& sObj : segments_) {
      segSig ^= static_cast<uint64_t>(sObj.def.startSlot);
      segSig *= 1099511628211ULL;
      segSig ^= static_cast<uint64_t>(sObj.def.endSlot);
      segSig *= 1099511628211ULL;
      segSig ^= static_cast<uint64_t>(sObj.def.selectedBackend);
      segSig *= 1099511628211ULL;
    }
    const int planPhaseVal = static_cast<int>(planLifecycle_.phase);
    const int execModeKey =
        (static_cast<int>(graphExecutionMode_) << 2) |
        (runtimeCompilationAllowed_ ? 2 : 0) |
        (hasActiveGraphBackends ? 1 : 0);
    const bool isFirstExec = (executeCount_ == 0);
    auto& cache = tlCpuReclaimPlanCache;
    const GraphSegment* segDataPtr = segments_.empty() ? nullptr : segments_.data();
    const bool cacheHit =
        cache.planPtr == this &&
        cache.slotsPtr == slots_ &&
        cache.numSlots == numSlots_ &&
        cache.totalOutputSlots == totalOutputSlots_ &&
        cache.reqPtr == requestedOutputSlotIndices_ &&
        cache.numReq == numRequestedOutputs_ &&
        cache.segmentsPtr == segDataPtr &&
        cache.numSegments == segments_.size() &&
        cache.segmentsSig == segSig &&
        cache.execMode == execModeKey &&
        cache.isFirstExec == isFirstExec &&
        cache.colorMapApplied == colorMap_.isApplied() &&
        cache.maxAllocCount == maxAllocatedSlots_.size() &&
        cache.frozenConstCount == planPhaseVal;
    if (!cacheHit) {
      cache.planPtr = this;
      cache.slotsPtr = slots_;
      cache.numSlots = numSlots_;
      cache.totalOutputSlots = totalOutputSlots_;
      cache.reqPtr = requestedOutputSlotIndices_;
      cache.numReq = numRequestedOutputs_;
      cache.segmentsPtr = segDataPtr;
      cache.numSegments = segments_.size();
      cache.segmentsSig = segSig;
      cache.execMode = execModeKey;
      cache.isFirstExec = isFirstExec;
      cache.colorMapApplied = colorMap_.isApplied();
      cache.maxAllocCount = maxAllocatedSlots_.size();
      cache.frozenConstCount = planPhaseVal;
      cache.cpuLastUse.assign(totalOutputSlots_, -1);
      cache.slotProducer.assign(totalOutputSlots_, -1);
      cache.slotCtxUserOffsets.assign(static_cast<size_t>(totalOutputSlots_) + 1, 0);
      // When runtime compilation / replay is enabled (non-SLOT_BY_SLOT modes), keep fused-chain
      // head/tail outputs in capturable segments pinned across warmup so REPLAYING introspection
      // never observes null outputs on slots bypassed by executeFusedChain. For non-capturable
      // dynamic segments (e.g. Piper vocoder) or GEM_SLOT_BY_SLOT, recycle dead fused-chain
      // outputs into CpuSbsReusePool to avoid 160+ MB of mmap page-fault churn.
      std::vector<uint8_t> slotInCapturableSeg(static_cast<size_t>(numSlots_), 0);
      for (const auto& otherSeg : segments_) {
        if (!otherSeg.def.isCapturable) continue;
        const int sEnd = std::min(otherSeg.def.endSlot, numSlots_ - 1);
        for (int s = std::max(0, otherSeg.def.startSlot); s <= sEnd; ++s) {
          slotInCapturableSeg[static_cast<size_t>(s)] = 1;
        }
      }
      const bool pinFusedChainForReplay =
          (runtimeCompilationAllowed_ || hasActiveGraphBackends) &&
          graphExecutionMode_ != GraphExecutionMode::GEM_SLOT_BY_SLOT &&
          graphExecutionMode_ != GraphExecutionMode::GEM_SHAPE_INFERENCE_ONLY;
      for (int s = 0; s < numSlots_; ++s) {
        const auto& candidate = slots_[s];
        const int lastUse = (candidate.frozenConstantSlot() ||
                             (pinFusedChainForReplay && slotInCapturableSeg[static_cast<size_t>(s)] &&
                              (candidate.fusedChain.isFusedChainHead ||
                               candidate.fusedChain.isFusedChainTail)))
                                ? numSlots_
                                : s;
        for (int o = 0; o < candidate.wiring.numOutputs; ++o) {
          int si = candidate.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_) {
            if (cache.slotProducer[si] < 0) cache.slotProducer[si] = s;
            cache.cpuLastUse[si] = std::max(cache.cpuLastUse[si], lastUse);
            cache.slotCtxUserOffsets[static_cast<size_t>(si) + 1]++;
          }
        }
        for (int i = 0; i < candidate.wiring.numInputs; ++i) {
          int si = candidate.wiring.inputSourceIndices[i];
          if (si >= 0 && si < totalOutputSlots_) {
            cache.cpuLastUse[si] = std::max(cache.cpuLastUse[si], lastUse);
            cache.slotCtxUserOffsets[static_cast<size_t>(si) + 1]++;
          }
        }
      }
      // Preserve inputs and outputs of compiled GRAPH_BACKEND segments (OpenVINO/oneDNN).
      // Once a replay-capable plan freezes shapes (SHAPES_FROZEN / REPLAYING), also pin
      // cross-segment inputs and cross-segment outputs of capturable EMULATED_REPLAY segments
      // so computeSegmentInputAddrKeyPortable and pointer snapshots stay fixed and converge
      // cleanly to REPLAYING without blocking strictly-internal or dynamic-segment reclamation.
      for (const auto& otherSeg : segments_) {
        if (otherSeg.def.selectedBackend == SelectedBackend::GRAPH_BACKEND) {
          for (int s = otherSeg.def.startSlot; s <= otherSeg.def.endSlot && s < numSlots_; ++s) {
            const auto& c = slots_[s];
            for (int o = 0; o < c.wiring.numOutputs; ++o) {
              const int si = c.wiring.outputSlotIndices[o];
              if (si >= 0 && si < totalOutputSlots_) cache.cpuLastUse[si] = numSlots_;
            }
            for (int i = 0; i < c.wiring.numInputs; ++i) {
              const int si = c.wiring.inputSourceIndices[i];
              if (si >= 0 && si < totalOutputSlots_) cache.cpuLastUse[si] = numSlots_;
            }
          }
        } else if (pinEmulatedCrossSegForReplay &&
                   otherSeg.def.selectedBackend == SelectedBackend::EMULATED_REPLAY &&
                   otherSeg.def.isCapturable) {
          for (int s = otherSeg.def.startSlot; s <= otherSeg.def.endSlot && s < numSlots_; ++s) {
            const auto& c = slots_[s];
            for (int o = 0; o < c.wiring.numOutputs; ++o) {
              const int si = c.wiring.outputSlotIndices[o];
              if (si >= 0 && si < totalOutputSlots_ && cache.cpuLastUse[si] > otherSeg.def.endSlot) {
                cache.cpuLastUse[si] = numSlots_;
              }
            }
            for (int i = 0; i < c.wiring.numInputs; ++i) {
              const int si = c.wiring.inputSourceIndices[i];
              if (si >= 0 && si < totalOutputSlots_) {
                const int prod = cache.slotProducer[si];
                if (prod < otherSeg.def.startSlot || prod > otherSeg.def.endSlot) {
                  cache.cpuLastUse[si] = numSlots_;
                }
              }
            }
          }
        }
      }
      // On Call 1 under GEM_AUTO (before detectFrozenConstants runs), preserve constant-derived
      // slots so phaseFreeze can detect and freeze every constant op cleanly.
      if (isFirstExec && graphExecutionMode_ != GraphExecutionMode::GEM_SLOT_BY_SLOT) {
        std::vector<uint8_t> depVar(static_cast<size_t>(totalOutputSlots_), 0);
        for (int s = 0; s < numSlots_; ++s) {
          const auto& c = slots_[s];
          bool isVar = c.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL) ||
                       c.ident.opName == "randomnormal" || c.ident.opName == "random_normal" ||
                       c.ident.opName == "randomuniform" || c.ident.opName == "random_uniform" ||
                       c.ident.opName == "random_standard_normal";
          for (int i = 0; !isVar && i < c.wiring.numInputs; ++i) {
            const int src = c.wiring.inputSourceIndices[i];
            if (src < 0) {
              const int extIdx = -(src + 1);
              if (externalInputIsVariable_.empty() ||
                  (extIdx < static_cast<int>(externalInputIsVariable_.size()) &&
                   externalInputIsVariable_[static_cast<size_t>(extIdx)])) {
                isVar = true;
              }
            } else if (src < totalOutputSlots_ && depVar[static_cast<size_t>(src)]) {
              isVar = true;
            }
          }
          if (isVar) {
            for (int o = 0; o < c.wiring.numOutputs; ++o) {
              const int si = c.wiring.outputSlotIndices[o];
              if (si >= 0 && si < totalOutputSlots_) depVar[static_cast<size_t>(si)] = 1;
            }
          } else {
            for (int o = 0; o < c.wiring.numOutputs; ++o) {
              const int si = c.wiring.outputSlotIndices[o];
              if (si >= 0 && si < totalOutputSlots_) cache.cpuLastUse[si] = numSlots_;
            }
          }
        }
      }
      for (int si : maxAllocatedSlots_) {
        if (si >= 0 && si < totalOutputSlots_) cache.cpuLastUse[si] = numSlots_;
      }
      if (colorMap_.isApplied()) {
        const int limit = std::min(totalOutputSlots_, colorMap_.totalSlots());
        for (int si = 0; si < limit; ++si) {
          if (colorMap_.colorOf(si) >= 0) cache.cpuLastUse[si] = numSlots_;
        }
      }
      for (int i = 0; i < numRequestedOutputs_; ++i) {
        int si = requestedOutputSlotIndices_[i];
        if (si >= 0 && si < totalOutputSlots_) cache.cpuLastUse[si] = numSlots_;
      }
      for (int si = 0; si < totalOutputSlots_; ++si) {
        cache.slotCtxUserOffsets[static_cast<size_t>(si) + 1] += cache.slotCtxUserOffsets[static_cast<size_t>(si)];
      }
      cache.slotCtxUsers.resize(static_cast<size_t>(cache.slotCtxUserOffsets[static_cast<size_t>(totalOutputSlots_)]));
      std::vector<int> userCursor(cache.slotCtxUserOffsets.begin(), cache.slotCtxUserOffsets.begin() + totalOutputSlots_);
      for (int s = 0; s < numSlots_; ++s) {
        const auto& candidate = slots_[s];
        for (int o = 0; o < candidate.wiring.numOutputs; ++o) {
          int si = candidate.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_) cache.slotCtxUsers[userCursor[si]++] = s;
        }
        for (int i = 0; i < candidate.wiring.numInputs; ++i) {
          int si = candidate.wiring.inputSourceIndices[i];
          if (si >= 0 && si < totalOutputSlots_) cache.slotCtxUsers[userCursor[si]++] = s;
        }
      }
      cache.expiringHead.assign(numSlots_, -1);
      cache.expiringNext.assign(totalOutputSlots_, -1);
      for (int si = 0; si < totalOutputSlots_; ++si) {
        const int lu = cache.cpuLastUse[si];
        if (lu >= 0 && lu < numSlots_) {
          cache.expiringNext[si] = cache.expiringHead[lu];
          cache.expiringHead[lu] = si;
        }
      }
    }
    planCachePtr = &cache;

    auto& execState = tlCpuExecReclaimState;
    if (!execState.initialized || execState.planPtr != this || execState.execCount != executeCount_ ||
        static_cast<int>(execState.slotDynState.size()) != totalOutputSlots_) {
      execState.reset();
      execState.planPtr = this;
      execState.execCount = executeCount_;
      execState.initialized = true;
      execState.pinnedBuffers.reserve(static_cast<size_t>(std::max(0, numExt)) + deferredSlotDeletes_.size() + 256);
      if (externalArrays != nullptr) {
        for (int i = 0; i < numExt; ++i) {
          if (externalArrays[i] != nullptr && externalArrays[i]->dataBuffer() != nullptr) {
            execState.pinnedBuffers.insert(externalArrays[i]->dataBuffer());
          }
        }
      }
      for (NDArray* arr : deferredSlotDeletes_) {
        if (arr != nullptr && arr->dataBuffer() != nullptr) execState.pinnedBuffers.insert(arr->dataBuffer());
      }
      execState.lastDeferredCount = deferredSlotDeletes_.size();
      for (int i = 0; i < untrackedOutputCacheSize_; ++i) {
        NDArray* arr = untrackedOutputCache_ == nullptr ? nullptr : untrackedOutputCache_[i];
        if (arr != nullptr && arr->dataBuffer() != nullptr) execState.pinnedBuffers.insert(arr->dataBuffer());
      }
      execState.slotDynState.assign(totalOutputSlots_, 0);
      execState.slotTrackedBuf.assign(totalOutputSlots_, nullptr);
      execState.liveBufRefCount.reserve(256);
      execState.waitingOnLiveBuf.reserve(64);
      execState.expiredDynamicSlots.reserve(32);
      execState.pendingPostSegmentExpire.reserve(32);
      for (int si = 0; si < totalOutputSlots_; ++si) {
        NDArray* arr = outputSlots_[si];
        if (arr == nullptr) continue;
        const int lu = cache.cpuLastUse[si];
        if (lu >= 0 && lu < numSlots_) {
          execState.markSlotLive(si, arr->dataBuffer(), /*isPostSeg=*/false);
        } else if (arr->dataBuffer() != nullptr) {
          execState.pinnedBuffers.insert(arr->dataBuffer());
        }
      }
      execState.lastReclaimSyncedStep = seg.def.startSlot - 1;
    } else if (seg.def.startSlot - 1 > execState.lastReclaimSyncedStep) {
      // Advance over skipped segments (e.g. allFrozenConstants or GRAPH_BACKEND) without losing tracking.
      execState.lastReclaimSyncedStep = seg.def.startSlot - 1;
    }
    execStatePtr = &execState;
  }
  DSP_DIAG(MEMORY, "CPU_LAST_USE_POLICY: segment=%d-%d enabled=%d mode=%d phase=%s controlFlow=%d deferred=%zu",
           seg.def.startSlot, seg.def.endSlot, reclaimCpuIntermediates ? 1 : 0,
           static_cast<int>(graphExecutionMode_), planLifecycle_.displayName(),
           hasControlFlow_ ? 1 : 0, deferredSlotDeletes_.size());
#endif

  // Reset per-segment allocation counters
  tl_dspAllocBytes = 0; tl_dspFreeBytes = 0;
  tl_dspAllocCount = 0; tl_dspFreeCount = 0; tl_dspFreeSkipCount = 0;
  // Resolve the live plan execution stream as a STREAM-VALUE. The `stream` PARAMETER is a
  // STREAM-POINTER (cudaStream_t*); dspStreamIsCapturing and DspThreadState both consume a
  // STREAM-VALUE (see the convention block in DspCudaDispatch.h) — passing the raw pointer
  // to them queries/uses a host address as a stream handle (CUDA 201 / SIGSEGV). Prefer the
  // live value in tl_dspExecutionStream, which platformBeginExecution pins to the plan-owned
  // stream (its heap DspStreamGuard outlives this call). On the FIRST execute the caller
  // stream points at a stale ContextBuffers stream whose context may have been replaced;
  // installing it as tl_dspGapStream made warmup ops routed through getCudaStream()'s
  // gap-stream branch (slot-0 output alloc + setToZeroBuffers) fail with CUDA 201. Fall back
  // to dereferencing the pointer parameter into a value.
  void* segmentStream = dspGetExecutionStream();
  if (segmentStream == nullptr) segmentStream = dspStreamPtrToValue(stream);
  bool streamIsCapturing = dspStreamIsCapturing(segmentStream);
  DspThreadState segmentThreadState(
      segmentStream,
      segmentStream,
      tl_graphExecutionActive,
      tl_dspReplayActive,
      /*replayOwner=*/this);

#ifdef SD_CUDA
  // BUF_FP_RING external-input fingerprints: async XOR fingerprint of each
  // external's device buffer at segment entry, on the LC stream (the same
  // stream family the H2D prepare and SBS op kernels ride) — records what
  // this exec's ops will actually read. Tracks [0..numExt-1], labels "e<i>".
  if (fpRingEnabled_ && seg.def.startSlot == 0) {
    auto* fpLc = LaunchContext::defaultContext();
    auto* fpStreamPtr = fpLc != nullptr ? fpLc->getCudaStream() : nullptr;
    if (fpStreamPtr != nullptr) {
      auto* fpExecCtx = static_cast<PlanExecutionContext*>(activeExecutionContext());
      int fpStep = fpExecCtx != nullptr ? fpExecCtx->fpStep : executeCount_;
      int fpMaxExt = numExt < BUF_FP_MAX_STAGING ? numExt : BUF_FP_MAX_STAGING;
      for (int fpEi = 0; fpEi < fpMaxExt; fpEi++) {
        NDArray* fpExt = externalArrays[fpEi];
        void* fpExtDevice = dspObservedBuffer(fpExt);
        if (fpExt != nullptr && !fpExt->isEmpty() && fpExtDevice != nullptr) {
          recordBufFingerprintPublic(*fpStreamPtr, fpStep, fpEi,
                                     fpExtDevice, dspSafeByteCount(fpExt));
          if (fpLabels_[fpEi].tag[0] == '\0') {
            snprintf(fpLabels_[fpEi].tag, sizeof(fpLabels_[fpEi].tag), "e%d", fpEi);
            fpLabels_[fpEi].extIdx = fpEi;
            fpLabels_[fpEi].groupIdx = -1;
            fpLabels_[fpEi].whichAB = -1;
          }
        }
      }
    }
  }
#endif

  // Dead-slot flags are reset once per plan execution (in the main execute loop),
  // NOT per segment — dead flags from Switch in seg N must persist to affect
  // ops in seg N+1.

  int stepIdx = seg.def.startSlot;
  int executedEnd = seg.def.endSlot;

  // Persistent per-execution O(1) ownership classification index for slot-by-slot warmup (executeCount_ < 2).
  // Rebuilds external/slot hash tables ONCE per execution instead of on every segment (~97 segments in
  // Kokoro × 1,513 ext arrays + 2,860 slots = ~12-18 ms saved on exec=0 and exec=1!) and covers ALL
  // segment sizes (>= 1 op) so small segments never fall back to O(N) classifyAndUpdateOwnership scans.
  const bool useFastOwnershipIndex =
      slotOwnership_ != nullptr && executeCount_ < 2 && !hasControlFlow_ &&
      (seg.def.endSlot - seg.def.startSlot + 1) >= 1;
  const bool useWarmupAncestorsTable =
      executeCount_ == 0 && !hasControlFlow_ && slotLiveness_ != nullptr &&
      slotLiveness_->producerStep != nullptr &&
      slotLiveness_->totalOutputSlots == totalOutputSlots_ &&
      (seg.def.endSlot - seg.def.startSlot + 1) >= 16;
  WarmupAncestorsScopeGuard warmupAncestorsGuard(
      this, slots_, numSlots_,
      useWarmupAncestorsTable ? slotLiveness_->producerStep : nullptr,
      totalOutputSlots_, useWarmupAncestorsTable);
  static thread_local std::unordered_set<const DataBuffer*> ownExtDbSet;
  static thread_local std::unordered_set<const NDArray*> ownExtArrSet;
  static thread_local std::unordered_map<const DataBuffer*, int> ownSlotDbFirst;
  static thread_local std::unordered_map<const NDArray*, int> ownSlotArrFirst;
  static thread_local const NativeDynamicShapePlan* ownExtCachedPlan = nullptr;
  static thread_local int ownExtCachedExec = -1;
  static thread_local NDArray* const* ownExtCachedPtr = nullptr;
  static thread_local int ownExtCachedNum = -1;
  static thread_local const NDArray* ownExtCachedFirst = nullptr;
  static thread_local const NDArray* ownExtCachedLast = nullptr;
  static thread_local const NativeDynamicShapePlan* ownSlotCachedPlan = nullptr;
  static thread_local int ownSlotCachedExec = -1;
  static thread_local int ownSlotCachedTotal = -1;
  static thread_local int ownSlotLastSegEnd = -1;
  if (useFastOwnershipIndex) {
    const NDArray* extFirst = (numExt > 0 && externalArrays != nullptr) ? externalArrays[0] : nullptr;
    const NDArray* extLast = (numExt > 0 && externalArrays != nullptr) ? externalArrays[numExt - 1] : nullptr;
    if (ownExtCachedPlan != this || ownExtCachedExec != executeCount_ ||
        ownExtCachedPtr != externalArrays || ownExtCachedNum != numExt ||
        ownExtCachedFirst != extFirst || ownExtCachedLast != extLast) {
      ownExtDbSet.clear();
      ownExtArrSet.clear();
      if (ownExtDbSet.bucket_count() < static_cast<size_t>(std::max(0, numExt)) * 2 + 16) {
        ownExtDbSet.reserve(static_cast<size_t>(std::max(0, numExt)) * 2 + 16);
        ownExtArrSet.reserve(static_cast<size_t>(std::max(0, numExt)) * 2 + 16);
      }
      for (int i = 0; i < numExt; ++i) {
        if (externalArrays[i] != nullptr) {
          ownExtArrSet.insert(externalArrays[i]);
          if (auto* db = externalArrays[i]->dataBuffer()) ownExtDbSet.insert(db);
        }
      }
      ownExtCachedPlan = this;
      ownExtCachedExec = executeCount_;
      ownExtCachedPtr = externalArrays;
      ownExtCachedNum = numExt;
      ownExtCachedFirst = extFirst;
      ownExtCachedLast = extLast;
    }
    if (ownSlotCachedPlan != this || ownSlotCachedExec != executeCount_ ||
        ownSlotCachedTotal != totalOutputSlots_ || seg.def.startSlot <= ownSlotLastSegEnd) {
      ownSlotDbFirst.clear();
      ownSlotArrFirst.clear();
      if (ownSlotDbFirst.bucket_count() < static_cast<size_t>(std::max(0, totalOutputSlots_)) * 2 + 16) {
        ownSlotDbFirst.reserve(static_cast<size_t>(std::max(0, totalOutputSlots_)) * 2 + 16);
        ownSlotArrFirst.reserve(static_cast<size_t>(std::max(0, totalOutputSlots_)) * 2 + 16);
      }
      for (int i = 0; i < totalOutputSlots_; ++i) {
        if (outputSlots_[i] != nullptr) {
          ownSlotArrFirst.emplace(outputSlots_[i], i);
          if (auto* db = outputSlots_[i]->dataBuffer()) ownSlotDbFirst.emplace(db, i);
        }
      }
      ownSlotCachedPlan = this;
      ownSlotCachedExec = executeCount_;
      ownSlotCachedTotal = totalOutputSlots_;
    }
    ownSlotLastSegEnd = seg.def.endSlot;
  }
  // A loop's last NextIteration ends a pass of the loop. While the loop's predicate holds, the
  // next pass starts at the loop's first Merge: the dead flags are set for it and the segment
  // stops here, for phaseReplay/phaseWarmup to resume at the segment that Merge starts.
  auto restartsLoopAfter = [this](int step) {
    const NativeSlot& slot = slots_[step];
    const int loop = slot.cf.loopRegionIndex;
    if (slot.cf.controlFlowType != CF_NEXT_ITERATION || loop < 0 || loop >= numLoopRegions_ ||
        loopRegions_[loop].nextIterSlot != step ||
        !dspLoopContinues(slots_, loopRegions_[loop], slotIsDead_, slotIsDeadSize_)) {
      return false;
    }
    dspPrepareLoopRestart(slots_, numSlots_, loopRegions_, numLoopRegions_, loop, slotIsDead_,
                          slotIsDeadSize_);
    cfLoopBackStep_ = loopRegions_[loop].mergeSlot;
    DSP_DIAG_SLOT(EXECUTE, step, "loop %d continues: next pass from slot %d", loop, cfLoopBackStep_);
    return true;
  };
  // A loop Merge's copy of its selected input (see CF_MERGE), kept in its output slot and
  // reused while shape and type hold. The slot owns it (SLOT_OWNED, recorded here), which tells
  // it apart from an array the shape pre-pass forwarded into the slot.
  // The selected value can live in the carried copy's own storage: a body whose next value is
  // its input (an identity, or a gradient passed through unchanged) publishes an alias of the
  // Merge's output. The same view already holds the value; a different view of that storage
  // would overlap the destination and is rejected.
  auto loopCarriedCopy = [this](int si, NDArray* selected) -> NDArray* {
    NDArray* carried = outputSlots_[si];
    const bool reusable =
        carried != nullptr && !carried->isView() &&
        slotOwnership_ != nullptr &&
        slotOwnership_[si].ownership == BufferOwnership::SLOT_OWNED &&
        slotOwnership_[si].dataBuffer == carried->dataBuffer() &&
        shape::equalsSoft(carried->shapeInfo(), selected->shapeInfo()) &&
        carried->dataType() == selected->dataType();
    if (reusable) {
      if (carried == selected) return carried;
      if (carried->dataBuffer() != selected->dataBuffer()) {
        carried->assign(selected);
        return carried;
      }
      if (selected->offset() == carried->offset() &&
          shape::strideEquals(carried->shapeInfo(), selected->shapeInfo())) {
        return carried;
      }
      DSP_THROW(EXECUTE,
                "loop Merge output slot %d: the selected value is a different view (offset %lld vs "
                "%lld) of the loop-carried copy's own storage",
                si, static_cast<long long>(selected->offset()),
                static_cast<long long>(carried->offset()));
    }
    carried = selected->dup(selected->ordering());
    writeOutputSlot(si, carried, "cf-merge-carried");
    if (slotOwnership_ != nullptr) {
      slotOwnership_[si].ownership = BufferOwnership::SLOT_OWNED;
      slotOwnership_[si].parentSlotIdx = -1;
      slotOwnership_[si].dataBuffer = carried->dataBuffer();
    }
    return carried;
  };
  bool functionalReplayCompleted = false;

  // A batched GEMM group runs its members in place of executeSlot, which is where a
  // slot's outputs are zeroed before it runs. A beta != 0 member reads its own output
  // (dsp::matmulReadsOutputBuffer), so the group's dispatch zeroes it first.
  static const auto prezeroBatchedGemmMembers =
      [](NativeDynamicShapePlan* plan, int groupIndex, void* streamPointer) {
    for (int memberSlot : plan->batchedGemmGroups_[groupIndex].slotIndices) {
      if (!plan->slots_[memberSlot].needsPrezero()) continue;
      GraphSegment zeroSeg;
      zeroSeg.def.startSlot = memberSlot;
      zeroSeg.def.endSlot = memberSlot;
      plan->prezeroSegmentOutputs(zeroSeg, streamPointer);
    }
  };

  auto executeCpuSlotWithFastPaths = [&](int targetSlotIdx) -> Status {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    NativeSlot& slot = slots_[targetSlotIdx];
    // In graph-compiled modes (including backends like Android NNAPI that resolve
    // even when runtimeCompilationAllowed_ is false), let exec=0 warmup run executeSlot()
    // so shapeCache.valid, cachedInputShapes, cachedOutputShapes, and contextPool_ are
    // fully populated before phaseFreeze(). In pure no-backend / GEM_SLOT_BY_SLOT modes
    // or once frozen/replaying/exec>=1, run inline directly.
    const bool noGraphCompileInline =
        graphExecutionMode_ == GraphExecutionMode::GEM_SLOT_BY_SLOT ||
        (!runtimeCompilationAllowed_ && getGraphBackendCandidates().empty());
    const bool cpuInlineDynViewOp =
        slot.hasDynamicOutputSize() &&
        (slot.ident.opName == "strided_slice" || slot.ident.opName == "create" ||
         slot.ident.opName == "reshape" || slot.ident.opName == "reshape_no_copy" ||
         slot.ident.opName == "range" || slot.ident.opName == "gather" ||
         slot.ident.opName == "pad");
    const bool cpuInlineMultiEligible =
        (noGraphCompileInline ||
         planLifecycle_.isInFrozenOrReplayState() ||
         executeCount_ >= 1) &&
        !streamIsCapturing &&
        !shapeOnlyMode_ &&
        !hasControlFlow_ &&
        !slot.frozenConstantSlot() &&
        !slot.isListOp() &&
        !slot.isIdentityOp() &&
        !slot.needsPrezero() &&
        !slot.fusedChain.isFusedChainHead &&
        !slot.fusedChain.isFusedChainTail &&
        slot.cf.controlFlowType == CF_NONE &&
        !sd::coverage::ledgerEnabled() &&
        !graph::OpTimingTracker::getInstance().isEnabled();
    const bool cpuInlineBaseEligible = cpuInlineMultiEligible && slot.wiring.numOutputs == 1;
    const bool cpuInlineCommonEligible = cpuInlineBaseEligible && !slot.hasDynamicOutputSize();
    const bool cpuInlineViewMetaEligible =
        cpuInlineBaseEligible && (!slot.hasDynamicOutputSize() || cpuInlineDynViewOp) &&
        slot.flags.ltEpilogueType == 0;
    if (cpuInlineViewMetaEligible &&
        tryExecuteCpuInlineViewOrMetaSlot(
            this, slots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
            protectedWeightBuffers_, dirtySlotGenerations_, currentDirtyGeneration_,
            externalArrays, numExt, targetSlotIdx,
            /*updateOwnershipNow=*/(executeCount_ >= 2 ||
                                    (syncOverrideDepth_ > 0 && planLifecycle_.isInFrozenOrReplayState())))) {
      return Status::OK;
    }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_TPU)
    if (cpuInlineMultiEligible && slot.wiring.numOutputs >= 2 &&
        slot.flags.ltEpilogueType == 0 &&
        (!slot.hasDynamicOutputSize() || slot.ident.opName == "split_v") &&
        !sd::ops::platforms::KernelSelectionEnvironment::hasForcedEngine() &&
        !sd::ops::platforms::KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) &&
        !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
        !sd::kernelspec::anyEpilogueOffered() &&
        tryExecuteCpuInlineSplitSlot(
            this, slots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
            dirtySlotGenerations_, currentDirtyGeneration_, externalArrays, numExt, targetSlotIdx,
            /*updateOwnershipNow=*/(executeCount_ >= 2 ||
                                    (syncOverrideDepth_ > 0 && planLifecycle_.isInFrozenOrReplayState())))) {
      return Status::OK;
    }
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && NOT_EXCLUDED(OP_lstmLayer)
    if (cpuInlineMultiEligible && !slot.hasDynamicOutputSize() &&
        (slot.wiring.numOutputs == 1 || slot.wiring.numOutputs == 3) &&
        slot.flags.ltEpilogueType == 0 &&
        !slot.ident.opName.empty() && slot.ident.opName[0] == 'l' && slot.ident.opName == "lstmLayer" &&
        !sd::ops::platforms::KernelSelectionEnvironment::hasForcedEngine() &&
        !sd::ops::platforms::KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) &&
        !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
        !sd::kernelspec::anyEpilogueOffered() &&
        tryExecuteCpuInlineLstmSlot(
            this, slots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
            dirtySlotGenerations_, currentDirtyGeneration_, externalArrays, numExt, targetSlotIdx,
            /*updateOwnershipNow=*/(executeCount_ >= 2 ||
                                    (syncOverrideDepth_ > 0 && planLifecycle_.isInFrozenOrReplayState())))) {
      return Status::OK;
    }
#endif
    bool cpuInlineElemEligible =
        cpuInlineCommonEligible &&
        slot.flags.ltEpilogue.activationPending == 0 &&
        !sd::ops::platforms::KernelSelectionEnvironment::hasForcedEngine() &&
        !sd::ops::platforms::KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) &&
        !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
        !sd::kernelspec::anyEpilogueOffered();
    if (cpuInlineElemEligible && slot.flags.ltEpilogueType != 0) {
      const auto epAct = static_cast<kernelspec::EpilogueActivation>(slot.flags.ltEpilogue.activation);
      const bool epInlineOkAct =
          (epAct == kernelspec::EpilogueActivation::NONE ||
           epAct == kernelspec::EpilogueActivation::GELU_TANH ||
           epAct == kernelspec::EpilogueActivation::GELU_ERF);
      const bool isBiasedMatmulChain =
          (slot.flags.ltEpilogue.producer == static_cast<uint8_t>(kernelspec::EpilogueProducer::BIASED_MATMUL));
      if (slot.flags.ltEpilogueMember == 0) {
        cpuInlineElemEligible = epInlineOkAct && (slot.ident.opName == "xw_plus_b");
      } else if (isBiasedMatmulChain && epInlineOkAct) {
        if (slot.isInPlaceFused() && slot.inPlaceFusedInputIdx() >= 0 &&
            slot.inPlaceFusedInputIdx() < slot.wiring.numInputs) {
          const int elidedSrcIdx = slot.wiring.inputSourceIndices[slot.inPlaceFusedInputIdx()];
          NDArray* elidedInput =
              (elidedSrcIdx < 0)
                  ? ((-(elidedSrcIdx + 1) < numExt) ? externalArrays[-(elidedSrcIdx + 1)] : nullptr)
                  : ((elidedSrcIdx < totalOutputSlots_) ? outputSlots_[elidedSrcIdx] : nullptr);
          if (elidedInput != nullptr &&
              kernelspec::epilogueMemberApplied(elidedInput, slot.flags.ltEpilogueMember, this, executeCount_)) {
            const int outSi = slot.wiring.outputSlotIndices[0];
            if (outSi >= 0 && outSi < totalOutputSlots_) {
              writeOutputSlot(outSi, elidedInput, "epilogue-elided-alias");
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            }
            slot.bumpGeneration();
            return Status::OK;
          }
        }
      } else {
        cpuInlineElemEligible = false;
      }
    }
    if (cpuInlineElemEligible &&
        tryExecuteCpuInlineElemFastSlot(
            this, slots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
            dirtySlotGenerations_, currentDirtyGeneration_, externalArrays, numExt, targetSlotIdx)) {
      return Status::OK;
    }
#endif
    const bool cpuDirectEligible =
        executeCount_ >= 2 &&
        seg.exec.executionCount >= 2 &&
        planLifecycle_.isInFrozenOrReplayState() &&
        !streamIsCapturing &&
        !shapeOnlyMode_ &&
        !hasControlFlow_ &&
        !slot.flags.isDynamicShape &&
        !slot.hasDynamicOutputSize() &&
        !slot.frozenConstantSlot() &&
        !slot.isListOp() &&
        !slot.isIdentityOp() &&
        !slot.needsPrezero() &&
        !slot.fusedChain.isFusedChainHead &&
        !slot.fusedChain.isFusedChainTail &&
        slot.flags.ltEpilogueType == 0 &&
        slot.cf.controlFlowType == CF_NONE;
    const bool cpuGapFastBase = cpuDirectEligible && syncOverrideDepth_ <= 0;
    if (cpuGapFastBase && slot.isViewCapableOp() &&
        !slot.flags.isDynamicShape && slot.shapeCacheValid() &&
        !slot.shapeCache.cachedOutputShapes.empty() &&
        slot.shapeCache.cachedOutputShapes[0] != nullptr &&
        slot.wiring.numInputs >= 1 && slot.wiring.numOutputs == 1 &&
        !sd::coverage::ledgerEnabled() &&
        !graph::OpTimingTracker::getInstance().isEnabled()) {
      const char vc0 = slot.ident.opName.empty() ? '\0' : slot.ident.opName[0];
      if (vc0 == 'r' && (slot.ident.opName == "reshape" || slot.ident.opName == "reshape_no_copy")) {
        const int outSi = slot.wiring.outputSlotIndices[0];
        const int in0Src = slot.wiring.inputSourceIndices[0];
        NDArray* outArr = (outSi >= 0 && outSi < totalOutputSlots_) ? outputSlots_[outSi] : nullptr;
        NDArray* in0Arr =
            (in0Src < 0)
                ? ((-(in0Src + 1) < numExt) ? externalArrays[-(in0Src + 1)] : nullptr)
                : ((in0Src < totalOutputSlots_) ? outputSlots_[in0Src] : nullptr);
        if (outArr != nullptr && in0Arr != nullptr && in0Arr->dataBuffer() != nullptr &&
            in0Arr->dataBuffer()->primary() != nullptr &&
            outArr->dataBuffer() == in0Arr->dataBuffer() &&
            outArr->offset() == in0Arr->offset() &&
            outArr->lengthOf() == in0Arr->lengthOf() &&
            shape::equalsStrict(outArr->shapeInfo(), slot.shapeCache.cachedOutputShapes[0])) {
          bool shapeMatches = true;
          if (slot.wiring.numInputs >= 2) {
            const int in1Src = slot.wiring.inputSourceIndices[1];
            NDArray* shapeArr =
                (in1Src < 0)
                    ? ((-(in1Src + 1) < numExt) ? externalArrays[-(in1Src + 1)] : nullptr)
                    : ((in1Src < totalOutputSlots_) ? outputSlots_[in1Src] : nullptr);
            const int outRank = outArr->rankOf();
            if (shapeArr == nullptr || shapeArr->isEmpty() || shapeArr->rankOf() > 1 ||
                shapeArr->lengthOf() != outRank ||
                (shapeArr->rankOf() == 1 && shapeArr->strideAt(0) != 1) ||
                (shapeArr->dataType() != DataType::INT64 && shapeArr->dataType() != DataType::INT32)) {
              shapeMatches = false;
            } else {
              int negOnes = 0;
              const bool isI64 = (shapeArr->dataType() == DataType::INT64);
              const LongType* p64 = isI64 ? shapeArr->bufferAsT<LongType>() : nullptr;
              const int32_t* p32 = isI64 ? nullptr : shapeArr->bufferAsT<int32_t>();
              for (int d = 0; d < outRank; ++d) {
                const LongType req = isI64 ? p64[d] : static_cast<LongType>(p32[d]);
                if (req == -1) {
                  if (++negOnes > 1) {
                    shapeMatches = false;
                    break;
                  }
                } else if (req <= 0 || req != outArr->sizeAt(d)) {
                  shapeMatches = false;
                  break;
                }
              }
            }
          }
          if (shapeMatches) {
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            slot.bumpGeneration();
            return Status::OK;
          }
        }
      } else if ((vc0 == 'e' && slot.ident.opName == "expand_dims") ||
                 (vc0 == 'p' && slot.ident.opName == "permute") ||
                 (vc0 == 's' && slot.ident.opName == "squeeze")) {
        const int outSi = slot.wiring.outputSlotIndices[0];
        const int in0Src = slot.wiring.inputSourceIndices[0];
        NDArray* outArr = (outSi >= 0 && outSi < totalOutputSlots_) ? outputSlots_[outSi] : nullptr;
        NDArray* in0Arr =
            (in0Src < 0)
                ? ((-(in0Src + 1) < numExt) ? externalArrays[-(in0Src + 1)] : nullptr)
                : ((in0Src < totalOutputSlots_) ? outputSlots_[in0Src] : nullptr);
        if (outArr != nullptr && in0Arr != nullptr && in0Arr->dataBuffer() != nullptr &&
            in0Arr->dataBuffer()->primary() != nullptr &&
            outArr->dataBuffer() == in0Arr->dataBuffer() &&
            outArr->offset() == in0Arr->offset() &&
            outArr->lengthOf() == in0Arr->lengthOf() &&
            outArr->dataType() == in0Arr->dataType() &&
            shape::equalsStrict(outArr->shapeInfo(), slot.shapeCache.cachedOutputShapes[0])) {
          bool viewVerified = false;
          if (vc0 == 'e') {
            const int inRank = in0Arr->rankOf();
            const int outRank = outArr->rankOf();
            bool haveAxis = false;
            LongType axis = 0;
            if (slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr) {
              axis = slot.args.iArgs[0];
              haveAxis = true;
            } else if (slot.wiring.numInputs >= 2) {
              const int in1Src = slot.wiring.inputSourceIndices[1];
              NDArray* axArr =
                  (in1Src < 0)
                      ? ((-(in1Src + 1) < numExt) ? externalArrays[-(in1Src + 1)] : nullptr)
                      : ((in1Src < totalOutputSlots_) ? outputSlots_[in1Src] : nullptr);
              if (axArr != nullptr && !axArr->isEmpty() && axArr->lengthOf() == 1 &&
                  axArr->buffer() != nullptr &&
                  (axArr->dataType() == DataType::INT64 || axArr->dataType() == DataType::INT32)) {
                axis = (axArr->dataType() == DataType::INT64)
                           ? *axArr->bufferAsT<LongType>()
                           : static_cast<LongType>(*axArr->bufferAsT<int32_t>());
                haveAxis = true;
              }
            }
            if (haveAxis) {
              if (axis < 0) axis += outRank;
              if (outRank == inRank + 1 && axis >= 0 && axis < outRank &&
                  outArr->sizeAt(static_cast<int>(axis)) == 1) {
                viewVerified = true;
                for (int id = 0, od = 0; id < inRank; ++id, ++od) {
                  if (od == static_cast<int>(axis)) ++od;
                  if (outArr->sizeAt(od) != in0Arr->sizeAt(id) ||
                      (in0Arr->sizeAt(id) > 1 && outArr->strideAt(od) != in0Arr->strideAt(id))) {
                    viewVerified = false;
                    break;
                  }
                }
              }
            }
          } else if (vc0 == 'p' && slot.args.numIArgs == in0Arr->rankOf() && slot.args.iArgs != nullptr) {
            const int rank = in0Arr->rankOf();
            if (outArr->rankOf() == rank && rank > 0 && rank <= SD_MAX_RANK) {
              uint32_t seenMask = 0;
              viewVerified = true;
              for (int d = 0; d < rank; ++d) {
                LongType p = slot.args.iArgs[d];
                if (p < 0) p += rank;
                if (p < 0 || p >= rank || (seenMask & (1u << p)) != 0 ||
                    outArr->sizeAt(d) != in0Arr->sizeAt(static_cast<int>(p)) ||
                    (in0Arr->sizeAt(static_cast<int>(p)) > 1 &&
                     outArr->strideAt(d) != in0Arr->strideAt(static_cast<int>(p)))) {
                  viewVerified = false;
                  break;
                }
                seenMask |= (1u << p);
              }
            }
          } else if (vc0 == 's') {
            const int inRank = in0Arr->rankOf();
            const int outRank = outArr->rankOf();
            if (outRank <= inRank && inRank <= SD_MAX_RANK) {
              uint32_t squeezeMask = 0;
              bool maskOk = true;
              if (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) {
                for (int k = 0; k < slot.args.numIArgs; ++k) {
                  LongType ax = slot.args.iArgs[k];
                  if (ax < 0) ax += inRank;
                  if (ax < 0 || ax >= inRank || in0Arr->sizeAt(static_cast<int>(ax)) != 1) {
                    maskOk = false;
                    break;
                  }
                  squeezeMask |= (1u << ax);
                }
              } else if (slot.wiring.numInputs >= 2) {
                const int in1Src = slot.wiring.inputSourceIndices[1];
                NDArray* axArr =
                    (in1Src < 0)
                        ? ((-(in1Src + 1) < numExt) ? externalArrays[-(in1Src + 1)] : nullptr)
                        : ((in1Src < totalOutputSlots_) ? outputSlots_[in1Src] : nullptr);
                if (axArr == nullptr || axArr->isEmpty() || axArr->rankOf() > 1 ||
                    (axArr->rankOf() == 1 && axArr->strideAt(0) != 1) ||
                    axArr->buffer() == nullptr ||
                    (axArr->dataType() != DataType::INT64 && axArr->dataType() != DataType::INT32)) {
                  maskOk = false;
                } else {
                  const bool isI64 = (axArr->dataType() == DataType::INT64);
                  const LongType* p64 = isI64 ? axArr->bufferAsT<LongType>() : nullptr;
                  const int32_t* p32 = isI64 ? nullptr : axArr->bufferAsT<int32_t>();
                  for (LongType k = 0; k < axArr->lengthOf(); ++k) {
                    LongType ax = isI64 ? p64[k] : static_cast<LongType>(p32[k]);
                    if (ax < 0) ax += inRank;
                    if (ax < 0 || ax >= inRank || in0Arr->sizeAt(static_cast<int>(ax)) != 1) {
                      maskOk = false;
                      break;
                    }
                    squeezeMask |= (1u << ax);
                  }
                }
              } else {
                for (int d = 0; d < inRank; ++d) {
                  if (in0Arr->sizeAt(d) == 1) squeezeMask |= (1u << d);
                }
              }
              if (maskOk) {
                int od = 0;
                viewVerified = true;
                for (int id = 0; id < inRank; ++id) {
                  if ((squeezeMask & (1u << id)) != 0) continue;
                  if (od >= outRank || outArr->sizeAt(od) != in0Arr->sizeAt(id) ||
                      (in0Arr->sizeAt(id) > 1 && outArr->strideAt(od) != in0Arr->strideAt(id))) {
                    viewVerified = false;
                    break;
                  }
                  ++od;
                }
                if (od != outRank) viewVerified = false;
              }
            }
          }
          if (viewVerified) {
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            slot.bumpGeneration();
            return Status::OK;
          }
        }
      }
    }
    // Self-verifying direct CPU fast paths validate live input/output pointers,
    // writable owned non-view output buffers, dtypes, ranks, strides, and exact
    // output dimensions at runtime, falling back to executeSlot() on any mismatch.
    // This allows terminal_outcome_sbs native segments on CPU (e.g. OpenVINO's
    // 91 native gather / onnx_multi_head_attention segments, which run under
    // SyncOverride and never seal slotPhase) to use the zero-alloc native helpers.
    const bool cpuGapFast = cpuGapFastBase && !slot.hasValueDependentShape();
    if (cpuDirectEligible && !slot.hasValueDependentShape() &&
        !sd::coverage::ledgerEnabled() &&
        !graph::OpTimingTracker::getInstance().isEnabled() &&
        slot.wiring.numOutputs >= 1 && slot.wiring.numOutputs <= 3 &&
        !slot.ident.opName.empty()) {
      auto resolveSlotInput = [&](int inputOrdinal) -> NDArray* {
        const int src = slot.wiring.inputSourceIndices[inputOrdinal];
        return (src < 0)
            ? ((-(src + 1) < numExt) ? externalArrays[-(src + 1)] : nullptr)
            : ((src < totalOutputSlots_) ? outputSlots_[src] : nullptr);
      };
      auto isNativeFloatDt = [](DataType dt) -> bool {
        return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16 ||
               dt == DataType::DOUBLE;
      };
      auto isWritableOwnedOutput = [&](int si, NDArray* arr) -> bool {
        if (arr == nullptr || arr->isView()) return false;
        if (slotOwnership_ == nullptr) return true;
        const auto own = slotOwnership_[si].ownership;
        return own == BufferOwnership::SLOT_OWNED || own == BufferOwnership::WORKSPACE;
      };
      const int outSi = slot.wiring.outputSlotIndices[0];
      NDArray* outArr = (outSi >= 0 && outSi < totalOutputSlots_) ? outputSlots_[outSi] : nullptr;
      if (!isWritableOwnedOutput(outSi, outArr)) outArr = nullptr;
      const char c0 = slot.ident.opName[0];
#if !defined(SD_TPU)
      const bool allowDirectCpuOps =
          outArr != nullptr &&
          (contextPool_[targetSlotIdx] == nullptr || contextPool_[targetSlotIdx]->engine() == samediff::ENGINE_ANY) &&
          !sd::ops::platforms::KernelSelectionEnvironment::hasForcedEngine() &&
          !sd::ops::platforms::KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) &&
          !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
          !sd::kernelspec::anyEpilogueOffered();
#if NOT_EXCLUDED(OP_matmul)
      if (allowDirectCpuOps && c0 == 'm' && slot.wiring.numOutputs == 1 && slot.wiring.numInputs == 2 &&
          slot.args.numDArgs <= 1 && slot.ident.opName == "matmul") {
        const LongType matmulArith =
            (slot.args.numIArgs > 3 && slot.args.iArgs != nullptr) ? slot.args.iArgs[3] : 0;
        const bool defaultI =
            (slot.args.numIArgs == 0 || slot.args.iArgs == nullptr) ||
            ((slot.args.numIArgs <= 0 || slot.args.iArgs[0] == 0) &&
             (slot.args.numIArgs <= 2 || slot.args.iArgs[2] == 0) &&
             (matmulArith == 0 || matmulArith == 1));
        const bool defaultT =
            (slot.args.numTArgs == 0 || slot.args.tArgs == nullptr) ||
            ((slot.args.numTArgs <= 0 || slot.args.tArgs[0] == 1.0) &&
             (slot.args.numTArgs <= 1 || slot.args.tArgs[1] == 0.0));
        if (defaultI && defaultT) {
          NDArray* x = resolveSlotInput(0);
          NDArray* y = resolveSlotInput(1);
          if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() && !outArr->isEmpty() &&
              (x->dataType() == DataType::FLOAT32 || x->dataType() == DataType::HALF) &&
              y->dataType() == x->dataType() &&
              (outArr->dataType() == x->dataType() ||
               (x->dataType() == DataType::HALF && outArr->dataType() == DataType::FLOAT32)) &&
              x->getDataBuffer() != outArr->getDataBuffer() &&
              y->getDataBuffer() != outArr->getDataBuffer()) {
            const bool serialDArgOk =
                (matmulArith == 0)
                    ? (slot.args.numDArgs == 0)
                    : (slot.args.numDArgs == 0
                           ? (outArr->dataType() == x->dataType())
                           : (slot.args.dArgs != nullptr && outArr->dataType() == slot.args.dArgs[0]));
            const bool transY =
                (slot.args.numIArgs > 1 && slot.args.iArgs != nullptr && slot.args.iArgs[1] != 0);
            const int xRank = x->rankOf();
            const int yRank = y->rankOf();
            const int zRank = outArr->rankOf();
            bool dimsOk = false;
            if (serialDArgOk && xRank == 3 && (yRank == 2 || (yRank == 3 && y->sizeAt(0) == 1)) && zRank == 3 &&
                x->sizeAt(0) == 1 && outArr->sizeAt(0) == 1 && x->sizeAt(1) >= 1 &&
                outArr->sizeAt(1) == x->sizeAt(1)) {
              const int yRowAxis = (yRank == 3) ? 1 : 0;
              const int yColAxis = (yRank == 3) ? 2 : 1;
              const LongType K = x->sizeAt(2);
              const LongType yK = transY ? y->sizeAt(yColAxis) : y->sizeAt(yRowAxis);
              const LongType N = transY ? y->sizeAt(yRowAxis) : y->sizeAt(yColAxis);
              dimsOk = (K > 0 && N > 0 && K == yK && outArr->sizeAt(2) == N);
            } else if (serialDArgOk && xRank == 2 && yRank == 2 && zRank == 2 &&
                       x->sizeAt(0) >= 1 && outArr->sizeAt(0) == x->sizeAt(0)) {
              const LongType K = x->sizeAt(1);
              const LongType yK = transY ? y->sizeAt(1) : y->sizeAt(0);
              const LongType N = transY ? y->sizeAt(0) : y->sizeAt(1);
              dimsOk = (K > 0 && N > 0 && K == yK && outArr->sizeAt(1) == N);
            } else if (serialDArgOk && matmulArith == 0 && x->dataType() == DataType::FLOAT32 &&
                       outArr->dataType() == DataType::FLOAT32 &&
                       xRank == 4 && yRank == 4 && zRank == 4 &&
                       (x->sizeAt(0) == y->sizeAt(0) || x->sizeAt(0) == 1 || y->sizeAt(0) == 1) &&
                       outArr->sizeAt(0) == std::max(x->sizeAt(0), y->sizeAt(0)) &&
                       (x->sizeAt(1) == y->sizeAt(1) || x->sizeAt(1) == 1 || y->sizeAt(1) == 1) &&
                       outArr->sizeAt(1) == std::max(x->sizeAt(1), y->sizeAt(1)) &&
                       x->sizeAt(2) >= 1 && outArr->sizeAt(2) == x->sizeAt(2)) {
              const LongType K = x->sizeAt(3);
              const LongType yK = transY ? y->sizeAt(3) : y->sizeAt(2);
              const LongType N = transY ? y->sizeAt(2) : y->sizeAt(3);
              dimsOk = (K > 0 && N > 0 && K == yK && outArr->sizeAt(3) == N);
            }
            if (dimsOk) {
#if !defined(SD_VULKAN)
              if (matmulArith == 1) {
                MmulHelper::matmulSerial(LaunchContext::defaultContext(), x, y, outArr, false, transY, 1.0, 0.0);
              } else {
                MmulHelper::matmul(x, y, outArr, false, transY, 1.0, 0.0);
              }
              outArr->tickWriteHost();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              slot.bumpGeneration();
              return Status::OK;
#else
              if (matmulArith == 0) {
                MmulHelper::matmul(x, y, outArr, false, transY, 1.0, 0.0);
                outArr->tickWriteHost();
                dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                slot.bumpGeneration();
                return Status::OK;
              }
#endif
            }
          }
        }
      }
#endif
#if NOT_EXCLUDED(OP_xw_plus_b)
      if (allowDirectCpuOps && c0 == 'x' && slot.wiring.numOutputs == 1 && slot.wiring.numInputs == 3 &&
          slot.ident.opName == "xw_plus_b") {
        const bool aTrans = (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr && slot.args.iArgs[0] != 0);
        const bool bTrans = (slot.args.numIArgs > 1 && slot.args.iArgs != nullptr && slot.args.iArgs[1] != 0);
        const bool cTrans = (slot.args.numIArgs > 2 && slot.args.iArgs != nullptr && slot.args.iArgs[2] != 0);
        if (!aTrans && !cTrans) {
          NDArray* x = resolveSlotInput(0);
          NDArray* w = resolveSlotInput(1);
          NDArray* b = resolveSlotInput(2);
          if (x != nullptr && w != nullptr && b != nullptr &&
              !x->isEmpty() && !w->isEmpty() && !b->isEmpty() && !outArr->isEmpty() &&
              x->dataType() == DataType::FLOAT32 && w->dataType() == DataType::FLOAT32 &&
              b->dataType() == DataType::FLOAT32 && outArr->dataType() == DataType::FLOAT32 &&
              x->buffer() != outArr->buffer() && w->buffer() != outArr->buffer() &&
              b->buffer() != outArr->buffer() &&
              w->rankOf() == 2 && shape::isDenseRowMajor(outArr->shapeInfo())) {
            const LongType wK = bTrans ? w->sizeAt(1) : w->sizeAt(0);
            const LongType N = bTrans ? w->sizeAt(0) : w->sizeAt(1);
            const bool biasOk =
                (b->rankOf() == 1 && b->sizeAt(0) == N && (N <= 1 || b->strideAt(0) == 1));
            bool dimsOk = false;
            if (biasOk && wK > 0 && N > 0) {
              if (x->rankOf() == 2 && outArr->rankOf() == 2 &&
                  x->sizeAt(0) >= 1 && x->sizeAt(0) == outArr->sizeAt(0) &&
                  x->sizeAt(1) == wK && outArr->sizeAt(1) == N) {
                dimsOk = true;
              } else if (x->rankOf() == 3 && outArr->rankOf() == 3 &&
                         x->sizeAt(0) == 1 && outArr->sizeAt(0) == 1 &&
                         x->sizeAt(1) >= 1 && x->sizeAt(1) == outArr->sizeAt(1) &&
                         x->sizeAt(2) == wK && outArr->sizeAt(2) == N) {
                dimsOk = true;
              }
            }
            if (dimsOk) {
              if (!sd::detail::tryRunCpuSpinMatmulBiasF32(x, w, b, outArr, bTrans)) {
                MmulHelper::matmul(x, w, outArr, false, bTrans, 1.0, 0.0);
                sd::ops::helpers::fusedAdd1DLast(*outArr, *b, *outArr);
              }
              outArr->tickWriteHost();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              slot.bumpGeneration();
              return Status::OK;
            }
          }
        }
      }
#endif
#if NOT_EXCLUDED(OP_swish_mul)
      if (allowDirectCpuOps && c0 == 's' && slot.wiring.numOutputs == 1 && slot.wiring.numInputs == 2 &&
          slot.ident.opName == "swish_mul") {
        NDArray* x = resolveSlotInput(0);
        NDArray* y = resolveSlotInput(1);
        if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() && !outArr->isEmpty() &&
            isNativeFloatDt(x->dataType()) && y->dataType() == x->dataType() &&
            outArr->dataType() == x->dataType() && x->isSameShape(outArr) && y->isSameShape(x)) {
          sd::ops::helpers::siluAndMul(LaunchContext::defaultContext(), x, y, outArr);
          outArr->tickWriteHost();
          dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
          slot.bumpGeneration();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_add)
      if (allowDirectCpuOps && c0 == 'a' && slot.wiring.numOutputs == 1 && slot.wiring.numInputs == 2 &&
          slot.ident.opName == "add") {
        NDArray* x = resolveSlotInput(0);
        NDArray* y = resolveSlotInput(1);
        if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() && !outArr->isEmpty() &&
            isNativeFloatDt(x->dataType()) && y->dataType() == x->dataType() &&
            outArr->dataType() == x->dataType() && x->isSameShape(outArr) && y->isSameShape(x) &&
            shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo()) &&
            shape::isDenseRowMajor(outArr->shapeInfo())) {
          sd::ops::helpers::fusedAddContiguous(*x, *y, *outArr);
          outArr->tickWriteHost();
          dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
          slot.bumpGeneration();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_cast)
      if (allowDirectCpuOps && c0 == 'c' && slot.wiring.numOutputs == 1 && slot.wiring.numInputs == 1 &&
          slot.ident.opName == "cast") {
        NDArray* in0 = resolveSlotInput(0);
        if (in0 != nullptr && !in0->isEmpty() && !outArr->isEmpty() &&
            isNativeFloatDt(in0->dataType()) && isNativeFloatDt(outArr->dataType()) &&
            outArr->isSameShape(in0)) {
          if (in0->dataType() == outArr->dataType()) {
            if (in0->buffer() != outArr->buffer()) {
              outArr->assign(in0);
            }
            outArr->tickWriteHost();
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            slot.bumpGeneration();
            return Status::OK;
          } else if (in0->buffer() != outArr->buffer()) {
            sd::ops::helpers::assign(LaunchContext::defaultContext(), outArr, in0);
            outArr->tickWriteHost();
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            slot.bumpGeneration();
            return Status::OK;
          }
        }
      }
#endif
#if NOT_EXCLUDED(OP_multiply)
      if (allowDirectCpuOps && c0 == 'm' && slot.wiring.numOutputs == 1 && slot.wiring.numInputs == 2 &&
          slot.ident.opName == "multiply") {
        NDArray* x = resolveSlotInput(0);
        NDArray* y = resolveSlotInput(1);
        if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() && !outArr->isEmpty() &&
            isNativeFloatDt(x->dataType()) && y->dataType() == x->dataType() &&
            outArr->dataType() == x->dataType() && x->isSameShape(outArr) && y->isSameShape(x) &&
            shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo()) &&
            shape::isDenseRowMajor(outArr->shapeInfo())) {
          sd::ops::helpers::fusedMultiplyContiguous(*x, *y, *outArr);
          outArr->tickWriteHost();
          dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
          slot.bumpGeneration();
          return Status::OK;
        }
      }
#endif
#endif
#if NOT_EXCLUDED(OP_rms_norm)
      if (outArr != nullptr && c0 == 'r' && slot.wiring.numOutputs == 1 &&
          slot.ident.opName == "rms_norm" &&
          (slot.wiring.numInputs == 1 || slot.wiring.numInputs == 2)) {
        NDArray* in0 = resolveSlotInput(0);
        NDArray* gamma = (slot.wiring.numInputs == 2) ? resolveSlotInput(1) : nullptr;
        const double eps = (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 1e-5f;
        if (in0 != nullptr && !in0->isEmpty() && in0->rankOf() >= 1 &&
            isNativeFloatDt(in0->dataType()) && outArr->dataType() == in0->dataType() &&
            outArr->isSameShape(in0) && eps >= 0.0 && std::isfinite(eps) &&
            (slot.wiring.numInputs == 1 ||
             (gamma != nullptr && !gamma->isEmpty() && isNativeFloatDt(gamma->dataType()) &&
              gamma->rankOf() == 1 && gamma->sizeAt(0) == in0->sizeAt(-1)))) {
          sd::ops::helpers::rmsNorm(LaunchContext::defaultContext(), in0, gamma, outArr, eps);
          outArr->tickWriteHost();
          dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
          slot.bumpGeneration();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_fused_rope)
      if (outArr != nullptr && c0 == 'f' && slot.wiring.numOutputs == 1 &&
          slot.ident.opName == "fused_rope" &&
          (slot.wiring.numInputs == 2 || slot.wiring.numInputs == 3)) {
        NDArray* in0 = resolveSlotInput(0);
        if (in0 != nullptr && !in0->isEmpty() && (in0->rankOf() == 3 || in0->rankOf() == 4) &&
            isNativeFloatDt(in0->dataType()) && outArr->dataType() == in0->dataType() &&
            outArr->isSameShape(in0)) {
          const int ropeType =
              (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) ? static_cast<int>(slot.args.iArgs[0]) : 0;
          const int rotaryDims =
              (slot.args.numIArgs > 2 && slot.args.iArgs != nullptr) ? static_cast<int>(slot.args.iArgs[2]) : 0;
          if (slot.wiring.numInputs == 2) {
            NDArray* posArr = resolveSlotInput(1);
            if (posArr != nullptr && !posArr->isEmpty() && (posArr->rankOf() == 0 || posArr->isScalar()) &&
                (posArr->dataType() == DataType::INT64 || posArr->dataType() == DataType::INT32)) {
              const double freqBase =
                  (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 10000.0;
              const double freqScale =
                  (slot.args.numTArgs > 1 && slot.args.tArgs != nullptr) ? slot.args.tArgs[1] : 1.0;
              sd::ops::helpers::fusedRoPE(in0, outArr, posArr, freqBase, freqScale, ropeType,
                                          LaunchContext::defaultContext(), rotaryDims);
              outArr->tickWriteHost();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              slot.bumpGeneration();
              return Status::OK;
            }
          } else if (slot.wiring.numInputs == 3) {
            NDArray* cosArr = resolveSlotInput(1);
            NDArray* sinArr = resolveSlotInput(2);
            if (cosArr != nullptr && sinArr != nullptr && !cosArr->isEmpty() && !sinArr->isEmpty() &&
                isNativeFloatDt(cosArr->dataType()) && isNativeFloatDt(sinArr->dataType()) &&
                cosArr->rankOf() >= 2 && cosArr->rankOf() <= 4 && sinArr->isSameShape(cosArr) &&
                cosArr->sizeAt(cosArr->rankOf() == 2 ? 0 : 1) >= in0->sizeAt(1) &&
                cosArr->sizeAt(cosArr->rankOf() - 1) >= in0->sizeAt(in0->rankOf() - 1) / 2 &&
                (cosArr->rankOf() == 2 || cosArr->sizeAt(0) >= in0->sizeAt(0))) {
              sd::ops::helpers::fusedRoPECached(in0, cosArr, sinArr, outArr, ropeType,
                                                LaunchContext::defaultContext());
              outArr->tickWriteHost();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              slot.bumpGeneration();
              return Status::OK;
            }
          }
        }
      }
#endif
#if NOT_EXCLUDED(OP_fused_layer_norm)
      if (outArr != nullptr && c0 == 'f' && slot.wiring.numOutputs == 1 &&
          slot.ident.opName == "fused_layer_norm" &&
          (slot.wiring.numInputs == 2 || slot.wiring.numInputs == 3)) {
        NDArray* in0 = resolveSlotInput(0);
        NDArray* gain = resolveSlotInput(1);
        NDArray* bias = (slot.wiring.numInputs == 3) ? resolveSlotInput(2) : nullptr;
        const double eps = (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 1e-5;
        if (in0 != nullptr && gain != nullptr && !in0->isEmpty() && !gain->isEmpty() &&
            in0->rankOf() >= 1 && isNativeFloatDt(in0->dataType()) &&
            outArr->dataType() == in0->dataType() && outArr->isSameShape(in0) &&
            isNativeFloatDt(gain->dataType()) && gain->rankOf() == 1 && gain->sizeAt(0) == in0->sizeAt(-1) &&
            eps >= 0.0 && std::isfinite(eps) &&
            (slot.wiring.numInputs == 2 ||
             (bias != nullptr && !bias->isEmpty() && isNativeFloatDt(bias->dataType()) &&
              bias->rankOf() == 1 && bias->sizeAt(0) == in0->sizeAt(-1)))) {
          const std::vector<LongType> axis = {in0->rankOf() - 1};
          sd::ops::helpers::layerNorm(in0, gain, bias, outArr, axis, eps,
                                      sd::ops::helpers::LayerNormValue::FUSED, LaunchContext::defaultContext());
          outArr->tickWriteHost();
          dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
          slot.bumpGeneration();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_skip_rms_norm)
      if (outArr != nullptr && c0 == 's' && slot.wiring.numOutputs <= 2 &&
          slot.ident.opName == "skip_rms_norm" &&
          (slot.wiring.numInputs == 3 || slot.wiring.numInputs == 4)) {
        const bool wantsHidden = (slot.args.numBArgs > 0 && slot.args.bArgs != nullptr && slot.args.bArgs[0]);
        const int hidSi = (slot.wiring.numOutputs == 2) ? slot.wiring.outputSlotIndices[1] : -1;
        NDArray* hiddenOut =
            (hidSi >= 0 && hidSi < totalOutputSlots_) ? outputSlots_[hidSi] : nullptr;
        if (!wantsHidden || hiddenOut != nullptr) {
          NDArray* in0 = resolveSlotInput(0);
          NDArray* skip = resolveSlotInput(1);
          NDArray* gamma = resolveSlotInput(2);
          NDArray* bias = (slot.wiring.numInputs == 4) ? resolveSlotInput(3) : nullptr;
          const double eps = (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 1e-5f;
          if (in0 != nullptr && skip != nullptr && gamma != nullptr &&
              !in0->isEmpty() && !skip->isEmpty() && !gamma->isEmpty() &&
              in0->rankOf() >= 1 && isNativeFloatDt(in0->dataType()) &&
              skip->dataType() == in0->dataType() && skip->isSameShape(in0) &&
              isNativeFloatDt(gamma->dataType()) && gamma->rankOf() == 1 &&
              gamma->sizeAt(0) == in0->sizeAt(-1) &&
              outArr->dataType() == in0->dataType() && outArr->isSameShape(in0) &&
              (slot.wiring.numInputs == 3 ||
               (bias != nullptr && !bias->isEmpty() && bias->dataType() == in0->dataType() &&
                bias->rankOf() == 1 && bias->sizeAt(0) == in0->sizeAt(-1))) &&
              (slot.wiring.numOutputs == 1 ||
               (hiddenOut != nullptr && isWritableOwnedOutput(hidSi, hiddenOut) &&
                hiddenOut->dataType() == in0->dataType() &&
                hiddenOut->isSameShape(in0))) &&
              eps >= 0.0 && std::isfinite(eps)) {
            sd::ops::helpers::skipRmsNorm(LaunchContext::defaultContext(), in0, skip, gamma, bias,
                                          outArr, hiddenOut, eps);
            outArr->tickWriteHost();
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            if (hiddenOut != nullptr) {
              hiddenOut->tickWriteHost();
              dirtySlotGenerations_[hidSi] = currentDirtyGeneration_;
            }
            slot.bumpGeneration();
            return Status::OK;
          }
        }
      }
#endif
      if (outArr != nullptr && (c0 == 's' || c0 == 'g') && slot.wiring.numOutputs == 1 &&
          (outArr->dataType() == DataType::INT64 || outArr->dataType() == DataType::INT32) &&
          !outArr->isEmpty() && outArr->buffer() != nullptr) {
        const DataType outDt = outArr->dataType();
        if (slot.ident.opName == "shape_of" && slot.wiring.numInputs == 1) {
          NDArray* in0 = resolveSlotInput(0);
          if (in0 != nullptr) {
            const int rank = in0->rankOf();
            if (rank > 0 && outArr->rankOf() == 1 && outArr->lengthOf() == rank && outArr->strideAt(0) == 1) {
              if (outDt == DataType::INT64) {
                LongType* dst = outArr->bufferAsT<LongType>();
                for (int d = 0; d < rank; ++d) dst[d] = in0->sizeAt(d);
              } else {
                int32_t* dst = outArr->bufferAsT<int32_t>();
                for (int d = 0; d < rank; ++d) dst[d] = static_cast<int32_t>(in0->sizeAt(d));
              }
              outArr->tickWriteHost();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              slot.bumpGeneration();
              return Status::OK;
            }
          }
        } else if (slot.ident.opName == "size_at" && slot.wiring.numInputs == 1 &&
                   slot.args.numIArgs >= 1 && slot.args.iArgs != nullptr && outArr->lengthOf() == 1) {
          NDArray* in0 = resolveSlotInput(0);
          if (in0 != nullptr) {
            const int rank = in0->rankOf();
            LongType dim = slot.args.iArgs[0];
            if (dim < 0) dim += rank;
            if (dim >= 0 && dim < rank) {
              const LongType sz = in0->sizeAt(static_cast<int>(dim));
              if (outDt == DataType::INT64) {
                *outArr->bufferAsT<LongType>() = sz;
              } else {
                *outArr->bufferAsT<int32_t>() = static_cast<int32_t>(sz);
              }
              outArr->tickWriteHost();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              slot.bumpGeneration();
              return Status::OK;
            }
          }
        } else if (slot.ident.opName == "stack" && slot.wiring.numInputs >= 1 &&
                   slot.wiring.numInputs <= 8 && outArr->rankOf() == 1 &&
                   outArr->lengthOf() == slot.wiring.numInputs && outArr->strideAt(0) == 1 &&
                   (slot.args.numIArgs == 0 ||
                    (slot.args.iArgs != nullptr && (slot.args.iArgs[0] == 0 || slot.args.iArgs[0] == -1)))) {
          NDArray* inPtrs[8];
          bool allOk = true;
          for (int k = 0; k < slot.wiring.numInputs; ++k) {
            NDArray* ink = resolveSlotInput(k);
            if (ink == nullptr || ink->isEmpty() || ink->buffer() == nullptr ||
                ink->rankOf() > 1 || ink->lengthOf() != 1 || ink->dataType() != outDt) {
              allOk = false;
              break;
            }
            inPtrs[k] = ink;
          }
          if (allOk) {
            if (outDt == DataType::INT64) {
              LongType* dst = outArr->bufferAsT<LongType>();
              for (int k = 0; k < slot.wiring.numInputs; ++k) dst[k] = *inPtrs[k]->bufferAsT<LongType>();
            } else {
              int32_t* dst = outArr->bufferAsT<int32_t>();
              for (int k = 0; k < slot.wiring.numInputs; ++k) dst[k] = *inPtrs[k]->bufferAsT<int32_t>();
            }
            outArr->tickWriteHost();
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            slot.bumpGeneration();
            return Status::OK;
          }
        } else if (slot.ident.opName == "gather" && slot.wiring.numInputs == 2 &&
                   outArr->lengthOf() == 1 && slot.args.numIArgs <= 1 &&
                   (slot.args.numIArgs == 0 ||
                    (slot.args.iArgs != nullptr && (slot.args.iArgs[0] == 0 || slot.args.iArgs[0] == -1)))) {
          NDArray* data = resolveSlotInput(0);
          NDArray* idxArr = resolveSlotInput(1);
          if (data != nullptr && idxArr != nullptr && !data->isEmpty() && !idxArr->isEmpty() &&
              data->buffer() != nullptr && idxArr->buffer() != nullptr &&
              data->rankOf() == 1 && data->strideAt(0) == 1 && data->dataType() == outDt &&
              idxArr->lengthOf() == 1 && outArr->rankOf() == idxArr->rankOf() &&
              (idxArr->dataType() == DataType::INT64 || idxArr->dataType() == DataType::INT32)) {
            LongType idx = (idxArr->dataType() == DataType::INT64)
                               ? *idxArr->bufferAsT<LongType>()
                               : static_cast<LongType>(*idxArr->bufferAsT<int32_t>());
            const LongType len = data->lengthOf();
            if (idx < 0) idx += len;
            if (idx >= 0 && idx < len) {
              if (outDt == DataType::INT64) {
                *outArr->bufferAsT<LongType>() = data->bufferAsT<LongType>()[idx];
              } else {
                *outArr->bufferAsT<int32_t>() = data->bufferAsT<int32_t>()[idx];
              }
              outArr->tickWriteHost();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              slot.bumpGeneration();
              return Status::OK;
            }
          }
        }
      }
      // Inline CPU fast path for tiny INT64/INT32 elementwise ops (add/subtract/multiply/floordiv/floormod)
      // and scalar-broadcast FP32 add/subtract/multiply (e.g. Piper dp.flows spline index math & encoder
      // shape arithmetic), bypassing full DeclarableOp/Context/ShapeUtils dispatch overhead.
      if (allowDirectCpuOps && outArr != nullptr && !outArr->isEmpty() && outArr->buffer() != nullptr &&
          slot.wiring.numOutputs == 1 && slot.wiring.numInputs == 2 &&
          (c0 == 'a' || c0 == 's' || c0 == 'm' || c0 == 'f')) {
        const DataType outDt = outArr->dataType();
        const LongType outLen = outArr->lengthOf();
        const bool outDenseC =
            shape::strideDescendingCAscendingF(outArr->shapeInfo()) &&
            (outArr->rankOf() <= 1 || outArr->ordering() == 'c');
        if (outDenseC && outLen >= 1 && outLen <= 8192 &&
            (outDt == DataType::INT64 || outDt == DataType::INT32 || outDt == DataType::FLOAT32)) {
          int opKind = -1;
          if (c0 == 'a' && slot.ident.opName == "add") opKind = 0;
          else if (c0 == 's' && slot.ident.opName == "subtract") opKind = 1;
          else if (c0 == 'm' && slot.ident.opName == "multiply") opKind = 2;
          else if (c0 == 'f' && outDt != DataType::FLOAT32 && slot.ident.opName == "floordiv") opKind = 3;
          else if (c0 == 'f' && outDt != DataType::FLOAT32 && slot.ident.opName == "floormod") opKind = 4;
          if (opKind >= 0) {
            NDArray* x = resolveSlotInput(0);
            NDArray* y = resolveSlotInput(1);
            if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
                x->buffer() != nullptr && y->buffer() != nullptr &&
                x->dataType() == outDt && y->dataType() == outDt) {
              const bool xScalar = (x->lengthOf() == 1);
              const bool yScalar = (y->lengthOf() == 1);
              const bool xMatch = xScalar || (x->isSameShape(outArr) &&
                                              shape::strideDescendingCAscendingF(x->shapeInfo()) &&
                                              (x->rankOf() <= 1 || x->ordering() == 'c'));
              const bool yMatch = yScalar || (y->isSameShape(outArr) &&
                                              shape::strideDescendingCAscendingF(y->shapeInfo()) &&
                                              (y->rankOf() <= 1 || y->ordering() == 'c'));
              if (xMatch && yMatch) {
                if (outDt == DataType::FLOAT32) {
                  const float* xp = x->bufferAsT<float>();
                  const float* yp = y->bufferAsT<float>();
                  float* zp = outArr->bufferAsT<float>();
                  if (!xScalar && yScalar) {
                    const float yv = yp[0];
                    if (opKind == 0) { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xp[i] + yv; }
                    else if (opKind == 1) { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xp[i] - yv; }
                    else { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xp[i] * yv; }
                  } else if (xScalar && !yScalar) {
                    const float xv = xp[0];
                    if (opKind == 0) { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xv + yp[i]; }
                    else if (opKind == 1) { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xv - yp[i]; }
                    else { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xv * yp[i]; }
                  } else if (xScalar && yScalar) {
                    zp[0] = (opKind == 0) ? (xp[0] + yp[0]) : ((opKind == 1) ? (xp[0] - yp[0]) : (xp[0] * yp[0]));
                  } else {
                    if (opKind == 0) { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xp[i] + yp[i]; }
                    else if (opKind == 1) { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xp[i] - yp[i]; }
                    else { PRAGMA_OMP_SIMD for (LongType i = 0; i < outLen; ++i) zp[i] = xp[i] * yp[i]; }
                  }
                  outArr->tickWriteHost();
                  dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                  slot.bumpGeneration();
                  return Status::OK;
                } else {
                  auto runIntOp = [&](auto tag) -> bool {
                    using IT = decltype(tag);
                    const IT* xp = x->bufferAsT<IT>();
                    const IT* yp = y->bufferAsT<IT>();
                    IT* zp = outArr->bufferAsT<IT>();
                    const IT x0 = xp[0];
                    const IT y0 = yp[0];
                    if (opKind == 0) {
                      for (LongType i = 0; i < outLen; ++i) zp[i] = (xScalar ? x0 : xp[i]) + (yScalar ? y0 : yp[i]);
                      return true;
                    } else if (opKind == 1) {
                      for (LongType i = 0; i < outLen; ++i) zp[i] = (xScalar ? x0 : xp[i]) - (yScalar ? y0 : yp[i]);
                      return true;
                    } else if (opKind == 2) {
                      for (LongType i = 0; i < outLen; ++i) zp[i] = (xScalar ? x0 : xp[i]) * (yScalar ? y0 : yp[i]);
                      return true;
                    } else {
                      const IT minVal = std::numeric_limits<IT>::min();
                      for (LongType i = 0; i < outLen; ++i) {
                        const IT a = xScalar ? x0 : xp[i];
                        const IT b = yScalar ? y0 : yp[i];
                        if (b == IT(0) || (a == minVal && b == IT(-1))) return false;
                      }
                      if (opKind == 3) {
                        for (LongType i = 0; i < outLen; ++i) {
                          const IT a = xScalar ? x0 : xp[i];
                          const IT b = yScalar ? y0 : yp[i];
                          IT q = a / b;
                          const IT r = a % b;
                          if (r != IT(0) && ((r < IT(0)) != (b < IT(0)))) --q;
                          zp[i] = q;
                        }
                      } else {
                        for (LongType i = 0; i < outLen; ++i) {
                          const IT a = xScalar ? x0 : xp[i];
                          const IT b = yScalar ? y0 : yp[i];
                          IT r = a % b;
                          if (r != IT(0) && ((r < IT(0)) != (b < IT(0)))) r += b;
                          zp[i] = r;
                        }
                      }
                      return true;
                    }
                  };
                  const bool intOk = (outDt == DataType::INT64) ? runIntOp(LongType{0}) : runIntOp(int32_t{0});
                  if (intOk) {
                    outArr->tickWriteHost();
                    dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                    slot.bumpGeneration();
                    return Status::OK;
                  }
                }
              }
            }
          }
        }
      }
      // Inline CPU fast path for tiny dense C-order gather (e.g. Piper dp.flows spline bin lookups).
      if (allowDirectCpuOps && outArr != nullptr && c0 == 'g' && slot.wiring.numOutputs == 1 &&
          slot.wiring.numInputs == 2 && slot.ident.opName == "gather" &&
          slot.args.numIArgs <= 1 && !outArr->isEmpty() && !outArr->isS() &&
          outArr->buffer() != nullptr && outArr->lengthOf() <= 8192 &&
          shape::strideDescendingCAscendingF(outArr->shapeInfo()) &&
          (outArr->rankOf() <= 1 || outArr->ordering() == 'c')) {
        NDArray* data = resolveSlotInput(0);
        NDArray* idxArr = resolveSlotInput(1);
        if (data != nullptr && idxArr != nullptr && !data->isEmpty() && !idxArr->isEmpty() &&
            data->buffer() != nullptr && idxArr->buffer() != nullptr &&
            data->dataBuffer() != outArr->dataBuffer() &&
            idxArr->dataBuffer() != outArr->dataBuffer() &&
            data->dataType() == outArr->dataType() &&
            (idxArr->dataType() == DataType::INT64 || idxArr->dataType() == DataType::INT32) &&
            shape::strideDescendingCAscendingF(data->shapeInfo()) &&
            (data->rankOf() <= 1 || data->ordering() == 'c') &&
            shape::strideDescendingCAscendingF(idxArr->shapeInfo()) &&
            (idxArr->rankOf() <= 1 || idxArr->ordering() == 'c')) {
          LongType axis = (slot.args.numIArgs == 1 && slot.args.iArgs != nullptr) ? slot.args.iArgs[0] : 0;
          const int dataRank = data->rankOf();
          if (axis < 0) axis += dataRank;
          if (dataRank >= 1 && axis >= 0 && axis < dataRank &&
              outArr->rankOf() == dataRank - 1 + idxArr->rankOf()) {
            LongType outer = 1;
            for (int d = 0; d < axis; ++d) outer *= data->sizeAt(d);
            const LongType axisLen = data->sizeAt(static_cast<int>(axis));
            LongType inner = 1;
            for (int d = static_cast<int>(axis) + 1; d < dataRank; ++d) inner *= data->sizeAt(d);
            const LongType numIdx = idxArr->lengthOf();
            if (outer * numIdx * inner == outArr->lengthOf()) {
              bool allInBounds = true;
              if (idxArr->dataType() == DataType::INT64) {
                const LongType* ip = idxArr->bufferAsT<LongType>();
                for (LongType j = 0; j < numIdx; ++j) {
                  if (ip[j] < 0 || ip[j] >= axisLen) { allInBounds = false; break; }
                }
              } else {
                const int32_t* ip = idxArr->bufferAsT<int32_t>();
                for (LongType j = 0; j < numIdx; ++j) {
                  if (ip[j] < 0 || ip[j] >= axisLen) { allInBounds = false; break; }
                }
              }
              if (allInBounds) {
                const size_t elemBytes = data->sizeOfT();
                const size_t innerBytes = static_cast<size_t>(inner) * elemBytes;
                const size_t inOuterBytes = static_cast<size_t>(axisLen) * innerBytes;
                const size_t outOuterBytes = static_cast<size_t>(numIdx) * innerBytes;
                const auto* inBase = static_cast<const uint8_t*>(data->bufferWithOffset(0));
                auto* outBase = static_cast<uint8_t*>(outArr->bufferWithOffset(0));
                const bool idx64 = (idxArr->dataType() == DataType::INT64);
                const LongType* ip64 = idx64 ? idxArr->bufferAsT<LongType>() : nullptr;
                const int32_t* ip32 = idx64 ? nullptr : idxArr->bufferAsT<int32_t>();
                for (LongType o = 0; o < outer; ++o) {
                  const uint8_t* inSlice = inBase + static_cast<size_t>(o) * inOuterBytes;
                  uint8_t* outSlice = outBase + static_cast<size_t>(o) * outOuterBytes;
                  if (innerBytes == 4) {
                    const auto* in32 = reinterpret_cast<const uint32_t*>(inSlice);
                    auto* out32 = reinterpret_cast<uint32_t*>(outSlice);
                    for (LongType j = 0; j < numIdx; ++j) {
                      const LongType idx = idx64 ? ip64[j] : static_cast<LongType>(ip32[j]);
                      out32[j] = in32[idx];
                    }
                  } else if (innerBytes == 8) {
                    const auto* in64 = reinterpret_cast<const uint64_t*>(inSlice);
                    auto* out64 = reinterpret_cast<uint64_t*>(outSlice);
                    for (LongType j = 0; j < numIdx; ++j) {
                      const LongType idx = idx64 ? ip64[j] : static_cast<LongType>(ip32[j]);
                      out64[j] = in64[idx];
                    }
                  } else {
                    for (LongType j = 0; j < numIdx; ++j) {
                      const LongType idx = idx64 ? ip64[j] : static_cast<LongType>(ip32[j]);
                      std::memcpy(outSlice + static_cast<size_t>(j) * innerBytes,
                                  inSlice + static_cast<size_t>(idx) * innerBytes, innerBytes);
                    }
                  }
                }
                outArr->tickWriteHost();
                dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                slot.bumpGeneration();
                return Status::OK;
              }
            }
          }
        }
      }
#if !defined(SD_TPU) && NOT_EXCLUDED(OP_onnx_multi_head_attention)
      if (allowDirectCpuOps && c0 == 'o' &&
          slot.wiring.numInputs >= 7 && slot.args.numIArgs >= 2 && slot.args.iArgs != nullptr &&
          slot.ident.opName == "onnx_multi_head_attention") {
        bool extraOutputsEmpty = true;
        for (int o = 1; o < slot.wiring.numOutputs; ++o) {
          const int esi = slot.wiring.outputSlotIndices[o];
          NDArray* eo = (esi >= 0 && esi < totalOutputSlots_) ? outputSlots_[esi] : nullptr;
          if (eo != nullptr && !eo->isEmpty()) {
            extraOutputsEmpty = false;
            break;
          }
        }
        if (extraOutputsEmpty) {
          NDArray* query = resolveSlotInput(0);
          NDArray* key = resolveSlotInput(1);
          NDArray* value = resolveSlotInput(2);
          NDArray* attnBias = resolveSlotInput(3);
          NDArray* pastKey = resolveSlotInput(4);
          NDArray* pastValue = resolveSlotInput(5);
          NDArray* cachePosInput = resolveSlotInput(6);
          NDArray* ropeCosInput = slot.wiring.numInputs > 7 ? resolveSlotInput(7) : nullptr;
          NDArray* ropeSinInput = slot.wiring.numInputs > 8 ? resolveSlotInput(8) : nullptr;
          const bool hasFusedRope =
              (ropeCosInput != nullptr && !ropeCosInput->isEmpty() && ropeCosInput->rankOf() > 0) ||
              (ropeSinInput != nullptr && !ropeSinInput->isEmpty() && ropeSinInput->rankOf() > 0);
          if (attnBias != nullptr && (attnBias->isEmpty() || attnBias->rankOf() == 0)) attnBias = nullptr;
          if (!hasFusedRope && query != nullptr && key != nullptr && value != nullptr &&
              !query->isEmpty() && !key->isEmpty() && !value->isEmpty() && !outArr->isEmpty() &&
              sd::ops::helpers::onnxMhaPastPresent(pastKey) &&
              sd::ops::helpers::onnxMhaPastPresent(pastValue) &&
              sd::ops::helpers::onnxMhaCachePositionUsable(cachePosInput) &&
              sd::graph::dspBufferConst(cachePosInput) != nullptr &&
              query->dataType() == DataType::FLOAT32 && key->dataType() == DataType::FLOAT32 &&
              value->dataType() == DataType::FLOAT32 && pastKey->dataType() == DataType::FLOAT32 &&
              pastValue->dataType() == DataType::FLOAT32 && outArr->dataType() == DataType::FLOAT32 &&
              (attnBias == nullptr || attnBias->dataType() == DataType::FLOAT32) &&
              query->rankOf() == 3 && key->rankOf() == 3 && value->rankOf() == 3 &&
              pastKey->rankOf() == 4 && pastValue->rankOf() == 4 && outArr->rankOf() == 3 &&
              query->sizeAt(1) == 1 && key->sizeAt(1) == 1 && value->sizeAt(1) == 1) {
            LongType hostPosition = 0;
            if (sd::readHostActualScalarAsLong(cachePosInput, &hostPosition)) {
              const sd::ops::helpers::KvWindowPair windows =
                  sd::ops::helpers::describeOnnxMhaKvWindows(key, value, pastKey, pastValue);
              const LongType numHeads = slot.args.iArgs[0];
              const LongType batch = query->sizeAt(0);
              const LongType hidden = query->sizeAt(2);
              if (windows.key.admits(hostPosition) && windows.value.admits(hostPosition) &&
                  numHeads > 0 && hidden > 0 && hidden % numHeads == 0 &&
                  key->sizeAt(0) == batch && value->sizeAt(0) == batch) {
                const LongType headDim = hidden / numHeads;
                const LongType kvHidden = key->sizeAt(2);
                if (headDim > 0 && kvHidden > 0 && kvHidden % headDim == 0) {
                  const LongType numKvHeads = kvHidden / headDim;
                  if (numKvHeads > 0 && numHeads % numKvHeads == 0 && value->sizeAt(2) % numKvHeads == 0) {
                    const LongType valueDim = value->sizeAt(2) / numKvHeads;
                    if (outArr->sizeAt(0) == batch && outArr->sizeAt(1) == 1 &&
                        outArr->sizeAt(2) == numHeads * valueDim) {
                      double scale = (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) ? slot.args.tArgs[0] : 0.0;
                      if (scale <= 0.0) {
                        scale = 1.0 / std::sqrt(static_cast<double>(headDim));
                      }
                      if (sd::detail::tryCpuOnnxMhaInPlaceDecode(query, key, value, pastKey, pastValue, outArr,
                                                                 attnBias, &hostPosition, numHeads, numKvHeads,
                                                                 headDim, valueDim, scale)) {
                        outArr->tickWriteHost();
                        pastKey->tickWriteHost();
                        pastValue->tickWriteHost();
                        dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                        const int pkSrc = slot.wiring.inputSourceIndices[4];
                        if (pkSrc >= 0 && pkSrc < totalOutputSlots_) {
                          dirtySlotGenerations_[pkSrc] = currentDirtyGeneration_;
                        }
                        const int pvSrc = slot.wiring.inputSourceIndices[5];
                        if (pvSrc >= 0 && pvSrc < totalOutputSlots_) {
                          dirtySlotGenerations_[pvSrc] = currentDirtyGeneration_;
                        }
                        slot.bumpGeneration();
                        return Status::OK;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
#endif
    }
    return cpuGapFast
               ? executeSlotGapFast(targetSlotIdx, externalArrays, numExt)
               : executeSlot(targetSlotIdx, externalArrays, numExt, stream);
#else
    return executeSlot(targetSlotIdx, externalArrays, numExt, stream);
#endif
  };

  auto* functionalHandle =
      dynamic_cast<FunctionalReplayHandle*>(seg.exec.replayHandle.get());
  auto recordFunctionalCommand =
      [&](FunctionalReplayCommandType type, int slotIndex, int argument = -1) -> bool {
    if (functionalHandle == nullptr ||
        functionalHandle->getState() != ReplayState::CAPTURING) {
      return true;
    }
    return functionalHandle->recordCommand(
        type, slots_[slotIndex].ident.op, slotIndex, argument);
  };

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  // O(1)-amortized dynamic slot retirement shared by both the live slot-by-slot loop
  // and FunctionalReplay fast path. For EMULATED_REPLAY segments, strictly internal slots
  // (producer >= startSlot) reclaim immediately mid-segment while cross-segment inputs
  // expiring inside this segment defer to pendingPostSegmentExpire until after
  // publishPointerSnapshot/commitPointerSnapshot completes.
  const bool deferCrossSegToPostCommit =
      (seg.def.selectedBackend == SelectedBackend::EMULATED_REPLAY);
  auto reclaimCpuIntermediatesAfterStep = [&](int completedStepIdx) {
    if (!reclaimCpuIntermediates || planCachePtr == nullptr || execStatePtr == nullptr) return;
    const auto& cache = *planCachePtr;
    auto& execState = *execStatePtr;
    const int cappedStep = std::min(completedStepIdx, seg.def.endSlot);
    auto enqueueExpiring = [&](int si) {
      if (si < 0 || si >= totalOutputSlots_ || outputSlots_[si] == nullptr) return;
      if (deferCrossSegToPostCommit && cache.slotProducer[si] >= 0 &&
          cache.slotProducer[si] < seg.def.startSlot) {
        const uint8_t st = execState.slotDynState[si];
        if (st != 3) {
          DataBuffer* curDb = outputSlots_[si]->dataBuffer();
          if (st == 1) {
            if (execState.slotTrackedBuf[si] != curDb) {
              execState.unmarkSlotLive(si);
              execState.markSlotLive(si, curDb, /*isPostSeg=*/true);
            } else {
              execState.slotDynState[si] = 3;
            }
          } else {
            execState.markSlotLive(si, curDb, /*isPostSeg=*/true);
          }
          execState.pendingPostSegmentExpire.push_back(si);
        }
      } else {
        const uint8_t st = execState.slotDynState[si];
        if (st != 2 && st != 3 && st != 4) {
          execState.markSlotExpired(si);
        }
      }
    };
    for (int ps = execState.lastReclaimSyncedStep + 1; ps <= cappedStep; ++ps) {
      auto trackOutputSlot = [&](int si) {
        if (si < 0 || si >= totalOutputSlots_) return;
        NDArray* arr = outputSlots_[si];
        if (arr == nullptr) return;
        const int lu = cache.cpuLastUse[si];
        if (lu < 0 || lu >= numSlots_) {
          if (execState.slotTrackedBuf[si] != nullptr) {
            execState.unmarkSlotLive(si);
            execState.slotDynState[si] = 0;
          }
          if (arr->dataBuffer() != nullptr) execState.pinnedBuffers.insert(arr->dataBuffer());
          return;
        }
        if (lu <= cappedStep) {
          enqueueExpiring(si);
        } else {
          DataBuffer* curDb = arr->dataBuffer();
          if (execState.slotDynState[si] == 0) {
            execState.markSlotLive(si, curDb, /*isPostSeg=*/false);
          } else if (execState.slotDynState[si] == 1 && execState.slotTrackedBuf[si] != curDb) {
            execState.unmarkSlotLive(si);
            execState.markSlotLive(si, curDb, /*isPostSeg=*/false);
          }
        }
      };
      const auto& psSlot = slots_[ps];
      for (int o = 0; o < psSlot.wiring.numOutputs; ++o) {
        trackOutputSlot(psSlot.wiring.outputSlotIndices[o]);
      }
      if (psSlot.fusedChain.isFusedChainHead && psSlot.fusedChain.fusedChainLength > 0) {
        const int chainLen = std::min(psSlot.fusedChain.fusedChainLength, MAX_FUSED_CHAIN);
        for (int ci = 0; ci < chainLen; ++ci) {
          const int memberStep = psSlot.fusedChain.fusedChainSlots[ci];
          if (memberStep < 0 || memberStep >= numSlots_) continue;
          const auto& memberSlot = slots_[memberStep];
          for (int o = 0; o < memberSlot.wiring.numOutputs; ++o) {
            trackOutputSlot(memberSlot.wiring.outputSlotIndices[o]);
          }
        }
      }
      for (int si = cache.expiringHead[ps]; si != -1; si = cache.expiringNext[si]) {
        enqueueExpiring(si);
      }
    }
    if (cappedStep > execState.lastReclaimSyncedStep) {
      execState.lastReclaimSyncedStep = cappedStep;
    }

    retireCpuExpiredSlotsImpl(
        cappedStep, cache.cpuLastUse, cache.slotCtxUserOffsets, cache.slotCtxUsers,
        protectedWeightBuffers_, deferredSlotDeletes_, outputSlots_, slotOwnership_,
        contextPool_, planOwnedArrays_, execState, cpuSbsReusePoolGuard.pool(),
        "CPU_LAST_USE_RELEASE");
  };
#endif

  const bool sbsProfileTiming =
      executionTimingEnabled_ ||
      (DSP_DIAG_ENABLED(TIMING) && dspDiagLevel() == DSP_LEVEL_FULL &&
       (seg.def.endSlot - seg.def.startSlot) >= 100 && seg.exec.executionCount == 0);
  struct SbsOpAgg {
    double totalUs = 0.0;
    double maxUs = 0.0;
    int count = 0;
  };
  struct SbsTopStep {
    std::string label;
    int slot = 0;
    double us = 0.0;
  };
  std::unordered_map<std::string, SbsOpAgg> sbsOpAgg;
  std::vector<SbsTopStep> sbsTopSteps;
  double sbsTotalUs = 0.0;
  if (sbsProfileTiming) sbsTopSteps.reserve(static_cast<size_t>(seg.def.endSlot - seg.def.startSlot + 1));

  // ── Fused CPU conv1d prologue/epilogue & MRF add3 in SBS & FunctionalReplay ──
  // Handles:
  //   1. conv1d -> (add | leakyrelu) [-> leakyrelu]
  //   2. leakyrelu -> conv1d [-> add [-> leakyrelu]]  (L1/L2-hot input prologue in fast_conv1d_s1_sgemm)
  //   3. add(a, b) -> add(s1, c) [-> multiply|divide(s2, scalar)] (single-pass AVX2/NEON MRF 3-way sum)
  // Eliminates multi-MB intermediate DRAM write+read passes & pool churn on x86_64 and ARM64 Pi 4B.
  auto tryRunSbsFusedConv1dEpilogue = [&](int sStart, int maxContig, int* outConsumed, const char** outLabel) -> bool {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    defined(HAVE_ONEDNN) && HAVE_ONEDNN
    if (hasControlFlow_ || streamIsCapturing || shapeOnlyMode_ || maxContig < 2 ||
        sStart < seg.def.startSlot || sStart + 1 > seg.def.endSlot ||
        sd::coverage::ledgerEnabled() || graph::OpTimingTracker::getInstance().isEnabled() ||
        sd::ops::platforms::KernelSelectionEnvironment::hasForcedEngine() ||
        sd::ops::platforms::KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) ||
        sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) ||
        sd::kernelspec::anyEpilogueOffered()) {
      return false;
    }
    const std::string& firstOp = slots_[sStart].ident.opName;
    const bool startIsConv = (firstOp == "conv1d");
    const bool startIsLeaky = (firstOp == "leakyrelu");
    const bool startIsAdd = (firstOp == "add");
    const bool startIsDeconv = (firstOp == "deconv2d");
    const bool startIsTanh = (firstOp == "tanh");
    const bool startIsSigmoid = (firstOp == "sigmoid");
    const bool startIsXwPlusB = (firstOp == "xw_plus_b");
    if (!startIsConv && !startIsLeaky && !startIsAdd && !startIsDeconv &&
        !startIsTanh && !startIsSigmoid && !startIsXwPlusB) {
      return false;
    }

    // On exec=0 (before shape freeze): only fuse when no graph backend will compile after exec=0
    // (GEM_SLOT_BY_SLOT, or jitMode=off with no resolvable graph backend candidate).
    const bool noGraphCompile = graphExecutionMode_ == GraphExecutionMode::GEM_SLOT_BY_SLOT ||
                                (!runtimeCompilationAllowed_ && getGraphBackendCandidates().empty());
    if (executeCount_ == 0 && !noGraphCompile) {
      return false;
    }

    auto slotFusableAllowInternalChain = [&](int idx) -> bool {
      const NativeSlot& sl = slots_[idx];
      if (sl.frozenConstantSlot() ||
          sl.needsPrezero() || sl.hasDynamicOutputSize() ||
          sl.flags.ltEpilogueType != 0 || sl.cf.controlFlowType != CF_NONE) {
        return false;
      }
      if (contextPool_[idx] != nullptr && contextPool_[idx]->engine() != samediff::ENGINE_ANY) {
        return false;
      }
      return sl.wiring.inputSourceIndices != nullptr && sl.wiring.outputSlotIndices != nullptr &&
             sl.wiring.numOutputs == 1;
    };

    auto slotFusableBase = [&](int idx) -> bool {
      if (!slotFusableAllowInternalChain(idx)) return false;
      const NativeSlot& sl = slots_[idx];
      return !sl.fusedChain.isFusedChainHead && !sl.fusedChain.isFusedChainTail;
    };

    if (startIsAdd) {
      if (slots_[sStart].fusedChain.isFusedChainTail ||
          !slotFusableAllowInternalChain(sStart) || !slotFusableAllowInternalChain(sStart + 1)) {
        return false;
      }
    } else if (!startIsXwPlusB) {
      if (!slotFusableBase(sStart) || slots_[sStart + 1].fusedChain.isFusedChainTail ||
          !slotFusableAllowInternalChain(sStart + 1)) {
        return false;
      }
    }

    struct SbsSlotUseCache {
      const NativeDynamicShapePlan* planPtr = nullptr;
      const NativeSlot* slotsPtr = nullptr;
      int numSlots = 0;
      int totalOutputSlots = 0;
      const int* reqPtr = nullptr;
      int numReq = 0;
      std::vector<uint32_t> useCount;
    };
    static thread_local SbsSlotUseCache tlUseCache;
    if (tlUseCache.planPtr != this || tlUseCache.slotsPtr != slots_ ||
        tlUseCache.numSlots != numSlots_ || tlUseCache.totalOutputSlots != totalOutputSlots_ ||
        tlUseCache.reqPtr != requestedOutputSlotIndices_ || tlUseCache.numReq != numRequestedOutputs_) {
      tlUseCache.planPtr = this;
      tlUseCache.slotsPtr = slots_;
      tlUseCache.numSlots = numSlots_;
      tlUseCache.totalOutputSlots = totalOutputSlots_;
      tlUseCache.reqPtr = requestedOutputSlotIndices_;
      tlUseCache.numReq = numRequestedOutputs_;
      tlUseCache.useCount.assign(static_cast<size_t>(totalOutputSlots_), 0);
      for (int s = 0; s < numSlots_; ++s) {
        const auto& sw = slots_[s].wiring;
        for (int i = 0; i < sw.numInputs; ++i) {
          const int src = sw.inputSourceIndices[i];
          if (src >= 0 && src < totalOutputSlots_) {
            ++tlUseCache.useCount[static_cast<size_t>(src)];
          }
        }
      }
      for (int i = 0; i < numRequestedOutputs_; ++i) {
        const int rsi = requestedOutputSlotIndices_[i];
        if (rsi >= 0 && rsi < totalOutputSlots_) {
          ++tlUseCache.useCount[static_cast<size_t>(rsi)];
        }
      }
    }

    // ── Pattern E: tanh(a) -> sigmoid(b) -> multiply(t, s) (or sigmoid -> tanh -> multiply) ──
    // Fuses Piper's 16x WaveNet flow gated activations into a single AVX2/NEON transcendental pass,
    // eliminating 32 intermediate buffers, 32 thread barriers, and 3x memory traffic.
    if (startIsTanh || startIsSigmoid) {
      if (maxContig < 3 || sStart + 2 > seg.def.endSlot ||
          !slotFusableBase(sStart) || !slotFusableBase(sStart + 1) || !slotFusableBase(sStart + 2)) {
        return false;
      }
      NativeSlot& s0 = slots_[sStart];
      NativeSlot& s1 = slots_[sStart + 1];
      NativeSlot& s2 = slots_[sStart + 2];
      const bool secondMatches = startIsTanh ? (s1.ident.opName == "sigmoid") : (s1.ident.opName == "tanh");
      if (!secondMatches || s2.ident.opName != "multiply" ||
          s0.wiring.numInputs != 1 || s1.wiring.numInputs != 1 || s2.wiring.numInputs != 2 ||
          s0.args.numIArgs != 0 || s0.args.numTArgs != 0 || s0.args.numDArgs != 0 ||
          s1.args.numIArgs != 0 || s1.args.numTArgs != 0 || s1.args.numDArgs != 0 ||
          s2.args.numIArgs != 0 || s2.args.numTArgs != 0 || s2.args.numDArgs != 0) {
        return false;
      }
      const int s0Out = s0.wiring.outputSlotIndices[0];
      const int s1Out = s1.wiring.outputSlotIndices[0];
      const int s2Out = s2.wiring.outputSlotIndices[0];
      if (s0Out < 0 || s0Out >= totalOutputSlots_ || s1Out < 0 || s1Out >= totalOutputSlots_ ||
          s2Out < 0 || s2Out >= totalOutputSlots_ ||
          s0Out == s1Out || s0Out == s2Out || s1Out == s2Out ||
          tlUseCache.useCount[static_cast<size_t>(s0Out)] != 1 ||
          tlUseCache.useCount[static_cast<size_t>(s1Out)] != 1 ||
          s1.wiring.inputSourceIndices[0] == s0Out) {
        return false;
      }
      const int m0 = s2.wiring.inputSourceIndices[0];
      const int m1 = s2.wiring.inputSourceIndices[1];
      if (!((m0 == s0Out && m1 == s1Out) || (m0 == s1Out && m1 == s0Out))) {
        return false;
      }
      if (sStart + 3 <= seg.def.endSlot && slots_[sStart + 3].fusedChain.isFusedChainTail) {
        return false;
      }
      const int tanhSrc = startIsTanh ? s0.wiring.inputSourceIndices[0] : s1.wiring.inputSourceIndices[0];
      const int sigSrc = startIsTanh ? s1.wiring.inputSourceIndices[0] : s0.wiring.inputSourceIndices[0];
      NDArray* tanhArr = planSourceArray(tanhSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      NDArray* sigArr = planSourceArray(sigSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      if (tanhArr == nullptr || sigArr == nullptr || tanhArr->isEmpty() || sigArr->isEmpty() ||
          tanhArr->dataType() != DataType::FLOAT32 || sigArr->dataType() != DataType::FLOAT32 ||
          tanhArr->dataBuffer() == nullptr || tanhArr->dataBuffer()->primary() == nullptr ||
          sigArr->dataBuffer() == nullptr || sigArr->dataBuffer()->primary() == nullptr ||
          tanhArr->hasPaddedBuffer() || sigArr->hasPaddedBuffer() ||
          !tanhArr->isSameShape(sigArr) ||
          !shape::isDenseRowMajor(tanhArr->shapeInfo()) || !shape::isDenseRowMajor(sigArr->shapeInfo())) {
        return false;
      }

      NDArray* outArr = outputSlots_[s2Out];
      if (outArr != nullptr) {
        const bool ownWritable =
            !outArr->isView() &&
            (slotOwnership_ == nullptr ||
             slotOwnership_[s2Out].ownership == BufferOwnership::SLOT_OWNED ||
             slotOwnership_[s2Out].ownership == BufferOwnership::WORKSPACE);
        if (!ownWritable || outArr->isEmpty() || outArr->dataType() != DataType::FLOAT32 ||
            outArr->dataBuffer() == nullptr || outArr->dataBuffer()->primary() == nullptr ||
            !outArr->isSameShape(tanhArr) || !shape::isDenseRowMajor(outArr->shapeInfo())) {
          return false;
        }
      } else {
        const int rank = tanhArr->rankOf();
        if (rank < 0 || rank > SD_MAX_RANK) return false;
        LongType outDims[SD_MAX_RANK];
        for (int d = 0; d < rank; ++d) outDims[d] = tanhArr->sizeAt(d);
        const LongType* wantShape =
            ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', rank, outDims);
        if (wantShape == nullptr) return false;
        if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
          outArr = cpuSbsReusePoolGuard.pool()->take(wantShape, DataType::FLOAT32, false);
        }
        if (outArr == nullptr) {
          outArr = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
        }
        writeOutputSlot(s2Out, outArr, "sbs-fused-gated-tanh-sigmoid");
        if (s2.shapeCache.cachedOutputShapes.empty()) {
          s2.shapeCache.cachedOutputShapes.push_back(wantShape);
        } else {
          s2.shapeCache.cachedOutputShapes[0] = wantShape;
        }
        if (contextPool_[sStart + 2] != nullptr) {
          contextPool_[sStart + 2]->setOutputArray(0, outArr);
        }
        if (slotOwnership_ != nullptr && outArr->dataBuffer() != nullptr) {
          resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, s2Out);
          auto& info = slotOwnership_[s2Out];
          info.deviceId = outArr->dataBuffer()->deviceId();
          info.ownership = BufferOwnership::SLOT_OWNED;
          info.parentSlotIdx = -1;
          info.dataBuffer = outArr->dataBuffer();
        }
      }
      if (outArr == nullptr || outArr->dataBuffer() == nullptr ||
          outArr->dataBuffer() == tanhArr->dataBuffer() || outArr->dataBuffer() == sigArr->dataBuffer()) {
        return false;
      }

      sd::ops::helpers::fusedGatedTanhSigmoidF32(
          static_cast<const float*>(tanhArr->bufferWithOffset(0)),
          static_cast<const float*>(sigArr->bufferWithOffset(0)),
          static_cast<float*>(outArr->bufferWithOffset(0)),
          tanhArr->lengthOf());
      outArr->tickWriteHost();
      dirtySlotGenerations_[s2Out] = currentDirtyGeneration_;
      for (int k = 0; k < 3; ++k) slots_[sStart + k].bumpGeneration();
      if (outConsumed != nullptr) *outConsumed = 3;
      if (outLabel != nullptr) *outLabel = "fused:gated_tanh_sigmoid";
      return true;
    }

#if NOT_EXCLUDED(OP_xw_plus_b)
    // ── Pattern F: xw_plus_b -> precise_gelu | relu ──
    // Fuses Kokoro ALBERT's 12x FFN linear -> precise_gelu layers (and generic linear -> relu)
    // by applying activation L1-hot per SGEMM output tile inside MmulHelper's spin pool.
    if (startIsXwPlusB) {
      NativeSlot& sXw = slots_[sStart];
      NativeSlot& sAct = slots_[sStart + 1];
      const bool actIsPreciseGelu =
          (sAct.ident.opName == "precise_gelu" && sAct.wiring.numInputs == 1 &&
           sAct.args.numIArgs == 0 && sAct.args.numTArgs == 0 && sAct.args.numDArgs == 0);
      const bool actIsRelu =
          (sAct.ident.opName == "relu" && sAct.wiring.numInputs == 1 &&
           sAct.args.numIArgs == 0 && sAct.args.numDArgs == 0 &&
           (sAct.args.numTArgs == 0 ||
            (sAct.args.numTArgs == 1 && sAct.args.tArgs != nullptr && sAct.args.tArgs[0] == 0.0)));
      if (!actIsPreciseGelu && !actIsRelu) return false;
      if (sXw.wiring.numInputs != 3 || sXw.args.numTArgs != 0 || sXw.args.numDArgs != 0) return false;
      const bool aTrans = (sXw.args.numIArgs > 0 && sXw.args.iArgs != nullptr && sXw.args.iArgs[0] != 0);
      const bool bTrans = (sXw.args.numIArgs > 1 && sXw.args.iArgs != nullptr && sXw.args.iArgs[1] != 0);
      const bool cTrans = (sXw.args.numIArgs > 2 && sXw.args.iArgs != nullptr && sXw.args.iArgs[2] != 0);
      if (aTrans || cTrans) return false;
      auto slotFusableForXwAct = [&](int idx) -> bool {
        const NativeSlot& sl = slots_[idx];
        if (sl.frozenConstantSlot() || sl.needsPrezero() || sl.hasDynamicOutputSize() ||
            sl.cf.controlFlowType != CF_NONE || sl.flags.ltEpilogue.activationPending != 0) {
          return false;
        }
        if (sl.flags.ltEpilogueType != 0) {
          const auto epAct = static_cast<kernelspec::EpilogueActivation>(sl.flags.ltEpilogue.activation);
          const bool epOkAct =
              (epAct == kernelspec::EpilogueActivation::NONE ||
               epAct == kernelspec::EpilogueActivation::GELU_TANH ||
               epAct == kernelspec::EpilogueActivation::GELU_ERF ||
               epAct == kernelspec::EpilogueActivation::RELU);
          const bool isBiasedMatmulChain =
              (sl.flags.ltEpilogue.producer == static_cast<uint8_t>(kernelspec::EpilogueProducer::BIASED_MATMUL));
          if (!isBiasedMatmulChain || !epOkAct) return false;
        }
        if (contextPool_[idx] != nullptr && contextPool_[idx]->engine() != samediff::ENGINE_ANY) {
          return false;
        }
        return sl.wiring.inputSourceIndices != nullptr && sl.wiring.outputSlotIndices != nullptr &&
               sl.wiring.numOutputs == 1;
      };
      if (sXw.fusedChain.isFusedChainTail || sAct.fusedChain.isFusedChainTail ||
          !slotFusableForXwAct(sStart) || !slotFusableForXwAct(sStart + 1)) {
        return false;
      }
      // Boundary guard: never split a FusionPass chain mid-chain.
      if (sStart + 2 <= seg.def.endSlot && slots_[sStart + 2].fusedChain.isFusedChainTail) {
        return false;
      }
      const int xwOut = sXw.wiring.outputSlotIndices[0];
      const int actOut = sAct.wiring.outputSlotIndices[0];
      if (xwOut < 0 || xwOut >= totalOutputSlots_ || actOut < 0 || actOut >= totalOutputSlots_ ||
          xwOut == actOut || tlUseCache.useCount[static_cast<size_t>(xwOut)] != 1 ||
          sAct.wiring.inputSourceIndices[0] != xwOut) {
        return false;
      }
      NDArray* xArr =
          planSourceArray(sXw.wiring.inputSourceIndices[0], externalArrays, numExt, outputSlots_, totalOutputSlots_);
      NDArray* wArr =
          planSourceArray(sXw.wiring.inputSourceIndices[1], externalArrays, numExt, outputSlots_, totalOutputSlots_);
      NDArray* bArr =
          planSourceArray(sXw.wiring.inputSourceIndices[2], externalArrays, numExt, outputSlots_, totalOutputSlots_);
      if (xArr == nullptr || wArr == nullptr || bArr == nullptr ||
          xArr->isEmpty() || wArr->isEmpty() || bArr->isEmpty() ||
          xArr->dataBuffer() == nullptr || xArr->dataBuffer()->primary() == nullptr ||
          wArr->dataBuffer() == nullptr || wArr->dataBuffer()->primary() == nullptr ||
          bArr->dataBuffer() == nullptr || bArr->dataBuffer()->primary() == nullptr ||
          xArr->dataType() != DataType::FLOAT32 || wArr->dataType() != DataType::FLOAT32 ||
          bArr->dataType() != DataType::FLOAT32 || wArr->rankOf() != 2 ||
          xArr->hasPaddedBuffer() || wArr->hasPaddedBuffer() || bArr->hasPaddedBuffer()) {
        return false;
      }
      const LongType wK = bTrans ? wArr->sizeAt(1) : wArr->sizeAt(0);
      const LongType N = bTrans ? wArr->sizeAt(0) : wArr->sizeAt(1);
      if (wK <= 0 || N <= 0 || bArr->lengthOf() != N || !shape::isDenseRowMajor(bArr->shapeInfo())) {
        return false;
      }
      const int xRank = xArr->rankOf();
      const bool isRank2 = (xRank == 2 && xArr->sizeAt(0) >= 1 && xArr->sizeAt(1) == wK);
      const bool isRank3 = (xRank == 3 && xArr->sizeAt(0) >= 1 && xArr->sizeAt(1) >= 1 && xArr->sizeAt(2) == wK);
      if (!isRank2 && !isRank3) return false;
      LongType outDims[3] = {xArr->sizeAt(0), isRank2 ? N : xArr->sizeAt(1), N};
      NDArray* outArr = outputSlots_[actOut];
      bool reuseExisting =
          (outArr != nullptr && outArr->dataType() == DataType::FLOAT32 && outArr->rankOf() == xRank &&
           !outArr->isEmpty() && outArr->dataBuffer() != nullptr && outArr->dataBuffer()->primary() != nullptr &&
           !outArr->hasPaddedBuffer() && shape::isDenseRowMajor(outArr->shapeInfo()) &&
           outArr->dataBuffer() != xArr->dataBuffer() && outArr->dataBuffer() != wArr->dataBuffer() &&
           outArr->dataBuffer() != bArr->dataBuffer());
      if (reuseExisting) {
        for (int d = 0; d < xRank; ++d) {
          if (outArr->sizeAt(d) != outDims[d]) {
            reuseExisting = false;
            break;
          }
        }
      }
      bool newlyCreated = false;
      const LongType* wantShape = nullptr;
      if (!reuseExisting) {
        wantShape = ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', xRank, outDims);
        if (wantShape == nullptr) return false;
        outArr = nullptr;
        if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
          outArr = cpuSbsReusePoolGuard.pool()->take(wantShape, DataType::FLOAT32, false);
        }
        if (outArr == nullptr) {
          outArr = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
        }
        newlyCreated = true;
      }
      if (outArr == nullptr || outArr->dataBuffer() == nullptr || outArr->dataBuffer()->primary() == nullptr ||
          outArr->dataBuffer() == xArr->dataBuffer() || outArr->dataBuffer() == wArr->dataBuffer() ||
          outArr->dataBuffer() == bArr->dataBuffer()) {
        if (newlyCreated && outArr != nullptr) {
          if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
            cpuSbsReusePoolGuard.pool()->put(outArr);
          } else {
            delete outArr;
          }
        }
        return false;
      }
      const int postAct = actIsPreciseGelu ? 1 : 2;
      if (!sd::detail::tryRunCpuSpinMatmulBiasActF32(xArr, wArr, bArr, outArr, bTrans, postAct)) {
        if (newlyCreated) {
          if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
            cpuSbsReusePoolGuard.pool()->put(outArr);
          } else {
            delete outArr;
          }
        }
        return false;
      }
      if (newlyCreated) {
        writeOutputSlot(actOut, outArr, "sbs-fused-xw-plus-b-act");
        if (sAct.shapeCache.cachedOutputShapes.empty()) {
          sAct.shapeCache.cachedOutputShapes.push_back(wantShape);
        } else {
          sAct.shapeCache.cachedOutputShapes[0] = wantShape;
        }
        if (contextPool_[sStart + 1] != nullptr) {
          contextPool_[sStart + 1]->setOutputArray(0, outArr);
        }
        if (slotOwnership_ != nullptr && outArr->dataBuffer() != nullptr) {
          resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, actOut);
          auto& info = slotOwnership_[actOut];
          info.deviceId = outArr->dataBuffer()->deviceId();
          info.ownership = BufferOwnership::SLOT_OWNED;
          info.parentSlotIdx = -1;
          info.dataBuffer = outArr->dataBuffer();
        }
      }
      outArr->tickWriteHost();
      dirtySlotGenerations_[actOut] = currentDirtyGeneration_;
      slots_[sStart].bumpGeneration();
      slots_[sStart + 1].bumpGeneration();
      if (outConsumed != nullptr) *outConsumed = 2;
      if (outLabel != nullptr) *outLabel = actIsPreciseGelu ? "fused:xw_plus_b_precise_gelu" : "fused:xw_plus_b_relu";
      return true;
    }
#endif

    // ── Pattern D: deconv2d(1D NCHW) -> squeeze(axis=2) [-> leakyrelu] ──
    // Eliminates Piper HiFi-GAN's 3x 4D deconv intermediate buffers, 3x squeeze ops, and 3x 15 MB DRAM
    // reads in standalone leakyrelu by emitting both squeezed and leakyrelu outputs L1-hot per tile.
    if (startIsDeconv) {
      NativeSlot& sDec = slots_[sStart];
      NativeSlot& sSq = slots_[sStart + 1];
      if ((sDec.wiring.numInputs != 2 && sDec.wiring.numInputs != 3) ||
          sDec.args.numIArgs < 9 || sDec.args.iArgs == nullptr ||
          sDec.args.numTArgs != 0 || sDec.args.numDArgs != 0 ||
          sSq.ident.opName != "squeeze" || (sSq.wiring.numInputs != 1 && sSq.wiring.numInputs != 2) ||
          sSq.args.numTArgs != 0 || sSq.args.numDArgs != 0) {
        return false;
      }
      const int decOutSi = sDec.wiring.outputSlotIndices[0];
      const int sqOutSi = sSq.wiring.outputSlotIndices[0];
      if (decOutSi < 0 || decOutSi >= totalOutputSlots_ || sqOutSi < 0 || sqOutSi >= totalOutputSlots_ ||
          decOutSi == sqOutSi || sSq.wiring.inputSourceIndices[0] != decOutSi ||
          tlUseCache.useCount[static_cast<size_t>(decOutSi)] != 1) {
        return false;
      }
      // Verify squeeze removes only axis 2 (height==1) of the 4D NCHW deconv2d output [bS, oC, 1, oW] -> [bS, oC, oW].
      bool sqAxis2Only = false;
      if (sSq.args.numIArgs == 1 && sSq.args.iArgs != nullptr) {
        const LongType a = sSq.args.iArgs[0];
        sqAxis2Only = (a == 2 || a == -2);
      } else if (sSq.args.numIArgs == 0 && sSq.wiring.numInputs == 2) {
        NDArray* axArr = planSourceArray(sSq.wiring.inputSourceIndices[1], externalArrays, numExt, outputSlots_,
                                         totalOutputSlots_);
        if (axArr != nullptr && axArr->lengthOf() == 1 &&
            axArr->dataBuffer() != nullptr && axArr->dataBuffer()->primary() != nullptr) {
          LongType a = 0;
          if (axArr->dataType() == DataType::INT64) a = *static_cast<const int64_t*>(axArr->bufferWithOffset(0));
          else if (axArr->dataType() == DataType::INT32) a = *static_cast<const int32_t*>(axArr->bufferWithOffset(0));
          else a = -999;
          sqAxis2Only = (a == 2 || a == -2);
        }
      }
      if (!sqAxis2Only) return false;

      const LongType sH = sDec.args.iArgs[2];
      const LongType sW = sDec.args.iArgs[3];
      const LongType pH = sDec.args.iArgs[4];
      const LongType pW = sDec.args.iArgs[5];
      const LongType dH = sDec.args.iArgs[6];
      const LongType dW = sDec.args.iArgs[7];
      const LongType isSameMode = sDec.args.iArgs[8];
      const bool isNCHW = (sDec.args.numIArgs > 9 ? (sDec.args.iArgs[9] == 0) : true);
      const int wFormat = static_cast<int>(sDec.args.numIArgs > 10 ? sDec.args.iArgs[10] : 0);
      if (!isNCHW || isSameMode != 0 || sH != 1 || pH != 0 || dH != 1 || dW != 1 || sW <= 1 || pW < 0 ||
          wFormat < 0 || wFormat > 2) {
        return false;
      }

      NDArray* xArr = planSourceArray(sDec.wiring.inputSourceIndices[0], externalArrays, numExt, outputSlots_,
                                      totalOutputSlots_);
      NDArray* wArr = planSourceArray(sDec.wiring.inputSourceIndices[1], externalArrays, numExt, outputSlots_,
                                      totalOutputSlots_);
      NDArray* bArr = (sDec.wiring.numInputs == 3)
                          ? planSourceArray(sDec.wiring.inputSourceIndices[2], externalArrays, numExt, outputSlots_,
                                            totalOutputSlots_)
                          : nullptr;
      if (xArr == nullptr || wArr == nullptr || xArr->isEmpty() || wArr->isEmpty() ||
          xArr->dataType() != DataType::FLOAT32 || wArr->dataType() != DataType::FLOAT32 ||
          xArr->dataBuffer() == nullptr || xArr->dataBuffer()->primary() == nullptr ||
          wArr->dataBuffer() == nullptr || wArr->dataBuffer()->primary() == nullptr ||
          xArr->hasPaddedBuffer() || wArr->hasPaddedBuffer() ||
          xArr->rankOf() != 4 || wArr->rankOf() != 4 || !shape::isDenseRowMajor(xArr->shapeInfo()) ||
          (bArr != nullptr && (bArr->isEmpty() || bArr->dataType() != DataType::FLOAT32 ||
                               bArr->dataBuffer() == nullptr || bArr->dataBuffer()->primary() == nullptr ||
                               bArr->hasPaddedBuffer() || !shape::isDenseRowMajor(bArr->shapeInfo())))) {
        return false;
      }
      const int axKh = (wFormat == 0) ? 0 : (wFormat == 1 ? 2 : 1);
      const int axKw = (wFormat == 0) ? 1 : (wFormat == 1 ? 3 : 2);
      const int axOc = (wFormat == 0) ? 2 : (wFormat == 1 ? 1 : 3);
      const int axIc = (wFormat == 0) ? 3 : 0;
      const LongType kH = sDec.args.iArgs[0] > 0 ? sDec.args.iArgs[0] : wArr->sizeAt(axKh);
      const LongType kW = sDec.args.iArgs[1] > 0 ? sDec.args.iArgs[1] : wArr->sizeAt(axKw);
      const LongType bS = xArr->sizeAt(0);
      const LongType iC = xArr->sizeAt(1);
      const LongType iH = xArr->sizeAt(2);
      const LongType iW = xArr->sizeAt(3);
      const LongType oC = wArr->sizeAt(axOc);
      if (kH != 1 || iH != 1 || kW < sW || (kW % sW) != 0 || bS < 1 || iC < 1 || iW < 1 || oC < 1 ||
          wArr->sizeAt(axIc) != iC || wArr->sizeAt(axKh) != 1 || wArr->sizeAt(axKw) != kW ||
          (bArr != nullptr && bArr->lengthOf() != oC)) {
        return false;
      }
      const LongType oW = sW * (iW - 1) + kW - 2 * pW;
      if (oW < 1) return false;

      // Optional trailing leakyrelu(squeezeOut) — dual-output fusion when squeezeOut has external consumers too.
      bool hasLeaky = false;
      int leakyOutSi = -1;
      float leakyAlpha = 0.01f;
      if (maxContig >= 3 && sStart + 2 <= seg.def.endSlot && slotFusableBase(sStart + 2) &&
          slots_[sStart + 2].ident.opName == "leakyrelu" &&
          slots_[sStart + 2].wiring.numInputs == 1 &&
          slots_[sStart + 2].wiring.inputSourceIndices[0] == sqOutSi &&
          slots_[sStart + 2].args.numIArgs == 0 && slots_[sStart + 2].args.numDArgs == 0 &&
          (slots_[sStart + 2].args.numTArgs == 0 ||
           (slots_[sStart + 2].args.numTArgs == 1 && slots_[sStart + 2].args.tArgs != nullptr))) {
        const int candLeakyOut = slots_[sStart + 2].wiring.outputSlotIndices[0];
        if (candLeakyOut >= 0 && candLeakyOut < totalOutputSlots_ &&
            candLeakyOut != sqOutSi && candLeakyOut != decOutSi) {
          hasLeaky = true;
          leakyOutSi = candLeakyOut;
          if (slots_[sStart + 2].args.numTArgs >= 1 && slots_[sStart + 2].args.tArgs != nullptr) {
            leakyAlpha = static_cast<float>(slots_[sStart + 2].args.tArgs[0]);
          }
        }
      }

      LongType outDims3[3] = {bS, oC, oW};
      auto acquireOut3D = [&](int targetSi, const char* tag) -> NDArray* {
        NDArray* arr = outputSlots_[targetSi];
        if (arr != nullptr) {
          const bool ownWritable =
              !arr->isView() &&
              (slotOwnership_ == nullptr ||
               slotOwnership_[targetSi].ownership == BufferOwnership::SLOT_OWNED ||
               slotOwnership_[targetSi].ownership == BufferOwnership::WORKSPACE);
          if (!ownWritable || arr->isEmpty() || arr->dataType() != DataType::FLOAT32 ||
              arr->dataBuffer() == nullptr || arr->dataBuffer()->primary() == nullptr ||
              arr->rankOf() != 3 || !shape::isDenseRowMajor(arr->shapeInfo()) ||
              arr->sizeAt(0) != bS || arr->sizeAt(1) != oC || arr->sizeAt(2) != oW) {
            return nullptr;
          }
          return arr;
        }
        const LongType* wantShape =
            ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', 3, outDims3);
        if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
          arr = cpuSbsReusePoolGuard.pool()->take(wantShape, DataType::FLOAT32, false);
        }
        if (arr == nullptr) {
          arr = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
        }
        writeOutputSlot(targetSi, arr, tag);
        if (slotOwnership_ != nullptr && arr->dataBuffer() != nullptr) {
          resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, targetSi);
          auto& info = slotOwnership_[targetSi];
          info.deviceId = arr->dataBuffer()->deviceId();
          info.ownership = BufferOwnership::SLOT_OWNED;
          info.parentSlotIdx = -1;
          info.dataBuffer = arr->dataBuffer();
        }
        return arr;
      };

      auto canAcquireOut3D = [&](int targetSi) -> bool {
        NDArray* arr = outputSlots_[targetSi];
        if (arr == nullptr) return true;
        const bool ownWritable =
            !arr->isView() &&
            (slotOwnership_ == nullptr ||
             slotOwnership_[targetSi].ownership == BufferOwnership::SLOT_OWNED ||
             slotOwnership_[targetSi].ownership == BufferOwnership::WORKSPACE);
        return ownWritable && !arr->isEmpty() && arr->dataType() == DataType::FLOAT32 &&
               arr->dataBuffer() != nullptr && arr->dataBuffer()->primary() != nullptr &&
               arr->rankOf() == 3 && shape::isDenseRowMajor(arr->shapeInfo()) &&
               arr->sizeAt(0) == bS && arr->sizeAt(1) == oC && arr->sizeAt(2) == oW &&
               arr->dataBuffer() != xArr->dataBuffer() && arr->dataBuffer() != wArr->dataBuffer() &&
               (bArr == nullptr || arr->dataBuffer() != bArr->dataBuffer());
      };
      if (!canAcquireOut3D(sqOutSi) || (hasLeaky && !canAcquireOut3D(leakyOutSi))) {
        return false;
      }

      NDArray* sqOutArr = acquireOut3D(sqOutSi, "sbs-fused-deconv2d-squeeze");
      if (sqOutArr == nullptr || sqOutArr->dataBuffer() == nullptr ||
          sqOutArr->dataBuffer() == xArr->dataBuffer() || sqOutArr->dataBuffer() == wArr->dataBuffer() ||
          (bArr != nullptr && sqOutArr->dataBuffer() == bArr->dataBuffer())) {
        return false;
      }
      NDArray* leakyOutArr = nullptr;
      if (hasLeaky) {
        leakyOutArr = acquireOut3D(leakyOutSi, "sbs-fused-deconv2d-squeeze-leakyrelu");
        if (leakyOutArr == nullptr || leakyOutArr->dataBuffer() == nullptr ||
            leakyOutArr->dataBuffer() == sqOutArr->dataBuffer() ||
            leakyOutArr->dataBuffer() == xArr->dataBuffer() || leakyOutArr->dataBuffer() == wArr->dataBuffer() ||
            (bArr != nullptr && leakyOutArr->dataBuffer() == bArr->dataBuffer())) {
          return false;
        }
      }

      if (!sd::ops::platforms::tryRunOneDnnFast1dDeconvWithLeakyOutF32(
              xArr, wArr, bArr, sqOutArr, leakyOutArr, leakyAlpha, kW, sW, pW, dW, iW, oW, wFormat)) {
        return false;
      }
      sqOutArr->tickWriteHost();
      dirtySlotGenerations_[sqOutSi] = currentDirtyGeneration_;
      if (hasLeaky && leakyOutArr != nullptr) {
        leakyOutArr->tickWriteHost();
        dirtySlotGenerations_[leakyOutSi] = currentDirtyGeneration_;
      }
      const int consumed = hasLeaky ? 3 : 2;
      for (int k = 0; k < consumed; ++k) slots_[sStart + k].bumpGeneration();
      if (outConsumed != nullptr) *outConsumed = consumed;
      if (outLabel != nullptr) {
        *outLabel = hasLeaky ? "fused:deconv2d_squeeze_leakyrelu" : "fused:deconv2d_squeeze";
      }
      return true;
    }

    // ── Pattern A: add(a, b) -> add(s1, c) [-> multiply|divide(s2, scalar)] [-> leakyrelu] ──
    if (startIsAdd) {
      NativeSlot& s0 = slots_[sStart];
      NativeSlot& s1 = slots_[sStart + 1];
      if (s1.ident.opName != "add" ||
          s0.wiring.numInputs != 2 || s1.wiring.numInputs != 2 ||
          s0.args.numIArgs != 0 || s0.args.numTArgs != 0 || s0.args.numDArgs != 0 ||
          s1.args.numIArgs != 0 || s1.args.numTArgs != 0 || s1.args.numDArgs != 0) {
        return false;
      }
      const int s0Out = s0.wiring.outputSlotIndices[0];
      const int s1Out = s1.wiring.outputSlotIndices[0];
      if (s0Out < 0 || s0Out >= totalOutputSlots_ || s1Out < 0 || s1Out >= totalOutputSlots_ ||
          s0Out == s1Out || tlUseCache.useCount[static_cast<size_t>(s0Out)] != 1) {
        return false;
      }
      int cSrc = 0;
      if (s1.wiring.inputSourceIndices[0] == s0Out && s1.wiring.inputSourceIndices[1] != s0Out) {
        cSrc = s1.wiring.inputSourceIndices[1];
      } else if (s1.wiring.inputSourceIndices[1] == s0Out && s1.wiring.inputSourceIndices[0] != s0Out) {
        cSrc = s1.wiring.inputSourceIndices[0];
      } else {
        return false;
      }
      NDArray* aArr = planSourceArray(s0.wiring.inputSourceIndices[0], externalArrays, numExt, outputSlots_, totalOutputSlots_);
      NDArray* bArr = planSourceArray(s0.wiring.inputSourceIndices[1], externalArrays, numExt, outputSlots_, totalOutputSlots_);
      NDArray* cArr = planSourceArray(cSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      if (aArr == nullptr || bArr == nullptr || cArr == nullptr ||
          aArr->isEmpty() || bArr->isEmpty() || cArr->isEmpty() ||
          aArr->dataType() != DataType::FLOAT32 || bArr->dataType() != DataType::FLOAT32 ||
          cArr->dataType() != DataType::FLOAT32 ||
          !shape::isDenseRowMajor(aArr->shapeInfo()) || !shape::isDenseRowMajor(bArr->shapeInfo()) ||
          !shape::isDenseRowMajor(cArr->shapeInfo()) ||
          !aArr->isSameShape(bArr) || !aArr->isSameShape(cArr)) {
        return false;
      }
      int consumed = 2;
      int finalOutSi = s1Out;
      SbsAdd3ScaleMode scaleMode = SbsAdd3ScaleMode::NONE;
      float scaleVal = 1.0f;
      NDArray* scaleArr = nullptr;
      if (maxContig >= 3 && sStart + 2 <= seg.def.endSlot &&
          tlUseCache.useCount[static_cast<size_t>(s1Out)] == 1 && slotFusableAllowInternalChain(sStart + 2)) {
        NativeSlot& s2 = slots_[sStart + 2];
        const bool isMul = (s2.ident.opName == "multiply");
        const bool isDiv = (s2.ident.opName == "divide");
        if ((isMul || isDiv) && s2.wiring.numInputs == 2 &&
            s2.args.numIArgs == 0 && s2.args.numTArgs == 0 && s2.args.numDArgs == 0) {
          int scSrc = 0;
          bool scValid = false;
          if (s2.wiring.inputSourceIndices[0] == s1Out && s2.wiring.inputSourceIndices[1] != s1Out) {
            scSrc = s2.wiring.inputSourceIndices[1];
            scValid = true;
          } else if (isMul && s2.wiring.inputSourceIndices[1] == s1Out && s2.wiring.inputSourceIndices[0] != s1Out) {
            scSrc = s2.wiring.inputSourceIndices[0];
            scValid = true;
          }
          const int s2Out = s2.wiring.outputSlotIndices[0];
          if (scValid && s2Out >= 0 && s2Out < totalOutputSlots_ && s2Out != s0Out && s2Out != s1Out) {
            NDArray* candScale = planSourceArray(scSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
            if (candScale != nullptr && !candScale->isEmpty() && candScale->dataType() == DataType::FLOAT32 &&
                candScale->lengthOf() == 1 && candScale->rankOf() <= aArr->rankOf()) {
              scaleArr = candScale;
              scaleVal = *static_cast<const float*>(scaleArr->bufferWithOffset(0));
              scaleMode = isMul ? SbsAdd3ScaleMode::MUL : SbsAdd3ScaleMode::DIV;
              finalOutSi = s2Out;
              consumed = 3;
            }
          }
        }
      }

      bool applyLeaky = false;
      float leakyAlpha = 0.01f;
      if (maxContig >= consumed + 1 && sStart + consumed <= seg.def.endSlot &&
          tlUseCache.useCount[static_cast<size_t>(finalOutSi)] == 1 &&
          slotFusableAllowInternalChain(sStart + consumed)) {
        NativeSlot& sAct = slots_[sStart + consumed];
        if (sAct.ident.opName == "leakyrelu" && sAct.wiring.numInputs == 1 &&
            sAct.wiring.inputSourceIndices[0] == finalOutSi &&
            sAct.args.numIArgs == 0 && sAct.args.numDArgs == 0 &&
            (sAct.args.numTArgs == 0 || (sAct.args.numTArgs == 1 && sAct.args.tArgs != nullptr))) {
          const int actOut = sAct.wiring.outputSlotIndices[0];
          if (actOut >= 0 && actOut < totalOutputSlots_ && actOut != s0Out && actOut != s1Out && actOut != finalOutSi) {
            if (sAct.args.numTArgs >= 1 && sAct.args.tArgs != nullptr) {
              leakyAlpha = static_cast<float>(sAct.args.tArgs[0]);
            }
            applyLeaky = true;
            finalOutSi = actOut;
            ++consumed;
          }
        }
      }

      // Boundary guard: no FusionPass chain may start inside [sStart..sStart+consumed-1] and spill past it.
      if (sStart + consumed <= seg.def.endSlot && slots_[sStart + consumed].fusedChain.isFusedChainTail) {
        return false;
      }

      NDArray* outArr = outputSlots_[finalOutSi];
      if (outArr != nullptr) {
        const bool ownWritable =
            !outArr->isView() &&
            (slotOwnership_ == nullptr ||
             slotOwnership_[finalOutSi].ownership == BufferOwnership::SLOT_OWNED ||
             slotOwnership_[finalOutSi].ownership == BufferOwnership::WORKSPACE);
        if (!ownWritable || outArr->isEmpty() || outArr->dataType() != DataType::FLOAT32 ||
            !outArr->isSameShape(aArr) || !shape::isDenseRowMajor(outArr->shapeInfo())) {
          return false;
        }
      } else {
        const int rank = aArr->rankOf();
        if (rank < 0 || rank > SD_MAX_RANK) return false;
        LongType outDims[SD_MAX_RANK];
        for (int d = 0; d < rank; ++d) outDims[d] = aArr->sizeAt(d);
        const LongType* wantShape =
            ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', rank, outDims);
        if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
          outArr = cpuSbsReusePoolGuard.pool()->take(wantShape, DataType::FLOAT32, false);
        }
        if (outArr == nullptr) {
          outArr = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
        }
        const char* allocTag = applyLeaky
                                   ? (scaleMode != SbsAdd3ScaleMode::NONE ? "sbs-fused-add3-scale-leakyrelu"
                                                                          : "sbs-fused-add3-leakyrelu")
                                   : (scaleMode != SbsAdd3ScaleMode::NONE ? "sbs-fused-add3-scale" : "sbs-fused-add3");
        writeOutputSlot(finalOutSi, outArr, allocTag);
        if (slotOwnership_ != nullptr && outArr->dataBuffer() != nullptr) {
          resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, finalOutSi);
          auto& info = slotOwnership_[finalOutSi];
          info.deviceId = outArr->dataBuffer()->deviceId();
          info.ownership = BufferOwnership::SLOT_OWNED;
          info.parentSlotIdx = -1;
          info.dataBuffer = outArr->dataBuffer();
        }
      }
      if (outArr == nullptr || outArr->dataBuffer() == nullptr ||
          aArr->dataBuffer() == outArr->dataBuffer() || bArr->dataBuffer() == outArr->dataBuffer() ||
          cArr->dataBuffer() == outArr->dataBuffer() ||
          (scaleArr != nullptr && scaleArr->dataBuffer() == outArr->dataBuffer())) {
        return false;
      }
      sbsRunAdd3F32(static_cast<const float*>(aArr->bufferWithOffset(0)),
                    static_cast<const float*>(bArr->bufferWithOffset(0)),
                    static_cast<const float*>(cArr->bufferWithOffset(0)),
                    static_cast<float*>(outArr->bufferWithOffset(0)),
                    aArr->lengthOf(), scaleMode, scaleVal, applyLeaky, leakyAlpha);
      outArr->tickWriteHost();
      dirtySlotGenerations_[finalOutSi] = currentDirtyGeneration_;
      for (int k = 0; k < consumed; ++k) slots_[sStart + k].bumpGeneration();
      if (outConsumed != nullptr) *outConsumed = consumed;
      if (outLabel != nullptr) {
        if (applyLeaky) {
          *outLabel = (scaleMode != SbsAdd3ScaleMode::NONE) ? "fused:add3_scale_leakyrelu" : "fused:add3_leakyrelu";
        } else {
          *outLabel = (scaleMode != SbsAdd3ScaleMode::NONE) ? "fused:add3_scale" : "fused:add3";
        }
      }
      return true;
    }

    // ── Pattern B/C: [leakyrelu ->] conv1d [-> add | leakyrelu] [-> leakyrelu] ──
    const bool hasPreLeaky = startIsLeaky;
    const int sConv = hasPreLeaky ? (sStart + 1) : sStart;
    float inputLeakyAlpha = 0.01f;
    int xSrc = 0;
    int preLeakyOut = -1;
    if (hasPreLeaky) {
      NativeSlot& preSlot = slots_[sStart];
      if (preSlot.wiring.numInputs != 1 || preSlot.args.numIArgs != 0 || preSlot.args.numDArgs != 0 ||
          (preSlot.args.numTArgs != 0 && (preSlot.args.numTArgs != 1 || preSlot.args.tArgs == nullptr))) {
        return false;
      }
      preLeakyOut = preSlot.wiring.outputSlotIndices[0];
      if (preLeakyOut < 0 || preLeakyOut >= totalOutputSlots_ ||
          tlUseCache.useCount[static_cast<size_t>(preLeakyOut)] != 1) {
        return false;
      }
      if (preSlot.args.numTArgs >= 1 && preSlot.args.tArgs != nullptr) {
        inputLeakyAlpha = static_cast<float>(preSlot.args.tArgs[0]);
      }
      xSrc = preSlot.wiring.inputSourceIndices[0];
    }

    NativeSlot& convSlot = slots_[sConv];
    if (convSlot.ident.opName != "conv1d") return false;
    const auto& wConv = convSlot.wiring;
    const auto& aConv = convSlot.args;
    if ((wConv.numInputs != 2 && wConv.numInputs != 3) || aConv.numIArgs < 5 || aConv.iArgs == nullptr) {
      return false;
    }
    const int convOut = wConv.outputSlotIndices[0];
    if (convOut < 0 || convOut >= totalOutputSlots_) return false;
    if (hasPreLeaky) {
      if (convOut == preLeakyOut || wConv.inputSourceIndices[0] != preLeakyOut ||
          wConv.inputSourceIndices[1] == preLeakyOut ||
          (wConv.numInputs == 3 && wConv.inputSourceIndices[2] == preLeakyOut)) {
        return false;
      }
    } else {
      xSrc = wConv.inputSourceIndices[0];
    }

    const LongType paddingMode = aConv.iArgs[4];
    const bool isNCW = (aConv.numIArgs > 5 ? aConv.iArgs[5] : 1) == 0;
    const int wFormat = static_cast<int>(aConv.numIArgs > 6 ? aConv.iArgs[6] : 0);
    if (paddingMode != 0 || !isNCW || wFormat < 0 || wFormat > 2) return false;

    int consumed = hasPreLeaky ? 2 : 1;
    int finalOutSi = convOut;
    bool postIsAdd = false;
    bool postIsAdd2 = false;
    bool postIsAdd3 = false;
    int postScaleMode = 0;  // 0=none, 1=mul, 2=div
    float postScaleVal = 1.0f;
    NDArray* postScaleArr = nullptr;
    bool applyLeaky = false;
    bool postIsRelu = false;
    float leakyAlpha = 0.01f;
    int resSrc = 0;
    int res2Src = 0;
    int res3Src = 0;

    // Try attaching post-conv epilogue (add | leakyrelu | relu) when convOut has single consumer at sConv + 1.
    // Allows FusionPass-headed add -> multiply/divide(scalar) chains (e.g. Kokoro AdainResBlk1d
    // conv1d -> add -> div(sqrt(2)) and HiFi-GAN MRF conv1d -> add -> add -> div(3.0)), enforced by the
    // chain boundary guard below so a FusionPass chain is never split mid-chain.
    const int sPost = sConv + 1;
    const int postOffset = sPost - sStart;
    if (postOffset < maxContig && sPost <= seg.def.endSlot &&
        tlUseCache.useCount[static_cast<size_t>(convOut)] == 1 &&
        !slots_[sPost].fusedChain.isFusedChainTail && slotFusableAllowInternalChain(sPost)) {
      NativeSlot& postSlot = slots_[sPost];
      const bool candAdd = (postSlot.ident.opName == "add");
      const bool candLeaky = (postSlot.ident.opName == "leakyrelu");
      const bool candRelu =
          (postSlot.ident.opName == "relu" &&
           (postSlot.args.numTArgs == 0 ||
            (postSlot.args.numTArgs == 1 && postSlot.args.tArgs != nullptr && postSlot.args.tArgs[0] == 0.0)));
      const int postOut = postSlot.wiring.outputSlotIndices[0];
      if ((candAdd || candLeaky || candRelu) && postOut >= 0 && postOut < totalOutputSlots_ &&
          postOut != convOut && postOut != preLeakyOut) {
        if (candAdd && postSlot.wiring.numInputs == 2 &&
            postSlot.args.numIArgs == 0 && postSlot.args.numTArgs == 0 && postSlot.args.numDArgs == 0) {
          const int a0 = postSlot.wiring.inputSourceIndices[0];
          const int a1 = postSlot.wiring.inputSourceIndices[1];
          if (a0 == convOut && a1 != convOut) {
            resSrc = a1;
            postIsAdd = true;
            finalOutSi = postOut;
            consumed = postOffset + 1;
          } else if (a1 == convOut && a0 != convOut) {
            resSrc = a0;
            postIsAdd = true;
            finalOutSi = postOut;
            consumed = postOffset + 1;
          }
        } else if ((candLeaky || candRelu) && postSlot.wiring.numInputs == 1 &&
                   postSlot.wiring.inputSourceIndices[0] == convOut &&
                   postSlot.args.numIArgs == 0 && postSlot.args.numDArgs == 0) {
          if (candRelu) {
            leakyAlpha = 0.0f;
            postIsRelu = true;
          } else if (postSlot.args.numTArgs >= 1 && postSlot.args.tArgs != nullptr) {
            leakyAlpha = static_cast<float>(postSlot.args.tArgs[0]);
          }
          applyLeaky = true;
          finalOutSi = postOut;
          consumed = postOffset + 1;
        }
      }
    }

    if (consumed < 2) return false;

    // Optional 2nd post-add: [leakyrelu ->] conv1d -> add(res1) -> add(res2)
    // Targets Kokoro HiFi-GAN vocoder MRF branch 1 (conv1d -> add(res) -> add(b0)) and
    // branch 2 (conv1d -> add(res) -> add(sum01) -> div(3.0)), eliminating 23 MB DRAM round-trips!
    const int sPost2 = sConv + 2;
    const int post2Offset = sPost2 - sStart;
    if (postIsAdd && post2Offset < maxContig && sPost2 <= seg.def.endSlot &&
        tlUseCache.useCount[static_cast<size_t>(finalOutSi)] == 1 &&
        slotFusableAllowInternalChain(sPost2)) {
      NativeSlot& add2Slot = slots_[sPost2];
      if (add2Slot.ident.opName == "add" && add2Slot.wiring.numInputs == 2 &&
          add2Slot.args.numIArgs == 0 && add2Slot.args.numTArgs == 0 && add2Slot.args.numDArgs == 0) {
        const int b0 = add2Slot.wiring.inputSourceIndices[0];
        const int b1 = add2Slot.wiring.inputSourceIndices[1];
        const int add2Out = add2Slot.wiring.outputSlotIndices[0];
        if (add2Out >= 0 && add2Out < totalOutputSlots_ &&
            add2Out != convOut && add2Out != finalOutSi && add2Out != preLeakyOut) {
          if (b0 == finalOutSi && b1 != finalOutSi && b1 != convOut) {
            res2Src = b1;
            postIsAdd2 = true;
            finalOutSi = add2Out;
            consumed = post2Offset + 1;
          } else if (b1 == finalOutSi && b0 != finalOutSi && b0 != convOut) {
            res2Src = b0;
            postIsAdd2 = true;
            finalOutSi = add2Out;
            consumed = post2Offset + 1;
          }
        }
      }
    }

    // Optional 3rd post-add: [leakyrelu ->] conv1d -> add(res1) -> add(res2) -> add(res3)
    // Targets Piper HiFi-GAN vocoder MRF branch 2 (leakyrelu -> conv1d -> add(res) -> add(b0) -> add(b1)),
    // eliminating the remaining 3x 15 MB DRAM round-trip adds (slot=4348 etc.)!
    const int sPost3 = sConv + 3;
    const int post3Offset = sPost3 - sStart;
    if (postIsAdd2 && post3Offset < maxContig && sPost3 <= seg.def.endSlot &&
        tlUseCache.useCount[static_cast<size_t>(finalOutSi)] == 1 &&
        slotFusableAllowInternalChain(sPost3)) {
      NativeSlot& add3Slot = slots_[sPost3];
      if (add3Slot.ident.opName == "add" && add3Slot.wiring.numInputs == 2 &&
          add3Slot.args.numIArgs == 0 && add3Slot.args.numTArgs == 0 && add3Slot.args.numDArgs == 0) {
        const int c0 = add3Slot.wiring.inputSourceIndices[0];
        const int c1 = add3Slot.wiring.inputSourceIndices[1];
        const int add3Out = add3Slot.wiring.outputSlotIndices[0];
        if (add3Out >= 0 && add3Out < totalOutputSlots_ &&
            add3Out != convOut && add3Out != finalOutSi && add3Out != preLeakyOut) {
          if (c0 == finalOutSi && c1 != finalOutSi && c1 != convOut) {
            res3Src = c1;
            postIsAdd3 = true;
            finalOutSi = add3Out;
            consumed = post3Offset + 1;
          } else if (c1 == finalOutSi && c0 != finalOutSi && c0 != convOut) {
            res3Src = c0;
            postIsAdd3 = true;
            finalOutSi = add3Out;
            consumed = post3Offset + 1;
          }
        }
      }
    }

    // Optional post-add[2|3] scalar multiply/divide: [leakyrelu ->] conv1d -> add [-> add [-> add]] -> multiply|divide(scalar)
    const int sPostScale = sConv + (postIsAdd3 ? 4 : (postIsAdd2 ? 3 : 2));
    const int postScaleOffset = sPostScale - sStart;
    if (postIsAdd && postScaleOffset < maxContig && sPostScale <= seg.def.endSlot &&
        tlUseCache.useCount[static_cast<size_t>(finalOutSi)] == 1 &&
        slotFusableAllowInternalChain(sPostScale)) {
      NativeSlot& scSlot = slots_[sPostScale];
      const bool isMul = (scSlot.ident.opName == "multiply");
      const bool isDiv = (scSlot.ident.opName == "divide" || scSlot.ident.opName == "realdiv");
      if ((isMul || isDiv) && scSlot.wiring.numInputs == 2 &&
          scSlot.args.numIArgs == 0 && scSlot.args.numTArgs == 0 && scSlot.args.numDArgs == 0) {
        int scSrc = 0;
        bool scValid = false;
        if (scSlot.wiring.inputSourceIndices[0] == finalOutSi && scSlot.wiring.inputSourceIndices[1] != finalOutSi) {
          scSrc = scSlot.wiring.inputSourceIndices[1];
          scValid = true;
        } else if (isMul && scSlot.wiring.inputSourceIndices[1] == finalOutSi &&
                   scSlot.wiring.inputSourceIndices[0] != finalOutSi) {
          scSrc = scSlot.wiring.inputSourceIndices[0];
          scValid = true;
        }
        const int scOut = scSlot.wiring.outputSlotIndices[0];
        if (scValid && scOut >= 0 && scOut < totalOutputSlots_ &&
            scOut != convOut && scOut != finalOutSi && scOut != preLeakyOut) {
          NDArray* candScale = planSourceArray(scSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
          if (candScale != nullptr && !candScale->isEmpty() && candScale->dataType() == DataType::FLOAT32 &&
              candScale->lengthOf() == 1 && candScale->rankOf() <= 3 &&
              candScale->dataBuffer() != nullptr && candScale->dataBuffer()->primary() != nullptr) {
            postScaleArr = candScale;
            postScaleVal = *static_cast<const float*>(candScale->bufferWithOffset(0));
            postScaleMode = isMul ? 1 : 2;
            finalOutSi = scOut;
            consumed = postScaleOffset + 1;
          }
        }
      }
    }

    // Optional post-add[2|3][-scale] leakyrelu|relu: [leakyrelu ->] conv1d -> add [-> add [-> add]] [-> mul|div(scalar)] -> leakyrelu|relu
    const int sPostLeaky = sConv + 2 + (postIsAdd2 ? 1 : 0) + (postIsAdd3 ? 1 : 0) + (postScaleMode != 0 ? 1 : 0);
    const int postLeakyOffset = sPostLeaky - sStart;
    if (postIsAdd && postLeakyOffset < maxContig && sPostLeaky <= seg.def.endSlot &&
        tlUseCache.useCount[static_cast<size_t>(finalOutSi)] == 1 &&
        slotFusableAllowInternalChain(sPostLeaky)) {
      NativeSlot& leakySlot = slots_[sPostLeaky];
      const bool postActIsLeaky = (leakySlot.ident.opName == "leakyrelu");
      const bool postActIsRelu =
          (leakySlot.ident.opName == "relu" &&
           (leakySlot.args.numTArgs == 0 ||
            (leakySlot.args.numTArgs == 1 && leakySlot.args.tArgs != nullptr && leakySlot.args.tArgs[0] == 0.0)));
      if ((postActIsLeaky || postActIsRelu) && leakySlot.wiring.numInputs == 1 &&
          leakySlot.wiring.inputSourceIndices[0] == finalOutSi &&
          leakySlot.args.numIArgs == 0 && leakySlot.args.numDArgs == 0) {
        const int leakyOut = leakySlot.wiring.outputSlotIndices[0];
        if (leakyOut >= 0 && leakyOut < totalOutputSlots_ &&
            leakyOut != convOut && leakyOut != finalOutSi && leakyOut != preLeakyOut) {
          applyLeaky = true;
          if (postActIsRelu) {
            leakyAlpha = 0.0f;
            postIsRelu = true;
          } else if (leakySlot.args.numTArgs >= 1 && leakySlot.args.tArgs != nullptr) {
            leakyAlpha = static_cast<float>(leakySlot.args.tArgs[0]);
          }
          finalOutSi = leakyOut;
          consumed = postLeakyOffset + 1;
        }
      }
    }

    // Boundary guard: never split a FusionPass chain mid-chain.
    if (sStart + consumed <= seg.def.endSlot && slots_[sStart + consumed].fusedChain.isFusedChainTail) {
      return false;
    }

    NDArray* xArr = planSourceArray(xSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
    NDArray* wArr = planSourceArray(wConv.inputSourceIndices[1], externalArrays, numExt, outputSlots_, totalOutputSlots_);
    NDArray* bArr = (wConv.numInputs == 3)
                        ? planSourceArray(wConv.inputSourceIndices[2], externalArrays, numExt, outputSlots_, totalOutputSlots_)
                        : nullptr;
    NDArray* resArr = postIsAdd
                          ? planSourceArray(resSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_)
                          : nullptr;
    NDArray* res2Arr = postIsAdd2
                           ? planSourceArray(res2Src, externalArrays, numExt, outputSlots_, totalOutputSlots_)
                           : nullptr;
    if (xArr == nullptr || wArr == nullptr || xArr->isEmpty() || wArr->isEmpty() ||
        xArr->dataBuffer() == nullptr || xArr->dataBuffer()->primary() == nullptr ||
        wArr->dataBuffer() == nullptr || wArr->dataBuffer()->primary() == nullptr ||
        xArr->dataType() != DataType::FLOAT32 || wArr->dataType() != DataType::FLOAT32 ||
        (bArr != nullptr && (bArr->isEmpty() || bArr->dataType() != DataType::FLOAT32 ||
                             bArr->dataBuffer() == nullptr || bArr->dataBuffer()->primary() == nullptr)) ||
        xArr->rankOf() != 3 || wArr->rankOf() != 3) {
      return false;
    }
    LongType kW = aConv.iArgs[0];
    const int kwAxis = (wFormat == 0) ? 0 : (wFormat == 1 ? 2 : 1);
    if (kW <= 0) kW = wArr->sizeAt(kwAxis);
    const LongType sW = aConv.iArgs[1];
    const LongType pW = aConv.iArgs[2];
    const LongType dW = aConv.iArgs[3];
    if (kW <= 0 || sW != 1 || pW < 0 || dW <= 0) return false;
    const LongType bS = xArr->sizeAt(0);
    const LongType iC = xArr->sizeAt(1);
    const LongType oC = (wFormat == 0) ? wArr->sizeAt(2) : wArr->sizeAt(0);
    const LongType kEff = (kW - 1) * dW + 1;
    const LongType oW = (xArr->sizeAt(2) + 2 * pW - kEff) / sW + 1;
    if (oW <= 0) return false;
    if (hasPreLeaky) {
      // Pre-check Paths 2 & 3 eligibility before allocating outputSlots_[finalOutSi].
      if (kW < 2 || kW > 15 || oW < 512 || iC > 512 || oC > 512 || (kW - 1) * dW > 512 ||
          xArr->hasPaddedBuffer() || !shape::isDenseRowMajor(xArr->shapeInfo())) {
        return false;
      }
    }
    if (postIsAdd) {
      if (resArr == nullptr || resArr->isEmpty() || resArr->dataType() != DataType::FLOAT32 ||
          resArr->dataBuffer() == nullptr || resArr->dataBuffer()->primary() == nullptr ||
          resArr->rankOf() != 3 || !shape::isDenseRowMajor(resArr->shapeInfo()) ||
          resArr->sizeAt(0) != bS || resArr->sizeAt(1) != oC || resArr->sizeAt(2) != oW) {
        return false;
      }
    }
    if (postIsAdd2) {
      if (res2Arr == nullptr || res2Arr->isEmpty() || res2Arr->dataType() != DataType::FLOAT32 ||
          res2Arr->dataBuffer() == nullptr || res2Arr->dataBuffer()->primary() == nullptr ||
          res2Arr->rankOf() != 3 || !shape::isDenseRowMajor(res2Arr->shapeInfo()) ||
          res2Arr->sizeAt(0) != bS || res2Arr->sizeAt(1) != oC || res2Arr->sizeAt(2) != oW) {
        return false;
      }
    }
    NDArray* res3Arr = nullptr;
    if (postIsAdd3) {
      res3Arr = planSourceArray(res3Src, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      if (res3Arr == nullptr || res3Arr->isEmpty() || res3Arr->dataType() != DataType::FLOAT32 ||
          res3Arr->dataBuffer() == nullptr || res3Arr->dataBuffer()->primary() == nullptr ||
          res3Arr->rankOf() != 3 || !shape::isDenseRowMajor(res3Arr->shapeInfo()) ||
          res3Arr->sizeAt(0) != bS || res3Arr->sizeAt(1) != oC || res3Arr->sizeAt(2) != oW) {
        return false;
      }
    }

    NDArray* outArr = outputSlots_[finalOutSi];
    if (outArr != nullptr) {
      const bool ownWritable =
          !outArr->isView() &&
          (slotOwnership_ == nullptr ||
           slotOwnership_[finalOutSi].ownership == BufferOwnership::SLOT_OWNED ||
           slotOwnership_[finalOutSi].ownership == BufferOwnership::WORKSPACE);
      if (!ownWritable || outArr->isEmpty() || outArr->dataType() != DataType::FLOAT32 ||
          outArr->dataBuffer() == nullptr || outArr->dataBuffer()->primary() == nullptr ||
          outArr->rankOf() != 3 || outArr->sizeAt(0) != bS || outArr->sizeAt(1) != oC ||
          outArr->sizeAt(2) != oW || !shape::isDenseRowMajor(outArr->shapeInfo())) {
        return false;
      }
    } else {
      LongType outDims[3] = {bS, oC, oW};
      // Always obtain a clean non-view dense C-order shapeInfo: resArr can be a view (e.g.
      // squeeze after deconv2d) whose shapeInfo carries ARRAY_IS_VIEW; copying it onto an
      // owning output NDArray makes ~NDArray() skip `delete _buffer` and leak multi-MB buffers.
      const LongType* wantShape =
          ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', 3, outDims);
      if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
        outArr = cpuSbsReusePoolGuard.pool()->take(wantShape, DataType::FLOAT32, false);
      }
      if (outArr == nullptr) {
        outArr = new NDArray(const_cast<LongType*>(wantShape), true, LaunchContext::defaultContext(), false);
      }
      writeOutputSlot(finalOutSi, outArr,
                      hasPreLeaky ? "sbs-fused-leaky-conv1d"
                                  : (consumed == 3 ? "sbs-fused-conv1d-add-leakyrelu"
                                                   : (postIsAdd ? "sbs-fused-conv1d-add" : "sbs-fused-conv1d-leakyrelu")));
      if (slotOwnership_ != nullptr && outArr->dataBuffer() != nullptr) {
        resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, finalOutSi);
        auto& info = slotOwnership_[finalOutSi];
        info.deviceId = outArr->dataBuffer()->deviceId();
        info.ownership = BufferOwnership::SLOT_OWNED;
        info.parentSlotIdx = -1;
        info.dataBuffer = outArr->dataBuffer();
      }
    }
    if (outArr == nullptr || outArr->dataBuffer() == nullptr ||
        xArr->dataBuffer() == outArr->dataBuffer() || wArr->dataBuffer() == outArr->dataBuffer() ||
        (resArr != nullptr && resArr->dataBuffer() == outArr->dataBuffer()) ||
        (res2Arr != nullptr && res2Arr->dataBuffer() == outArr->dataBuffer()) ||
        (res3Arr != nullptr && res3Arr->dataBuffer() == outArr->dataBuffer()) ||
        (bArr != nullptr && bArr->dataBuffer() == outArr->dataBuffer()) ||
        (postScaleArr != nullptr && postScaleArr->dataBuffer() == outArr->dataBuffer())) {
      return false;
    }
    const bool ok =
        (postIsAdd3 || postIsAdd2 || postScaleMode != 0)
            ? sd::ops::platforms::tryRunOneDnnFast1dConvWithPostAdd3ScaleF32(
                  xArr, wArr, bArr, resArr, res2Arr, res3Arr, outArr, kW, sW, pW, dW, /*channelsFirst=*/true, wFormat,
                  /*applyLeakyRelu=*/applyLeaky, leakyAlpha, hasPreLeaky, inputLeakyAlpha,
                  postScaleMode, postScaleVal)
            : sd::ops::platforms::tryRunOneDnnFast1dConvWithEpilogueF32(
                  xArr, wArr, bArr, resArr, outArr, kW, sW, pW, dW, /*channelsFirst=*/true, wFormat,
                  /*applyLeakyRelu=*/applyLeaky, leakyAlpha, hasPreLeaky, inputLeakyAlpha);
    if (!ok) return false;
    outArr->tickWriteHost();
    dirtySlotGenerations_[finalOutSi] = currentDirtyGeneration_;
    for (int k = 0; k < consumed; ++k) slots_[sStart + k].bumpGeneration();
    if (outConsumed != nullptr) *outConsumed = consumed;
    if (outLabel != nullptr) {
      if (hasPreLeaky) {
        if (postIsAdd3) {
          *outLabel = (postScaleMode != 0)
                          ? (applyLeaky ? "fused:leakyrelu_conv1d_add3_scale_leakyrelu"
                                        : "fused:leakyrelu_conv1d_add3_scale")
                          : (applyLeaky ? "fused:leakyrelu_conv1d_add3_leakyrelu"
                                        : "fused:leakyrelu_conv1d_add3");
        } else if (postIsAdd2) {
          *outLabel = (postScaleMode != 0)
                          ? (applyLeaky ? "fused:leakyrelu_conv1d_add2_scale_leakyrelu"
                                        : "fused:leakyrelu_conv1d_add2_scale")
                          : (applyLeaky ? "fused:leakyrelu_conv1d_add2_leakyrelu"
                                        : "fused:leakyrelu_conv1d_add2");
        } else if (postScaleMode != 0) {
          *outLabel = applyLeaky ? "fused:leakyrelu_conv1d_add_scale_leakyrelu"
                                 : "fused:leakyrelu_conv1d_add_scale";
        } else {
          *outLabel = (postIsAdd && applyLeaky)
                          ? "fused:leakyrelu_conv1d_add_leakyrelu"
                          : (postIsAdd ? "fused:leakyrelu_conv1d_add"
                                       : (applyLeaky ? "fused:leakyrelu_conv1d_leakyrelu" : "fused:leakyrelu_conv1d"));
        }
      } else {
        if (postIsAdd3) {
          *outLabel = (postScaleMode != 0)
                          ? (applyLeaky ? "fused:conv1d_add3_scale_leakyrelu" : "fused:conv1d_add3_scale")
                          : (applyLeaky ? "fused:conv1d_add3_leakyrelu" : "fused:conv1d_add3");
        } else if (postIsAdd2) {
          *outLabel = (postScaleMode != 0)
                          ? (applyLeaky ? "fused:conv1d_add2_scale_leakyrelu" : "fused:conv1d_add2_scale")
                          : (applyLeaky ? "fused:conv1d_add2_leakyrelu" : "fused:conv1d_add2");
        } else if (postScaleMode != 0) {
          *outLabel = applyLeaky ? "fused:conv1d_add_scale_leakyrelu" : "fused:conv1d_add_scale";
        } else {
          *outLabel = (consumed == 3)
                          ? (postIsRelu ? "fused:conv1d_add_relu" : "fused:conv1d_add_leakyrelu")
                          : (postIsAdd ? "fused:conv1d_add"
                                       : (postIsRelu ? "fused:conv1d_relu" : "fused:conv1d_leakyrelu"));
        }
      }
    }
    return true;
#else
    (void)sStart;
    (void)maxContig;
    (void)outConsumed;
    (void)outLabel;
    return false;
#endif
  };

  // ── Fused CPU InstanceNorm/LayerNorm + Affine [+ LeakyReLU | Snake1D] in SBS & FunctionalReplay ─
  // Mirrors TritonCpuGraphBackend's fused:instancenorm_snake1d / fused:instancenorm_leakyrelu /
  // fused:norm_affine so exec=0 (every new-length TTS sentence) and jitMode=off / non-Triton
  // ARM64 Pi 4B builds fuse all 9..14 AdaIN ops into a single L1-resident AVX2/NEON pass.
  auto tryRunSbsFusedNormEpilogue = [&](int sMean, int maxAllowedSlots, int* outConsumedSlots, const char** outLabel) -> bool {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
    const bool noGraphCompile = graphExecutionMode_ == GraphExecutionMode::GEM_SLOT_BY_SLOT ||
                                (!runtimeCompilationAllowed_ && getGraphBackendCandidates().empty());
    if ((executeCount_ == 0 && !noGraphCompile) || hasControlFlow_ || streamIsCapturing || shapeOnlyMode_ ||
        maxAllowedSlots < 5 || sMean < seg.def.startSlot || sMean + 4 > seg.def.endSlot ||
        sd::coverage::ledgerEnabled() || graph::OpTimingTracker::getInstance().isEnabled() ||
        sd::ops::platforms::KernelSelectionEnvironment::hasForcedEngine() ||
        sd::ops::platforms::KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) ||
        sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) ||
        sd::kernelspec::anyEpilogueOffered()) {
      return false;
    }

    auto slotEligible = [&](int s) -> bool {
      if (s < seg.def.startSlot || s > seg.def.endSlot) return false;
      const NativeSlot& sl = slots_[s];
      // Do NOT reject internal FusionPass chains (e.g. add->sqrt or divide->multiply->add)
      // inside the matched norm/snake block; boundary checks below verify no chain crosses [sMean..end].
      if (sl.frozenConstantSlot() || sl.needsPrezero() || sl.hasDynamicOutputSize() ||
          sl.flags.ltEpilogueType != 0 || sl.cf.controlFlowType != CF_NONE) {
        return false;
      }
      if (contextPool_[s] != nullptr && contextPool_[s]->engine() != samediff::ENGINE_ANY) return false;
      if (sl.wiring.numOutputs != 1 || sl.wiring.inputSourceIndices == nullptr || sl.wiring.outputSlotIndices == nullptr) {
        return false;
      }
      const int outIdx = sl.wiring.outputSlotIndices[0];
      if (outIdx < 0 || outIdx >= totalOutputSlots_) return false;
      return true;
    };

    auto matchSquare = [&](const NativeSlot& sl, int inSlot, int& outInternalUses) -> bool {
      const auto& w = sl.wiring;
      if (sl.ident.opName == "square" && w.numInputs == 1 && w.inputSourceIndices[0] == inSlot) {
        outInternalUses = 1;
        return true;
      }
      if (sl.ident.opName == "multiply" && w.numInputs == 2 &&
          w.inputSourceIndices[0] == inSlot && w.inputSourceIndices[1] == inSlot) {
        outInternalUses = 2;
        return true;
      }
      if ((sl.ident.opName == "Pow" || sl.ident.opName == "pow") && w.numInputs >= 1 &&
          w.inputSourceIndices[0] == inSlot) {
        if (w.numInputs == 1 && sl.args.numTArgs >= 1 && sl.args.tArgs != nullptr && sl.args.tArgs[0] == 2.0) {
          outInternalUses = 1;
          return true;
        }
        if (w.numInputs == 2) {
          NDArray* expArr = planSourceArray(w.inputSourceIndices[1], externalArrays, numExt, outputSlots_, totalOutputSlots_);
          float expVal = 0.0f;
          if (sbsReadScalarFloat(expArr, expVal) && expVal == 2.0f) {
            outInternalUses = 1;
            return true;
          }
        }
      }
      return false;
    };

    struct SbsNormUseCache {
      const NativeDynamicShapePlan* planPtr = nullptr;
      const NativeSlot* slotsPtr = nullptr;
      int numSlots = 0;
      int totalOutputSlots = 0;
      const int* reqPtr = nullptr;
      int numReq = 0;
      std::vector<uint32_t> useCount;
    };
    static thread_local SbsNormUseCache tlNormUse;
    auto ensureNormUseCount = [&]() {
      if (tlNormUse.planPtr != this || tlNormUse.slotsPtr != slots_ ||
          tlNormUse.numSlots != numSlots_ || tlNormUse.totalOutputSlots != totalOutputSlots_ ||
          tlNormUse.reqPtr != requestedOutputSlotIndices_ || tlNormUse.numReq != numRequestedOutputs_) {
        tlNormUse.planPtr = this;
        tlNormUse.slotsPtr = slots_;
        tlNormUse.numSlots = numSlots_;
        tlNormUse.totalOutputSlots = totalOutputSlots_;
        tlNormUse.reqPtr = requestedOutputSlotIndices_;
        tlNormUse.numReq = numRequestedOutputs_;
        tlNormUse.useCount.assign(static_cast<size_t>(totalOutputSlots_), 0);
        for (int s = 0; s < numSlots_; ++s) {
          const auto& sw = slots_[s].wiring;
          for (int i = 0; i < sw.numInputs; ++i) {
            const int src = sw.inputSourceIndices[i];
            if (src >= 0 && src < totalOutputSlots_) ++tlNormUse.useCount[static_cast<size_t>(src)];
          }
        }
        for (int i = 0; i < numRequestedOutputs_; ++i) {
          const int rsi = requestedOutputSlotIndices_[i];
          if (rsi >= 0 && rsi < totalOutputSlots_) ++tlNormUse.useCount[static_cast<size_t>(rsi)];
        }
      }
    };

    // Standalone [Affine +] Snake1D fusion (e.g. Kokoro CSE-shared InstanceNorm feeding 3 parallel ResBlocks):
    //   7-slot fused:affine_snake1d: mul(x, gamma) -> add(beta) -> mul(alpha) -> sin -> square -> div/mul(invAlpha) -> add(y)
    //   5-slot fused:snake1d:        mul(y, alpha) -> sin -> square -> div/mul(invAlpha) -> add(y)
    if (slots_[sMean].ident.opName == "multiply") {
      if (slots_[sMean].fusedChain.isFusedChainTail) return false;
      bool matchedAffineSnake = false;
      bool hasAffine = false;
      int consumed = 0;
      int finalOutSlot = -1;
      int xSrc = -1;
      int gammaSrc = -1;
      int betaSrc = -1;
      int alphaSrc = -1;
      int invAlphaSrc = -1;
      bool snakeDiv = false;

      // Try 7-slot affine + Snake1D first
      if (maxAllowedSlots >= 7 && sMean + 6 <= seg.def.endSlot &&
          slots_[sMean + 1].ident.opName == "add" &&
          slots_[sMean + 2].ident.opName == "multiply" &&
          slots_[sMean + 3].ident.opName == "sin" &&
          (slots_[sMean + 5].ident.opName == "divide" || slots_[sMean + 5].ident.opName == "realdiv" ||
           slots_[sMean + 5].ident.opName == "multiply") &&
          slots_[sMean + 6].ident.opName == "add" &&
          (sMean + 7 > seg.def.endSlot || !slots_[sMean + 7].fusedChain.isFusedChainTail)) {
        bool allElig = true;
        for (int k = 0; k < 7; ++k) {
          if (!slotEligible(sMean + k)) { allElig = false; break; }
        }
        if (allElig) {
          const auto& wMulG = slots_[sMean].wiring;
          const auto& wAddB = slots_[sMean + 1].wiring;
          const auto& wMulA = slots_[sMean + 2].wiring;
          const auto& wSin = slots_[sMean + 3].wiring;
          const auto& wTerm = slots_[sMean + 5].wiring;
          const auto& wAddF = slots_[sMean + 6].wiring;
          if (wMulG.numInputs == 2 && wAddB.numInputs == 2 && wMulA.numInputs == 2 &&
              wSin.numInputs == 1 && wTerm.numInputs == 2 && wAddF.numInputs == 2) {
            const int t1Out = wMulG.outputSlotIndices[0];
            const int yOut = wAddB.outputSlotIndices[0];
            const int ayOut = wMulA.outputSlotIndices[0];
            const int sOut = wSin.outputSlotIndices[0];
            const int s2Out = slots_[sMean + 4].wiring.outputSlotIndices[0];
            const int termOut = wTerm.outputSlotIndices[0];
            int bSrc = -1;
            if (wAddB.inputSourceIndices[0] == t1Out) bSrc = wAddB.inputSourceIndices[1];
            else if (wAddB.inputSourceIndices[1] == t1Out) bSrc = wAddB.inputSourceIndices[0];
            int aSrc = -1;
            if (wMulA.inputSourceIndices[0] == yOut) aSrc = wMulA.inputSourceIndices[1];
            else if (wMulA.inputSourceIndices[1] == yOut) aSrc = wMulA.inputSourceIndices[0];
            int sInternalUses = 0;
            const bool termIsMul = (slots_[sMean + 5].ident.opName == "multiply");
            int iaSrc = -1;
            if (termIsMul) {
              if (wTerm.inputSourceIndices[0] == s2Out) iaSrc = wTerm.inputSourceIndices[1];
              else if (wTerm.inputSourceIndices[1] == s2Out) iaSrc = wTerm.inputSourceIndices[0];
            } else if (wTerm.inputSourceIndices[0] == s2Out) {
              iaSrc = wTerm.inputSourceIndices[1];
            }
            const bool finalAddOk =
                (wAddF.inputSourceIndices[0] == yOut && wAddF.inputSourceIndices[1] == termOut) ||
                (wAddF.inputSourceIndices[1] == yOut && wAddF.inputSourceIndices[0] == termOut);
            if (bSrc != -1 && aSrc != -1 && iaSrc != -1 && finalAddOk &&
                wSin.inputSourceIndices[0] == ayOut &&
                matchSquare(slots_[sMean + 4], sOut, sInternalUses)) {
              ensureNormUseCount();
              if (tlNormUse.useCount[static_cast<size_t>(t1Out)] == 1 &&
                  tlNormUse.useCount[static_cast<size_t>(yOut)] == 2 &&
                  tlNormUse.useCount[static_cast<size_t>(ayOut)] == 1 &&
                  tlNormUse.useCount[static_cast<size_t>(sOut)] == static_cast<uint32_t>(sInternalUses) &&
                  tlNormUse.useCount[static_cast<size_t>(s2Out)] == 1 &&
                  tlNormUse.useCount[static_cast<size_t>(termOut)] == 1) {
                NDArray* a0 = planSourceArray(wMulG.inputSourceIndices[0], externalArrays, numExt, outputSlots_, totalOutputSlots_);
                NDArray* a1 = planSourceArray(wMulG.inputSourceIndices[1], externalArrays, numExt, outputSlots_, totalOutputSlots_);
                if (a0 != nullptr && a1 != nullptr) {
                  if (a0->lengthOf() >= a1->lengthOf()) {
                    xSrc = wMulG.inputSourceIndices[0];
                    gammaSrc = wMulG.inputSourceIndices[1];
                  } else {
                    xSrc = wMulG.inputSourceIndices[1];
                    gammaSrc = wMulG.inputSourceIndices[0];
                  }
                  betaSrc = bSrc;
                  alphaSrc = aSrc;
                  invAlphaSrc = iaSrc;
                  snakeDiv = !termIsMul;
                  hasAffine = true;
                  consumed = 7;
                  finalOutSlot = wAddF.outputSlotIndices[0];
                  matchedAffineSnake = true;
                }
              }
            }
          }
        }
      }

      // Fallback: 5-slot standalone Snake1D
      if (!matchedAffineSnake && maxAllowedSlots >= 5 && sMean + 4 <= seg.def.endSlot &&
          slots_[sMean + 1].ident.opName == "sin" &&
          (slots_[sMean + 3].ident.opName == "divide" || slots_[sMean + 3].ident.opName == "realdiv" ||
           slots_[sMean + 3].ident.opName == "multiply") &&
          slots_[sMean + 4].ident.opName == "add" &&
          (sMean + 5 > seg.def.endSlot || !slots_[sMean + 5].fusedChain.isFusedChainTail)) {
        bool allElig = true;
        for (int k = 0; k < 5; ++k) {
          if (!slotEligible(sMean + k)) { allElig = false; break; }
        }
        if (allElig) {
          const auto& wMulA = slots_[sMean].wiring;
          const auto& wSin = slots_[sMean + 1].wiring;
          const auto& wTerm = slots_[sMean + 3].wiring;
          const auto& wAddF = slots_[sMean + 4].wiring;
          if (wMulA.numInputs == 2 && wSin.numInputs == 1 && wTerm.numInputs == 2 && wAddF.numInputs == 2) {
            const int ayOut = wMulA.outputSlotIndices[0];
            const int sOut = wSin.outputSlotIndices[0];
            const int s2Out = slots_[sMean + 2].wiring.outputSlotIndices[0];
            const int termOut = wTerm.outputSlotIndices[0];
            int yCand = -1;
            if (wAddF.inputSourceIndices[0] == termOut) yCand = wAddF.inputSourceIndices[1];
            else if (wAddF.inputSourceIndices[1] == termOut) yCand = wAddF.inputSourceIndices[0];
            int aSrc = -1;
            if (yCand != -1) {
              if (wMulA.inputSourceIndices[0] == yCand) aSrc = wMulA.inputSourceIndices[1];
              else if (wMulA.inputSourceIndices[1] == yCand) aSrc = wMulA.inputSourceIndices[0];
            }
            int sInternalUses = 0;
            const bool termIsMul = (slots_[sMean + 3].ident.opName == "multiply");
            int iaSrc = -1;
            if (termIsMul) {
              if (wTerm.inputSourceIndices[0] == s2Out) iaSrc = wTerm.inputSourceIndices[1];
              else if (wTerm.inputSourceIndices[1] == s2Out) iaSrc = wTerm.inputSourceIndices[0];
            } else if (wTerm.inputSourceIndices[0] == s2Out) {
              iaSrc = wTerm.inputSourceIndices[1];
            }
            if (yCand != -1 && aSrc != -1 && iaSrc != -1 && wSin.inputSourceIndices[0] == ayOut &&
                matchSquare(slots_[sMean + 2], sOut, sInternalUses)) {
              ensureNormUseCount();
              if (tlNormUse.useCount[static_cast<size_t>(ayOut)] == 1 &&
                  tlNormUse.useCount[static_cast<size_t>(sOut)] == static_cast<uint32_t>(sInternalUses) &&
                  tlNormUse.useCount[static_cast<size_t>(s2Out)] == 1 &&
                  tlNormUse.useCount[static_cast<size_t>(termOut)] == 1) {
                xSrc = yCand;
                alphaSrc = aSrc;
                invAlphaSrc = iaSrc;
                snakeDiv = !termIsMul;
                hasAffine = false;
                consumed = 5;
                finalOutSlot = wAddF.outputSlotIndices[0];
                matchedAffineSnake = true;
              }
            }
          }
        }
      }

      if (!matchedAffineSnake) return false;

      NDArray* xArr = planSourceArray(xSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      if (xArr == nullptr || xArr->isEmpty() || xArr->dataType() != DataType::FLOAT32 ||
          xArr->dataBuffer() == nullptr || xArr->dataBuffer()->primary() == nullptr ||
          xArr->rankOf() < 2 || !shape::isDenseRowMajor(xArr->shapeInfo())) {
        return false;
      }
      const LongType rowLen = xArr->sizeAt(-1);
      const LongType totalElems = xArr->lengthOf();
      if (rowLen <= 0 || totalElems <= 0 || (totalElems % rowLen) != 0) return false;
      const LongType numRows = totalElems / rowLen;

      NDArray* gammaArr = hasAffine ? planSourceArray(gammaSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_) : nullptr;
      NDArray* betaArr = hasAffine ? planSourceArray(betaSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_) : nullptr;
      NDArray* alphaArr = planSourceArray(alphaSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      NDArray* invAlphaArr = planSourceArray(invAlphaSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      SbsNormParamMode gammaMode = SbsNormParamMode::SCALAR;
      SbsNormParamMode betaMode = SbsNormParamMode::SCALAR;
      SbsNormParamMode alphaMode = SbsNormParamMode::SCALAR;
      SbsNormParamMode invAlphaMode = SbsNormParamMode::SCALAR;
      if (hasAffine && (!sbsClassifyNormParam(gammaArr, xArr, numRows, rowLen, gammaMode) ||
                        !sbsClassifyNormParam(betaArr, xArr, numRows, rowLen, betaMode))) {
        return false;
      }
      if (!sbsClassifyNormParam(alphaArr, xArr, numRows, rowLen, alphaMode) ||
          !sbsClassifyNormParam(invAlphaArr, xArr, numRows, rowLen, invAlphaMode)) {
        return false;
      }

      NDArray* finalOutArr = outputSlots_[finalOutSlot];
      if (finalOutArr != nullptr) {
        if (finalOutArr->dataType() != DataType::FLOAT32 ||
            finalOutArr->dataBuffer() == nullptr || finalOutArr->dataBuffer()->primary() == nullptr ||
            !finalOutArr->isSameShape(xArr) ||
            !shape::isDenseRowMajor(finalOutArr->shapeInfo())) {
          return false;
        }
      } else {
        const LongType* wantOutShape = xArr->shapeInfo();
        if (ArrayOptions::isView(wantOutShape)) {
          LongType xDims[SD_MAX_RANK];
          const int xr = xArr->rankOf();
          for (int d = 0; d < xr; ++d) xDims[d] = xArr->sizeAt(d);
          wantOutShape = ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', xr, xDims);
        }
        if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
          finalOutArr = cpuSbsReusePoolGuard.pool()->take(wantOutShape, DataType::FLOAT32, false);
        }
        if (finalOutArr == nullptr) {
          finalOutArr = new NDArray(const_cast<LongType*>(wantOutShape), /*initialize=*/false, LaunchContext::defaultContext(), false);
        }
        writeOutputSlot(finalOutSlot, finalOutArr, "sbs-fused-affine-snake1d");
        if (slotOwnership_ != nullptr && finalOutArr->dataBuffer() != nullptr) {
          resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, finalOutSlot);
          auto& info = slotOwnership_[finalOutSlot];
          info.deviceId = finalOutArr->dataBuffer()->deviceId();
          info.ownership = BufferOwnership::SLOT_OWNED;
          info.parentSlotIdx = -1;
          info.dataBuffer = finalOutArr->dataBuffer();
        }
      }
      const DataBuffer* fDb = finalOutArr->dataBuffer();
      if (fDb == nullptr || fDb == xArr->dataBuffer() ||
          (gammaArr != nullptr && fDb == gammaArr->dataBuffer()) ||
          (betaArr != nullptr && fDb == betaArr->dataBuffer()) ||
          fDb == alphaArr->dataBuffer() || fDb == invAlphaArr->dataBuffer()) {
        return false;
      }

      runSbsFusedAffineSnake1dF32(
          static_cast<const float*>(xArr->buffer()),
          static_cast<float*>(finalOutArr->buffer()),
          gammaArr != nullptr ? static_cast<const float*>(gammaArr->buffer()) : nullptr, gammaMode,
          betaArr != nullptr ? static_cast<const float*>(betaArr->buffer()) : nullptr, betaMode,
          static_cast<const float*>(alphaArr->buffer()), alphaMode,
          static_cast<const float*>(invAlphaArr->buffer()), invAlphaMode,
          hasAffine, snakeDiv, numRows, rowLen);

      finalOutArr->tickWriteHost();
      dirtySlotGenerations_[finalOutSlot] = currentDirtyGeneration_;
      if (outConsumedSlots != nullptr) *outConsumedSlots = consumed;
      if (outLabel != nullptr) *outLabel = hasAffine ? "fused:affine_snake1d" : "fused:snake1d";
      return true;
    }

    if (maxAllowedSlots < 6 || sMean + 5 > seg.def.endSlot ||
        slots_[sMean].ident.opName != "reduce_mean" ||
        slots_[sMean + 1].ident.opName != "subtract") {
      return false;
    }
    const bool hasMeanSquare = (slots_[sMean + 2].ident.opName == "mean_square");
    const int bareLen = hasMeanSquare ? 6 : 7;
    if (maxAllowedSlots < bareLen || sMean + bareLen - 1 > seg.def.endSlot) {
      return false;
    }
    const int sSub = sMean + 1;
    const int sSq = hasMeanSquare ? -1 : (sMean + 2);
    const int sVar = hasMeanSquare ? (sMean + 2) : (sMean + 3);
    const int sEps = sVar + 1;
    const int sSqrt = sVar + 2;
    const int sDiv = sVar + 3;

    if ((!hasMeanSquare && slots_[sVar].ident.opName != "reduce_mean") ||
        slots_[sSqrt].ident.opName != "sqrt") {
      return false;
    }

    const bool isDivOp = (slots_[sDiv].ident.opName == "divide" || slots_[sDiv].ident.opName == "realdiv");
    if (!isDivOp) {
      return false;
    }

    if (slots_[sMean].fusedChain.isFusedChainTail) return false;
    for (int s = sMean; s <= sDiv; ++s) {
      if (!slotEligible(s)) return false;
    }

    auto isLastAxisReduceMean = [&](const NativeSlot& sl, int xRank, bool& outKeepDims) -> bool {
      if (sl.ident.opName != "reduce_mean" || sl.wiring.numInputs < 1 || sl.wiring.numInputs > 2) return false;
      LongType axis = 0;
      if (sl.wiring.numInputs == 1) {
        if (sl.args.numIArgs != 1 || sl.args.iArgs == nullptr) return false;
        axis = sl.args.iArgs[0];
      } else {
        if (sl.args.numIArgs != 0) return false;
        NDArray* axArr = planSourceArray(sl.wiring.inputSourceIndices[1], externalArrays, numExt, outputSlots_, totalOutputSlots_);
        if (axArr == nullptr || axArr->lengthOf() != 1) return false;
        if (axArr->dataType() == DataType::INT64) axis = *static_cast<const int64_t*>(axArr->buffer());
        else if (axArr->dataType() == DataType::INT32) axis = static_cast<LongType>(*static_cast<const int32_t*>(axArr->buffer()));
        else return false;
      }
      if (axis != -1 && axis != static_cast<LongType>(xRank - 1)) return false;
      outKeepDims = false;
      if (sl.args.numBArgs > 0 && sl.args.bArgs != nullptr) outKeepDims = sl.args.bArgs[0];
      else if (sl.args.numTArgs > 0 && sl.args.tArgs != nullptr) outKeepDims = (sl.args.tArgs[0] != 0.0);
      return true;
    };

    const auto& wMean = slots_[sMean].wiring;
    const auto& wSub = slots_[sSub].wiring;
    const auto& wVar = slots_[sVar].wiring;
    const auto& wEps = slots_[sEps].wiring;
    const auto& wSqrt = slots_[sSqrt].wiring;
    const auto& wDiv = slots_[sDiv].wiring;

    if (wMean.numInputs < 1 || wSub.numInputs != 2 || wVar.numInputs < 1 ||
        wSqrt.numInputs != 1 || wDiv.numInputs != 2) {
      return false;
    }

    const int xSrc = wMean.inputSourceIndices[0];
    const int meanOut = wMean.outputSlotIndices[0];
    const int diffOut = wSub.outputSlotIndices[0];
    const int sqOut = hasMeanSquare ? -1 : slots_[sSq].wiring.outputSlotIndices[0];
    const int varOut = wVar.outputSlotIndices[0];
    const int varEpsOut = wEps.outputSlotIndices[0];
    const int stdOut = wSqrt.outputSlotIndices[0];
    const int normOut = wDiv.outputSlotIndices[0];

    int diffSqUses = 0;
    if (wSub.inputSourceIndices[0] != xSrc || wSub.inputSourceIndices[1] != meanOut ||
        wSqrt.inputSourceIndices[0] != varEpsOut ||
        wDiv.inputSourceIndices[0] != diffOut || wDiv.inputSourceIndices[1] != stdOut) {
      return false;
    }
    if (hasMeanSquare) {
      if (wVar.numInputs != 1 || wVar.inputSourceIndices[0] != diffOut) return false;
      diffSqUses = 1;
    } else {
      if (!matchSquare(slots_[sSq], diffOut, diffSqUses) || wVar.inputSourceIndices[0] != sqOut) return false;
    }

    float epsVal = 0.0f;
    bool epsOk = false;
    if (slots_[sEps].ident.opName == "add_scalar" && wEps.numInputs == 1 &&
        wEps.inputSourceIndices[0] == varOut &&
        slots_[sEps].args.numTArgs >= 1 && slots_[sEps].args.tArgs != nullptr) {
      epsVal = static_cast<float>(slots_[sEps].args.tArgs[0]);
      epsOk = std::isfinite(epsVal) && epsVal >= 0.0f;
    } else if (slots_[sEps].ident.opName == "add" && wEps.numInputs == 2) {
      int otherSrc = -1;
      if (wEps.inputSourceIndices[0] == varOut) otherSrc = wEps.inputSourceIndices[1];
      else if (wEps.inputSourceIndices[1] == varOut) otherSrc = wEps.inputSourceIndices[0];
      if (otherSrc != -1) {
        NDArray* epsArr = planSourceArray(otherSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
        if (sbsReadScalarFloat(epsArr, epsVal) && std::isfinite(epsVal) && epsVal >= 0.0f) epsOk = true;
      }
    }
    if (!epsOk) return false;

    ensureNormUseCount();

    // diffOut must ONLY be used by sSq/mean_square (diffSqUses) + sDiv (1).
    // sqOut (when present) and varEpsOut must be single-use dead intermediates.
    if (tlNormUse.useCount[static_cast<size_t>(diffOut)] != static_cast<uint32_t>(diffSqUses + 1) ||
        (!hasMeanSquare && tlNormUse.useCount[static_cast<size_t>(sqOut)] != 1) ||
        tlNormUse.useCount[static_cast<size_t>(varEpsOut)] != 1) {
      return false;
    }

    NDArray* xArr = planSourceArray(xSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
    if (xArr == nullptr || xArr->isEmpty() || xArr->dataType() != DataType::FLOAT32 ||
        xArr->dataBuffer() == nullptr || xArr->dataBuffer()->primary() == nullptr ||
        xArr->hasPaddedBuffer() || xArr->rankOf() < 2) {
      return false;
    }
    const bool xIsDenseC = shape::isDenseRowMajor(xArr->shapeInfo());
    if (!xIsDenseC) {
      // Allow clean strided/permuted FP32 views (e.g. Kokoro seg=[1622-1676] slot=1633..1640
      // after lstmLayer->stack->permute) up to 256K elements by staging into an L2-hot scratch buffer.
      if (xArr->lengthOf() > 262144 || xArr->rankOf() > SD_MAX_RANK) return false;
      const LongType* xSt = xArr->stridesOf();
      for (int d = 0; d < xArr->rankOf(); ++d) {
        if (xSt[d] < 0) return false;
      }
    }
    bool meanKeepDims = false;
    bool varKeepDims = false;
    if (!isLastAxisReduceMean(slots_[sMean], xArr->rankOf(), meanKeepDims) || !meanKeepDims) {
      return false;
    }
    if (hasMeanSquare) {
      varKeepDims = (slots_[sVar].args.numIArgs == 0 || slots_[sVar].args.iArgs == nullptr ||
                     slots_[sVar].args.iArgs[0] != 0);
    } else if (!isLastAxisReduceMean(slots_[sVar], xArr->rankOf(), varKeepDims)) {
      return false;
    }
    const LongType rowLen = xArr->sizeAt(-1);
    const LongType totalElems = xArr->lengthOf();
    if (rowLen <= 0 || totalElems <= 0 || (totalElems % rowLen) != 0) return false;
    const LongType numRows = totalElems / rowLen;

    // Optional affine tail: mul(normOut, gamma) -> add(t1Out, beta) when normOut is single-use.
    // When absent (or CSE-shared across parallel MRF ResBlocks with useCount > 1), fuse bare InstanceNorm directly.
    bool hasAffineTail = false;
    int baseLen = bareLen;
    int yOut = normOut;
    NDArray* gammaArr = nullptr;
    NDArray* betaArr = nullptr;
    SbsNormParamMode gammaMode = SbsNormParamMode::SCALAR;
    SbsNormParamMode betaMode = SbsNormParamMode::SCALAR;
    if (maxAllowedSlots >= bareLen + 2 && sMean + bareLen + 1 <= seg.def.endSlot &&
        tlNormUse.useCount[static_cast<size_t>(normOut)] == 1) {
      const int sScale = sVar + 4;
      const int sShift = sVar + 5;
      if (slots_[sScale].ident.opName == "multiply" && slots_[sShift].ident.opName == "add" &&
          slotEligible(sScale) && slotEligible(sShift)) {
        const auto& wScale = slots_[sScale].wiring;
        const auto& wShift = slots_[sShift].wiring;
        if (wScale.numInputs == 2 && wShift.numInputs == 2) {
          const int t1Out = wScale.outputSlotIndices[0];
          int gammaSrc = -1;
          if (wScale.inputSourceIndices[0] == normOut) gammaSrc = wScale.inputSourceIndices[1];
          else if (wScale.inputSourceIndices[1] == normOut) gammaSrc = wScale.inputSourceIndices[0];
          int betaSrc = -1;
          if (wShift.inputSourceIndices[0] == t1Out) betaSrc = wShift.inputSourceIndices[1];
          else if (wShift.inputSourceIndices[1] == t1Out) betaSrc = wShift.inputSourceIndices[0];
          if (gammaSrc != -1 && betaSrc != -1 && tlNormUse.useCount[static_cast<size_t>(t1Out)] == 1) {
            NDArray* gCand = planSourceArray(gammaSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
            NDArray* bCand = planSourceArray(betaSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
            SbsNormParamMode gMode = SbsNormParamMode::SCALAR;
            SbsNormParamMode bMode = SbsNormParamMode::SCALAR;
            if (sbsClassifyNormParam(gCand, xArr, numRows, rowLen, gMode) &&
                sbsClassifyNormParam(bCand, xArr, numRows, rowLen, bMode)) {
              hasAffineTail = true;
              baseLen = bareLen + 2;
              yOut = wShift.outputSlotIndices[0];
              gammaArr = gCand;
              betaArr = bCand;
              gammaMode = gMode;
              betaMode = bMode;
            }
          }
        }
      }
    }

    // Try longest epilogue first: Snake1D (baseLen+5 slots) -> LeakyReLU (baseLen+1 slots) -> Affine / Bare
    SbsNormEpilogueKind epKind = SbsNormEpilogueKind::AFFINE;
    int consumed = baseLen;
    int finalOutSlot = yOut;
    float leakyAlpha = 0.01f;
    NDArray* alphaArr = nullptr;
    NDArray* invAlphaArr = nullptr;
    SbsNormParamMode alphaMode = SbsNormParamMode::SCALAR;
    SbsNormParamMode invAlphaMode = SbsNormParamMode::SCALAR;
    bool snakeDiv = false;

    if (hasAffineTail && maxAllowedSlots >= baseLen + 5 && sMean + baseLen + 4 <= seg.def.endSlot &&
        tlNormUse.useCount[static_cast<size_t>(yOut)] == 2) {
      const int sMulA = sMean + baseLen;
      const int sSin = sMean + baseLen + 1;
      const int sSinSq = sMean + baseLen + 2;
      const int sTerm = sMean + baseLen + 3;
      const int sAddF = sMean + baseLen + 4;
      const bool termIsMul = (slots_[sTerm].ident.opName == "multiply");
      const bool termIsDiv = (slots_[sTerm].ident.opName == "divide" || slots_[sTerm].ident.opName == "realdiv");
      if (slots_[sMulA].ident.opName == "multiply" && slots_[sSin].ident.opName == "sin" &&
          (termIsMul || termIsDiv) && slots_[sAddF].ident.opName == "add" &&
          slotEligible(sMulA) && slotEligible(sSin) && slotEligible(sSinSq) &&
          slotEligible(sTerm) && slotEligible(sAddF)) {
        const auto& wMulA = slots_[sMulA].wiring;
        const auto& wSin = slots_[sSin].wiring;
        const auto& wSinSq = slots_[sSinSq].wiring;
        const auto& wTerm = slots_[sTerm].wiring;
        const auto& wAddF = slots_[sAddF].wiring;
        if (wMulA.numInputs == 2 && wSin.numInputs == 1 && wTerm.numInputs == 2 && wAddF.numInputs == 2) {
          int alphaSrc = -1;
          if (wMulA.inputSourceIndices[0] == yOut) alphaSrc = wMulA.inputSourceIndices[1];
          else if (wMulA.inputSourceIndices[1] == yOut) alphaSrc = wMulA.inputSourceIndices[0];
          const int ayOut = wMulA.outputSlotIndices[0];
          const int sOut = wSin.outputSlotIndices[0];
          int sInternalUses = 0;
          if (alphaSrc != -1 && wSin.inputSourceIndices[0] == ayOut &&
              tlNormUse.useCount[static_cast<size_t>(ayOut)] == 1 &&
              matchSquare(slots_[sSinSq], sOut, sInternalUses) &&
              tlNormUse.useCount[static_cast<size_t>(sOut)] == static_cast<uint32_t>(sInternalUses)) {
            const int s2Out = wSinSq.outputSlotIndices[0];
            const int termOut = wTerm.outputSlotIndices[0];
            int invAlphaSrc = -1;
            if (termIsMul) {
              if (wTerm.inputSourceIndices[0] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[1];
              else if (wTerm.inputSourceIndices[1] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[0];
            } else {
              if (wTerm.inputSourceIndices[0] == s2Out) invAlphaSrc = wTerm.inputSourceIndices[1];
            }
            const bool finalAddOk =
                (wAddF.inputSourceIndices[0] == yOut && wAddF.inputSourceIndices[1] == termOut) ||
                (wAddF.inputSourceIndices[1] == yOut && wAddF.inputSourceIndices[0] == termOut);
            if (invAlphaSrc != -1 && finalAddOk &&
                tlNormUse.useCount[static_cast<size_t>(s2Out)] == 1 &&
                tlNormUse.useCount[static_cast<size_t>(termOut)] == 1) {
              NDArray* aCand = planSourceArray(alphaSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
              NDArray* iaCand = planSourceArray(invAlphaSrc, externalArrays, numExt, outputSlots_, totalOutputSlots_);
              SbsNormParamMode aMode = SbsNormParamMode::SCALAR;
              SbsNormParamMode iaMode = SbsNormParamMode::SCALAR;
              if (sbsClassifyNormParam(aCand, xArr, numRows, rowLen, aMode) &&
                  sbsClassifyNormParam(iaCand, xArr, numRows, rowLen, iaMode)) {
                epKind = SbsNormEpilogueKind::AFFINE_SNAKE1D;
                consumed = baseLen + 5;
                finalOutSlot = wAddF.outputSlotIndices[0];
                alphaArr = aCand;
                invAlphaArr = iaCand;
                alphaMode = aMode;
                invAlphaMode = iaMode;
                snakeDiv = termIsDiv;
              }
            }
          }
        }
      }
    } else if (hasAffineTail && maxAllowedSlots >= baseLen + 1 && sMean + baseLen <= seg.def.endSlot &&
               tlNormUse.useCount[static_cast<size_t>(yOut)] == 1 &&
               slots_[sMean + baseLen].ident.opName == "leakyrelu" && slotEligible(sMean + baseLen)) {
      const auto& wAct = slots_[sMean + baseLen].wiring;
      if (wAct.numInputs == 1 && wAct.inputSourceIndices[0] == yOut) {
        if (slots_[sMean + baseLen].args.numTArgs >= 1 && slots_[sMean + baseLen].args.tArgs != nullptr) {
          leakyAlpha = static_cast<float>(slots_[sMean + baseLen].args.tArgs[0]);
        }
        epKind = SbsNormEpilogueKind::AFFINE_LEAKY_RELU;
        consumed = baseLen + 1;
        finalOutSlot = wAct.outputSlotIndices[0];
      }
    }

    // Boundary guard: no FusionPass chain may start inside [sMean..sMean+consumed-1] and spill past it.
    if (sMean + consumed <= seg.def.endSlot && slots_[sMean + consumed].fusedChain.isFusedChainTail) {
      return false;
    }

    // When dynamic reclamation is inactive (e.g. REPLAYING phase of a replay-audited plan),
    // do not skip intermediate slots whose outputSlots_ entry is still null (e.g. reclaimed on
    // warmup exec=0/1 before replay began); letting one pass execute populates them so
    // replay slot-visibility invariants hold, and subsequent replay passes fuse normally.
    if (!reclaimCpuIntermediates) {
      for (int s = sMean; s < sMean + consumed; ++s) {
        const int osi = slots_[s].wiring.outputSlotIndices[0];
        if (osi != finalOutSlot && osi >= 0 && osi < totalOutputSlots_ && outputSlots_[osi] == nullptr) {
          return false;
        }
      }
    }

    const bool meanLiveOutside = (tlNormUse.useCount[static_cast<size_t>(meanOut)] > 1);
    const bool varLiveOutside = (tlNormUse.useCount[static_cast<size_t>(varOut)] > 1);
    const bool stdLiveOutside = (tlNormUse.useCount[static_cast<size_t>(stdOut)] > 1);

    auto ensureLiveStatSlot = [&](int outIdx, const LongType* shapeInfo, const char* tag) -> NDArray* {
      NDArray* arr = outputSlots_[outIdx];
      if (arr != nullptr) return arr;
      arr = new NDArray(const_cast<LongType*>(shapeInfo), /*initialize=*/false, LaunchContext::defaultContext(), false);
      writeOutputSlot(outIdx, arr, tag);
      if (slotOwnership_ != nullptr && arr->dataBuffer() != nullptr) {
        resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, outIdx);
        auto& info = slotOwnership_[outIdx];
        info.deviceId = arr->dataBuffer()->deviceId();
        info.ownership = BufferOwnership::SLOT_OWNED;
        info.parentSlotIdx = -1;
        info.dataBuffer = arr->dataBuffer();
      }
      return arr;
    };

    const LongType* meanKeepShapeInfo = nullptr;
    const LongType* varShapeInfo = nullptr;
    auto getMeanKeepShapeInfo = [&]() -> const LongType* {
      if (meanKeepShapeInfo != nullptr) return meanKeepShapeInfo;
      LongType dims[SD_MAX_RANK];
      const int xr = xArr->rankOf();
      for (int d = 0; d < xr - 1; ++d) dims[d] = xArr->sizeAt(d);
      dims[xr - 1] = 1;
      meanKeepShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', xr, dims);
      return meanKeepShapeInfo;
    };
    auto getVarShapeInfo = [&]() -> const LongType* {
      if (varShapeInfo != nullptr) return varShapeInfo;
      if (varKeepDims) {
        varShapeInfo = getMeanKeepShapeInfo();
      } else {
        LongType dims[SD_MAX_RANK];
        const int xr = xArr->rankOf();
        for (int d = 0; d < xr - 1; ++d) dims[d] = xArr->sizeAt(d);
        varShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', xr - 1, dims);
      }
      return varShapeInfo;
    };

    NDArray* meanArr = outputSlots_[meanOut];
    NDArray* varArr = outputSlots_[varOut];
    NDArray* stdArr = outputSlots_[stdOut];
    if (meanArr == nullptr && meanLiveOutside) {
      meanArr = ensureLiveStatSlot(meanOut, getMeanKeepShapeInfo(), "sbs-fused-norm-mean");
    }
    if (varArr == nullptr && varLiveOutside) {
      varArr = ensureLiveStatSlot(varOut, getVarShapeInfo(), "sbs-fused-norm-var");
    }
    if (stdArr == nullptr && stdLiveOutside) {
      stdArr = ensureLiveStatSlot(stdOut, getVarShapeInfo(), "sbs-fused-norm-std");
    }

    const bool meanWritable = (meanArr != nullptr && meanArr->dataType() == DataType::FLOAT32 &&
                               meanArr->dataBuffer() != nullptr && meanArr->dataBuffer()->primary() != nullptr &&
                               shape::isDenseRowMajor(meanArr->shapeInfo()) && meanArr->lengthOf() == numRows &&
                               meanArr->dataBuffer() != xArr->dataBuffer());
    const bool varWritable = (varArr != nullptr && varArr->dataType() == DataType::FLOAT32 &&
                              varArr->dataBuffer() != nullptr && varArr->dataBuffer()->primary() != nullptr &&
                              shape::isDenseRowMajor(varArr->shapeInfo()) && varArr->lengthOf() == numRows &&
                              varArr->dataBuffer() != xArr->dataBuffer());
    const bool stdWritable = (stdArr != nullptr && stdArr->dataType() == DataType::FLOAT32 &&
                              stdArr->dataBuffer() != nullptr && stdArr->dataBuffer()->primary() != nullptr &&
                              shape::isDenseRowMajor(stdArr->shapeInfo()) && stdArr->lengthOf() == numRows &&
                              stdArr->dataBuffer() != xArr->dataBuffer());
    if ((meanLiveOutside && !meanWritable) || (varLiveOutside && !varWritable) || (stdLiveOutside && !stdWritable)) {
      return false;
    }

    NDArray* finalOutArr = outputSlots_[finalOutSlot];
    if (finalOutArr != nullptr) {
      if (finalOutArr->dataType() != DataType::FLOAT32 ||
          finalOutArr->dataBuffer() == nullptr || finalOutArr->dataBuffer()->primary() == nullptr ||
          !finalOutArr->isSameShape(xArr) ||
          !shape::isDenseRowMajor(finalOutArr->shapeInfo())) {
        return false;
      }
    } else {
      const LongType* wantOutShape = xArr->shapeInfo();
      if (!xIsDenseC || ArrayOptions::isView(wantOutShape)) {
        LongType xDims[SD_MAX_RANK];
        const int xr = xArr->rankOf();
        for (int d = 0; d < xr; ++d) xDims[d] = xArr->sizeAt(d);
        wantOutShape = ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', xr, xDims);
      }
      if (reclaimCpuIntermediates && cpuSbsReusePoolGuard.pool() != nullptr) {
        finalOutArr = cpuSbsReusePoolGuard.pool()->take(wantOutShape, DataType::FLOAT32, false);
      }
      if (finalOutArr == nullptr) {
        finalOutArr = new NDArray(const_cast<LongType*>(wantOutShape), /*initialize=*/false, LaunchContext::defaultContext(), false);
      }
      writeOutputSlot(finalOutSlot, finalOutArr, "sbs-fused-norm-epilogue");
      if (slotOwnership_ != nullptr && finalOutArr->dataBuffer() != nullptr) {
        resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, finalOutSlot);
        auto& info = slotOwnership_[finalOutSlot];
        info.deviceId = finalOutArr->dataBuffer()->deviceId();
        info.ownership = BufferOwnership::SLOT_OWNED;
        info.parentSlotIdx = -1;
        info.dataBuffer = finalOutArr->dataBuffer();
      }
    }
    const DataBuffer* fDb = finalOutArr->dataBuffer();
    if (fDb == nullptr || fDb == xArr->dataBuffer() ||
        (gammaArr != nullptr && fDb == gammaArr->dataBuffer()) ||
        (betaArr != nullptr && fDb == betaArr->dataBuffer()) ||
        (alphaArr != nullptr && fDb == alphaArr->dataBuffer()) ||
        (invAlphaArr != nullptr && fDb == invAlphaArr->dataBuffer()) ||
        (meanWritable && fDb == meanArr->dataBuffer()) ||
        (varWritable && fDb == varArr->dataBuffer()) ||
        (stdWritable && fDb == stdArr->dataBuffer())) {
      return false;
    }

    static thread_local std::vector<float> s_normDenseX;
    const float* xDataPtr = static_cast<const float*>(xArr->bufferWithOffset(0));
    if (!xIsDenseC) {
      if (s_normDenseX.size() < static_cast<size_t>(totalElems)) {
        s_normDenseX.resize(static_cast<size_t>(totalElems));
      }
      float* dstX = s_normDenseX.data();
      const int xr = xArr->rankOf();
      const LongType* xDims = shape::shapeOf(xArr->shapeInfo());
      const LongType* xSt = shape::stride(xArr->shapeInfo());
      const LongType colStride = xSt[xr - 1];
      const bool isSimple2dTranspose =
          ((xr == 2 && xSt[0] == 1 && colStride == numRows) ||
           (xr == 3 && xDims[0] == 1 && xSt[1] == 1 && colStride == numRows));
      if (isSimple2dTranspose) {
        // 8x8 cache-blocked transpose [rowLen, numRows] -> [numRows, rowLen] (~3 us for [512, 63]).
        for (LongType j0 = 0; j0 < rowLen; j0 += 8) {
          const LongType j1 = std::min<LongType>(rowLen, j0 + 8);
          for (LongType r0 = 0; r0 < numRows; r0 += 8) {
            const LongType r1 = std::min<LongType>(numRows, r0 + 8);
            for (LongType j = j0; j < j1; ++j) {
              const float* sCol = xDataPtr + j * colStride;
              for (LongType r = r0; r < r1; ++r) {
                dstX[r * rowLen + j] = sCol[r];
              }
            }
          }
        }
      } else {
        LongType coords[SD_MAX_RANK] = {};
        for (LongType r = 0; r < numRows; ++r) {
          LongType rowOff = 0;
          for (int d = 0; d < xr - 1; ++d) rowOff += coords[d] * xSt[d];
          float* dstRow = dstX + r * rowLen;
          if (colStride == 1) {
            std::memcpy(dstRow, xDataPtr + rowOff, static_cast<size_t>(rowLen) * sizeof(float));
          } else {
            const float* srcRow = xDataPtr + rowOff;
            for (LongType j = 0; j < rowLen; ++j) dstRow[j] = srcRow[j * colStride];
          }
          for (int d = xr - 2; d >= 0; --d) {
            if (++coords[d] < xDims[d]) break;
            coords[d] = 0;
          }
        }
      }
      xDataPtr = dstX;
    }

    static constexpr float kNormBareOne = 1.0f;
    static constexpr float kNormBareZero = 0.0f;
    runSbsFusedNormEpilogueF32(
        xDataPtr,
        (meanWritable && meanLiveOutside) ? static_cast<float*>(meanArr->buffer()) : nullptr,
        (varWritable && varLiveOutside) ? static_cast<float*>(varArr->buffer()) : nullptr,
        (stdWritable && stdLiveOutside) ? static_cast<float*>(stdArr->buffer()) : nullptr,
        static_cast<float*>(finalOutArr->buffer()),
        gammaArr != nullptr ? static_cast<const float*>(gammaArr->buffer()) : &kNormBareOne, gammaMode,
        betaArr != nullptr ? static_cast<const float*>(betaArr->buffer()) : &kNormBareZero, betaMode,
        alphaArr != nullptr ? static_cast<const float*>(alphaArr->buffer()) : nullptr, alphaMode,
        invAlphaArr != nullptr ? static_cast<const float*>(invAlphaArr->buffer()) : nullptr, invAlphaMode,
        snakeDiv, epsVal, leakyAlpha, epKind, numRows, rowLen);

    if (meanWritable) {
      meanArr->tickWriteHost();
      dirtySlotGenerations_[meanOut] = currentDirtyGeneration_;
    }
    if (varWritable) {
      varArr->tickWriteHost();
      dirtySlotGenerations_[varOut] = currentDirtyGeneration_;
    }
    if (stdWritable) {
      stdArr->tickWriteHost();
      dirtySlotGenerations_[stdOut] = currentDirtyGeneration_;
    }
    finalOutArr->tickWriteHost();
    dirtySlotGenerations_[finalOutSlot] = currentDirtyGeneration_;
    for (int s = sMean; s < sMean + consumed; ++s) slots_[s].bumpGeneration();
    if (outConsumedSlots != nullptr) *outConsumedSlots = consumed;
    if (outLabel != nullptr) {
      *outLabel = (epKind == SbsNormEpilogueKind::AFFINE_SNAKE1D)
                      ? "fused:instancenorm_snake1d"
                      : (epKind == SbsNormEpilogueKind::AFFINE_LEAKY_RELU
                             ? "fused:instancenorm_leakyrelu"
                             : (hasAffineTail ? "fused:norm_affine" : "fused:instancenorm_bare"));
    }
    return true;
#else
    (void)sMean;
    (void)maxAllowedSlots;
    (void)outConsumedSlots;
    (void)outLabel;
    return false;
#endif
  };

  // ── Functional Replay Fast Path ────────────────────────────────────────
  // A finalized program records semantic commands, not just slot numbers.
  // Replay validates the borrowed op identity and resolves current invocation
  // inputs before executing each command.
  if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 2 && !hasControlFlow_ &&
      functionalHandle != nullptr && functionalHandle->hasReplayProgram()) {
    using FastSlotFn = decltype(executeCpuSlotWithFastPaths);
    using FusedConvEpFn = decltype(tryRunSbsFusedConv1dEpilogue);
    using FusedNormEpFn = decltype(tryRunSbsFusedNormEpilogue);
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
    using ReclaimStepFn = decltype(reclaimCpuIntermediatesAfterStep);
#endif
    const auto& replayCommands = functionalHandle->getProgram().commands();
    struct FunctionalReplayInvocation {
      NativeDynamicShapePlan* plan;
      GraphSegment* segment;
      NDArray** externalArrays;
      int numExternalArrays;
      void* streamPointer;
      void* streamValue;
      bool captureActive;
      FastSlotFn* runFastSlot;
      FusedConvEpFn* tryFusedConvEp;
      FusedNormEpFn* tryFusedNormEp;
      const std::vector<FunctionalReplayCommand>* commands;
      size_t cmdCursor;
      int skipUntilSlot;
      bool profileTiming;
      std::unordered_map<std::string, SbsOpAgg>* opAgg;
      std::vector<SbsTopStep>* topSteps;
      double* totalUs;
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
      ReclaimStepFn* reclaimAfterStep;
#endif
    } invocation{
        this, &seg, externalArrays, numExt, stream, segmentStream,
        streamIsCapturing, &executeCpuSlotWithFastPaths, &tryRunSbsFusedConv1dEpilogue,
        &tryRunSbsFusedNormEpilogue,
        &replayCommands, 0, -1,
        sbsProfileTiming, &sbsOpAgg, &sbsTopSteps, &sbsTotalUs
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
        , reclaimCpuIntermediates ? &reclaimCpuIntermediatesAfterStep : nullptr
#endif
    };

    FunctionalReplayExecutionContext replayContext;
    replayContext.userData = &invocation;
    replayContext.execute =
        [](void* userData, const FunctionalReplayCommand& command) -> Status {
      auto* call = static_cast<FunctionalReplayInvocation*>(userData);
      auto* plan = call->plan;
      if (plan == nullptr || call->segment == nullptr) return Status::BAD_INPUT;
      const size_t myCmdIdx = call->cmdCursor++;
      if (call->skipUntilSlot >= 0 && command.slotIndex <= call->skipUntilSlot) {
        if (command.slotIndex == call->skipUntilSlot) call->skipUntilSlot = -1;
        return Status::OK;
      }
      if (command.slotIndex < call->segment->def.startSlot ||
          command.slotIndex > call->segment->def.endSlot ||
          command.slotIndex < 0 || command.slotIndex >= plan->numSlots_) {
        return Status::BAD_GRAPH;
      }

      NativeSlot& replaySlot = plan->slots_[command.slotIndex];
      if (command.op == nullptr || replaySlot.ident.op != command.op) {
        return Status::BAD_GRAPH;
      }

      const auto cmdT0 =
          call->profileTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

      auto runSlot = [&]() -> Status {
        Status status = (*call->runFastSlot)(command.slotIndex);
        if (status == Status::OK && opSanityEnabled(plan->diagnosticExecuteCount())) {
          recordSlotOpSanity(
              "FUNCTIONAL_REPLAY", call->segment->def.startSlot,
              command.slotIndex, plan->slots_, plan->outputSlots_,
              plan->totalOutputSlots_, plan->diagnosticExecuteCount(),
              call->captureActive);
        }
        return status;
      };
      auto runGroup = [&](int groupIndex) -> Status {
        prezeroBatchedGemmMembers(plan, groupIndex, call->streamPointer);
        Status status = plan->executeBatchedGemmGroup(
            groupIndex, call->externalArrays,
            call->numExternalArrays, call->streamValue);
        if (status == Status::OK) {
          plan->noteBatchedGemmGroupDispatched(groupIndex, command.slotIndex, *call->segment);
          if (opSanityEnabled(plan->diagnosticExecuteCount())) {
            for (int groupSlot : plan->batchedGemmGroups_[groupIndex].slotIndices) {
              recordSlotOpSanity(
                  "FUNCTIONAL_REPLAY_BATCH", call->segment->def.startSlot,
                  groupSlot, plan->slots_, plan->outputSlots_,
                  plan->totalOutputSlots_, plan->diagnosticExecuteCount(),
                  call->captureActive);
            }
          }
        }
        return status;
      };

      Status cmdStatus = Status::BAD_GRAPH;
      switch (command.type) {
        case FunctionalReplayCommandType::EXECUTE_SLOT: {
          // Group membership is read again on every replay: a group forms after the
          // first programs are recorded, and one that spans segments runs only while
          // its dispatch conditions hold.
          const int slotGroup =
              command.slotIndex < static_cast<int>(plan->slotToBatchedGemmGroup_.size())
                  ? plan->slotToBatchedGemmGroup_[command.slotIndex] : -1;
          if (slotGroup >= 0 &&
              slotGroup < static_cast<int>(plan->batchedGemmGroups_.size())) {
            if (plan->batchedGemmGroups_[slotGroup].triggerSlot == command.slotIndex) {
              if (plan->batchedGemmGroupDispatchable(
                      slotGroup, *call->segment, call->captureActive)) {
                cmdStatus = runGroup(slotGroup);
                break;
              }
            } else if (plan->batchedGemmMemberCovered(command.slotIndex)) {
              cmdStatus = Status::OK;
              break;
            }
          }
          if (call->commands != nullptr && myCmdIdx + 4 < call->commands->size()) {
            int maxContig = 1;
            const size_t cap = std::min<size_t>(14, call->commands->size() - myCmdIdx);
            for (size_t k = 1; k < cap; ++k) {
              const auto& c = (*call->commands)[myCmdIdx + k];
              if (c.type != FunctionalReplayCommandType::EXECUTE_SLOT ||
                  c.slotIndex != command.slotIndex + static_cast<int>(k)) {
                break;
              }
              ++maxContig;
            }
            if (maxContig >= 5) {
              int consumedNorm = 0;
              const char* normTag = "fused:norm_affine";
              if ((*call->tryFusedNormEp)(command.slotIndex, maxContig, &consumedNorm, &normTag) && consumedNorm >= 5) {
                const int endSlot = command.slotIndex + consumedNorm - 1;
                call->skipUntilSlot = endSlot;
                if (opSanityEnabled(plan->diagnosticExecuteCount())) {
                  recordSlotOpSanity(
                      "FUNCTIONAL_REPLAY_FUSED_NORM_EP", call->segment->def.startSlot,
                      endSlot, plan->slots_, plan->outputSlots_,
                      plan->totalOutputSlots_, plan->diagnosticExecuteCount(),
                      call->captureActive);
                }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
                if (call->reclaimAfterStep != nullptr) {
                  for (int s = command.slotIndex; s <= endSlot; ++s) {
                    (*call->reclaimAfterStep)(s);
                  }
                }
#endif
                if (call->profileTiming) {
                  const double us =
                      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - cmdT0).count();
                  *(call->totalUs) += us;
                  const std::string fusedLabel = normTag;
                  auto& agg = (*(call->opAgg))[fusedLabel];
                  agg.totalUs += us;
                  if (us > agg.maxUs) agg.maxUs = us;
                  ++agg.count;
                  call->topSteps->push_back({fusedLabel, command.slotIndex, us});
                }
                return Status::OK;
              }
            }
          }
          if (call->commands != nullptr && myCmdIdx + 1 < call->commands->size()) {
            int maxConvContig = 1;
            const size_t convCap = std::min<size_t>(7, call->commands->size() - myCmdIdx);
            for (size_t k = 1; k < convCap; ++k) {
              const auto& c = (*call->commands)[myCmdIdx + k];
              if (c.type != FunctionalReplayCommandType::EXECUTE_SLOT ||
                  c.slotIndex != command.slotIndex + static_cast<int>(k)) {
                break;
              }
              ++maxConvContig;
            }
            int consumedConv = 0;
            const char* fusedTag = "fused:conv1d_add";
            if (maxConvContig >= 2 &&
                (*call->tryFusedConvEp)(command.slotIndex, maxConvContig, &consumedConv, &fusedTag) &&
                consumedConv >= 2) {
              const int endSlot = command.slotIndex + consumedConv - 1;
              call->skipUntilSlot = endSlot;
              if (opSanityEnabled(plan->diagnosticExecuteCount())) {
                recordSlotOpSanity(
                    "FUNCTIONAL_REPLAY_FUSED_CONV_EP", call->segment->def.startSlot,
                    endSlot, plan->slots_, plan->outputSlots_,
                    plan->totalOutputSlots_, plan->diagnosticExecuteCount(),
                    call->captureActive);
              }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
              if (call->reclaimAfterStep != nullptr) {
                for (int s = command.slotIndex; s <= endSlot; ++s) {
                  (*call->reclaimAfterStep)(s);
                }
              }
#endif
              if (call->profileTiming) {
                const double us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - cmdT0).count();
                *(call->totalUs) += us;
                const std::string fusedLabel = fusedTag;
                auto& agg = (*(call->opAgg))[fusedLabel];
                agg.totalUs += us;
                if (us > agg.maxUs) agg.maxUs = us;
                ++agg.count;
                call->topSteps->push_back({fusedLabel, command.slotIndex, us});
              }
              return Status::OK;
            }
          }
          cmdStatus = runSlot();
          break;
        }

        case FunctionalReplayCommandType::FORWARD_IDENTITY: {
          if (!replaySlot.isIdentityOp() ||
              replaySlot.wiring.numInputs != 1 ||
              replaySlot.wiring.numOutputs < 1) {
            return Status::BAD_GRAPH;
          }

          int sourceIndex = replaySlot.wiring.inputSourceIndices[0];
          NDArray* input = nullptr;
          if (sourceIndex >= 0) {
            if (sourceIndex >= plan->totalOutputSlots_) {
              return Status::BAD_GRAPH;
            }
            input = plan->outputSlots_[sourceIndex];
          } else {
            int externalIndex = -(sourceIndex + 1);
            if (externalIndex < 0 ||
                externalIndex >= call->numExternalArrays ||
                call->externalArrays == nullptr) {
              return Status::BAD_INPUT;
            }
            input = call->externalArrays[externalIndex];
          }
          if (input == nullptr) return Status::BAD_INPUT;

          for (int output = 0; output < replaySlot.wiring.numOutputs; output++) {
            int outputIndex = replaySlot.wiring.outputSlotIndices[output];
            if (outputIndex < 0 || outputIndex >= plan->totalOutputSlots_) {
              return Status::BAD_GRAPH;
            }
          }
          for (int output = 0; output < replaySlot.wiring.numOutputs; output++) {
            plan->writeOutputSlot(
                replaySlot.wiring.outputSlotIndices[output],
                input, "functional-replay-identity");
          }
          replaySlot.bumpGeneration();
          if (opSanityEnabled(plan->diagnosticExecuteCount())) {
            recordSlotOpSanity(
                "FUNCTIONAL_REPLAY", call->segment->def.startSlot,
                command.slotIndex, plan->slots_, plan->outputSlots_,
                plan->totalOutputSlots_, plan->diagnosticExecuteCount(),
                call->captureActive);
          }
          cmdStatus = Status::OK;
          break;
        }

        case FunctionalReplayCommandType::EXECUTE_BATCHED_GEMM: {
          int groupIndex = command.argument;
          if (groupIndex < 0 ||
              groupIndex >= static_cast<int>(plan->batchedGemmGroups_.size()) ||
              command.slotIndex >=
                  static_cast<int>(plan->slotToBatchedGemmGroup_.size())) {
            return Status::BAD_GRAPH;
          }
          auto& group = plan->batchedGemmGroups_[groupIndex];
          if (group.triggerSlot != command.slotIndex ||
              plan->slotToBatchedGemmGroup_[command.slotIndex] != groupIndex) {
            return Status::BAD_GRAPH;
          }
          if (!plan->batchedGemmGroupDispatchable(
                  groupIndex, *call->segment, call->captureActive)) {
            cmdStatus = runSlot();
            break;
          }
          cmdStatus = runGroup(groupIndex);
          break;
        }
      }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
      if (cmdStatus == Status::OK && call->reclaimAfterStep != nullptr) {
        (*call->reclaimAfterStep)(command.slotIndex);
      }
#endif
      if (call->profileTiming && cmdStatus == Status::OK) {
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - cmdT0).count();
        *(call->totalUs) += us;
        auto& agg = (*(call->opAgg))[replaySlot.ident.opName];
        agg.totalUs += us;
        if (us > agg.maxUs) agg.maxUs = us;
        ++agg.count;
        call->topSteps->push_back({replaySlot.ident.opName, command.slotIndex, us});
      }
      return cmdStatus;
    };

    int commandCount = functionalHandle->getProgram().size();
    DSP_DIAG(EXECUTE,
             "FUNCTIONAL_REPLAY: seg[%d-%d] executing %d semantic commands",
             seg.def.startSlot, seg.def.endSlot, commandCount);
    Status replayStatus = functionalHandle->replayWithContext(replayContext);
    if (replayStatus != Status::OK) {
      DSP_DIAG(EXECUTE,
               "FUNCTIONAL_REPLAY: seg[%d-%d] failed status=%s (%d)",
               seg.def.startSlot, seg.def.endSlot,
               statusName_seg(replayStatus),
               static_cast<int>(replayStatus));
      recordFailureDetailIfMissing(
          replayStatus,
          "functional replay returned " +
              std::string(statusName_seg(replayStatus)) + " (" +
              std::to_string(static_cast<int>(replayStatus)) +
              ") for segment [" + std::to_string(seg.def.startSlot) + "-" +
              std::to_string(seg.def.endSlot) +
              "] without command-level failure detail");
      return replayStatus;
    }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
    if (reclaimCpuIntermediates) {
      reclaimCpuIntermediatesAfterStep(seg.def.endSlot);
    }
#endif
    functionalReplayCompleted = true;
  }

  while (!functionalReplayCompleted && stepIdx <= seg.def.endSlot) {
    const auto sbsStepT0 =
        sbsProfileTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    NativeSlot& slot = slots_[stepIdx];

    // STEP_ENTER trace: only during warmup to avoid per-slot string formatting
    // overhead (std::to_string heap alloc) in frozen steady-state decode.
    if (executeCount_ < 2) {
      DSP_DIAG_SLOT(EXECUTE, stepIdx,
                    "STEP_ENTER step=%d op=%s cf=%d numIn=%d numOut=%d outSlots=[%d%s%s] "
                    "identity=%d fusedHead=%d fusedTail=%d fusedLen=%d frozenConst=%d",
                    stepIdx, slot.ident.opName.c_str(),
                    (int)slot.cf.controlFlowType,
                    slot.wiring.numInputs, slot.wiring.numOutputs,
                    slot.wiring.numOutputs > 0 ? slot.wiring.outputSlotIndices[0] : -1,
                    slot.wiring.numOutputs > 1 ? "," : "",
                    slot.wiring.numOutputs > 1 ? std::to_string(slot.wiring.outputSlotIndices[1]).c_str() : "",
                    slot.isIdentityOp() ? 1 : 0,
                    slot.fusedChain.isFusedChainHead ? 1 : 0,
                    slot.fusedChain.isFusedChainTail ? 1 : 0,
                    slot.fusedChain.fusedChainLength,
                    slot.frozenConstantSlot() ? 1 : 0);
    }

    // ── Control flow dispatch ────────────────────────────────────────
    if (slot.cf.controlFlowType != CF_NONE) {
      // Dead propagation: if all inputs are dead and this is not a Merge, propagate dead
      if (slot.cf.controlFlowType != CF_MERGE && hasControlFlow_ && slotIsDead_ != nullptr) {
        if (anyInputDead(slot, slotIsDead_, slotIsDeadSize_)) {
          DSP_DIAG_SLOT(EXECUTE, stepIdx,
                        "slot %d (%s) DEAD: propagated from dead input (cf=%d)",
                        stepIdx, slot.ident.opName.c_str(), (int)slot.cf.controlFlowType);
          markOutputsDead(slot, slotIsDead_, slotIsDeadSize_);
          recordSlotOpSanity(
              "SLOT_BY_SLOT_CF_DEAD", seg.def.startSlot, stepIdx,
              slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
              streamIsCapturing, true);
          if (restartsLoopAfter(stepIdx)) {
            executedEnd = stepIdx;
            break;
          }
          stepIdx++;
          continue;
        }
      }

      switch (slot.cf.controlFlowType) {
        case CF_SWITCH: {
          // Switch: input[0] = data, input[1] = predicate
          // If predicate is true: output[1] = data, output[0] is dead
          // If predicate is false: output[0] = data, output[1] is dead
          NDArray* data = resolveCfInput(slot, 0, outputSlots_, totalOutputSlots_, externalArrays, numExt);
          NDArray* pred = resolveCfInput(slot, 1, outputSlots_, totalOutputSlots_, externalArrays, numExt);
          bool predValue = false;
          if (pred != nullptr && !pred->isEmpty()) {
            auto* predBuf = pred->dataBuffer();
            if (predBuf != nullptr && !predBuf->isClosed() &&
                predBuf->isSpecialActual() && !predBuf->isPrimaryActual() &&
                segmentStream != nullptr && !streamIsCapturing) {
              noteHostWait();
              dspSynchronizeStream(segmentStream);
            }
            predValue = pred->e<bool>(0);
          }
          int liveIdx = predValue ? 1 : 0;
          int deadIdx = predValue ? 0 : 1;
          for (int i = 0; i < slot.wiring.numOutputs; i++) {
            int si = slot.wiring.outputSlotIndices[i];
            if (si >= 0 && si < totalOutputSlots_) {
              if (i == liveIdx) {
                writeOutputSlot(si, data, "cf-switch-live");
                if (slotIsDead_) slotIsDead_[si] = false;
              } else {
                writeOutputSlot(si, nullptr, "cf-switch-dead");
                if (slotIsDead_) slotIsDead_[si] = true;
              }
            }
          }
          verifyCfSlotWrite(stepIdx, "SWITCH", slot.ident.opName.c_str(),
                            outputSlots_, slot.wiring.outputSlotIndices, slot.wiring.numOutputs, totalOutputSlots_);
          break;
        }

        case CF_MERGE: {
          // Merge: select first non-dead, non-null input
          NDArray* selected = nullptr;
          for (int i = 0; i < slot.wiring.numInputs; i++) {
            int srcIdx = slot.wiring.inputSourceIndices[i];
            bool isDead = (srcIdx >= 0 && srcIdx < slotIsDeadSize_ && slotIsDead_ && slotIsDead_[srcIdx]);
            if (!isDead) {
              NDArray* inp = resolveCfInput(slot, i, outputSlots_, totalOutputSlots_, externalArrays, numExt);
              if (inp != nullptr) {
                selected = inp;
                break;
              }
            }
          }
          // A loop's Merge publishes its own copy of the value the pass starts from. Its
          // NextIteration input is a body op's output, which that op overwrites during the next
          // pass while the pass may still read the value (another body op, a nested loop's
          // Enter), and an Enter input may be a caller's array. The copy also gives the body
          // the same input pointers in every pass and execution. A dead loop Merge keeps its
          // copy and is only marked dead.
          const bool loopMerge = slot.cf.loopRegionIndex >= 0;
          for (int i = 0; i < slot.wiring.numOutputs; i++) {
            int si = slot.wiring.outputSlotIndices[i];
            if (si >= 0 && si < totalOutputSlots_) {
              if (!loopMerge) {
                writeOutputSlot(si, selected, "cf-merge");
              } else if (selected != nullptr) {
                loopCarriedCopy(si, selected);
              }
              if (slotIsDead_) slotIsDead_[si] = (selected == nullptr);
            }
          }
          verifyCfSlotWrite(stepIdx, "MERGE", slot.ident.opName.c_str(),
                            outputSlots_, slot.wiring.outputSlotIndices, slot.wiring.numOutputs, totalOutputSlots_);
          break;
        }

        case CF_ENTER:
        case CF_EXIT:
        case CF_LOOP_COND:
          // Identity: forward input[0] to output[0]
          forwardInput(this, slot, outputSlots_, totalOutputSlots_, externalArrays, numExt,
                       slot.cf.controlFlowType == CF_ENTER ? "cf-enter"
                       : slot.cf.controlFlowType == CF_EXIT ? "cf-exit"
                       : "cf-loop-cond");
          {
            const char* cfName = (slot.cf.controlFlowType == CF_ENTER) ? "ENTER" :
                                  (slot.cf.controlFlowType == CF_EXIT) ? "EXIT" : "LOOP_COND";
            verifyCfSlotWrite(stepIdx, cfName, slot.ident.opName.c_str(),
                              outputSlots_, slot.wiring.outputSlotIndices, slot.wiring.numOutputs, totalOutputSlots_);
          }
          break;

        case CF_NEXT_ITERATION: {
          // Forward input[0] to output[0]
          forwardInput(this, slot, outputSlots_, totalOutputSlots_, externalArrays, numExt,
                       "cf-next-iter");
          verifyCfSlotWrite(stepIdx, "NEXT_ITER", slot.ident.opName.c_str(),
                            outputSlots_, slot.wiring.outputSlotIndices, slot.wiring.numOutputs, totalOutputSlots_);

          // Live: the loop's next pass takes this value (restartsLoopAfter)
          if (slotIsDead_ != nullptr) {
            for (int o = 0; o < slot.wiring.numOutputs; o++) {
              const int si = slot.wiring.outputSlotIndices[o];
              if (si >= 0 && si < slotIsDeadSize_) slotIsDead_[si] = false;
            }
          }
          break;
        }

        default:
          break;
      }

      // Release schedule removed: arrays persist (one array per slot, never nullified)

      recordSlotOpSanity(
          "SLOT_BY_SLOT_CF", seg.def.startSlot, stepIdx,
          slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
          streamIsCapturing);

      if (restartsLoopAfter(stepIdx)) {
        executedEnd = stepIdx;
        break;
      }
      stepIdx++;
      continue;
    }

    // ── Dead propagation for regular ops in CF graphs ────────────────
    if (hasControlFlow_ && slotIsDead_ != nullptr) {
      if (anyInputDead(slot, slotIsDead_, slotIsDeadSize_)) {
        markOutputsDead(slot, slotIsDead_, slotIsDeadSize_);
        recordSlotOpSanity(
            "SLOT_BY_SLOT_DEAD", seg.def.startSlot, stepIdx,
            slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
            streamIsCapturing, true);
        stepIdx++;
        continue;
      }
    }

    // ── Batched GEMM dispatch ─────────────────────────────────────────
    // Strategy: the FIRST member in each group is the trigger.
    // When reached, it executes the entire batch and populates outputs for
    // ALL members. Non-first members are skipped (output already computed).
    // This ensures downstream ops between members see valid outputs.
    // No backend predicate is needed here: every backend that compiles
    // NativeDynamicShapePlan_batchgemm_common.cpp (CPU, CUDA, TPU, and now
    // Vulkan -- MainBuildFlow.cmake's SD_VULKAN branch no longer excludes
    // it) has a real executeBatchedGemmGroup (CUDA: NativeDynamicShapePlan_
    // batchgemm.cu's cublasGemmBatchedEx call; CPU/TPU:
    // NativeDynamicShapePlan_cuda_stubs.cpp's per-member op->execute() loop;
    // Vulkan: graph/vulkan/NativeDynamicShapePlan.cpp's per-member
    // platformExecuteSlot() loop), and batchedGemmGroups_ is only ever
    // non-empty when detectBatchedGemmGroups() (shared, same TU) found a
    // real group -- which itself re-checks
    // Environment::getInstance().dspBatchedGemm() before populating
    // anything. Emptiness is therefore already the correct and only guard;
    // a backend predicate would just be redundant with it.
    if (!batchedGemmGroups_.empty() && stepIdx < (int)slotToBatchedGemmGroup_.size()) {
      int bgIdx = slotToBatchedGemmGroup_[stepIdx];
      if (bgIdx >= 0 && bgIdx < (int)batchedGemmGroups_.size()) {
        auto& bgGroup = batchedGemmGroups_[bgIdx];
        // A trigger whose group may not run here, and a member whose group did not run
        // in this invocation, fall through and execute as plain slots.
        if (stepIdx == bgGroup.triggerSlot &&
            batchedGemmGroupDispatchable(bgIdx, seg, streamIsCapturing)) {
          // This is the trigger (FIRST slot in group) — execute entire batch.
          // All members' inputs are guaranteed available (checked at detection time).
          // On CUDA, executeBatchedGemmGroup reinterpret_casts its void* param to
          // cudaStream_t, so it needs the stream VALUE — pass segmentStream (the live
          // segment stream), NOT the raw pointer param `stream` (which yields a garbage
          // cuBLAS stream → EXECUTION_FAILED). CPU/TPU's and Vulkan's executeBatchedGemmGroup
          // both ignore the stream argument entirely (CPU/TPU: no CUDA stream concept;
          // Vulkan: platformExecuteSlot resolves its own execution stream per member),
          // so passing the same value here is harmless for both.
          prezeroBatchedGemmMembers(this, bgIdx, stream);
          Status batchStatus = executeBatchedGemmGroup(bgIdx, externalArrays, numExt, segmentStream);

          if (batchStatus == Status::OK) {
            noteBatchedGemmGroupDispatched(bgIdx, stepIdx, seg);
            if (!recordFunctionalCommand(
                    FunctionalReplayCommandType::EXECUTE_BATCHED_GEMM,
                    stepIdx, bgIdx)) {
              DSP_DIAG(EXECUTE,
                       "FUNCTIONAL_CAPTURE: failed to record batched GEMM group %d at slot %d",
                       bgIdx, stepIdx);
              return Status::BAD_GRAPH;
            }
            for (int groupSlot : bgGroup.slotIndices) {
              recordSlotOpSanity(
                  "SLOT_BY_SLOT_BATCH", seg.def.startSlot, groupSlot,
                  slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
                  streamIsCapturing);
            }
            // Release schedule removed: arrays persist (one array per slot)
            stepIdx++;
            continue;
          }
          // Batched GEMM failure is a hard error — do not silently fall back to individual execution
          DSP_THROW(EXECUTE,
                    "batched GEMM group %d failed with %s (%d) at slot %d (%s). "
                    "Fix the batched GEMM execution — silent fallback to individual execution is not permitted.",
                    bgIdx, statusName_seg(batchStatus), static_cast<int>(batchStatus),
                    stepIdx, slots_[stepIdx].ident.opName.c_str());
        } else if (batchedGemmMemberCovered(stepIdx)) {
          // Non-first member: output already computed by this invocation's batch call.
          // The program still records the slot, so a replay re-reads whether the
          // batch ran before it skips.
          if (!recordFunctionalCommand(
                  FunctionalReplayCommandType::EXECUTE_SLOT, stepIdx)) {
            DSP_DIAG(EXECUTE,
                     "FUNCTIONAL_CAPTURE: failed to record batched GEMM member slot %d",
                     stepIdx);
            return Status::BAD_GRAPH;
          }
          stepIdx++;
          continue;
        }
      }
    }

    // ── Outer-level fast skips (frozen steady-state) ─────────────────
    // When shapes are frozen and past warmup, skip trivially no-op slots
    // at the loop level, avoiding executeSlot() function call overhead.
    // This mirrors the GPU compositeReplay gap loop optimization.
    if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 2) {
      // Frozen constant: output never changes, skip entirely
      if (slot.frozenConstantSlot()) {
        bool allPopulated = true;
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          int si = slot.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_) {
            NDArray* arr = outputSlots_[si];
            if (arr == nullptr || arr->dataBuffer() == nullptr ||
                (!arr->isEmpty() && arr->dataBuffer()->primary() == nullptr &&
                 arr->dataBuffer()->special() == nullptr)) {
              allPopulated = false;
              break;
            }
          }
        }
        if (allPopulated) {
          recordSlotOpSanity(
              "SLOT_BY_SLOT_FROZEN", seg.def.startSlot, stepIdx,
              slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
              streamIsCapturing);
          stepIdx++;
          continue;
        }
      }

      // Fused chain tail: head already executed the entire chain
      if (slot.fusedChain.isFusedChainTail) {
        recordSlotOpSanity(
            "SLOT_BY_SLOT_FUSED_TAIL", seg.def.startSlot, stepIdx,
            slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
            streamIsCapturing);
        stepIdx++;
        continue;
      }

      // Identity op: just alias input → output
      if (slot.isIdentityOp() && slot.wiring.numInputs == 1 && slot.wiring.numOutputs >= 1) {
        int srcIdx = slot.wiring.inputSourceIndices[0];
        NDArray* input = planSourceArray(srcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
        if (input != nullptr) {
          for (int o = 0; o < slot.wiring.numOutputs; o++) {
            int si = slot.wiring.outputSlotIndices[o];
            if (si >= 0 && si < totalOutputSlots_) {
              writeOutputSlot(si, input, "outer-identity");
            }
          }
          slot.bumpGeneration();
          if (!recordFunctionalCommand(
                  FunctionalReplayCommandType::FORWARD_IDENTITY,
                  stepIdx)) {
            DSP_DIAG(EXECUTE,
                     "FUNCTIONAL_CAPTURE: failed to record identity at slot %d",
                     stepIdx);
            return Status::BAD_GRAPH;
          }
          recordSlotOpSanity(
              "SLOT_BY_SLOT_IDENTITY", seg.def.startSlot, stepIdx,
              slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
              streamIsCapturing);
          stepIdx++;
          continue;
        }
      }
    }

    // ── Fused CPU InstanceNorm/LayerNorm/Affine + [LeakyReLU | Snake1D] (exec >= 0 SBS / capture) ─
    if (stepIdx + 4 <= seg.def.endSlot) {
      int consumedNorm = 0;
      const char* sbsFusedNormTag = "fused:norm_affine";
      if (tryRunSbsFusedNormEpilogue(stepIdx, seg.def.endSlot - stepIdx + 1, &consumedNorm, &sbsFusedNormTag) &&
          consumedNorm >= 5) {
        for (int k = 0; k < consumedNorm; ++k) {
          if (!recordFunctionalCommand(FunctionalReplayCommandType::EXECUTE_SLOT, stepIdx + k)) {
            DSP_DIAG(EXECUTE,
                     "FUNCTIONAL_CAPTURE: failed to record fused norm epilogue slots %d-%d",
                     stepIdx, stepIdx + consumedNorm - 1);
            return Status::BAD_GRAPH;
          }
        }
        if (opSanityEnabled(diagnosticExecuteCount())) {
          recordSlotOpSanity(
              "SLOT_BY_SLOT_FUSED_NORM_EP", seg.def.startSlot, stepIdx + consumedNorm - 1,
              slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
              streamIsCapturing);
        }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
        if (reclaimCpuIntermediates) {
          for (int k = 0; k < consumedNorm; ++k) {
            reclaimCpuIntermediatesAfterStep(stepIdx + k);
          }
        }
#endif
        if (sbsProfileTiming) {
          const double us =
              std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - sbsStepT0).count();
          sbsTotalUs += us;
          const std::string fusedLabel = sbsFusedNormTag;
          auto& agg = sbsOpAgg[fusedLabel];
          agg.totalUs += us;
          if (us > agg.maxUs) agg.maxUs = us;
          ++agg.count;
          sbsTopSteps.push_back({fusedLabel, stepIdx, us});
        }
        stepIdx += consumedNorm;
        continue;
      }
    }

    // ── Fused CPU conv1d + epilogue (add / leakyrelu / add+leakyrelu) (exec >= 0 live SBS / capture) ─
    const char* sbsFusedConvTag = "fused:conv1d_add";
    int consumedConv = 0;
    const int maxConvAvail = seg.def.endSlot - stepIdx + 1;
    if (maxConvAvail >= 2 &&
        tryRunSbsFusedConv1dEpilogue(stepIdx, std::min(maxConvAvail, 7), &consumedConv, &sbsFusedConvTag) &&
        consumedConv >= 2) {
      for (int k = 0; k < consumedConv; ++k) {
        if (!recordFunctionalCommand(FunctionalReplayCommandType::EXECUTE_SLOT, stepIdx + k)) {
          DSP_DIAG(EXECUTE,
                   "FUNCTIONAL_CAPTURE: failed to record fused conv1d epilogue slots %d-%d",
                   stepIdx, stepIdx + consumedConv - 1);
          return Status::BAD_GRAPH;
        }
      }
      if (opSanityEnabled(diagnosticExecuteCount())) {
        recordSlotOpSanity(
            "SLOT_BY_SLOT_FUSED_CONV_EP", seg.def.startSlot, stepIdx + consumedConv - 1,
            slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
            streamIsCapturing);
      }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
      if (reclaimCpuIntermediates) {
        for (int k = 0; k < consumedConv; ++k) {
          reclaimCpuIntermediatesAfterStep(stepIdx + k);
        }
      }
#endif
      if (sbsProfileTiming) {
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - sbsStepT0).count();
        sbsTotalUs += us;
        const std::string fusedLabel = sbsFusedConvTag;
        auto& agg = sbsOpAgg[fusedLabel];
        agg.totalUs += us;
        if (us > agg.maxUs) agg.maxUs = us;
        ++agg.count;
        sbsTopSteps.push_back({fusedLabel, stepIdx, us});
      }
      stepIdx += consumedConv;
      continue;
    }

    // ── Normal op execution ──────────────────────────────────────────
    Status status;
    bool retriedAfterTrim = false;
    bool shouldRetry = false;
    // Capacity-shift: when a retry lands on an alternate device, this guard
    // redirects the DSP execution stream to that device's own stream for the
    // retry (the pinned plan stream belongs to the full device). Null while
    // inactive; destroyed before the next slot executes.
    std::unique_ptr<DspStreamGuard> shiftedExecStream_;
    recordGdrInputSanity(
        "SLOT_BY_SLOT", seg.def.startSlot, stepIdx,
        slots_, outputSlots_, totalOutputSlots_, externalArrays, numExt,
        externalInputNames_, diagnosticExecuteCount(), streamIsCapturing);
    do {
      shouldRetry = false;
      try {
#ifdef SD_CUDA
        const auto& numericDiagnostics = DspDiagnostics::getInstance();
        if (executeCount_ == 0 && !streamIsCapturing &&
            numericDiagnostics.traceSlot() == stepIdx &&
            (numericDiagnostics.getEnabledMask() & DSP_DIAG_VERIFY) &&
            numericDiagnostics.getLevel() == DSP_LEVEL_FULL) {
          const auto& traced = slots_[stepIdx];
          for (int i = 0; i < traced.wiring.numInputs; ++i) {
            const int source = traced.wiring.inputSourceIndices[i];
            NDArray* input = source >= 0 && source < totalOutputSlots_
                ? outputSlots_[source]
                : (source < 0 && -(source + 1) < numExt
                    ? externalArrays[-(source + 1)] : nullptr);
            const std::string boundary = "before-warmup-op-" + std::to_string(stepIdx) +
                "-" + traced.ident.opName + "-input-" + std::to_string(i);
            probePhaseCompileOutputs(&input, &source, 1, stream,
                                     executeCount_, boundary.c_str());
          }
        }
#endif
        status = executeCpuSlotWithFastPaths(stepIdx);
      } catch (const std::exception& e) {
        std::string msg = e.what();
        if (!streamIsCapturing &&
            !retriedAfterTrim && (msg.find("cannot allocate") != std::string::npos ||
                                   msg.find("out of memory") != std::string::npos ||
                                   msg.find("Error code: [2]") != std::string::npos)) {
          retriedAfterTrim = true;
          shouldRetry = true;
          DSP_DIAG_SLOT(MEMORY, stepIdx, "slot %d (%s) OOM, trimming pool and retrying...",
                    stepIdx, slots_[stepIdx].ident.opName.c_str());
          dspClearLastCudaError();
          {
            int dev = dspGetCurrentDevice();
            if (dev >= 0) {
              if (dspMemPoolTrim(dev, 0)) {
                DSP_DIAG(MEMORY, "trimmed memory pool on device %d", dev);
              }
            }
          }
          continue;  // retry the slot execution after trimming
        }
        // POLICY (device-shift react): a MemoryCounter capacity rejection during
        // input sync means the consumer's device is full and the data could not
        // be brought to it. The op is sound — its chosen device is out of
        // budget. The failing input is typically HOST-RESIDENT after failover
        // (metadata deviceId is unreliable there), so pick the alternate device
        // by FREE BUDGET — large enough for the biggest input plus working room
        // — and re-run this slot once on it. Transparent: one CAPACITY_SHIFT_EXEC.
        if (!streamIsCapturing && !retriedAfterTrim &&
            (msg.find("exceeds device or DEVICE-group memory limits") != std::string::npos ||
             msg.find("requested target exceeds device") != std::string::npos)) {
          NativeSlot& retrySlot = slots_[stepIdx];
          size_t needBytes = 0;
          for (int i = 0; i < retrySlot.wiring.numInputs; ++i) {
            int srcIdx = retrySlot.wiring.inputSourceIndices[i];
            NDArray* cand = planSourceArray(srcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
            if (cand == nullptr) continue;
            const size_t candBytes = static_cast<size_t>(cand->lengthOf()) *
                                     static_cast<size_t>(cand->sizeOfT());
            if (candBytes > needBytes) needBytes = candBytes;
          }
          int altDevice = -1;
          size_t bestFree = 0;
          const int curDev = dspGetCurrentDevice();
          const int numDevs = dspGetDeviceCount();
          const LongType deviceBudget = Environment::getInstance().maxDeviceMemory();
          const bool enforceBudget = deviceBudget > 0 && ::isMemoryPoolEnabled();
          for (int d = 0; d < numDevs; d++) {
            if (d == curDev) continue;
            auto& counter = memory::MemoryCounter::getInstance();
            const LongType dLimit = counter.deviceLimit(d);
            const LongType dUsed = counter.allocatedDevice(d);
            const LongType physTotal = ::getDeviceTotalMemory(d);
            LongType poolUsed = 0;
            LongType poolReserved = 0;
            size_t physAvail = 0;
            if (physTotal > 0) {
              const LongType physFree = ::getDeviceFreeMemory(d);
              try {
                ::getMemoryPoolStats(d, &poolUsed, &poolReserved);
              } catch (...) {
                poolUsed = 0;
                poolReserved = 0;
              }
              const size_t reusable = poolReserved > poolUsed ? static_cast<size_t>(poolReserved - poolUsed) : 0;
              physAvail = (physFree > 0 ? static_cast<size_t>(physFree) : 0) + reusable;
            }
            size_t dFree = (dLimit > 0)
                ? (dUsed < dLimit ? static_cast<size_t>(dLimit - dUsed) : 0)
                : (physTotal > 0 ? physAvail : 0);
            if (physTotal > 0 && dFree > physAvail) {
              dFree = physAvail;
            }
            if (enforceBudget) {
              const size_t budgetRem = deviceBudget > poolUsed ? static_cast<size_t>(deviceBudget - poolUsed) : 0;
              if (dFree > budgetRem) dFree = budgetRem;
            }
            const size_t headroom = (dLimit > 0)
                ? std::min<size_t>(64u << 20, static_cast<size_t>(dLimit / 8))
                : (64u << 20);
            if (dFree > needBytes + headroom && dFree > bestFree) {
              bestFree = dFree;
              altDevice = d;
            }
          }
          if (altDevice >= 0) {
            retriedAfterTrim = true;
            shouldRetry = true;
            DSP_DIAG(EXECUTE,
                     "CAPACITY_SHIFT_EXEC: slot %d (%s) consumer device %d full — "
                     "retrying on device %d (free=%zuMB, transparent shift)",
                     stepIdx, retrySlot.ident.opName.c_str(),
                     curDev, altDevice, bestFree >> 20);
            // Switch CUDA device AND the DSP execution-stream TLS so the retry's
            // allocs/copies/kernels resolve against the alternate device's own
            // stream (the pinned plan stream belongs to the full device).
            dspSetCurrentDevice(altDevice);
            shiftedExecStream_.reset(
                new DspStreamGuard(nullptr, altDevice));
            continue;  // retry this slot on the alternate device
          }
        }
        std::string detail = e.what();
        appendSlotInputExceptionContext(detail, slots_[stepIdx],
                                        slots_, numSlots_,
                                        outputSlots_, totalOutputSlots_,
                                        externalArrays, numExt);
        DSP_THROW(EXECUTE, "slot %d (%s) threw exception: %s",
                  stepIdx, slots_[stepIdx].ident.opName.c_str(), detail.c_str());
      } catch (...) {
        DSP_THROW(EXECUTE, "slot %d (%s) threw unknown exception",
                  stepIdx, slots_[stepIdx].ident.opName.c_str());
      }
    } while (shouldRetry);

#ifdef SD_CUDA
    // Sample the producer NOW, before the next op can reuse colored storage.
    // VERIFY/full plus traceSlot explicitly selects one op and its inputs above.
    // Never scan every warmup op: blocking probes can exceed model-call deadlines.
    // The shared probe checks producer streams for capture before synchronizing.
    const auto& numericDiagnostics = DspDiagnostics::getInstance();
    if (status == Status::OK && executeCount_ == 0 && !streamIsCapturing &&
        numericDiagnostics.traceSlot() == stepIdx &&
        (numericDiagnostics.getEnabledMask() & DSP_DIAG_VERIFY) &&
        numericDiagnostics.getLevel() == DSP_LEVEL_FULL) {
      const auto& produced = slots_[stepIdx];
      const std::string boundary = "after-warmup-op-" + std::to_string(stepIdx) +
                                   "-" + produced.ident.opName;
      for (int o = 0; o < produced.wiring.numOutputs; ++o) {
        const int outputSlot = produced.wiring.outputSlotIndices[o];
        if (outputSlot < 0 || outputSlot >= totalOutputSlots_) continue;
        NDArray* output = outputSlots_[outputSlot];
        probePhaseCompileOutputs(&output, &outputSlot, 1, stream,
                                 executeCount_, boundary.c_str());
      }
    }
#endif

    // ── DIAG: bisect per-slot output freshness across decode steps ──────
    // In SLOT_BY_SLOT phase every slot re-executes each step. If a slot's
    // output is byte-identical across consecutive decode steps despite fresh
    // external inputs, that slot is the freeze origin. Dump the first output
    // of the first 64 slots (embedding + first layer) so consecutive steps
    // can be diffed. EXECUTE-gated so it costs nothing when disabled.
    if (status == Status::OK && stepIdx < 64 && planLifecycle_.isSlotBySlot()
        && DSP_DIAG_ENABLED(EXECUTE)) {
      NativeSlot& dslot = slots_[stepIdx];
      if (dslot.wiring.numOutputs >= 1) {
        int si = dslot.wiring.outputSlotIndices[0];
        if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr
            && DSP_BUF(outputSlots_[si]) != nullptr) {
          DSP_DIAG(EXECUTE, "SLOTOUT_BISECT slot=%d op=%s len=%lld devvals=%s",
                   stepIdx, dslot.ident.opName.c_str(),
                   (long long)outputSlots_[si]->lengthOf(),
                   dspDumpSlotValues(DSP_BUF(outputSlots_[si]),
                                     outputSlots_[si]->dataType(),
                                     outputSlots_[si]->lengthOf(), 4).c_str());
        }
      }
    }

    // ── Post-slot output validation ─────────────────────────────────────
    // After each slot executes, verify its outputs are valid before the next
    // slot reads them as inputs. Catches the exact slot that produces an
    // invalid array, rather than discovering it N slots later.
    // Skip in frozen steady-state (executeCount >= 3): all slot outputs have
    // been validated on prior executions. This eliminates ~1883 validateSlotOutputs
    // calls per decode step.
    if (status == Status::OK && executeCount_ < 3) {
      auto& doneSlot = slots_[stepIdx];
      char postSlotErr[512] = {};
      int badOutputs = validateSlotOutputs(
          stepIdx, doneSlot.ident.opName.c_str(),
          outputSlots_, totalOutputSlots_,
          doneSlot.wiring.outputSlotIndices, doneSlot.wiring.numOutputs,
          executeCount_, planLifecycle_.toLegacyCode(),
          postSlotErr, sizeof(postSlotErr));
      if (badOutputs > 0) {
        DSP_THROW(MEMORY,
                 "SLOT_OUTPUT_INVALID: %d invalid output(s) detected AFTER slot %d (%s) "
                 "execution: %s",
                 badOutputs, stepIdx, doneSlot.ident.opName.c_str(), postSlotErr);
      }
    }

    if (status == Status::OK && opSanityEnabled(diagnosticExecuteCount())) {
      recordSlotOpSanity(
          "SLOT_BY_SLOT", seg.def.startSlot, stepIdx,
          slots_, outputSlots_, totalOutputSlots_, diagnosticExecuteCount(),
          streamIsCapturing);
    }

    // ── Diagnostic: per-slot CUDA error check on warmup execution ──────────
    // Diagnostics must preserve GPU enqueue semantics. Inspect launch/setup
    // errors without clearing them; deferred execution errors are reported by
    // the caller's existing completion/readback, never by a per-slot wait.
    if (DSP_DIAG_ENABLED(EXECUTE) && status == Status::OK && seg.exec.executionCount == 0
        && !streamIsCapturing && dspGetGraphCaptureStream() == nullptr) {
      int launchErr = dspPeekLastCudaError();
      if (launchErr != 0) {
        // Log all inputs to the failing slot
        auto& faultSlot = slots_[stepIdx];
        for (int i = 0; i < faultSlot.wiring.numInputs; i++) {
          int srcIdx = faultSlot.wiring.inputSourceIndices[i];
          NDArray* inp = planSourceArray(srcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
          if (inp != nullptr && inp->dataBuffer() != nullptr) {
            DSP_DIAG(EXECUTE,
                "  FAULT INPUT[%d] srcIdx=%d: shape=%s special=%p primary=%p "
                "len=%lld db=%p closed=%d devId=%d",
                i, srcIdx, ShapeUtils::shapeAsString(inp).c_str(),
                inp->dataBuffer()->special(), inp->dataBuffer()->primary(),
                (long long)inp->lengthOf(), (void*)inp->dataBuffer(),
                inp->dataBuffer()->isClosed() ? 1 : 0,
                inp->dataBuffer()->deviceId());
          } else {
            DSP_DIAG(EXECUTE, "  FAULT INPUT[%d] srcIdx=%d: %s",
                     i, srcIdx, inp ? "db=null" : "null");
          }
        }
        // Log outputs of the failing slot
        for (int i = 0; i < faultSlot.wiring.numOutputs; i++) {
          int si = faultSlot.wiring.outputSlotIndices[i];
          NDArray* out = (si >= 0 && si < totalOutputSlots_) ? outputSlots_[si] : nullptr;
          if (out != nullptr && out->dataBuffer() != nullptr) {
            DSP_DIAG(EXECUTE,
                "  FAULT OUTPUT[%d] slotIdx=%d: shape=%s special=%p len=%lld",
                i, si, ShapeUtils::shapeAsString(out).c_str(),
                out->dataBuffer()->special(), (long long)out->lengthOf());
          } else {
            DSP_DIAG(EXECUTE, "  FAULT OUTPUT[%d] slotIdx=%d: %s",
                     i, si, out ? "db=null" : "null");
          }
        }
        DSP_THROW_CUDA(EXECUTE, static_cast<cudaError_t>(launchErr),
                       "CUDA LAUNCH DIAGNOSTIC: dspPeekLastCudaError after slot %d (%s) "
                       "returned error %d. "
                       "seg=[%d-%d] execCount=%d shapesFrozen=%d",
                       stepIdx, slots_[stepIdx].ident.opName.c_str(),
                       static_cast<int>(launchErr),
                       seg.def.startSlot, seg.def.endSlot, executeCount_, static_cast<int>(planLifecycle_.isShapesFrozen()));
      }
    }

    if (status != Status::OK) {
      // Record the failure in the execution flow log FIRST so it's
      // available even if the exception below is caught by a caller.
      auto* execCtx = static_cast<PlanExecutionContext*>(activeExecutionContext());
      if (execCtx != nullptr) {
        execCtx->recordFlow(PlanExecutionContext::FlowEventType::SLOT_EXEC_FAIL,
                             stepIdx, static_cast<int>(status));
        // Dump entire flow log on failure so we can see exactly what
        // happened this execution (auto-seal, frozen constants, etc.)
        execCtx->dumpFlowLog(executeCount_);
      }

      char buf[1024];
      auto* errorReference =
          sd::LaunchContext::defaultContext()->errorReference();
      const char* existingMsg = errorReference->errorMessage();
      if (existingMsg != nullptr && existingMsg[0] != '\0') {
        // Keep the originating exception first so the fixed ErrorReference buffer
        // cannot truncate it behind repeated status-wrapper prefixes.
        snprintf(buf, sizeof(buf), "%s [slot %d (%s) returned %s (%d)]",
                 existingMsg, stepIdx, slots_[stepIdx].ident.opName.c_str(),
                 statusName_seg(status), static_cast<int>(status));
      } else {
        snprintf(buf, sizeof(buf),
                 "slot %d (%s) returned %s (%d) without native failure detail; "
                 "the op/platform implementation returned an error status without "
                 "setting LaunchContext::errorReference",
                 stepIdx, slots_[stepIdx].ident.opName.c_str(),
                 statusName_seg(status), static_cast<int>(status));
      }
      errorReference->setErrorCode(static_cast<int>(status));
      errorReference->setErrorMessage(buf);

      // Log full input details for the failing slot
      auto& failedSlot = slots_[stepIdx];
      for (int i = 0; i < failedSlot.wiring.numInputs; i++) {
        int srcIdx = failedSlot.wiring.inputSourceIndices[i];
        if (srcIdx >= 0) {
          NDArray* inp = (srcIdx < totalOutputSlots_ ? outputSlots_[srcIdx] : nullptr);
          if (inp != nullptr) {
            // Protect rankOf() call — if shapeInfo is null, rankOf() would throw
            // and propagate out of this catch handler, causing cascading failures.
            try {
              // Check if the source slot is frozen — if so, that's critical diagnostic info
              bool srcIsFrozen = false;
              for (int fs = 0; fs < numSlots_; fs++) {
                for (int fo = 0; fo < slots_[fs].wiring.numOutputs; fo++) {
                  if (slots_[fs].wiring.outputSlotIndices[fo] == srcIdx) {
                    srcIsFrozen = slots_[fs].frozenConstantSlot();
                    break;
                  }
                }
                if (srcIsFrozen) break;
              }
              DSP_DIAG(EXECUTE, "  input[%d] from outputSlot[%d]: rank=%lld shape=%s "
                        "shapeInfo=%p db=%p frozenSrc=%d",
                        i, srcIdx, (long long)inp->rankOf(),
                        ShapeUtils::shapeAsString(inp).c_str(),
                        (void*)inp->shapeInfo(), (void*)inp->dataBuffer(),
                        srcIsFrozen ? 1 : 0);
            } catch (...) {
              DSP_DIAG(EXECUTE, "  input[%d] from outputSlot[%d]: ptr=%p (shapeInfo INVALID)",
                        i, srcIdx, (void*)inp);
            }
          } else {
            DSP_DIAG(EXECUTE, "  input[%d] from outputSlot[%d]: null", i, srcIdx);
          }
        } else {
          DSP_DIAG(EXECUTE, "  input[%d] from external[%d]", i, -(srcIdx + 1));
        }
      }

      // Log output slot info for the failing slot
      for (int o = 0; o < failedSlot.wiring.numOutputs; o++) {
        int outIdx = failedSlot.wiring.outputSlotIndices[o];
        NDArray* out = (outIdx >= 0 && outIdx < totalOutputSlots_) ? outputSlots_[outIdx] : nullptr;
        if (out != nullptr) {
          try {
            DSP_DIAG(EXECUTE, "  output[%d] outputSlot[%d]: rank=%lld shape=%s db=%p",
                      o, outIdx, (long long)out->rankOf(),
                      ShapeUtils::shapeAsString(out).c_str(),
                      (void*)out->dataBuffer());
          } catch (...) {
            DSP_DIAG(EXECUTE, "  output[%d] outputSlot[%d]: ptr=%p (shapeInfo INVALID)",
                      o, outIdx, (void*)out);
          }
        } else {
          DSP_DIAG(EXECUTE, "  output[%d] outputSlot[%d]: %s", o, outIdx,
                    outIdx >= 0 ? "null" : "invalid-idx");
        }
      }

      dspClearLastCudaError();
      DSP_THROW(EXECUTE, "%s", buf);
    }

    // Classify ownership for all outputs produced by this slot.
    // Skip in frozen steady-state: ownership is stable after warmup.
    if (slotOwnership_ != nullptr && executeCount_ < 2) {
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        int si = slot.wiring.outputSlotIndices[o];
        if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
          if (useFastOwnershipIndex) {
            NDArray* outArr = outputSlots_[si];
            DataBuffer* outBuf = outArr->dataBuffer();
            if (outBuf == nullptr) {
              resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, si);
            } else {
              const bool isView = outArr->isView();
              const bool extHit = ownExtArrSet.count(outArr) != 0 ||
                                  (isView && ownExtDbSet.count(outBuf) != 0);
              if (extHit) {
                resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, si);
                auto& info = slotOwnership_[si];
                info.deviceId = outBuf->deviceId();
                info.ownership = BufferOwnership::VIEW_OF_WEIGHT;
                info.dataBuffer = outBuf;
              } else {
                int cand = -1;
                if (isView) {
                  auto it = ownSlotDbFirst.find(outBuf);
                  if (it != ownSlotDbFirst.end() && it->second < si) cand = it->second;
                } else {
                  auto it = ownSlotArrFirst.find(outArr);
                  if (it != ownSlotArrFirst.end() && it->second < si) cand = it->second;
                }
                if (cand < 0) {
                  resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, si);
                  auto& info = slotOwnership_[si];
                  info.deviceId = outBuf->deviceId();
                  info.ownership = BufferOwnership::SLOT_OWNED;
                  info.parentSlotIdx = -1;
                  info.dataBuffer = outBuf;
                } else if (outputSlots_[cand] != nullptr &&
                           outputSlots_[cand]->dataBuffer() == outBuf &&
                           (isView || outputSlots_[cand] == outArr)) {
                  resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, si);
                  auto& info = slotOwnership_[si];
                  info.deviceId = outBuf->deviceId();
                  info.ownership = BufferOwnership::VIEW_OF_SLOT;
                  info.parentSlotIdx = cand;
                  info.dataBuffer = outBuf;
                  if (slotOwnership_[cand].ownership == BufferOwnership::SLOT_OWNED) {
                    slotOwnership_[cand].addViewRef();
                  }
                } else {
                  classifyAndUpdateOwnership(
                      slotOwnership_[si], outArr, si,
                      externalArrays, numExt,
                      outputSlots_, totalOutputSlots_,
                      slotOwnership_);
                }
              }
              auto insArr = ownSlotArrFirst.emplace(outArr, si);
              if (!insArr.second && (si < insArr.first->second || outputSlots_[insArr.first->second] != outArr)) {
                insArr.first->second = si;
              }
              auto insDb = ownSlotDbFirst.emplace(outBuf, si);
              if (!insDb.second && (si < insDb.first->second || outputSlots_[insDb.first->second] == nullptr ||
                                    outputSlots_[insDb.first->second]->dataBuffer() != outBuf)) {
                insDb.first->second = si;
              }
            }
          } else {
            classifyAndUpdateOwnership(
                slotOwnership_[si], outputSlots_[si], si,
                externalArrays, numExt,
                outputSlots_, totalOutputSlots_,
                slotOwnership_);
          }
        }
      }
    }

    bool skipFunctionalRecord =
        slot.frozenConstantSlot() || slot.fusedChain.isFusedChainTail;
    if (!skipFunctionalRecord &&
        !recordFunctionalCommand(
            FunctionalReplayCommandType::EXECUTE_SLOT, stepIdx)) {
      DSP_DIAG(EXECUTE,
               "FUNCTIONAL_CAPTURE: failed to record executable slot %d (%s)",
               stepIdx, slot.ident.opName.c_str());
      return Status::BAD_GRAPH;
    }

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
    if (reclaimCpuIntermediates) {
      reclaimCpuIntermediatesAfterStep(stepIdx);
    }
#endif

    if (sbsProfileTiming) {
      const double us =
          std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - sbsStepT0).count();
      sbsTotalUs += us;
      auto& agg = sbsOpAgg[slot.ident.opName];
      agg.totalUs += us;
      if (us > agg.maxUs) agg.maxUs = us;
      ++agg.count;
      sbsTopSteps.push_back({slot.ident.opName, stepIdx, us});
    }

    stepIdx++;
  }

  const double minProfileUs = executionTimingEnabled_ ? 1000.0 : 50000.0;
  if (sbsProfileTiming && sbsTotalUs >= minProfileUs) {
    const bool emitDiag = DSP_DIAG_ENABLED(TIMING);
    const bool diagEchoes = emitDiag && dspDiagLevel() >= DSP_LEVEL_FULL;
    const bool printDirect = executionTimingEnabled_ && !diagEchoes;
    const char* modeLabel = functionalReplayCompleted ? "functional_replay" : "slot_by_slot";
    if (emitDiag) {
      DSP_DIAG(TIMING, "sbs_seg_profile SUMMARY mode=%s seg=[%d-%d] exec=%d total_ms=%.3f ops=%zu",
               modeLabel, seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
               sbsTotalUs / 1000.0, sbsTopSteps.size());
    }
    if (printDirect) {
      sd_printf("[DSP_TIMING] sbs_seg_profile SUMMARY mode=%s seg=[%d-%d] exec=%d total_ms=%.3f ops=%zu\n",
                modeLabel, seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
                sbsTotalUs / 1000.0, sbsTopSteps.size());
    }
    std::vector<std::pair<std::string, SbsOpAgg>> sorted(sbsOpAgg.begin(), sbsOpAgg.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.second.totalUs > b.second.totalUs; });
    for (size_t i = 0; i < std::min<size_t>(sorted.size(), 25); ++i) {
      const auto& kv = sorted[i];
      if (emitDiag) {
        DSP_DIAG(TIMING, "sbs_seg_profile OP %-42s total_ms=%8.3f (%5.1f%%) count=%4d avg_us=%8.1f max_ms=%7.3f",
                 kv.first.c_str(), kv.second.totalUs / 1000.0,
                 sbsTotalUs > 0.0 ? 100.0 * kv.second.totalUs / sbsTotalUs : 0.0, kv.second.count,
                 kv.second.totalUs / std::max(1, kv.second.count), kv.second.maxUs / 1000.0);
      }
      if (printDirect) {
        sd_printf("[DSP_TIMING] sbs_seg_profile OP %-42s total_ms=%8.3f (%5.1f%%) count=%4d avg_us=%8.1f max_ms=%7.3f\n",
                  kv.first.c_str(), kv.second.totalUs / 1000.0,
                  sbsTotalUs > 0.0 ? 100.0 * kv.second.totalUs / sbsTotalUs : 0.0, kv.second.count,
                  kv.second.totalUs / std::max(1, kv.second.count), kv.second.maxUs / 1000.0);
      }
    }
    std::sort(sbsTopSteps.begin(), sbsTopSteps.end(),
              [](const auto& a, const auto& b) { return a.us > b.us; });
    for (size_t i = 0; i < std::min<size_t>(sbsTopSteps.size(), 15); ++i) {
      if (emitDiag) {
        DSP_DIAG(TIMING, "sbs_seg_profile TOP[%zu] slot=%d %-40s ms=%.3f",
                 i, sbsTopSteps[i].slot, sbsTopSteps[i].label.c_str(), sbsTopSteps[i].us / 1000.0);
      }
      if (printDirect) {
        sd_printf("[DSP_TIMING] sbs_seg_profile TOP[%zu] slot=%d %-40s ms=%.3f\n",
                  i, sbsTopSteps[i].slot, sbsTopSteps[i].label.c_str(), sbsTopSteps[i].us / 1000.0);
      }
    }
  }

  if (!viewProducerDetectionDone_) {
    viewProducerDetectionDone_ = true;
    int viewCount = 0;
    // slots_ has exactly numSlots_ elements (NativePlanCompiler: new NativeSlot[numSteps]).
    // totalOutputSlots_ counts output-slot INDEX entries and is >= numSlots_ whenever any op
    // has 2+ outputs, so using it here read slots_[numSlots_..totalOutputSlots_-1] OUT OF
    // BOUNDS — the SLOT_BY_SLOT SIGSEGV (SEGV_ACCERR) on the 2419-slot prefill. isViewProducer
    // is a per-SLOT (per-op) property, so the scan must be bounded by numSlots_.
    for (int i = 0; i < numSlots_; i++) {
      if (slots_[i].slotPhase.isViewProducer) viewCount++;
    }
    DSP_DIAG(SHAPE, "view producer detection done: %d/%d slots are view producers",
              viewCount, numSlots_);
  }

  // Log per-segment allocation/free summary
  DSP_DIAG(MEMORY, "SEG-MEM: seg[%d-%d] exec=%d alloc=%lldMB(%d) free=%lldMB(%d) freeSkip=%d net=%lldMB",
           seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
           tl_dspAllocBytes / (1024*1024), tl_dspAllocCount,
           tl_dspFreeBytes / (1024*1024), tl_dspFreeCount, tl_dspFreeSkipCount,
           (tl_dspAllocBytes - tl_dspFreeBytes) / (1024*1024));

  seg.exec.executionCount++;

  // ── Segment boundary validation (warmup only) ──────────────────────────
  // After a slot-by-slot segment completes, verify all outputs in the segment
  // range are valid before downstream segments read them as inputs.
  // Gated to first 4 executions only — in frozen steady-state, shapes and
  // buffers are stable and this O(totalSlots) scan is pure overhead.
  if (executeCount_ < 4) {
    char segErr[512] = {};
    int segInvalid = validateSlotRange(
        slots_, numSlots_, seg.def.startSlot, executedEnd,
        outputSlots_, totalOutputSlots_,
        executeCount_, planLifecycle_.toLegacyCode(),
        segErr, sizeof(segErr),
        hasControlFlow_ ? slotIsDead_ : nullptr, hasControlFlow_ ? slotIsDeadSize_ : 0);
    if (segInvalid > 0) {
      DSP_THROW(MEMORY,
               "SEGMENT_BOUNDARY_INVALID: %d invalid array(s) at end of seg[%d-%d] "
               "(slot-by-slot, segExecCount=%d): %s",
               segInvalid, seg.def.startSlot, seg.def.endSlot,
               seg.exec.executionCount, segErr);
    }
  }

  // ── Pin externally-owned buffers this segment re-reads on later frozen re-execs ─────────
  // A NOT_FUSIBLE / slot-by-slot segment never reaches the CUDA-graph seal sites, so its
  // cached device addresses were previously UNPROTECTED: a frozen segment caches a VIEW over a
  // weight (e.g. a reshape-over-constant — outputSlots_[slot] shares the weight's device buffer)
  // and re-reads it every exec, but a user close()/rebind of that weight freed the buffer →
  // err700 illegal access on the next re-exec. Pin views + SOURCE_VARIABLE weights here once
  // shapes are frozen; pinOwnedOutputs=false leaves recomputed intermediates and known
  // migration-temporary inputs freeable. Those inputs are refreshed on every invocation,
  // not stable cached addresses. Output-view pins remain protected independently.
  if (planLifecycle_.isShapesFrozen()) {
    pinSegmentGraphBakedSlots(seg, externalArrays, numExt, /*pinOwnedOutputs=*/false);
  }

#ifdef SD_CUDA
  if (!pendingReboundWritebacks_.empty() && externalArrays == effectiveExternals_) {
    const std::string writebackError = flushReboundWritebacks(
        stream != nullptr ? *static_cast<cudaStream_t*>(stream) : nullptr,
        seg.def.startSlot, executedEnd);
    if (!writebackError.empty()) {
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          std::string("CUDA slot-by-slot staging write-back [") +
              std::to_string(seg.def.startSlot) + "-" + std::to_string(executedEnd) + "]: " +
              writebackError);
      return Status::KERNEL_FAILURE;
    }
  }
#endif

  return Status::OK;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Emulated Graph Replay
// ═══════════════════════════════════════════════════════════════════════════════
//
// Executes ops slot-by-slot but emulates the full graph replay lifecycle:
//   executionCount == 0 (WARMUP): Record baseline shape key + address snapshot
//   executionCount == 1 (EMULATED_CAPTURE): Verify shape/address stability
//   executionCount >= 2 (EMULATED_REPLAY): Steady-state with stability tracking
//
// Emits DSP_DIAG_EMULATED_REPLAY diagnostics at every phase, reporting what a
// real CUDA graph replay backend would see. This lets users diagnose graph
// replay failures without needing actual CUDA graph capture.
// ═══════════════════════════════════════════════════════════════════════════════

namespace {

FunctionalReplayPointerBinding snapshotFunctionalReplayPointer(
    FunctionalReplayPointerRole role, int index, int sourceType,
    bool requiredAtEntry, NDArray* array) {
  FunctionalReplayPointerBinding binding;
  binding.role = role;
  binding.index = index;
  binding.sourceType = sourceType;
  binding.requiredAtEntry = requiredAtEntry;
  binding.array = array;
  if (array == nullptr) return binding;

  binding.shapeInfo = array->shapeInfo();
  if (binding.shapeInfo == nullptr) return binding;

  binding.offset = array->offset();
  binding.length = array->lengthOf();
  binding.dataType = static_cast<int>(array->dataType());
  binding.empty = array->isEmpty();

  auto* dataBuffer = array->dataBuffer();
  binding.dataBuffer = dataBuffer;
  if (dataBuffer == nullptr) {
    binding.live = binding.empty;
    return binding;
  }
  if (!dataBuffer->isValid()) return binding;

  // Use raw DataBuffer identities. NDArray::specialBuffer() can allocate or
  // migrate; pointer observation must never change residency.
  binding.primaryBuffer = dataBuffer->primary();
  binding.specialBuffer = dataBuffer->special();
  binding.live = binding.empty || binding.primaryBuffer != nullptr ||
                 binding.specialBuffer != nullptr;
  return binding;
}

Status buildFunctionalReplayPointerSnapshot(
    const GraphSegment& seg, NativeSlot* slots, int numSlots,
    NDArray** externalArrays, int numExt,
    NDArray** outputSlots, int totalOutputSlots,
    std::vector<FunctionalReplayPointerBinding>* bindings,
    SegmentTopologyCacheEntry* topoCache = nullptr,
    const int* requestedOutputs = nullptr,
    int numRequestedOutputs = 0,
    bool frozenConstDone = false) {
  if (bindings == nullptr || slots == nullptr || numSlots < 0 ||
      numExt < 0 || totalOutputSlots < 0) {
    return Status::BAD_INPUT;
  }

  bindings->clear();
  if (topoCache != nullptr && topoCache->funcSnapshotWiringValid &&
      topoCache->funcSnapshotFrozenDone == frozenConstDone) {
    bindings->reserve(topoCache->funcExtBindings.size() +
                      topoCache->funcCrossSegIndices.size() +
                      topoCache->funcProducedOutputIndices.size());
    for (const auto& extBind : topoCache->funcExtBindings) {
      if (extBind.first < 0 || extBind.first >= numExt || externalArrays == nullptr) {
        return Status::BAD_INPUT;
      }
      bindings->push_back(snapshotFunctionalReplayPointer(
          FunctionalReplayPointerRole::EXTERNAL_INPUT, extBind.first,
          extBind.second, true, externalArrays[extBind.first]));
    }
    for (int outputIndex : topoCache->funcCrossSegIndices) {
      if (outputIndex < 0 || outputIndex >= totalOutputSlots) return Status::BAD_GRAPH;
      NDArray* array = outputSlots == nullptr ? nullptr : outputSlots[outputIndex];
      bindings->push_back(snapshotFunctionalReplayPointer(
          FunctionalReplayPointerRole::CROSS_SEGMENT_INPUT, outputIndex,
          SOURCE_OP_OUTPUT, true, array));
    }
    for (int outputIndex : topoCache->funcProducedOutputIndices) {
      if (outputIndex < 0 || outputIndex >= totalOutputSlots) return Status::BAD_GRAPH;
      NDArray* array = outputSlots == nullptr ? nullptr : outputSlots[outputIndex];
      bindings->push_back(snapshotFunctionalReplayPointer(
          FunctionalReplayPointerRole::SEGMENT_OUTPUT, outputIndex,
          SOURCE_OP_OUTPUT, false, array));
    }
    return Status::OK;
  }

  std::vector<int> externalIndices;
  std::vector<int> externalTypes(static_cast<size_t>(numExt), -1);
  std::vector<int> segInternalProduced;
  std::vector<int> allProducedOutputIndices;
  std::vector<int> crossSegmentIndices;

  for (int slotIndex = seg.def.startSlot;
       slotIndex <= seg.def.endSlot; slotIndex++) {
    if (slotIndex < 0 || slotIndex >= numSlots) return Status::BAD_GRAPH;
    const NativeSlot& slot = slots[slotIndex];

    for (int output = 0; output < slot.wiring.numOutputs; output++) {
      int outputIndex = slot.wiring.outputSlotIndices[output];
      if (outputIndex < 0 || outputIndex >= totalOutputSlots) {
        return Status::BAD_GRAPH;
      }
      segInternalProduced.push_back(outputIndex);
      // Dead frozen-constant intermediates have their outputSlots_ explicitly
      // released and nulled by detectFrozenConstants(); nothing live reads them.
      if (!slot.deadFrozenIntermediate) {
        allProducedOutputIndices.push_back(outputIndex);
      }
    }
  }

  std::sort(segInternalProduced.begin(), segInternalProduced.end());
  segInternalProduced.erase(
      std::unique(segInternalProduced.begin(), segInternalProduced.end()),
      segInternalProduced.end());
  std::sort(allProducedOutputIndices.begin(), allProducedOutputIndices.end());
  allProducedOutputIndices.erase(
      std::unique(allProducedOutputIndices.begin(), allProducedOutputIndices.end()),
      allProducedOutputIndices.end());

  for (int slotIndex = seg.def.startSlot;
       slotIndex <= seg.def.endSlot; slotIndex++) {
    const NativeSlot& slot = slots[slotIndex];
    // Frozen constant slots never execute during replay and never read their inputs
    // (which may themselves be freed deadFrozenIntermediate slots with null outputSlots_).
    if (slot.frozenConstantSlot()) continue;
    for (int input = 0; input < slot.wiring.numInputs; input++) {
      int sourceIndex = slot.wiring.inputSourceIndices[input];
      if (sourceIndex < 0) {
        int externalIndex = -(sourceIndex + 1);
        if (externalIndex < 0 || externalIndex >= numExt ||
            externalArrays == nullptr ||
            slot.wiring.inputSourceTypes == nullptr) {
          return Status::BAD_INPUT;
        }
        int sourceType = static_cast<int>(
            slot.wiring.inputSourceTypes[input]);
        if (externalTypes[externalIndex] >= 0 &&
            externalTypes[externalIndex] != sourceType) {
          return Status::BAD_GRAPH;
        }
        if (externalTypes[externalIndex] < 0) {
          externalTypes[externalIndex] = sourceType;
          externalIndices.push_back(externalIndex);
        }
        continue;
      }

      if (sourceIndex >= totalOutputSlots) return Status::BAD_GRAPH;
      if (!std::binary_search(segInternalProduced.begin(),
                              segInternalProduced.end(), sourceIndex)) {
        crossSegmentIndices.push_back(sourceIndex);
      }
    }
  }

  // Only true boundary outputs (requested graph outputs or outputs consumed by a
  // live slot outside [startSlot..endSlot]) are SEGMENT_OUTPUT bindings. Strictly
  // segment-internal intermediates may be reclaimed/pooled mid-segment on CPU.
  std::vector<int> producedOutputIndices;
  if (requestedOutputs != nullptr || numRequestedOutputs > 0) {
    std::vector<uint8_t> leavesSegment(static_cast<size_t>(totalOutputSlots), 0);
    if (requestedOutputs != nullptr) {
      for (int r = 0; r < numRequestedOutputs; ++r) {
        const int si = requestedOutputs[r];
        if (si >= 0 && si < totalOutputSlots) leavesSegment[static_cast<size_t>(si)] = 1;
      }
    }
    for (int s = 0; s < numSlots; ++s) {
      if (s >= seg.def.startSlot && s <= seg.def.endSlot) continue;
      const NativeSlot& outside = slots[s];
      if (outside.frozenConstantSlot()) continue;
      for (int i = 0; i < outside.wiring.numInputs; ++i) {
        const int src = outside.wiring.inputSourceIndices[i];
        if (src >= 0 && src < totalOutputSlots) {
          leavesSegment[static_cast<size_t>(src)] = 1;
        }
      }
    }
    producedOutputIndices.reserve(allProducedOutputIndices.size());
    for (int outputIndex : allProducedOutputIndices) {
      if (leavesSegment[static_cast<size_t>(outputIndex)] != 0) {
        producedOutputIndices.push_back(outputIndex);
      }
    }
  } else {
    producedOutputIndices = allProducedOutputIndices;
  }

  std::sort(externalIndices.begin(), externalIndices.end());
  std::sort(crossSegmentIndices.begin(), crossSegmentIndices.end());
  crossSegmentIndices.erase(
      std::unique(crossSegmentIndices.begin(), crossSegmentIndices.end()),
      crossSegmentIndices.end());

  if (topoCache != nullptr) {
    topoCache->funcExtBindings.clear();
    topoCache->funcExtBindings.reserve(externalIndices.size());
    bool anyVar = false;
    for (int externalIndex : externalIndices) {
      const int st = externalTypes[externalIndex];
      if (st == SOURCE_VARIABLE) anyVar = true;
      topoCache->funcExtBindings.emplace_back(externalIndex, st);
    }
    topoCache->funcSnapshotHasVariableExt = anyVar;
    topoCache->funcCrossSegIndices = crossSegmentIndices;
    topoCache->funcProducedOutputIndices = producedOutputIndices;
    topoCache->funcSnapshotFrozenDone = frozenConstDone;
    topoCache->funcSnapshotWiringValid = true;
  }

  bindings->reserve(externalIndices.size() + crossSegmentIndices.size() +
                    producedOutputIndices.size());
  for (int externalIndex : externalIndices) {
    bindings->push_back(snapshotFunctionalReplayPointer(
        FunctionalReplayPointerRole::EXTERNAL_INPUT, externalIndex,
        externalTypes[externalIndex], true,
        externalArrays[externalIndex]));
  }
  for (int outputIndex : crossSegmentIndices) {
    NDArray* array = outputSlots == nullptr ? nullptr : outputSlots[outputIndex];
    bindings->push_back(snapshotFunctionalReplayPointer(
        FunctionalReplayPointerRole::CROSS_SEGMENT_INPUT, outputIndex,
        SOURCE_OP_OUTPUT, true, array));
  }
  for (int outputIndex : producedOutputIndices) {
    NDArray* array = outputSlots == nullptr ? nullptr : outputSlots[outputIndex];
    bindings->push_back(snapshotFunctionalReplayPointer(
        FunctionalReplayPointerRole::SEGMENT_OUTPUT, outputIndex,
        SOURCE_OP_OUTPUT, false, array));
  }
  return Status::OK;
}

std::string describeFunctionalPointerSnapshotFailure(
    const GraphSegment& seg, const char* phase, Status status,
    const std::vector<FunctionalReplayPointerBinding>& bindings,
    const NativeSlot* slots, int numSlots,
    NDArray* const* outputSlots = nullptr, int totalOutputSlots = 0) {
  std::string detail = "functional replay pointer " + std::string(phase) +
      " failed for seg[" + std::to_string(seg.def.startSlot) + "-" +
      std::to_string(seg.def.endSlot) + "] status=" + statusName_seg(status) +
      " (" + std::to_string(static_cast<int>(status)) + ") bindings=" +
      std::to_string(bindings.size());
  for (const auto& b : bindings) {
    const bool hasLiveIdentity =
        b.array != nullptr && b.shapeInfo != nullptr &&
        (b.empty || (b.dataBuffer != nullptr &&
                     (b.primaryBuffer != nullptr || b.specialBuffer != nullptr)));
    if (b.live && hasLiveIdentity) continue;
    const char* roleName =
        b.role == FunctionalReplayPointerRole::EXTERNAL_INPUT ? "EXTERNAL_INPUT"
        : (b.role == FunctionalReplayPointerRole::CROSS_SEGMENT_INPUT ? "CROSS_SEGMENT_INPUT"
                                                                      : "SEGMENT_OUTPUT");
    detail += " firstBad={role=" + std::string(roleName) +
        " idx=" + std::to_string(b.index) +
        " live=" + (b.live ? "1" : "0") +
        " arr=" + (b.array != nullptr ? "ok" : "null") +
        " shape=" + (b.shapeInfo != nullptr ? "ok" : "null") +
        " db=" + (b.dataBuffer != nullptr ? "ok" : "null") +
        " primary=" + (b.primaryBuffer != nullptr ? "ok" : "null") +
        " special=" + (b.specialBuffer != nullptr ? "ok" : "null") +
        " empty=" + (b.empty ? "1" : "0");
    if (b.role != FunctionalReplayPointerRole::EXTERNAL_INPUT && slots != nullptr && b.index >= 0) {
      for (int s = 0; s < numSlots; ++s) {
        const auto& sl = slots[s];
        for (int o = 0; o < sl.wiring.numOutputs; ++o) {
          if (sl.wiring.outputSlotIndices[o] == b.index) {
            detail += " producerSlot=" + std::to_string(s) + "(" + sl.ident.opName + ")" +
                " frozen=" + (sl.frozenConstantSlot() ? "1" : "0") +
                " deadFrozen=" + (sl.deadFrozenIntermediate ? "1" : "0") +
                " fusedHead=" + (sl.fusedChain.isFusedChainHead ? "1" : "0") +
                " fusedTail=" + (sl.fusedChain.isFusedChainTail ? "1" : "0");
            if (sl.wiring.numInputs > 0 && sl.wiring.inputSourceIndices != nullptr) {
              const int in0Src = sl.wiring.inputSourceIndices[0];
              detail += " in0Src=" + std::to_string(in0Src);
              if (in0Src >= 0 && outputSlots != nullptr && in0Src < totalOutputSlots) {
                NDArray* in0Arr = outputSlots[in0Src];
                DataBuffer* in0Db = in0Arr != nullptr ? in0Arr->dataBuffer() : nullptr;
                detail += std::string(" in0Primary=") +
                    (in0Db != nullptr && in0Db->primary() != nullptr ? "ok" : "null");
              }
            }
            s = numSlots;
            break;
          }
        }
      }
    }
    detail += "}";
    break;
  }
  return detail;
}

}  // namespace

LongType NativeDynamicShapePlan::computeSegmentInputAddrKeyPortable(
    GraphSegment& seg, NDArray** externalInputs, int numExt) {
  // FNV-1a hash of buffer addresses for all CROSS-SEGMENT inputs plus all
  // non-PLACEHOLDER external inputs (weights / constants). On CUDA, uses
  // specialBuffer(); on CPU, uses primaryBuffer(). Address changes between
  // executions indicate the graph would have stale pointers.
  //
  // PLACEHOLDER externals (position_ids, attention_mask, …) are excluded —
  // Java allocates fresh arrays for them every decode step, so their
  // pointers always change; hashing them would pin the plan below
  // REPLAYING forever. Weights / constants are device-authoritative
  // and supposed to be stable; a user-visible close+associateArrayWithVariable
  // rebind on one of them should invalidate the cached replay rather than
  // silently replay against freed device memory.
  uint64_t hash = dsp::FNV1A64_OFFSET_BASIS;
  auto mix = [&hash](uintptr_t val) {
    dsp::fnv1aMixValue(hash, static_cast<uint64_t>(val));
  };

  // externalInputIsVariable_ is populated at plan-load time, not at
  // shape-freeze time — in explicit graphExecutionMode (CUDA_GRAPHS,
  // TRITON, NVRTC_JIT, PTX_JIT) the plan never goes through AUTO_SEAL so
  // planLifecycle_.isShapesFrozen() stays false even once graph replay is active. Gate on
  // the vector being non-empty only.
  const bool canClassifyExternals = !externalInputIsVariable_.empty();

  // Exclude strictly segment-internal outputs (produced inside [startSlot..endSlot])
  // so mid-segment CPU intermediate reclamation never perturbs the segment's
  // cross-segment input address key or blocks SHAPES_FROZEN -> REPLAYING convergence.
  std::vector<int> segInternalProduced;
  const int segSpan = seg.def.endSlot - seg.def.startSlot + 1;
  if (segSpan > 0) segInternalProduced.reserve(static_cast<size_t>(segSpan));
  for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
    const NativeSlot& slot = slots_[s];
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      const int outIdx = slot.wiring.outputSlotIndices[o];
      if (outIdx >= 0) segInternalProduced.push_back(outIdx);
    }
  }
  std::sort(segInternalProduced.begin(), segInternalProduced.end());
  segInternalProduced.erase(
      std::unique(segInternalProduced.begin(), segInternalProduced.end()),
      segInternalProduced.end());

  for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
    NativeSlot& slot = slots_[s];
    if (slot.frozenConstantSlot()) continue;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {
        if (!canClassifyExternals) continue;
        int extIdx = -(srcIdx + 1);
        if (extIdx < 0 || extIdx >= numExt) continue;
        if (extIdx >= static_cast<int>(externalInputIsVariable_.size())) continue;
        // Skip ALL variable inputs — their addresses churn every step as Java
        // recreates NDArray wrappers, preventing addr key stabilization.
        // Variable data sync is handled by performPreReplaySync + staging buffers.
        if (externalInputIsVariable_[extIdx]) continue;
        NDArray* extArr = externalInputs[extIdx];
        if (extArr == nullptr) continue;
        mix(reinterpret_cast<uintptr_t>(dspBuffer(extArr)));
        continue;
      }
      if (std::binary_search(segInternalProduced.begin(), segInternalProduced.end(), srcIdx)) {
        continue;
      }
      NDArray* arr = nullptr;
      if (srcIdx < totalOutputSlots_) {
        arr = outputSlots_[srcIdx];
      }
      if (arr != nullptr) {
        // Guard against stale view NDArrays whose DataBuffer has been freed
        // between calls. In EMULATED_REPLAY (and unfrozen slot-by-slot),
        // placeholder arrays are closed by Java after each execution. View
        // chains (permute→reshape→...) that wrap a placeholder's DataBuffer
        // become dangling. Calling specialBuffer() on such an array triggers
        // syncToDevice → migrate() on the freed DataBuffer, reading corrupted
        // _lenInBytes/_deviceId fields → SIGSEGV in Workspace::allocateBytes.
        auto* db = arr->dataBuffer();
        if (db == nullptr || !db->isValid()) {
          mix(0);
        } else {
          mix(reinterpret_cast<uintptr_t>(dspBuffer(arr)));
        }
      } else {
        mix(0);  // cross-segment nullptr sentinel
      }
    }
  }
  return hash;
}

Status NativeDynamicShapePlan::executeSegmentEmulatedReplay(
    GraphSegment& seg, NDArray** externalArrays, int numExt, void* stream) {
  DSP_REQUIRE_PLAN_PHASE_AT_LEAST(PlanPhase::SLOT_BY_SLOT, "executeSegmentEmulatedReplay");
  if (seg.def.selectedBackend != SelectedBackend::EMULATED_REPLAY) {
    DSP_DIAG(FALLBACK,
             "FUNCTIONAL_POINTER_TRACKER_SCOPE_VIOLATION: seg[%d-%d] backend=%d",
             seg.def.startSlot, seg.def.endSlot,
             static_cast<int>(seg.def.selectedBackend));
    return Status::BAD_GRAPH;
  }

  int segSize = seg.def.endSlot - seg.def.startSlot + 1;
  int execCount = seg.exec.executionCount;

  // ── Phase determination ─────────────────────────────────────────────────
  const char* phaseName;
  if (execCount == 0) {
    DSP_SET_SEG_PHASE(seg, ExecutionPhase::WARMUP, "emulated_replay_exec0");
    phaseName = "WARMUP";
  } else if (execCount == 1) {
    DSP_SET_SEG_PHASE(seg, ExecutionPhase::COMPILING, "emulated_replay_capture");  // "capture" equivalent
    phaseName = "EMULATED_CAPTURE";
  } else {
    DSP_SET_SEG_PHASE(seg, ExecutionPhase::REPLAYING, "emulated_replay_steady");
    phaseName = "EMULATED_REPLAY";
  }

  // phaseWarmup() executes this segment slot-by-slot before the first call into
  // the emulated replay backend and leaves executionCount at 1. Treat that
  // centralized warmup as complete so this call can record the functional
  // replay program instead of remaining in BUILDING:WARMUP indefinitely.
  if (execCount >= 1 && seg.exec.segPhase.needsWarmup()) {
    SegmentLifecycle::skipToCapturing(
        seg.exec, "emulated_replay",
        seg.def.startSlot, seg.def.endSlot);
  }

  DSP_DIAG(EMULATED_REPLAY,
           "EMULATED seg[%d-%d] phase=%s execCount=%d slots=%d capturable=%d frozen=%d",
           seg.def.startSlot, seg.def.endSlot, phaseName, execCount, segSize,
           seg.def.isCapturable ? 1 : 0, planLifecycle_.isShapesFrozen() ? 1 : 0);

  // ── External input dtype validation ────────────────────────────────────
  // Fresh placeholder arrays passed from Java must have valid dtypes (FLOAT32,
  // HALF, etc.). An UNKNOWN dtype on a freshly created NDArray means its
  // shapeInfo extras word lost its dtype flags — typically from a
  // ConstantShapeHelper trie entry being overwritten by a corrected shape
  // from a prior plan execution, or from a freed DataBuffer whose shapeInfo
  // pointer was recycled.  Detect and repair here before the UNKNOWN poisons
  // downstream view chains and causes "Unknown data type requested" throws.
  // Validate/repair externalArray dtypes once per (plan, executeCount, externalArrays, numExt)
  // rather than repeating a full numExt scan across every emulated segment (e.g. 91x601=54,691/tok).
  static thread_local const NativeDynamicShapePlan* tlExtDtypePlan = nullptr;
  static thread_local int tlExtDtypeExecCount = -1;
  static thread_local NDArray** tlExtDtypeArrays = nullptr;
  static thread_local int tlExtDtypeNumExt = -1;
  if (tlExtDtypePlan != this || tlExtDtypeExecCount != executeCount_ ||
      tlExtDtypeArrays != externalArrays || tlExtDtypeNumExt != numExt) {
    for (int ei = 0; ei < numExt; ei++) {
      if (externalArrays[ei] == nullptr) continue;
      auto extDt = externalArrays[ei]->dataType();
      if (extDt == DataType::UNKNOWN || extDt == DataType::INHERIT) {
        // Repair: the DataBuffer knows its true type even if shapeInfo is corrupt.
        auto* db = externalArrays[ei]->dataBuffer();
        if (db != nullptr && db->isValid()) {
          DataType dbDt = db->getDataType();
          if (dbDt != DataType::UNKNOWN && dbDt != DataType::INHERIT) {
            const LongType* curShape = externalArrays[ei]->shapeInfo();
            int rank = shape::rank(curShape);
            const LongType* fixedShape = ConstantShapeHelper::getInstance().createShapeInfo(
                dbDt, shape::order(curShape), rank, shape::shapeOf(curShape));
            externalArrays[ei]->setShapeInfo(const_cast<LongType*>(fixedShape));
            DSP_DIAG(SHAPE,
                "EXT_INPUT_DTYPE_REPAIR: ext[%d] had UNKNOWN dtype, repaired to %s "
                "from DataBuffer (execCount=%d phase=%s)",
                ei, DataTypeUtils::asString(dbDt).c_str(), execCount, phaseName);
          } else {
            DSP_THROW(SHAPE,
                "EXT_INPUT_UNRECOVERABLE: ext[%d] has UNKNOWN dtype AND DataBuffer "
                "dtype is also UNKNOWN/INHERIT. Cannot execute. execCount=%d phase=%s "
                "db=%p valid=%d closed=%d",
                ei, execCount, phaseName, (void*)db, db->isValid() ? 1 : 0,
                db->isClosed() ? 1 : 0);
          }
        }
      }
    }
    tlExtDtypePlan = this;
    tlExtDtypeExecCount = executeCount_;
    tlExtDtypeArrays = externalArrays;
    tlExtDtypeNumExt = numExt;
  }

  // ── View wrapper refresh ───────────────────────────────────────────────
  // View-producer slots (permute, reshape, etc.) wrap their input's DataBuffer.
  // When the placeholder is replaced between calls and the old one is closed,
  // the view in outputSlots_ holds a dangling DataBuffer pointer. Refresh
  // stale view wrappers BEFORE any key computation or slot execution to
  // prevent downstream slots from reading UNKNOWN dtype from freed memory.
  //
  // The guard resolves the first produced output slot rather than treating
  // the operation start index as a flat output index. This matters when an
  // earlier operation has multiple outputs and the segment's first output is
  // not numerically equal to its first operation. The segment executionCount
  // can also be reset by platformReleaseSegmentGpuResources while output
  // arrays from a previous execution persist, so populated outputs still need
  // refresh in that case.
  const int firstOutputSlot = dsp::firstSegmentOutputSlot(
      slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
      totalOutputSlots_);
  bool hasPopulatedSlots = (outputSlots_ != nullptr && firstOutputSlot >= 0 &&
      outputSlots_[firstOutputSlot] != nullptr);
  if (hasPopulatedSlots) {
    // refreshStaleViewWrappersInSegment self-marks args stale (markArgsStale) when
    // it refreshes or demotes any view wrapper — no manual bump+reset needed here.
    refreshStaleViewWrappersInSegment(seg, externalArrays, numExt);
  }

  // ── Gap 1: Fast path — skip key recomputation when stable ──────────────
  // When the generation counter shows no refresh needed (both shape and addr
  // keys matched on previous execution), skip expensive hash computations and
  // go straight to slot-by-slot execution. This eliminates shape key overhead
  // (~5-10us per segment) that real graph replay also avoids.
  SegmentTopologyCacheEntry& emulatedTopo = getSegmentTopologyCacheEntry(
      this, seg, slots_, numSlots_, totalOutputSlots_,
      requestedOutputSlotIndices_, numRequestedOutputs_);
  bool fastPath = false;
  // Never fast-path when this segment reads variable external inputs: their data may have
  // been mutated in-place (e.g. putScalar during gradient checking) without changing the pointer.
  bool hasVariableInputs = emulatedTopo.funcSnapshotWiringValid
                               ? emulatedTopo.funcSnapshotHasVariableExt
                               : !cachedVariableExtIndices_.empty();
  if (execCount >= 2 && !seg.exec.needsArgRefresh() && !hasVariableInputs) {
    fastPath = true;
    // Ext-input address-key guard: the generation counter only
    // advances when NATIVE code observes a change. When the Java fast-path
    // resolver replaces a placeholder (new INDArray + new device buffer),
    // nothing bumps the generation — the fast path then dispatches with
    // capture/staging buffers still referencing the PREVIOUS (freed) device
    // address, and the kernel reads recycled memory. Re-use the canonical
    // staleness detector: recompute the (cheap, pointer-hash) input addr key
    // and demote to the full path on baseline mismatch. lastExternalInputAddrs_
    // is useless here — it is re-recorded at every execute ENTRY, so it always
    // matches the current arrays by construction.
    LongType fastPathAddrKey =
        computeSegmentInputAddrKeyPortable(seg, externalArrays, numExt);
    if (fastPathAddrKey != seg.exec.capturedInputAddrKey) {
      DSP_DIAG(FALLBACK,
               "FAST_PATH_EXT_ADDR_MISMATCH: input addr key 0x%llx != captured "
               "0x%llx with gen %llu unbumped (Java-side placeholder "
               "re-resolution). Demoting to full key path — staging/arg refresh "
               "will run.",
               (long long)fastPathAddrKey,
               (long long)seg.exec.capturedInputAddrKey,
               (unsigned long long)seg.exec.argTableGeneration);
      fastPath = false;
    }
  }
  if (fastPath) {
    DSP_DIAG(EMULATED_REPLAY,
             "  FAST PATH: args current (gen %llu), skipping key recomputation",
             (unsigned long long)seg.exec.argTableGeneration);
  }

  LongType currentShapeKey = 0;
  LongType currentAddrKey = 0;

  if (!fastPath) {
    // ── Compute shape key ──────────────────────────────────────────────────
    currentShapeKey = computeSegmentShapeKey(seg, externalArrays, numExt);
    currentAddrKey = computeSegmentInputAddrKeyPortable(seg, externalArrays, numExt);
  }

  if (execCount == 0) {
    // ══════════════════════════════════════════════════════════════════════
    // WARMUP: baseline keys + fusion analysis + capture buffer sizing + DOT
    // ══════════════════════════════════════════════════════════════════════
    seg.exec.recordReplayBaselineKeys(currentShapeKey, currentAddrKey,
                                      "emulated_replay_warmup");
    seg.exec.markArgsStale();

    DSP_DIAG(EMULATED_REPLAY,
             "  WARMUP baseline: shapeKey=0x%llx addrKey=0x%llx",
             (long long)currentShapeKey, (long long)currentAddrKey);

    // ── Gap 3: Capture buffer sizing (byte-level) ────────────────────────
    int numPlaceholders = 0, numConstants = 0, numVariables = 0;
    size_t placeholderBytes = 0, constantBytes = 0, variableBytes = 0;
    // Track unique external indices to avoid double-counting
    std::unordered_set<int> seenExt;

    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      NativeSlot& slot = slots_[s];
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < 0) {
          int extIdx = -(srcIdx + 1);
          if (seenExt.count(extIdx)) continue;
          seenExt.insert(extIdx);

          int8_t srcType = slot.wiring.inputSourceTypes[i];
          size_t bytes = 0;
          if (extIdx < numExt && externalArrays[extIdx] != nullptr) {
            bytes = externalArrays[extIdx]->lengthOf() * externalArrays[extIdx]->sizeOfT();
          }

          if (srcType == SOURCE_PLACEHOLDER) {
            numPlaceholders++;
            placeholderBytes += bytes;
          } else if (srcType == SOURCE_CONSTANT) {
            numConstants++;
            constantBytes += bytes;
          } else if (srcType == SOURCE_VARIABLE) {
            numVariables++;
            variableBytes += bytes;
          }
        }
      }
    }

    DSP_DIAG(EMULATED_REPLAY,
             "  capture buffers: %d placeholders (%zuKB staging needed), "
             "%d constants (%zuKB direct ref), %d variables (%zuKB direct ref if frozen)",
             numPlaceholders, placeholderBytes / 1024,
             numConstants, constantBytes / 1024,
             numVariables, variableBytes / 1024);

    // Per-placeholder detail for large inputs
    if (DSP_DIAG_ENABLED(EMULATED_REPLAY)) {
      seenExt.clear();
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        NativeSlot& slot = slots_[s];
        for (int i = 0; i < slot.wiring.numInputs; i++) {
          int srcIdx = slot.wiring.inputSourceIndices[i];
          if (srcIdx < 0) {
            int extIdx = -(srcIdx + 1);
            if (seenExt.count(extIdx)) continue;
            seenExt.insert(extIdx);
            if (slot.wiring.inputSourceTypes[i] == SOURCE_PLACEHOLDER &&
                extIdx < numExt && externalArrays[extIdx] != nullptr) {
              auto* arr = externalArrays[extIdx];
              size_t bytes = arr->lengthOf() * arr->sizeOfT();
              DSP_DIAG(EMULATED_REPLAY,
                       "    ext[%d] PLACEHOLDER shape=[%s] dtype=%d bytes=%zu",
                       extIdx, ShapeUtils::shapeAsString(arr).c_str(),
                       (int)arr->dataType(), bytes);
            }
          }
        }
      }
    }

    // ── Gap 2: Kernel fusion analysis ────────────────────────────────────
    int numIdentity = 0, numViewOps = 0, numFusedChains = 0, numFusedTails = 0;
    int numInPlaceFused = 0, numDataDependent = 0, numControlFlow = 0;
    int numMatmul = 0, numElementwise = 0, numOther = 0;
    int totalFusedChainOps = 0;

    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      NativeSlot& slot = slots_[s];
      if (slot.isIdentityOp())     numIdentity++;
      if (slot.isViewCapableOp())  numViewOps++;
      if (slot.fusedChain.isFusedChainHead) { numFusedChains++; totalFusedChainOps += slot.fusedChain.fusedChainLength; }
      if (slot.fusedChain.isFusedChainTail) numFusedTails++;
      if (slot.isInPlaceFused())        numInPlaceFused++;
      if (slot.isDataDependent())  numDataDependent++;
      if (slot.cf.controlFlowType != CF_NONE) numControlFlow++;

      // Classify by op name heuristic
      const auto& name = slot.ident.opName;
      if (name.find("matmul") != std::string::npos || name.find("mmul") != std::string::npos ||
          name.find("gemm") != std::string::npos || name.find("batched_gemm") != std::string::npos) {
        numMatmul++;
      } else if (slot.isIdentityOp() || slot.isViewCapableOp() || slot.fusedChain.isFusedChainTail) {
        // Already counted above — these are "free" ops
      } else {
        // Heuristic: ops with no iArgs, 1-2 inputs, and no data dependency are likely elementwise
        if (!slot.isDataDependent() && slot.wiring.numInputs <= 2 && slot.wiring.numOutputs == 1) {
          numElementwise++;
        } else {
          numOther++;
        }
      }
    }

    int eliminatedOps = numIdentity + numFusedTails;
    int effectiveOps = segSize - eliminatedOps;

    DSP_DIAG(EMULATED_REPLAY,
             "  fusion analysis: %d total ops, %d effective (-%d identity, -%d fused tails)",
             segSize, effectiveOps, numIdentity, numFusedTails);
    DSP_DIAG(EMULATED_REPLAY,
             "    matmul=%d elementwise=%d view=%d inPlaceFused=%d dataDep=%d controlFlow=%d other=%d",
             numMatmul, numElementwise, numViewOps, numInPlaceFused,
             numDataDependent, numControlFlow, numOther);
    if (numFusedChains > 0) {
      DSP_DIAG(EMULATED_REPLAY,
               "    fused chains: %d chains covering %d ops (avg %.1f ops/chain)",
               numFusedChains, totalFusedChainOps,
               numFusedChains > 0 ? (float)totalFusedChainOps / numFusedChains : 0.0f);
    }

    // Segment pattern classification
    const char* pattern = "MIXED";
    if (numDataDependent > 0)           pattern = "DATA_DEPENDENT (non-capturable)";
    else if (numMatmul > 0 && numElementwise > 0) pattern = "MATMUL_EPILOGUE (best for graph capture)";
    else if (numMatmul > 0)             pattern = "PURE_MATMUL (cuBLAS graph capture)";
    else if (numElementwise == effectiveOps) pattern = "PURE_ELEMENTWISE (best for kernel fusion)";
    else if (numViewOps == segSize)      pattern = "PURE_VIEW (zero compute, identity graph)";

    DSP_DIAG(EMULATED_REPLAY, "    segment pattern: %s", pattern);

    // ── Gap 4: DOT graph topology ────────────────────────────────────────
    if (DSP_DIAG_ENABLED(EMULATED_REPLAY)) {
      DSP_DIAG(EMULATED_REPLAY, "  DOT_BEGIN seg[%d-%d]", seg.def.startSlot, seg.def.endSlot);
      DSP_DIAG(EMULATED_REPLAY, "  digraph segment_%d_%d {", seg.def.startSlot, seg.def.endSlot);
      DSP_DIAG(EMULATED_REPLAY, "    rankdir=TB;");
      DSP_DIAG(EMULATED_REPLAY, "    node [shape=box, fontsize=10];");

      // External input nodes
      std::unordered_set<int> emittedExt;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        NativeSlot& slot = slots_[s];
        for (int i = 0; i < slot.wiring.numInputs; i++) {
          int srcIdx = slot.wiring.inputSourceIndices[i];
          if (srcIdx < 0) {
            int extIdx = -(srcIdx + 1);
            if (emittedExt.count(extIdx)) continue;
            emittedExt.insert(extIdx);
            const char* srcLabel = "EXT";
            if (slot.wiring.inputSourceTypes[i] == SOURCE_PLACEHOLDER) srcLabel = "PH";
            else if (slot.wiring.inputSourceTypes[i] == SOURCE_CONSTANT) srcLabel = "CONST";
            else if (slot.wiring.inputSourceTypes[i] == SOURCE_VARIABLE) srcLabel = "VAR";
            DSP_DIAG(EMULATED_REPLAY,
                     "    ext_%d [label=\"%s[%d]\", shape=ellipse, style=filled, fillcolor=lightblue];",
                     extIdx, srcLabel, extIdx);
          }
        }
      }

      // Op nodes
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        NativeSlot& slot = slots_[s];
        const char* color = "white";
        if (slot.isIdentityOp())         color = "gray90";
        else if (slot.fusedChain.isFusedChainHead) color = "lightyellow";
        else if (slot.fusedChain.isFusedChainTail) color = "lightyellow";
        else if (slot.isViewCapableOp())  color = "honeydew";
        else if (slot.isDataDependent())  color = "mistyrose";

        DSP_DIAG(EMULATED_REPLAY,
                 "    slot_%d [label=\"[%d] %s\", style=filled, fillcolor=%s];",
                 s, s, slot.ident.opName.empty() ? "?" : slot.ident.opName.c_str(), color);
      }

      // Edges
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        NativeSlot& slot = slots_[s];
        for (int i = 0; i < slot.wiring.numInputs; i++) {
          int srcIdx = slot.wiring.inputSourceIndices[i];
          if (srcIdx < 0) {
            int extIdx = -(srcIdx + 1);
            DSP_DIAG(EMULATED_REPLAY, "    ext_%d -> slot_%d;", extIdx, s);
          } else if (srcIdx >= 0) {
            // Find which slot produces this output
            bool foundProducer = false;
            for (int ps = seg.def.startSlot; ps < s && !foundProducer; ps++) {
              NativeSlot& pslot = slots_[ps];
              for (int o = 0; o < pslot.wiring.numOutputs; o++) {
                if (pslot.wiring.outputSlotIndices[o] == srcIdx) {
                  DSP_DIAG(EMULATED_REPLAY, "    slot_%d -> slot_%d;", ps, s);
                  foundProducer = true;
                  break;
                }
              }
            }
            if (!foundProducer) {
              // Cross-segment input
              DSP_DIAG(EMULATED_REPLAY, "    cross_%d [label=\"slot[%d]\", shape=diamond];", srcIdx, srcIdx);
              DSP_DIAG(EMULATED_REPLAY, "    cross_%d -> slot_%d;", srcIdx, s);
            }
          }
        }
      }

      DSP_DIAG(EMULATED_REPLAY, "  }");
      DSP_DIAG(EMULATED_REPLAY, "  DOT_END seg[%d-%d]", seg.def.startSlot, seg.def.endSlot);
    }

  } else if (!fastPath) {
    // ══════════════════════════════════════════════════════════════════════
    // POST-WARMUP: stability checks (not on fast path)
    // ══════════════════════════════════════════════════════════════════════
    bool shapeStable = (currentShapeKey == seg.exec.cachedShapeKey);
    bool addrStable = (currentAddrKey == seg.exec.capturedInputAddrKey);

    const char* shapeVerdict = shapeStable ? "STABLE" : "CHANGED";
    const char* addrVerdict = addrStable ? "STABLE" : "CHANGED";

    DSP_DIAG(EMULATED_REPLAY,
             "  stability: shape=%s (0x%llx vs cached 0x%llx) addr=%s (0x%llx vs cached 0x%llx)",
             shapeVerdict,
             (long long)currentShapeKey, (long long)seg.exec.cachedShapeKey,
             addrVerdict,
             (long long)currentAddrKey, (long long)seg.exec.capturedInputAddrKey);

    if (!shapeStable) {
      DSP_DIAG(EMULATED_REPLAY,
               "  ** SHAPE KEY CHANGED: CUDA graph would INVALIDATE and re-capture. "
               "Identify which input shapes changed between executions.");

      // Detailed: find which external inputs changed shape
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        NativeSlot& slot = slots_[s];
        for (int i = 0; i < slot.wiring.numInputs; i++) {
          int srcIdx = slot.wiring.inputSourceIndices[i];
          if (srcIdx < 0) {
            int extIdx = -(srcIdx + 1);
            if (extIdx < numExt && externalArrays[extIdx] != nullptr) {
              auto* arr = externalArrays[extIdx];
              DSP_DIAG(EMULATED_REPLAY,
                       "    ext[%d] type=%d shape=[%s] dtype=%d",
                       extIdx, (int)slot.wiring.inputSourceTypes[i],
                       ShapeUtils::shapeAsString(arr).c_str(),
                       (int)arr->dataType());
            }
          }
        }
      }

      seg.exec.cachedShapeKey = currentShapeKey;
    }

    if (!addrStable) {
      DSP_DIAG(EMULATED_REPLAY,
               "  ** ADDRESS KEY CHANGED: capture buffer D2D copies needed. "
               "Placeholders with new addresses require staging buffer updates.");
      seg.exec.recordReplayInputAddrKey(currentAddrKey,
                                        "emulated_replay_addr_changed");
    }

    // Replay readiness assessment
    if (shapeStable && addrStable) {
      seg.exec.markArgsCurrent();      // Generation counter: no refresh needed
      DSP_DIAG(EMULATED_REPLAY,
               "  REPLAY READY: shapes and addresses stable — "
               "CUDA graph replay would succeed without re-capture. (fast path enabled)");
    } else {
      seg.exec.markArgsStale();         // Generation counter: force refresh
      if (shapeStable && !addrStable) {
        DSP_DIAG(EMULATED_REPLAY,
                 "  REPLAY with D2D: shapes stable but addresses changed — "
                 "CUDA graph would replay after capture buffer D2D copies.");
      } else {
        DSP_DIAG(EMULATED_REPLAY,
                 "  RE-CAPTURE needed: shape change requires full graph re-capture.");
      }
    }
  }
  // else: fast path — no key computation, no stability check, just execute

  // ── Record or replay a functional command program ─────────────────────
  bool functionalRecordable = false;
  bool functionalReplaySucceeded = false;
  bool functionalProgramReady = false;
  bool functionalCaptureStarted = false;
  bool functionalReplayExpected = false;
  int functionalReplayCountBefore = 0;
  int functionalReplayDelta = 0;
  // Re-entrancy-safe thread-local scratch reuse for pointer snapshots (avoids 91+ malloc/free per token).
  static thread_local std::vector<FunctionalReplayPointerBinding> tlFunctionalPointerSnapshotPool;
  struct ScopedFunctionalPointerSnapshot {
    std::vector<FunctionalReplayPointerBinding> vec;
    ScopedFunctionalPointerSnapshot() {
      vec.swap(tlFunctionalPointerSnapshotPool);
      vec.clear();
    }
    ~ScopedFunctionalPointerSnapshot() {
      vec.clear();
      if (tlFunctionalPointerSnapshotPool.capacity() < vec.capacity()) {
        tlFunctionalPointerSnapshotPool.swap(vec);
      }
    }
  } functionalPointerSnapshotGuard;
  auto& functionalPointerSnapshot = functionalPointerSnapshotGuard.vec;
  functionalRecordable = seg.def.isFunctionalReplayEligible && !hasControlFlow_;
  auto* functionalHandle =
      dynamic_cast<FunctionalReplayHandle*>(seg.exec.replayHandle.get());

  if (functionalRecordable && seg.exec.segPhase.needsCapture()) {
    if (seg.exec.replayHandle != nullptr && functionalHandle == nullptr) {
      DSP_DIAG(EMULATED_REPLAY,
               "  replacing non-functional replay handle backend=%s",
               seg.exec.replayHandle->backendName());
      seg.exec.replayHandle.reset();
    }
    if (seg.exec.replayHandle == nullptr) {
      seg.exec.replayHandle = GraphReplayFactory::createFunctional();
      functionalHandle =
          dynamic_cast<FunctionalReplayHandle*>(seg.exec.replayHandle.get());
    }
    if (functionalHandle == nullptr) {
      DSP_DIAG(EMULATED_REPLAY,
               "  ** FUNCTIONAL CAPTURE UNAVAILABLE for recordable seg[%d-%d]",
               seg.def.startSlot, seg.def.endSlot);
      SegmentLifecycle::invalidateSegmentCaptures(
          this, seg, "functional_replay_factory_unavailable");
      return Status::BAD_GRAPH;
    }

    if (!functionalHandle->hasReplayProgram()) {
      if (functionalHandle->getState() != ReplayState::EMPTY) {
        functionalHandle->abortCapture();
      }
      if (!functionalHandle->beginCapture(nullptr)) {
        DSP_DIAG(EMULATED_REPLAY,
                 "  ** FUNCTIONAL CAPTURE BEGIN FAILED for seg[%d-%d]",
                 seg.def.startSlot, seg.def.endSlot);
        SegmentLifecycle::invalidateSegmentCaptures(
            this, seg, "functional_replay_begin_failed");
        return Status::BAD_GRAPH;
      }
      functionalCaptureStarted = true;
      DSP_DIAG(EMULATED_REPLAY,
               "  FUNCTIONAL CAPTURE: recording seg[%d-%d]",
               seg.def.startSlot, seg.def.endSlot);
    }
  }

  functionalReplayExpected =
      functionalHandle != nullptr &&
      functionalHandle->hasReplayProgram() &&
      !planLifecycle_.isSlotBySlot() &&
      executeCount_ >= 2 && !hasControlFlow_;
  if (functionalHandle != nullptr) {
    functionalReplayCountBefore =
        functionalHandle->getStatistics().replayCount;
  }

  if (functionalReplayExpected) {
    Status pointerStatus = buildFunctionalReplayPointerSnapshot(
        seg, slots_, numSlots_, externalArrays, numExt,
        outputSlots_, totalOutputSlots_, &functionalPointerSnapshot, &emulatedTopo,
        requestedOutputSlotIndices_, numRequestedOutputs_, frozenConstantDetectionDone_);
    if (pointerStatus == Status::OK) {
      pointerStatus =
          functionalHandle->validatePointerSnapshotForReplay(
              functionalPointerSnapshot);
    }
    if (pointerStatus != Status::OK) {
      const std::string detail = describeFunctionalPointerSnapshotFailure(
          seg, "preflight", pointerStatus, functionalPointerSnapshot, slots_, numSlots_,
          outputSlots_, totalOutputSlots_);
      DSP_DIAG(EMULATED_REPLAY,
               "  ** FUNCTIONAL POINTER PREFLIGHT FAILED: %s",
               detail.c_str());
      recordPlanFailureIfMissing(pointerStatus, detail);
      SegmentLifecycle::invalidateSegmentCaptures(
          this, seg, "functional_replay_pointer_preflight_failed");
      return pointerStatus;
    }
  }

  const bool diagEmulated = DSP_DIAG_ENABLED(EMULATED_REPLAY);
  const auto tSlotStart =
      diagEmulated ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
  Status status = Status::OK;
  try {
    if (functionalCaptureStarted || functionalReplayExpected) {
      // Functional replay owns the alias publication for this invocation. A
      // fresh placeholder wrapper is expected when callers replace/close
      // inputs between calls, so allow identity/view publication to refresh
      // under the existing narrow shape-change guard without relaxing the
      // ordinary frozen-phase ownership checks elsewhere.
      ShapeChangeWarmupGuard functionalPublicationGuard(
          *this, seg.def.startSlot, seg.def.endSlot);
      status = executeSegmentSlotBySlot(
          seg, externalArrays, numExt, stream);
    } else if (!seg.def.isFunctionalReplayEligible || hasControlFlow_) {
      // Data-dependent/control-flow segments execute live. Compiler-mode
      // placement hands them to this backend when no graph backend admits
      // them; before that they were SLOT_BY_SLOT, and every live slot-by-slot
      // lane (terminal_outcome_sbs, sbs_warmup, frozenFastPath_terminal_sbs)
      // runs under SyncOverride. Keep that contract here: it publishes device
      // actuality and keeps a slot whose extent follows a value-dependent
      // producer (Where -> reshape) off a frozen context sealed for an earlier
      // extent. Without it the frozen fast path and this path disagree on the
      // same segment.
      SyncOverride liveSlotBySlotSync(*this, "emulated_live_sbs");
      status = executeSegmentSlotBySlot(
          seg, externalArrays, numExt, stream);
    } else {
      status = executeSegmentSlotBySlot(
          seg, externalArrays, numExt, stream);
    }
  } catch (...) {
    if (functionalCaptureStarted && functionalHandle != nullptr) {
      functionalHandle->abortCapture();
    }
    if (functionalCaptureStarted || functionalReplayExpected) {
      SegmentLifecycle::invalidateSegmentCaptures(
          this, seg,
          functionalCaptureStarted
              ? "functional_replay_capture_exception"
              : "functional_replay_execution_exception");
    }
    throw;
  }

  if (diagEmulated) {
    auto tSlotEnd = std::chrono::high_resolution_clock::now();
    auto slotUs = std::chrono::duration_cast<std::chrono::microseconds>(
                      tSlotEnd - tSlotStart)
                      .count();

    // Dispatch overhead estimate: ~15us per effective op (shape inference + dispatch)
    // Identity/fused-tail ops are skipped by executeSlot, so don't count them.
    int estimatedSkippedOps = 0;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      if (slots_[s].isIdentityOp() ||
          slots_[s].fusedChain.isFusedChainTail) {
        estimatedSkippedOps++;
      }
    }
    int effectiveDispatchOps = segSize - estimatedSkippedOps;
    long long estimatedDispatchUs = effectiveDispatchOps * 15LL;

    DSP_DIAG(EMULATED_REPLAY,
             "  execution: %lldus total (%d ops, %d dispatched, %d skipped)%s",
             (long long)slotUs, segSize, effectiveDispatchOps, estimatedSkippedOps,
             fastPath ? " [FAST PATH]" : "");
    DSP_DIAG(EMULATED_REPLAY,
             "  overhead estimate: ~%lldus dispatch + ~%lldus compute = %lldus. "
             "Graph replay would save ~%lldus (%.0f%%)",
             estimatedDispatchUs,
             (long long)slotUs - estimatedDispatchUs,
             (long long)slotUs,
             estimatedDispatchUs,
             slotUs > 0 ? (100.0 * estimatedDispatchUs / slotUs) : 0.0);
  }

  if (status != Status::OK) {
    seg.exec.markArgsStale();
    DSP_DIAG(EMULATED_REPLAY,
             "  ** EXECUTION FAILED: status=%s (%d)",
             statusName_seg(status), static_cast<int>(status));
    if (functionalCaptureStarted && functionalHandle != nullptr) {
      functionalHandle->abortCapture();
    }
    if (functionalCaptureStarted || functionalReplayExpected) {
      SegmentLifecycle::invalidateSegmentCaptures(
          this, seg,
          functionalCaptureStarted
              ? "functional_replay_capture_failed"
              : "functional_replay_execution_failed");
    }
    return status;
  }

  if (functionalCaptureStarted) {
    if (!functionalHandle->endCapture(nullptr) ||
        !functionalHandle->finalize()) {
      functionalHandle->abortCapture();
      DSP_DIAG(EMULATED_REPLAY,
               "  ** FUNCTIONAL CAPTURE FINALIZE FAILED for seg[%d-%d]",
               seg.def.startSlot, seg.def.endSlot);
      SegmentLifecycle::invalidateSegmentCaptures(
          this, seg, "functional_replay_finalize_failed");
      return Status::BAD_GRAPH;
    }
    DSP_DIAG(EMULATED_REPLAY,
             "  FUNCTIONAL CAPTURE READY: seg[%d-%d] commands=%d",
             seg.def.startSlot, seg.def.endSlot,
             functionalHandle->getRecordedOpCount());
  }

  functionalProgramReady =
      functionalHandle != nullptr &&
      functionalHandle->hasReplayProgram();
  if (functionalHandle != nullptr) {
    int replayCountAfter =
        functionalHandle->getStatistics().replayCount;
    functionalReplayDelta =
        replayCountAfter - functionalReplayCountBefore;
    functionalReplaySucceeded = functionalReplayDelta > 0;
  }

  if ((functionalCaptureStarted || functionalReplaySucceeded) &&
      functionalHandle != nullptr) {
    functionalPointerSnapshot.clear();
    Status pointerStatus = buildFunctionalReplayPointerSnapshot(
        seg, slots_, numSlots_, externalArrays, numExt,
        outputSlots_, totalOutputSlots_, &functionalPointerSnapshot, &emulatedTopo,
        requestedOutputSlotIndices_, numRequestedOutputs_, frozenConstantDetectionDone_);
    if (pointerStatus == Status::OK) {
      pointerStatus = functionalCaptureStarted
                          ? functionalHandle->publishPointerSnapshot(
                                functionalPointerSnapshot)
                          : functionalHandle->commitPointerSnapshot(
                                functionalPointerSnapshot);
    }
    if (pointerStatus != Status::OK) {
      const std::string detail = describeFunctionalPointerSnapshotFailure(
          seg, functionalCaptureStarted ? "capture" : "replay",
          pointerStatus, functionalPointerSnapshot, slots_, numSlots_,
          outputSlots_, totalOutputSlots_);
      DSP_DIAG(EMULATED_REPLAY,
               "  ** FUNCTIONAL POINTER COMMIT FAILED: %s",
               detail.c_str());
      recordPlanFailureIfMissing(pointerStatus, detail);
      SegmentLifecycle::invalidateSegmentCaptures(
          this, seg,
          functionalCaptureStarted
              ? "functional_replay_pointer_publish_failed"
              : "functional_replay_pointer_commit_failed");
      return pointerStatus;
    }

    if (functionalCaptureStarted) {
      DSP_DIAG(EMULATED_REPLAY,
               "  FUNCTIONAL POINTER SNAPSHOT: seg[%d-%d] bindings=%zu",
               seg.def.startSlot, seg.def.endSlot,
               functionalPointerSnapshot.size());
    } else {
      const auto& changes = functionalHandle->getLastPointerChanges();
      DSP_DIAG(EMULATED_REPLAY,
               "  FUNCTIONAL POINTER CHECK: seg[%d-%d] bindings=%d "
               "changed=%d array=%d dataBuffer=%d primary=%d special=%d "
               "shapeInfo=%d offset=%d metadata=%d comparisons=%lld",
               seg.def.startSlot, seg.def.endSlot,
               changes.bindingCount, changes.changedBindings,
               changes.arrayChanges, changes.dataBufferChanges,
               changes.primaryBufferChanges, changes.specialBufferChanges,
               changes.shapeInfoChanges, changes.offsetChanges,
               changes.metadataChanges,
               functionalHandle->getPointerComparisonCount());
    }
  }

  if (functionalReplaySucceeded) {
    seg.exec.lastReplayExecCount = executeCount_;
    totalGraphReplays_ += functionalReplayDelta;
  }

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  // Now that publishPointerSnapshot/commitPointerSnapshot has validated all
  // CROSS_SEGMENT_INPUT and SEGMENT_OUTPUT bindings for this EMULATED_REPLAY segment,
  // retire any cross-segment inputs whose global last use fell within this segment
  // straight into the plan-wide CpuSbsReusePool for immediate reuse by the next segment.
  if (((!runtimeCompilationAllowed_ && getGraphBackendCandidates().empty()) ||
       !planLifecycle_.isInFrozenOrReplayState() || !seg.def.isCapturable) &&
      tlCpuExecReclaimState.initialized &&
      tlCpuExecReclaimState.planPtr == this &&
      tlCpuExecReclaimState.execCount == executeCount_ &&
      tlCpuReclaimPlanCache.planPtr == this &&
      !tlCpuExecReclaimState.pendingPostSegmentExpire.empty()) {
    for (int psi : tlCpuExecReclaimState.pendingPostSegmentExpire) {
      if (psi >= 0 && psi < totalOutputSlots_ && tlCpuExecReclaimState.slotDynState[psi] == 3) {
        tlCpuExecReclaimState.markSlotExpired(psi);
      }
    }
    tlCpuExecReclaimState.pendingPostSegmentExpire.clear();
    retireCpuExpiredSlotsImpl(
        seg.def.endSlot, tlCpuReclaimPlanCache.cpuLastUse,
        tlCpuReclaimPlanCache.slotCtxUserOffsets, tlCpuReclaimPlanCache.slotCtxUsers,
        protectedWeightBuffers_, deferredSlotDeletes_, outputSlots_, slotOwnership_,
        contextPool_, planOwnedArrays_, tlCpuExecReclaimState, tlCpuSbsReusePool,
        "CPU_POST_SEG_RELEASE");
  }
#endif

  // ── EMULATED_REPLAY segPhase lifecycle transitions ─────────────────────
  // The first pass warms the segment. The second pass records and publishes an
  // immutable functional program for static capturable segments. Later passes
  // replay that program. Data-dependent/control-flow segments remain explicit
  // diagnostic slot-by-slot emulation and never report a replay launch.
  const bool ownsFunctionalReplayLifecycle =
      seg.def.selectedBackend == SelectedBackend::EMULATED_REPLAY;
  if (ownsFunctionalReplayLifecycle && execCount == 0 &&
      seg.exec.segPhase.needsWarmup()) {
    DSP_DIAG(EMULATED_REPLAY,
             "  LIFECYCLE: seg[%d-%d] BUILDING:WARMUP -> BUILDING:CAPTURING "
             "(warmup done, execCount=%d)",
             seg.def.startSlot, seg.def.endSlot, execCount);
    SegmentLifecycle::skipToCapturing(
        seg.exec, "emulated_replay",
        seg.def.startSlot, seg.def.endSlot);
  } else if (ownsFunctionalReplayLifecycle && execCount >= 1 &&
             seg.exec.segPhase.needsCapture()) {
    if (functionalRecordable) {
      if (!functionalProgramReady) {
        DSP_DIAG(EMULATED_REPLAY,
                 "  ** FUNCTIONAL PROGRAM MISSING for recordable seg[%d-%d]",
                 seg.def.startSlot, seg.def.endSlot);
        SegmentLifecycle::invalidateSegmentCaptures(
            this, seg, "functional_replay_program_missing");
        return Status::BAD_GRAPH;
      }
      SegmentLifecycle::markFunctionalReplaySealed(
          seg.exec, seg.def.startSlot, seg.def.endSlot);
    } else {
      SegmentLifecycle::markEmulatedSealed(
          seg.exec, seg.def.startSlot, seg.def.endSlot);
    }
  }

  if (functionalReplaySucceeded) {
    DSP_DIAG(EMULATED_REPLAY,
             "  FUNCTIONAL REPLAY OK: seg[%d-%d] totalReplays=%lld",
             seg.def.startSlot, seg.def.endSlot,
             static_cast<long long>(totalGraphReplays_));
  }

  // executeSegmentSlotBySlot increments seg.exec.executionCount after either
  // normal execution or successful functional replay.
  return Status::OK;
}

}  // namespace graph
}  // namespace sd
