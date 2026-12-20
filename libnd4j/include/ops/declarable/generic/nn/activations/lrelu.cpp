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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_lrelu)

#include <execution/Threads.h>
#include <graph/DspDeviceDispatch.h>
#include <ops/declarable/headers/activations.h>
#include <ops/declarable/helpers/legacy_helpers.h>
#include <system/Environment.h>

#include <algorithm>
#include <thread>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {

namespace {

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool lreluHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) void lreluContigRangeAvx2F32_(
    const float* x, float* z, float alpha, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vAlpha = _mm256_set1_ps(alpha);
  for (; i + 32 <= stop; i += 32) {
    __m256 v0 = _mm256_loadu_ps(x + i);
    __m256 v1 = _mm256_loadu_ps(x + i + 8);
    __m256 v2 = _mm256_loadu_ps(x + i + 16);
    __m256 v3 = _mm256_loadu_ps(x + i + 24);
    __m256 m0 = _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ);
    __m256 m1 = _mm256_cmp_ps(v1, vZero, _CMP_LT_OQ);
    __m256 m2 = _mm256_cmp_ps(v2, vZero, _CMP_LT_OQ);
    __m256 m3 = _mm256_cmp_ps(v3, vZero, _CMP_LT_OQ);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(v0, _mm256_mul_ps(v0, vAlpha), m0));
    _mm256_storeu_ps(z + i + 8, _mm256_blendv_ps(v1, _mm256_mul_ps(v1, vAlpha), m1));
    _mm256_storeu_ps(z + i + 16, _mm256_blendv_ps(v2, _mm256_mul_ps(v2, vAlpha), m2));
    _mm256_storeu_ps(z + i + 24, _mm256_blendv_ps(v3, _mm256_mul_ps(v3, vAlpha), m3));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 v = _mm256_loadu_ps(x + i);
    __m256 m = _mm256_cmp_ps(v, vZero, _CMP_LT_OQ);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(v, _mm256_mul_ps(v, vAlpha), m));
  }
  for (; i < stop; ++i) {
    const float v = x[i];
    z[i] = v < 0.0f ? (alpha * v) : v;
  }
}
#endif

static void lreluContigRangeF32_(const float* x, float* z, float alpha, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
#if defined(__aarch64__)
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vAlpha = vdupq_n_f32(alpha);
  for (; i + 16 <= stop; i += 16) {
    __builtin_prefetch(x + i + 64, 0, 0);
    float32x4_t v0 = vld1q_f32(x + i + 0);
    float32x4_t v1 = vld1q_f32(x + i + 4);
    float32x4_t v2 = vld1q_f32(x + i + 8);
    float32x4_t v3 = vld1q_f32(x + i + 12);
    uint32x4_t m0 = vcltq_f32(v0, vZero);
    uint32x4_t m1 = vcltq_f32(v1, vZero);
    uint32x4_t m2 = vcltq_f32(v2, vZero);
    uint32x4_t m3 = vcltq_f32(v3, vZero);
    vst1q_f32(z + i + 0, vbslq_f32(m0, vmulq_f32(v0, vAlpha), v0));
    vst1q_f32(z + i + 4, vbslq_f32(m1, vmulq_f32(v1, vAlpha), v1));
    vst1q_f32(z + i + 8, vbslq_f32(m2, vmulq_f32(v2, vAlpha), v2));
    vst1q_f32(z + i + 12, vbslq_f32(m3, vmulq_f32(v3, vAlpha), v3));
  }
  for (; i + 4 <= stop; i += 4) {
    float32x4_t v = vld1q_f32(x + i);
    uint32x4_t m = vcltq_f32(v, vZero);
    vst1q_f32(z + i, vbslq_f32(m, vmulq_f32(v, vAlpha), v));
  }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (lreluHasAvx2_()) {
    lreluContigRangeAvx2F32_(x, z, alpha, start, stop);
    return;
  }
  PRAGMA_OMP_SIMD
  for (sd::LongType k = start; k < stop; ++k) {
    const float v = x[k];
    z[k] = v < 0.0f ? (alpha * v) : v;
  }
  return;
#else
  PRAGMA_OMP_SIMD
  for (sd::LongType k = start; k < stop; ++k) {
    const float v = x[k];
    z[k] = v < 0.0f ? (alpha * v) : v;
  }
  return;
#endif
  for (; i < stop; ++i) {
    const float v = x[i];
    z[i] = v < 0.0f ? (alpha * v) : v;
  }
}

static void lreluFastCpuF32_(const float* x, float* z, float alpha, sd::LongType len) {
#if defined(__aarch64__)
  constexpr sd::LongType kInlineThreshold = 32768;
#else
  constexpr sd::LongType kInlineThreshold = 16384;
#endif
  if (len <= kInlineThreshold) {
    lreluContigRangeF32_(x, z, alpha, 0, len);
    return;
  }
  const sd::LongType envMax =
      std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  sd::LongType physMax = std::min<sd::LongType>(16, envMax);
#if defined(__aarch64__)
  static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
  if (kSmallArmCluster) {
    physMax = std::min<sd::LongType>(physMax, 2);
  }
#endif
  const sd::LongType byWork = std::max<sd::LongType>(1, len / 16384);
  const int numTasks = static_cast<int>(std::max<sd::LongType>(1, std::min<sd::LongType>(physMax, byWork)));
  if (numTasks <= 1) {
    lreluContigRangeF32_(x, z, alpha, 0, len);
    return;
  }
  struct SpinCtx {
    const float* x;
    float* z;
    float alpha;
    sd::LongType len;
    int numTasks;
  } ctx{x, z, alpha, len, numTasks};
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->len / c->numTasks;
    const sd::LongType rem = c->len % c->numTasks;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) lreluContigRangeF32_(c->x, c->z, c->alpha, st, en);
  };
  if (numTasks <= 8 && sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
  if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
  auto func = PRAGMA_THREADS_FOR { lreluContigRangeF32_(x, z, alpha, start, stop); };
  samediff::Threads::parallel_for(func, 0, len, 1, numTasks);
}

}  // namespace

CONFIGURABLE_OP_IMPL(lrelu, 1, 1, true, -2, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  double alpha = block.numT() > 0 ? T_ARG(0) : 0.01;

  if (!sd::graph::dspHasDeviceMemory() && !input->isEmpty() &&
      input->dataType() == DataType::FLOAT32 && output->dataType() == DataType::FLOAT32 &&
      shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo()) &&
      input->lengthOf() == output->lengthOf()) {
    NDArray::preparePrimaryUse({output}, {input});
    lreluFastCpuF32_(input->bufferAsT<float>(), output->bufferAsT<float>(), static_cast<float>(alpha),
                     input->lengthOf());
    NDArray::registerPrimaryUse({output}, {input});
    STORE_RESULT(output);
    return Status::OK;
  }

  input->applyScalar(scalar::LeakyRELU, alpha, output);
  STORE_RESULT(output);

  return Status::OK;
}

DECLARE_TYPES(lrelu) {
  // FP8 values compute in FLOAT32 and round once (ADR-0166): the scalar transform selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION);
}

CONFIGURABLE_OP_IMPL(lrelu_bp, 2, 1, true, -2, 0) {
  auto input = INPUT_VARIABLE(0);
  auto epsilon = INPUT_VARIABLE(1);

  auto z = OUTPUT_VARIABLE(0);

  double alpha = block.numT() > 0 ? T_ARG(0) : 0.01;

  // x is declared ANY but the helper computes the gradient in a float type. When x is
  // already float, keep the float-to-float bridge (cast epsilon down to x's own precision
  // when they differ). When x is not float, that direction would truncate the real gradient
  // to an integer/bool, so cast x up to epsilon's float dtype instead.
  NDArray* inputCast = nullptr;
  NDArray* epsilonCast = nullptr;
  NDArray* inputToUse = input;
  NDArray* epsilonToUse = epsilon;
  if (!DataTypeUtils::isR(input->dataType())) {
    inputCast = input->cast(epsilon->dataType());
    inputToUse = inputCast;
  } else if (epsilon->dataType() != input->dataType()) {
    epsilonCast = epsilon->cast(input->dataType());
    epsilonToUse = epsilonCast;
  }
  helpers::leakyReluDerivative(block.launchContext(), inputToUse, epsilonToUse, z, alpha);
  delete inputCast;
  delete epsilonCast;
  return Status::OK;
}

DECLARE_TYPES(lrelu_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the derivative helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD | OP_TRAIT_SCALAR_OR_LENGTH_OPERANDS);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      // x and dL/dz both arrive in the output's type (ADR-0131): x's own floating type, or dL/dz's when x is not
      // floating (DataTypeAdmission.h), so neither is narrowed.
      ->setValueInputs({0, 1});
}
}  // namespace ops
}  // namespace sd

#endif
