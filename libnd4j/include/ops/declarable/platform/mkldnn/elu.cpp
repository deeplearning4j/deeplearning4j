/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/legacy_transform_edges.h>
#include <system/platform_boilerplate.h>

#include "mkldnnEltwise.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
// elu: exponential linear unit, alpha = T_ARG(0) (default 1).
// Native (generic elu -> applyScalar(ELU)): sd_elu = x >= 0 ? x : alpha * sd_expm1(x), with
// sd_expm1 the TRUE expm1 (clamped to [-88, 88]; bf16/f16 evaluated in float, rounded once).
// Vendor (eltwise_elu): x > 0 ? x : alpha * (exp(x) - 1), the naive form, evaluated in f32 for
// every storage type and rounded once to it.
// Error of the vendor negative branch relative to alpha * expm1(x) (oneDNN exp <= 2 ulp, libm
// expm1f <= 1 ulp; the alpha multiply is one rounding in both): the absolute exp error is carried
// unreduced into |e^x - 1|, so
//   f32, x <= -0.25: <= 1.19e-7 / 0.2212 = 5.4e-7, + 6e-8 native = 6.0e-7 (falling with x; below
//                   -17 both are exactly -alpha, including -inf and the native -88 clamp, since
//                   the vendor exp underflows to [0, FLT_MIN) and e^-88 - 1 rounds to -1).
//   f32, -0.25 < x < 0: grows like 1.19e-7 / |x| (1.9e-6 at -1/16) and is meaningless once exp
//                   rounds to 1 (|x| < 2^-25: vendor 0, native alpha * x) -> recomputed natively.
//   bf16/f16, x <= -2^-9: the f32 error is <= 1.19e-7 / 0.00195 = 6.1e-5 relative, a quarter of
//                   the f16 half-ulp (2.4e-4) and 1/32 of the bf16 half-ulp, so the rounded vendor
//                   value is the correctly rounded storage value, as close to the native as the
//                   native's own double rounding (expm1 then alpha *) allows (<= 1 storage ulp).
// Positive branch: x itself in both. Positive subnormals go native (the vendor JIT may flush
// them; an f16 subnormal is a normal float and is kept). Zeros go native (the vendor returns
// alpha * 0, i.e. +0 for -0, where native returns x unchanged), as do NaN (fails every comparison).
// The fix-up is one extra read of x; it rewrites only the untrusted elements.
static constexpr float kEluF32NegativeBound = -0.25f;
static constexpr float kEluLowPrecisionNegativeBound = -0.001953125f;  // -2^-9

template <typename T>
static void eluFixup(NDArray& x, NDArray& z, double alpha, float negativeBound) {
  const T a = static_cast<T>(alpha);
  legacyedges::fixupEdges<T>(
      x, z,
      [negativeBound](T v) {
        const float f = static_cast<float>(v);
        return f >= std::numeric_limits<float>::min() || f <= negativeBound;
      },
      [a](T v) { return sd::math::sd_elu<T, T>(v, a); });
}

PLATFORM_IMPL(elu, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "ELU_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  const double alpha = block.numT() > 0 ? T_ARG(0) : 1.0;
  sd::onednnUtils::eltwiseFwdMKLDNN(input, output, dnnl::algorithm::eltwise_elu, static_cast<float>(alpha), 0.f);

  switch (input->dataType()) {
#if defined(HAS_BFLOAT16)
    case DataType::BFLOAT16:
      eluFixup<bfloat16>(*input, *output, alpha, kEluLowPrecisionNegativeBound);
      break;
#endif
#if defined(HAS_FLOAT16)
    case DataType::HALF:
      eluFixup<float16>(*input, *output, alpha, kEluLowPrecisionNegativeBound);
      break;
#endif
    default:
      eluFixup<float>(*input, *output, alpha, kEluF32NegativeBound);
      break;
  }
  return sd::Status::OK;
}

// The fix-up re-reads x after the primitive wrote z, so the CHECK proves what the legacy
// admission would (legacyedges::fixupOperandsUsable); in-place / aliased calls run native.
PLATFORM_CHECK(elu, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN ELU OP");
  req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectTrue(makeInfoVariable(sd::onednnUtils::isSupportedEltwiseType(x->dataType()), TYPE_MSG_INPUT),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::floatStorageFixupCompiled(x->dataType()), TYPE_MSG_INPUT),
                     EXPECTED_TRUE) &&
      req.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT), x->dataType()) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(x, z), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

DEFINE_MKLDNN_ELTWISE_BP(elu_bp, "ELU", dnnl::algorithm::eltwise_elu,
                         (block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1.0f), 0.0f)

}  // namespace platforms
}  // namespace ops
}  // namespace sd
