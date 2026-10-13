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

//
// OneDNN implementation of power function: x^y with a scalar exponent y.
// Note: This is for scalar exponent only. For element-wise power, the native binary Pow runs.
//

#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/legacy_transform_edges.h>
#include <system/platform_boilerplate.h>

#include <limits>

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
// Pow with a scalar exponent (generic broadcastable/pow.cpp, scalar::Pow): sd_pow<X, Y, Z>(x, y) =
// p_pow<Z>(Z(x), Z(y)), i.e. powf(x, e) in f32 for float / half / bf16 storage rounded once to the
// storage type, with e the exponent rounded to the output type. The CHECK proves e is exact in the
// storage type, so the vendor receives native's exponent.
// Vendor: eltwise_pow(alpha = 1, beta = e) = alpha * powf(x, e) in f32 rounded once on store -- the
// same libm call -- except that the x64 JIT evaluates five exponents without powf:
//   e == 0: alpha, e == 1: x * alpha -- exactly powf(x, 0) = 1 and powf(x, 1) = x;
//   e == -1: alpha / x, e == 0.5: sqrt(x), e == 2: x * x -- correctly rounded where powf is within
//   one f32 ulp, but sqrt(-0) = -0 and sqrt(-inf) = NaN where powf gives +0 and +inf, and the
//   rounding of 1 / x and x * x can land on the other side of the f32 overflow / subnormal boundary
//   from powf's.
// oneDNN never changes the floating-point environment (3.8.1 has no MXCSR write), so the multiply
// by alpha = 1 is exact on subnormals too. The fix-up recomputes natively every element outside the
// trusted domain of the evaluation the vendor picks for e (always NaN, which no vendor path is
// required to keep payload-exact).
template <typename T>
static void powScalarFixup(NDArray& x, NDArray& z, float exponent) {
  const T e = static_cast<T>(exponent);
  auto native = [e](T v) { return simdOps::Pow<T, T, T>::op(v, e); };
  if (exponent == -1.f) {
    // |x| in [FLT_MIN, 2^126]: 1 / x is a normal finite f32.
    legacyedges::fixupEdges<T>(
        x, z,
        [](T v) {
          const float f = static_cast<float>(v);
          const float a = f < 0.f ? -f : f;
          return a >= std::numeric_limits<float>::min() && a <= 0x1p126f;
        },
        native);
  } else if (exponent == 0.5f) {
    // Positive (subnormal and +inf included): sqrt and powf agree up to rounding.
    legacyedges::fixupEdges<T>(
        x, z, [](T v) { return static_cast<float>(v) >= std::numeric_limits<float>::denorm_min(); }, native);
  } else if (exponent == 2.f) {
    // |x| in [2^-63, 2^63]: x * x is a normal finite f32.
    legacyedges::fixupEdges<T>(
        x, z,
        [](T v) {
          const float f = static_cast<float>(v);
          const float a = f < 0.f ? -f : f;
          return a >= 0x1p-63f && a <= 0x1p63f;
        },
        native);
  } else {
    // e == 0, e == 1 and the powf path: exactly native's value away from NaN.
    legacyedges::fixupEdges<T>(x, z, [](T v) { return v == v; }, native);
  }
}

PLATFORM_IMPL(Pow, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);  // scalar exponent (CHECK)
  auto z = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(x->rankOf() <= 6, 0, "POW_MKLDNN OP: the rank of input must be less or equal 6, but got rank = %i instead !",
               x->rankOf());

  const float exponent = static_cast<float>(y->e<double>(0));
  legacyedges::dispatchFloatStorage(x->dataType(), [&](auto tag) {
    using T = decltype(tag);
    sd::onednnUtils::eltwiseFwdMKLDNN(x, z, dnnl::algorithm::eltwise_pow, 1.f, exponent);
    powScalarFixup<T>(*x, *z, exponent);
  });
  return sd::Status::OK;
}

// The output must be x's shape (a [1, 1] exponent broadcasts a rank-1 x to rank 2), and the fix-up
// re-reads x after the primitive wrote z, so the CHECK proves fixupOperandsUsable; in-place /
// aliased calls run native. The exponent must be exact in the storage type: native rounds it to the
// output type (half / bf16) before powf, the vendor would get the f32 value.
PLATFORM_CHECK(Pow, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN POW OP");
  req.expectTrue(makeInfoVariable(y->isScalar(), "SCALAR_EXPONENT"), EXPECTED_TRUE) &&
      req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectTrue(makeInfoVariable(sd::onednnUtils::isSupportedEltwiseType(x->dataType()), TYPE_MSG_INPUT),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::floatStorageFixupCompiled(x->dataType()), TYPE_MSG_INPUT),
                     EXPECTED_TRUE) &&
      req.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT), x->dataType()) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(x, z), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE) &&
      req.expectTrue(
          makeInfoVariable(legacyedges::exactInStorage(x->dataType(), y->e<double>(0)), "exponentExactInStorage"),
          EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
