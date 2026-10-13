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

#include <limits>

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

// The native slope and offset are the storage-type values T(0.2f) and T(0.5f); the vendor gets
// exactly those values, so its f32 evaluation differs from native only by rounding order.
template <typename T>
static float hardSigmoidSlope() {
  return static_cast<float>(static_cast<T>(0.2f));
}
template <typename T>
static float hardSigmoidOffset() {
  return static_cast<float>(static_cast<T>(0.5f));
}

//////////////////////////////////////////////////////////////////////
// hardsigmoid (generic nn/activations/hardsigmoid.cpp, transform::HardSigmoid):
// min(1, max(0, T(0.2f) * x + T(0.5f))) evaluated in the storage type. NaN stays NaN.
// Vendor: eltwise_hardsigmoid(alpha = T(0.2f), beta = T(0.5f)) = max(0, min(1, alpha * x + beta)) in
// f32, rounded once to the storage type. Away from NaN the two agree up to the rounding of the
// affine part (a fused or unfused multiply-add, and bf16/f16 native arithmetic rounding after each
// operation): at most one storage ulp inside (0, 1), exact at the clamped ends; subnormal x gives
// 0.5 in both. NaN (the vendor clamps it to a bound) is recomputed natively.
template <typename T>
static void hardSigmoidFixup(NDArray& x, NDArray& z) {
  legacyedges::fixupEdges<T>(
      x, z, [](T v) { return v == v; }, [](T v) { return simdOps::HardSigmoid<T>::op(v, nullptr); });
}

PLATFORM_IMPL(hardsigmoid, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "HARDSIGMOID_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    sd::onednnUtils::eltwiseFwdMKLDNN(input, output, dnnl::algorithm::eltwise_hardsigmoid, hardSigmoidSlope<T>(),
                                      hardSigmoidOffset<T>());
    hardSigmoidFixup<T>(*input, *output);
  });
  return sd::Status::OK;
}

// The fix-up re-reads x after the primitive wrote z, so the CHECK proves fixupOperandsUsable;
// in-place / aliased calls run native.
PLATFORM_CHECK(hardsigmoid, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN HARDSIGMOID OP");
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

//////////////////////////////////////////////////////////////////////
// hardsigmoid_bp (helpers::hardSigmoidDerivative): dLdx = dLdz * (x >= -2.5 && x <= 2.5 ? T(0.2f) : 0).
// Vendor: eltwise_hardsigmoid backward from src: v = alpha * x + beta; v <= 0 || v >= 1 ? 0 :
// dLdz * alpha, with alpha = T(0.2f): native's exact slope, so inside the product is the same single
// rounding of an exact f32 product. The vendor zeroes x = +-2.5 (v hits 0 or 1) where native does not,
// so it is trusted only for |x| <= 2.49, where v is strictly inside (0, 1) for every storage slope,
// and only where the product dLdz * alpha is zero for a zero dLdz or normal (incl. inf): a subnormal
// product may be flushed and NaN keeps no payload guarantee. Everything else is recomputed natively.
template <typename T>
static void hardSigmoidBpFixup(NDArray& x, NDArray& dLdz, NDArray& dLdx) {
  const float slope = hardSigmoidSlope<T>();
  legacyedges::fixupEdgesBinary<T>(
      x, dLdz, dLdx,
      [slope](T xv, T yv) {
        const float xf = static_cast<float>(xv);
        const float yf = static_cast<float>(yv);
        const float product = yf * slope;
        return (xf < 0.f ? -xf : xf) <= 2.49f && legacyedges::vendorScalarUsable(product) &&
               (product != 0.f || yf == 0.f);
      },
      [](T xv, T yv) { return yv * simdOps::HardSigmoidDerivative<T>::op(xv, nullptr); });
}

PLATFORM_IMPL(hardsigmoid_bp, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "HARDSIGMOID_BP_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    sd::onednnUtils::eltwiseBpMKLDNN(input, dLdz, dLdx, dnnl::algorithm::eltwise_hardsigmoid, hardSigmoidSlope<T>(),
                                     hardSigmoidOffset<T>());
    hardSigmoidBpFixup<T>(*input, *dLdz, *dLdx);
  });
  return sd::Status::OK;
}

PLATFORM_CHECK(hardsigmoid_bp, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN HARDSIGMOID BP OP");
  req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 0) &&
      req.expectTrue(makeInfoVariable(sd::onednnUtils::isSupportedEltwiseType(x->dataType()), TYPE_MSG_INPUT0),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::floatStorageFixupCompiled(x->dataType()), TYPE_MSG_INPUT0),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(x, dLdx), "inputPackedSameShapeNoOverlap"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(dLdz, dLdx), "gradPackedSameShapeNoOverlap"),
                     EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
