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

//////////////////////////////////////////////////////////////////////
// hardtanh (generic nn/activations/hardtanh.cpp, transform::HardTanh):
// x < -1 ? -1 : x > 1 ? 1 : x. NaN stays NaN.
// Vendor: eltwise_clip(-1, 1) = min(max(x, -1), 1) in f32, the same selections for every x but NaN
// (the JIT max returns -1) and subnormals (may be flushed); zeros keep their sign because the
// bounds are not zeros. Those two classes are recomputed natively.
template <typename T>
static void hardTanhFixup(NDArray& x, NDArray& z) {
  legacyedges::fixupEdges<T>(
      x, z,
      [](T v) {
        const float f = static_cast<float>(v);
        return f == 0.f || (f < 0.f ? -f : f) >= std::numeric_limits<float>::min();
      },
      [](T v) { return simdOps::HardTanh<T>::op(v, nullptr); });
}

PLATFORM_IMPL(hardtanh, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "HARDTANH_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  sd::onednnUtils::eltwiseFwdMKLDNN(input, output, dnnl::algorithm::eltwise_clip, -1.f, 1.f);
  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    hardTanhFixup<T>(*input, *output);
  });
  return sd::Status::OK;
}

// The fix-up re-reads x after the primitive wrote z, so the CHECK proves fixupOperandsUsable;
// in-place / aliased calls run native.
PLATFORM_CHECK(hardtanh, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN HARDTANH OP");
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
// hardtanh_bp (helpers::hardTanhDerivative): dLdx = dLdz * (x >= -1 && x <= 1 ? 1 : 0).
// Vendor: eltwise_clip backward from src: dLdz where -1 < x <= 1, else dLdz * 0. Trusted where
// -1 < x <= 1 (both select dLdz; a flushed subnormal x stays inside) and dLdz is neither NaN nor
// subnormal. x == -1 (native passes, vendor masks), x outside [-1, 1] and NaN x are recomputed
// natively, so the native dLdz * 0 is kept bit for bit.
template <typename T>
static void hardTanhBpFixup(NDArray& x, NDArray& dLdz, NDArray& dLdx) {
  legacyedges::fixupEdgesBinary<T>(
      x, dLdz, dLdx,
      [](T xv, T yv) {
        const float xf = static_cast<float>(xv);
        return xf > -1.f && xf <= 1.f && legacyedges::vendorScalarUsable(static_cast<float>(yv));
      },
      [](T xv, T yv) { return yv * simdOps::HardTanhDerivative<T>::op(xv, nullptr); });
}

PLATFORM_IMPL(hardtanh_bp, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "HARDTANH_BP_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  sd::onednnUtils::eltwiseBpMKLDNN(input, dLdz, dLdx, dnnl::algorithm::eltwise_clip, -1.f, 1.f);
  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    hardTanhBpFixup<T>(*input, *dLdz, *dLdx);
  });
  return sd::Status::OK;
}

PLATFORM_CHECK(hardtanh_bp, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN HARDTANH BP OP");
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
