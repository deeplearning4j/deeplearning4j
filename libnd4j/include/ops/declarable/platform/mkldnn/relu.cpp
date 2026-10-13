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

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
// relu (generic nn/activations/relu.cpp): z = scalar::RELU(x, cutoff) = x < cutoff ? cutoff : x, with
// cutoff = T_ARG(0) (default 0) held in the input type. The cutoff is a lower clamp, not a negative
// slope: NaN stays NaN and -0 stays -0 at cutoff 0.
// Vendor: eltwise_clip(alpha = cutoff, beta = FLT_MAX) = min(max(x, cutoff), FLT_MAX) in f32. For a
// normal finite x that is the max of two distinct non-NaN values, x or the cutoff, both exact in the
// storage type, so it equals native. Recomputed natively: NaN (the JIT max returns the cutoff), zeros
// (the JIT max of two zeros returns the cutoff's sign), subnormals (may be flushed) and +-inf.
// The CHECK admits only a cutoff exactly representable in the storage type (every rounding path then
// agrees on its value) that the vendor compares exactly (vendorScalarUsable) and that is at most
// FLT_MAX: a +inf cutoff would come back as FLT_MAX for every f32 element.
template <typename T>
static void reluFixup(NDArray& x, NDArray& z, T cutoff) {
  legacyedges::fixupEdges<T>(
      x, z,
      [](T v) {
        const float f = static_cast<float>(v);
        const float a = f < 0.f ? -f : f;
        return a >= std::numeric_limits<float>::min() && a <= std::numeric_limits<float>::max();
      },
      [cutoff](T v) { return simdOps::RELU<T, T, T>::op(v, cutoff, nullptr); });
}

static double reluCutoff(graph::Context& block) { return block.numT() > 0 ? T_ARG(0) : 0.0; }

PLATFORM_IMPL(relu, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "RELU_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  const double cutoff = reluCutoff(block);
  sd::onednnUtils::eltwiseFwdMKLDNN(input, output, dnnl::algorithm::eltwise_clip, static_cast<float>(cutoff),
                                    std::numeric_limits<float>::max());
  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    reluFixup<T>(*input, *output, static_cast<T>(cutoff));
  });
  return sd::Status::OK;
}

// The fix-up re-reads x after the primitive wrote z, so the CHECK proves fixupOperandsUsable;
// in-place / aliased calls run native.
PLATFORM_CHECK(relu, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);
  const double cutoff = reluCutoff(block);

  Requirements req("ONEDNN RELU OP");
  req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectTrue(makeInfoVariable(sd::onednnUtils::isSupportedEltwiseType(x->dataType()), TYPE_MSG_INPUT),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::floatStorageFixupCompiled(x->dataType()), TYPE_MSG_INPUT),
                     EXPECTED_TRUE) &&
      req.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT), x->dataType()) &&
      req.expectTrue(makeInfoVariable(legacyedges::exactInStorage(x->dataType(), cutoff), "cutoffExactInStorage"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::vendorScalarUsable(static_cast<float>(cutoff)) &&
                                          cutoff <= std::numeric_limits<float>::max(),
                                      "cutoffNotNanSubnormalNorPositiveInf"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(x, z), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////
// relu_bp (helpers::reluDerivative): dLdx = x > 0 ? dLdz : 0.
// Vendor: eltwise_relu backward from src with slope 0: dLdz where x > 0, else dLdz * 0. Trusted where
// x is positive and normal (or +inf), so the vendor selects dLdz, and dLdz is neither NaN nor
// subnormal (the vendor JIT may flush it). Everything else -- x <= 0, NaN, subnormal x, where the
// vendor's dLdz * 0 is -0 or NaN instead of the native +0 -- is recomputed natively.
template <typename T>
static void reluBpFixup(NDArray& x, NDArray& dLdz, NDArray& dLdx) {
  legacyedges::fixupEdgesBinary<T>(
      x, dLdz, dLdx,
      [](T xv, T yv) {
        return static_cast<float>(xv) >= std::numeric_limits<float>::min() &&
               legacyedges::vendorScalarUsable(static_cast<float>(yv));
      },
      [](T xv, T yv) { return xv > static_cast<T>(0.f) ? yv : static_cast<T>(0.f); });
}

PLATFORM_IMPL(relu_bp, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "RELU_BP_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  sd::onednnUtils::eltwiseBpMKLDNN(input, dLdz, dLdx, dnnl::algorithm::eltwise_relu, 0.f, 0.f);
  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    reluBpFixup<T>(*input, *dLdz, *dLdx);
  });
  return sd::Status::OK;
}

PLATFORM_CHECK(relu_bp, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN RELU BP OP");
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
