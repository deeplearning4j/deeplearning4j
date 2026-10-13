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
// relu6 (generic nn/activations/relu6.cpp): z = scalar::RELU6(x, cutoff): r = x < cutoff ? cutoff : x,
// then r < 6 ? r : 6, with the required cutoff T_ARG(0) held in the input type. NaN gives 6.
// Vendor: eltwise_clip(alpha = cutoff, beta = 6) = min(max(x, cutoff), 6) in f32, the same two
// selections for any x that is neither NaN, zero nor subnormal (+-inf included): the JIT max returns
// the cutoff for NaN (native 6) and the cutoff's sign for two zeros (native keeps -0), and subnormals
// may be flushed, so those are recomputed natively. The CHECK admits only a cutoff exactly
// representable in the storage type that the vendor compares exactly.
template <typename T>
static void relu6Fixup(NDArray& x, NDArray& z, T cutoff) {
  legacyedges::fixupEdges<T>(
      x, z,
      [](T v) {
        const float f = static_cast<float>(v);
        return (f < 0.f ? -f : f) >= std::numeric_limits<float>::min();
      },
      [cutoff](T v) { return simdOps::RELU6<T, T, T>::op(v, cutoff, nullptr); });
}

PLATFORM_IMPL(relu6, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "RELU6_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  const double cutoff = T_ARG(0);
  sd::onednnUtils::eltwiseFwdMKLDNN(input, output, dnnl::algorithm::eltwise_clip, static_cast<float>(cutoff), 6.f);
  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    relu6Fixup<T>(*input, *output, static_cast<T>(cutoff));
  });
  return sd::Status::OK;
}

// The fix-up re-reads x after the primitive wrote z, so the CHECK proves fixupOperandsUsable;
// in-place / aliased calls run native.
PLATFORM_CHECK(relu6, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);
  // The native op requires the cutoff; without it native reports the missing argument.
  if (block.numT() < 1) return false;
  const double cutoff = T_ARG(0);

  Requirements req("ONEDNN RELU6 OP");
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
      req.expectTrue(makeInfoVariable(legacyedges::vendorScalarUsable(static_cast<float>(cutoff)),
                                      "cutoffNotNanNorSubnormal"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(x, z), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////
// relu6_bp (helpers::relu6Derivative): dLdx = x > 0 && x < 6 ? dLdz : 0. The native gradient ignores
// the forward cutoff, so the vendor runs at alpha 0 whatever T_ARG(0) holds.
// Vendor: eltwise_clip backward from src: dLdz where 0 < x <= 6, else dLdz * 0. Trusted where
// FLT_MIN <= x < 6 (the vendor selects dLdz; x == 6 passes the vendor mask but not native's) and dLdz
// is neither NaN nor subnormal. Everything else -- where the vendor's dLdz * 0 is -0 or NaN instead
// of the native +0, x == 6, subnormal or NaN x -- is recomputed natively.
template <typename T>
static void relu6BpFixup(NDArray& x, NDArray& dLdz, NDArray& dLdx) {
  legacyedges::fixupEdgesBinary<T>(
      x, dLdz, dLdx,
      [](T xv, T yv) {
        const float xf = static_cast<float>(xv);
        return xf >= std::numeric_limits<float>::min() && xf < 6.f &&
               legacyedges::vendorScalarUsable(static_cast<float>(yv));
      },
      [](T xv, T yv) { return xv > static_cast<T>(0.f) && xv < static_cast<T>(6.f) ? yv : static_cast<T>(0.f); });
}

PLATFORM_IMPL(relu6_bp, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "RELU6_BP_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  sd::onednnUtils::eltwiseBpMKLDNN(input, dLdz, dLdx, dnnl::algorithm::eltwise_clip, 0.f, 6.f);
  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    relu6BpFixup<T>(*input, *dLdz, *dLdx);
  });
  return sd::Status::OK;
}

PLATFORM_CHECK(relu6_bp, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN RELU6 BP OP");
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
