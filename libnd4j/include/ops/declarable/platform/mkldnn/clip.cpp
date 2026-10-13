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
// OneDNN implementation of clip_by_value operation: clamp(x, min, max)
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
// clipbyvalue (generic transforms/clip_by_value.cpp, helpers::clipByValue):
// z = x > right ? T(right) : x < left ? T(left) : x. NaN stays NaN. The bounds come from
//  - T_ARG(0), T_ARG(1) when the op has fewer than 3 inputs and t-arguments; native requires left < right;
//  - otherwise INPUT_VARIABLE(1), INPUT_VARIABLE(2) read as e<T>(0) in the input's storage type,
//    with no ordering requirement (left > right makes native return right above right, left elsewhere).
// readClipBounds mirrors that selection and reports false wherever native would reject the call, so the
// CHECK leaves those to the native error path.
static bool readClipBounds(graph::Context& block, DataType storage, double& left, double& right) {
  if (block.width() < 3 && !block.getTArguments()->empty()) {
    if (block.numT() < 2) return false;
    left = T_ARG(0);
    right = T_ARG(1);
    return left < right;
  }
  if (block.width() < 3) return false;
  auto leftArr = INPUT_VARIABLE(1);
  auto rightArr = INPUT_VARIABLE(2);
  if (leftArr->isEmpty() || rightArr->isEmpty()) return false;
  legacyedges::dispatchFloatStorage(storage, [&](auto tag) {
    using T = decltype(tag);
    left = static_cast<double>(leftArr->e<T>(0));
    right = static_cast<double>(rightArr->e<T>(0));
  });
  return true;
}

// Vendor: eltwise_clip(alpha = left, beta = right) = min(max(x, left), right) in f32. With both bounds
// exact in the storage type (and so in f32), left <= right, and neither NaN nor subnormal, every x that
// is neither NaN, zero nor subnormal (+-inf included) gets the same selection and the same stored value
// as native. NaN (the JIT max returns the bound), zeros (the JIT max of two zeros returns the bound's
// sign) and subnormals (may be flushed) are recomputed natively.
template <typename T>
static void clipFixup(NDArray& x, NDArray& z, T left, T right) {
  legacyedges::fixupEdges<T>(
      x, z,
      [](T v) {
        const float f = static_cast<float>(v);
        return (f < 0.f ? -f : f) >= std::numeric_limits<float>::min();
      },
      [left, right](T v) { return v > right ? right : v < left ? left : v; });
}

PLATFORM_IMPL(clipbyvalue, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const sd::LongType rank = input->rankOf();
  REQUIRE_TRUE(rank <= 6, 0, "CLIP_MKLDNN OP: the rank of input must be less or equal 6, but got rank = %i instead !",
               rank);

  double left = 0.0, right = 0.0;
  REQUIRE_TRUE(readClipBounds(block, input->dataType(), left, right), 0,
               "CLIP_MKLDNN OP: the bounds were admitted by the platform check but can no longer be read");

  sd::onednnUtils::eltwiseFwdMKLDNN(input, output, dnnl::algorithm::eltwise_clip, static_cast<float>(left),
                                    static_cast<float>(right));
  legacyedges::dispatchFloatStorage(input->dataType(), [&](auto tag) {
    using T = decltype(tag);
    clipFixup<T>(*input, *output, static_cast<T>(left), static_cast<T>(right));
  });
  return sd::Status::OK;
}

// The fix-up re-reads x after the primitive wrote z, so the CHECK proves fixupOperandsUsable;
// in-place / aliased calls run native.
PLATFORM_CHECK(clipbyvalue, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN CLIP OP");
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
  if (!req) {
    req.logTheSuccess();
    return req;
  }

  // Reading the bounds dispatches on the storage type, so it runs only after the type checks passed.
  double left = 0.0, right = 0.0;
  const bool readable = readClipBounds(block, x->dataType(), left, right);
  req.expectTrue(makeInfoVariable(readable, "boundsAcceptedByNativeOp"), EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(left <= right, "leftNotAboveRight"), EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::exactInStorage(x->dataType(), left) &&
                                          legacyedges::exactInStorage(x->dataType(), right),
                                      "boundsExactInStorage"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::vendorScalarUsable(static_cast<float>(left)) &&
                                          legacyedges::vendorScalarUsable(static_cast<float>(right)),
                                      "boundsNotNanNorSubnormal"),
                     EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
