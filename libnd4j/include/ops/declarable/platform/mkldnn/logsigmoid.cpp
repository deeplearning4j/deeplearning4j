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
// OneDNN implementation of legacy TRANSFORM_STRICT LogSigmoid (49).
// The native functor is -sd_log1p(sd_exp(-x)) = -log1pf(expf(clamp(-x, -88, 88))): accurate to a
// few ulp RELATIVE at every x (including the tiny results of large positive x). Composing
// eltwise_logistic and eltwise_log (log of a sigmoid rounded to float) no longer matches it: the
// rounding of s = sigmoid(x) near 1 is a relative error of ulp(s) / (2 s |log s|) in the log,
// 1.5e-7 / (s |log s|) for one oneDNN ulp -- above 1e-6 from x ~ 1.5 on, and meaningless once s
// rounds to 1 (x >= 17: vendor 0, native -e^-x).
//
// One eltwise_soft_relu with alpha = -1 computes (1 / alpha) ln(1 + e^(alpha x)) = -softplus(-x),
// which is log(sigmoid(x)) without forming the sigmoid (the 1/alpha scaling is an exact sign
// flip); one primitive pass instead of the former two. Its kernel evaluates softplus(y), y = -x,
// as n ln2 + ln(2^-n + e^r) with y = n ln2 + r, |r| <= ln2/2:
//   n >= 0 (y >= -0.3466, x <= 0.3466): every term is non-negative, no cancellation; the result
//          is within a few oneDNN ulp of the true softplus, i.e. < 1e-6 relative to native.
//   n <= -1 (x > 0.3466): n ln2 and ln(2^-n + e^r) cancel; at y = -2 an ulp of the 2.2-sized
//          terms is already 3.8e-6 relative to the 0.127 result, and by y ~ -17 the result is
//          noise. These elements are recomputed natively.
//   y > 88.72 (x < -88.72): the kernel returns y = -x; native clamps sd_exp at 88 and returns
//          -(88 + log1p(e^-88)) = -88. Trusted stops at x > -87, inside both regimes' agreement.
// Trusted: -87 < x <= 0.34. Zeros and subnormals give -ln2 in both (the vendor flushing a
// subnormal changes nothing at that precision); NaN fails both comparisons and +-inf fall
// outside, all recomputed by simdOps::LogSigmoid.
//

#include <ops/declarable/platform/legacy_transform_edges.h>

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
PLATFORM_TRANSFORM_STRICT_IMPL(LogSigmoid, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "LOGSIGMOID_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  // log(sigmoid(x)) = -softplus(-x) = (1 / alpha) ln(1 + e^(alpha x)) with alpha = -1.
  sd::onednnUtils::eltwiseFwdMKLDNN(input, output, dnnl::algorithm::eltwise_soft_relu, -1.f, 0.f);

  legacyedges::fixupEdges<float>(*input, *output, [](float v) { return v > -87.0f && v <= 0.34f; },
                                 [](float v) { return simdOps::LogSigmoid<float>::op(v, nullptr); });
  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////
PLATFORM_TRANSFORM_STRICT_CHECK(LogSigmoid, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN LOGSIGMOID OP");
  req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectEq(makeInfoVariable(x->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
