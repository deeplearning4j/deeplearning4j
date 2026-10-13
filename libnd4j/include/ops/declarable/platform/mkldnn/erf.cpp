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
// MKL VML implementations of the legacy transforms
//   TRANSFORM_STRICT Erf (45)  = p_erf  = erff / erf
//   TRANSFORM_STRICT Erfc (50) = p_erfc = erfcf / erfc
// on the ONEDNN engine (the oneDNN helper set is where the MKL VML link lives).
//
// Registered only when MKL VML is linked (HAVE_MKL_VML): without it sd::vml::erf is a
// single-threaded std::erf loop, which cannot beat the native parallel transform, so there is
// nothing to register.
//
// vsErf/vdErf and vsErfc/vdErfc (default VML_HA mode) are within ~1 ulp of erff/erfcf, so they
// agree with the native functors to vendor-ulp accuracy. The native functor recomputes NaN, +-inf
// and subnormal inputs (and, for Erfc, x >= 9, where erfc(x) is subnormal or 0 and VML may flush).
// Erfc used to be computed as 1 - erf(x): that cancels catastrophically for x > ~1
// (erfc(4) = 1.5e-8 came out as 0 in float) and did not match the native erfcf; it now uses
// vsErfc.
//
// The helpers take packed arrays only (tryInvokeHelperLegacy admission: packed, same shape and
// order, no overlap), so the former view/coordinate paths are gone.
//

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/mkldnn/mkldnnUtils.h>
#include <system/platform_boilerplate.h>

#ifdef HAVE_MKL_VML

#include <helpers/MklVmlHelper.h>
#include <ops/declarable/platform/legacy_transform_edges.h>

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
static bool vmlUnaryCheck(const char* name, NDArray* x, NDArray* z) {
  Requirements req(name);
  req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT), EXPECTED_FALSE) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectTrue(makeInfoVariable(x->dataType() == DataType::FLOAT32 || x->dataType() == DataType::DOUBLE,
                                      TYPE_MSG_INPUT),
                     "Must be FLOAT32 or DOUBLE") &&
      req.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT), makeInfoVariable(x->dataType(), TYPE_MSG_INPUT));
  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////
PLATFORM_TRANSFORM_STRICT_IMPL(Erf, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  const auto n = input->lengthOf();

  if (input->dataType() == DataType::DOUBLE)
    sd::vml::erf(n, input->bufferAsT<double>(), output->bufferAsT<double>());
  else
    sd::vml::erf(n, input->bufferAsT<float>(), output->bufferAsT<float>());

  legacyedges::fixupUnary<simdOps::Erf>(*input, *output,
                                        [](auto v) { return legacyedges::zeroOrNormalFinite(v); });
  return sd::Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Erf, ENGINE_ONEDNN) {
  return vmlUnaryCheck("ONEDNN ERF OP (MKL VML)", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////
PLATFORM_TRANSFORM_STRICT_IMPL(Erfc, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  const auto n = static_cast<MKL_INT>(input->lengthOf());

  if (input->dataType() == DataType::DOUBLE)
    vdErfc(n, input->bufferAsT<double>(), output->bufferAsT<double>());
  else
    vsErfc(n, input->bufferAsT<float>(), output->bufferAsT<float>());

  legacyedges::fixupUnary<simdOps::Erfc>(
      *input, *output, [](auto v) { return v < decltype(v)(9) && legacyedges::zeroOrNormalFinite(v); });
  return sd::Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Erfc, ENGINE_ONEDNN) {
  return vmlUnaryCheck("ONEDNN ERFC OP (MKL VML)", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MKL_VML
