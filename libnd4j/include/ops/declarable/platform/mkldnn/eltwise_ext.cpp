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
// OneDNN implementation of the legacy transforms
//   TRANSFORM_STRICT Expm1 (51)       native sd_expm1 = expm1f(clamp(x, -88, 88))
//                                     vendor: exp, then linear 1*y - 1
//   TRANSFORM_STRICT Log1p (44)       native sd_log1p = log1pf(x) (x == -1 -> log(SD_EPSILON))
//                                     vendor: linear 1*x + 1, then log
//   TRANSFORM_STRICT PreciseGELU (55) tanh-form GELU (eltwise_gelu_tanh)
// The native Expm1/Log1p are the TRUE expm1/log1p (relative accuracy ~1 ulp at every |x|), while
// oneDNN has no expm1/log1p primitive: the two-step pipelines are the naive formulas and lose
// relative accuracy near 0 by cancellation. The trusted domains below are re-derived against the
// true functions (error analysis at each helper); every element outside them, and every edge
// value, is recomputed natively (legacy_transform_edges.h), so the helper output matches native to
// < 1e-6 relative everywhere.
//
// Error model used below: oneDNN f32 exp/log are within 2 ulp of the correctly rounded result
// (the same assumption the Exp/Log helpers rely on), libm expm1f/log1pf within 1 ulp; one float
// rounding is at most half an ulp. ulp(1) = 2^-23 = 1.19e-7, ulp on [0.5, 1) = 5.96e-8.
//
// expm1 and log1p are two-pass pipelines with an f32 intermediate and stay f32-only.
//

#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/legacy_transform_edges.h>
#include <system/platform_boilerplate.h>

#include "mkldnnEltwise.h"
#include "mkldnnUtils.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
// f32 two-step CHECK shared by Expm1 and Log1p.
static bool twoStepF32Check(const char* name, NDArray* x, NDArray* z) {
  Requirements req(name);
  req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectEq(makeInfoVariable(x->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32);
  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////
// EXPM1: exp(x) - 1  (f32 only — multi-pass with f32 intermediate)
static void expm1MKLDNN(NDArray* x, NDArray* z) {
  dnnl::memory::dims shape = *x->getShapeAsFlatVector();

  dnnl::memory::desc x_mkl_md, x_user_md, z_mkl_md, z_user_md;

  x_user_md = x_mkl_md = dnnl::memory::desc(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, x_user_md);

  z_user_md = z_mkl_md = dnnl::memory::desc(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, z_user_md);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream stream(engine);

  // Step 1: exp(x)
  dnnl::eltwise_forward::primitive_desc exp_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                       algorithm::eltwise_exp, x_mkl_md, x_mkl_md, 0.f, 0.f);

  dnnl::memory exp_mem(exp_prim_desc.dst_desc(), engine);

  std::unordered_map<int, dnnl::memory> exp_args;
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, exp_prim_desc.src_desc(), exp_args[DNNL_ARG_SRC]);
  exp_args[DNNL_ARG_DST] = exp_mem;

  dnnl::eltwise_forward(exp_prim_desc).execute(stream, exp_args);

  // Step 2: exp(x) - 1 using linear: y = 1*x + (-1)
  dnnl::eltwise_forward::primitive_desc sub_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                       algorithm::eltwise_linear, exp_prim_desc.dst_desc(), z_mkl_md, 1.0f, -1.0f);

  std::unordered_map<int, dnnl::memory> sub_args;
  sub_args[DNNL_ARG_SRC] = exp_mem;

  auto z_user_mem =
      onednnUtils::loadDataToMklStream(*z, engine, stream, z_user_md, sub_prim_desc.dst_desc(), sub_args[DNNL_ARG_DST]);

  dnnl::eltwise_forward(sub_prim_desc).execute(stream, sub_args);

  if (sub_prim_desc.dst_desc() != z_user_mem.get_desc())
    dnnl::reorder(sub_args[DNNL_ARG_DST], z_user_mem).execute(stream, sub_args[DNNL_ARG_DST], z_user_mem);

  stream.wait();
}

//////////////////////////////////////////////////////////////////////
// Vendor: y = exp_v(x) (<= 2 ulp of y), then y - 1. For y in [0.5, 2] the subtraction is exact
// (Sterbenz); elsewhere it adds half an ulp of the result. The absolute error of y is carried
// into a result of magnitude |e^x - 1| unreduced, so relative to the true expm1:
//   x <= -0.25: y in (0, 0.779], 2 ulp(y) <= 1.19e-7, |expm1(x)| >= 0.2212
//               -> <= 1.19e-7 / 0.2212 = 5.4e-7 (+ 6e-8 native) = 6.0e-7, falling as x decreases;
//               below -17 both round to -1 (+ulp).
//   x >=  0.5:  y >= 1.6487, 2 ulp(y) / y <= 2.4e-7 relative, |expm1(x)| >= 0.6487
//               -> <= 2.38e-7 / 0.6487 = 3.7e-7 (+ 6e-8 rounding + 6e-8 native) = 4.9e-7,
//               tending to the 2.4e-7 exp error for large x.
//   -0.25 < x < 0.5: the bound grows like 1.19e-7 / |x| (1.9e-6 at x = -1/16, 1.5e-5 at 2^-7)
//               and the result is meaningless below |x| ~ 2^-24 (vendor 0 vs native x), so the
//               whole window is recomputed natively.
// Trusted: (-87, -0.25] or [0.5, 88) -- inside sd_exp's clamp, where the vendor exp neither
// overflows nor flushes. NaN fails every comparison and is recomputed natively.
PLATFORM_TRANSFORM_STRICT_IMPL(Expm1, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "EXPM1_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  expm1MKLDNN(input, output);

  legacyedges::fixupEdges<float>(
      *input, *output,
      [](float v) { return legacyedges::expTrusted(v) && (v >= 0.5f || v <= -0.25f); },
      [](float v) { return simdOps::Expm1<float>::op(v, nullptr); });
  return sd::Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Expm1, ENGINE_ONEDNN) {
  return twoStepF32Check("ONEDNN EXPM1 OP", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////
// LOG1P: log(1 + x)  (f32 only — multi-pass with f32 intermediate)
static void log1pMKLDNN(NDArray* x, NDArray* z) {
  dnnl::memory::dims shape = *x->getShapeAsFlatVector();

  dnnl::memory::desc x_mkl_md, x_user_md, z_mkl_md, z_user_md;

  x_user_md = x_mkl_md = dnnl::memory::desc(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, x_user_md);

  z_user_md = z_mkl_md = dnnl::memory::desc(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, z_user_md);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream stream(engine);

  // Step 1: 1 + x using linear: y = 1*x + 1
  dnnl::eltwise_forward::primitive_desc add_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                       algorithm::eltwise_linear, x_mkl_md, x_mkl_md, 1.0f, 1.0f);

  dnnl::memory add_mem(add_prim_desc.dst_desc(), engine);

  std::unordered_map<int, dnnl::memory> add_args;
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, add_prim_desc.src_desc(), add_args[DNNL_ARG_SRC]);
  add_args[DNNL_ARG_DST] = add_mem;

  dnnl::eltwise_forward(add_prim_desc).execute(stream, add_args);

  // Step 2: log(1 + x)
  dnnl::eltwise_forward::primitive_desc log_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                       algorithm::eltwise_log, add_prim_desc.dst_desc(), z_mkl_md, 0.f, 0.f);

  std::unordered_map<int, dnnl::memory> log_args;
  log_args[DNNL_ARG_SRC] = add_mem;

  auto z_user_mem =
      onednnUtils::loadDataToMklStream(*z, engine, stream, z_user_md, log_prim_desc.dst_desc(), log_args[DNNL_ARG_DST]);

  dnnl::eltwise_forward(log_prim_desc).execute(stream, log_args);

  if (log_prim_desc.dst_desc() != z_user_mem.get_desc())
    dnnl::reorder(log_args[DNNL_ARG_DST], z_user_mem).execute(stream, log_args[DNNL_ARG_DST], z_user_mem);

  stream.wait();
}

//////////////////////////////////////////////////////////////////////
// Vendor: t = fl(1 + x) (linear is an FMA with alpha = 1: one rounding, <= ulp(t) / 2), then
// log_v(t) (<= 2 ulp). The native is log1pf(x), which never forms 1 + x, so the rounding of t is
// an error of ulp(t) / (2 t) absolute in the log, i.e. relative to the true log1p(x):
//   x >= 0.125:          t in [1.125, 2): 5.96e-8 / (1.125 * 0.1178) = 4.5e-7 (+ 2.4e-7 log),
//                        falling as x grows (t = x exactly once x >= 2^24, where
//                        log(x) vs log1p(x) differ by 1 / (x log x)).
//   -1 < x <= -0.0625:   t in (0, 0.9375], ulp(t) / 2 <= 2.98e-8:
//                        2.98e-8 / (0.9375 * 0.06454) = 4.9e-7 (+ 2.4e-7 log); for x <= -0.5,
//                        1 + x is exact (Sterbenz) and only the log error remains.
//   -0.0625 < x < 0.125: the bound grows like 6e-8 / |x| and x below 2^-24 rounds 1 + x to 1
//                        (vendor 0, native x), so the window is recomputed natively.
// Trusted additionally needs t to be a positive normal finite number: x == -1 (p_log maps 0 to
// log(SD_EPSILON)), x < -1, +inf and NaN all go native. A float x > -1 gives t >= 2^-24, normal.
PLATFORM_TRANSFORM_STRICT_IMPL(Log1p, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "LOG1P_MKLDNN OP: the rank of input must be <= 6, but got %i",
               input->rankOf());

  log1pMKLDNN(input, output);

  legacyedges::fixupEdges<float>(
      *input, *output,
      [](float v) { return legacyedges::normalPositive(1.0f + v) && (v >= 0.125f || v <= -0.0625f); },
      [](float v) { return simdOps::Log1p<float>::op(v, nullptr); });
  return sd::Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Log1p, ENGINE_ONEDNN) {
  return twoStepF32Check("ONEDNN LOG1P OP", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////
// PreciseGELU: native (x/2) * (1 + sd_tanh(sqrt(2/pi) * (x + 0.044715 x^3))); eltwise_gelu_tanh is
// 0.5 x (1 + tanh(0.79788458 x (1 + 0.044715 x^2))) -- the same expression. For x <= -2,
// 1 + tanh(.) cancels and the native sd_tanh<float> ((1-p)/(1+p)) error dominates, so the two no
// longer agree to ~1e-6 relative; x >= 1e4 is excluded so x^3 never overflows in only one of the
// two forms. Those elements, NaN, +-inf and subnormals are recomputed with simdOps::PreciseGELU.
// (This was registered under the name gelu_tanh, which is not an op: no CUSTOM_OP_IMPL/OP_IMPL of
// that name exists.)
DEFINE_MKLDNN_LEGACY_ELTWISE_FWD_FIXUP(
    TRANSFORM_STRICT, PreciseGELU, "PRECISE_GELU", dnnl::algorithm::eltwise_gelu_tanh, 0.f, 0.f,
    legacyedges::fixupEdges<float>(
        *input, *output, [](float v) { return v > -2.0f && v < 1.0e4f && legacyedges::zeroOrNormalFinite(v); },
        [](float v) { return simdOps::PreciseGELU<float>::op(v, nullptr); }))

}  // namespace platforms
}  // namespace ops
}  // namespace sd
