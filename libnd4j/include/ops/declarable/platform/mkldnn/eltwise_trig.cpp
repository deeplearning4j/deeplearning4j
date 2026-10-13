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
// OneDNN implementation of legacy TRANSFORM_STRICT Cosh (40), composed from eltwise/binary
// primitives: (exp(x) + exp(-x)) / 2. Both terms are positive, so the sum does not cancel and the
// result equals coshf (native p_cosh) to oneDNN ulp accuracy for |x| < 87 (exp(x) overflows from
// 88.72 on, while coshf stays finite up to ~89.4). |x| >= 87, NaN and subnormals are recomputed
// natively.
//
// Sinh is NOT registered: (exp(x) - exp(-x)) / 2 cancels catastrophically near 0 (sinh(1e-3)
// comes out with ~1e-4 relative error, sinh(1e-6) with ~6% against sinhf), and the fix-up would
// have to recompute the whole |x| < 0.5 band natively -- the bulk of typical data -- so the
// five-pass composition cannot beat the native single pass.
//

#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/legacy_transform_edges.h>
#include <system/platform_boilerplate.h>

#include "mkldnnUtils.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
// COSH: (exp(x) + exp(-x)) / 2
// Implemented using exp operations
static void coshMKLDNN(NDArray* x, NDArray* z) {
  dnnl::memory::dims shape = *x->getShapeAsFlatVector();

  dnnl::memory::desc x_md = dnnl::memory::desc(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*x));
  dnnl::memory::desc z_md = dnnl::memory::desc(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*z));

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::primitive_attr attr;
  dnnl::stream stream(engine);

  // Step 1: exp(x)
  // OneDNN 3.x API: primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta)
  dnnl::eltwise_forward::primitive_desc exp_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                       algorithm::eltwise_exp, x_md, x_md, 0.f, 0.f);

  dnnl::memory exp_x_mem(exp_prim_desc.dst_desc(), engine);

  std::unordered_map<int, dnnl::memory> exp_args;
  dnnl::memory x_mem(x_md, engine, x->buffer());
  exp_args[DNNL_ARG_SRC] = x_mem;
  exp_args[DNNL_ARG_DST] = exp_x_mem;

  dnnl::eltwise_forward(exp_prim_desc).execute(stream, exp_args);

  // Step 2: -x using linear: y = -1*x + 0
  // OneDNN 3.x API: primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta)
  dnnl::eltwise_forward::primitive_desc neg_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                       algorithm::eltwise_linear, x_md, x_md, -1.0f, 0.0f);

  dnnl::memory neg_x_mem(neg_prim_desc.dst_desc(), engine);

  std::unordered_map<int, dnnl::memory> neg_args;
  neg_args[DNNL_ARG_SRC] = x_mem;
  neg_args[DNNL_ARG_DST] = neg_x_mem;

  dnnl::eltwise_forward(neg_prim_desc).execute(stream, neg_args);

  // Step 3: exp(-x)
  dnnl::memory exp_neg_x_mem(exp_prim_desc.dst_desc(), engine);

  std::unordered_map<int, dnnl::memory> exp_neg_args;
  exp_neg_args[DNNL_ARG_SRC] = neg_x_mem;
  exp_neg_args[DNNL_ARG_DST] = exp_neg_x_mem;

  dnnl::eltwise_forward(exp_prim_desc).execute(stream, exp_neg_args);

  // Step 4: exp(x) + exp(-x) using binary add
  // OneDNN 3.x API: binary::primitive_desc(engine, algorithm, src0_md, src1_md, dst_md)
  dnnl::binary::primitive_desc add_prim_desc(engine, dnnl::algorithm::binary_add,
                                              exp_prim_desc.dst_desc(), exp_prim_desc.dst_desc(), exp_prim_desc.dst_desc());

  dnnl::memory sum_mem(add_prim_desc.dst_desc(), engine);

  std::unordered_map<int, dnnl::memory> add_args;
  add_args[DNNL_ARG_SRC_0] = exp_x_mem;
  add_args[DNNL_ARG_SRC_1] = exp_neg_x_mem;
  add_args[DNNL_ARG_DST] = sum_mem;

  dnnl::binary(add_prim_desc).execute(stream, add_args);

  // Step 5: divide by 2 using linear: y = 0.5*x + 0
  // OneDNN 3.x API: primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta)
  dnnl::eltwise_forward::primitive_desc div_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                       algorithm::eltwise_linear, add_prim_desc.dst_desc(), z_md, 0.5f, 0.0f);

  std::unordered_map<int, dnnl::memory> div_args;
  div_args[DNNL_ARG_SRC] = sum_mem;

  dnnl::memory z_mem(z_md, engine, z->buffer());
  div_args[DNNL_ARG_DST] = z_mem;

  dnnl::eltwise_forward(div_prim_desc).execute(stream, div_args);

  stream.wait();
}

//////////////////////////////////////////////////////////////////////
// The plain-format descriptors above are exact for the legacy path: tryInvokeHelperLegacy admits
// only packed x and z of the same shape and order, so getFormat gives both the same layout.
PLATFORM_TRANSFORM_STRICT_IMPL(Cosh, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() <= 6, 0, "COSH_MKLDNN OP: rank must be <= 6, but got rank = %i", input->rankOf());

  coshMKLDNN(input, output);

  legacyedges::fixupEdges<float>(
      *input, *output,
      [](float v) { return v > -87.0f && v < 87.0f && legacyedges::zeroOrNormalFinite(v); },
      [](float v) { return simdOps::Cosh<float>::op(v, nullptr); });
  return sd::Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Cosh, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN COSH OP");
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
