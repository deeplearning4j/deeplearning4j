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
// OneDNN implementation of axpy.
// Native contract (generic/blas/axpy.cpp): z = a * INPUT1 + INPUT0, with a from the scalar
// input 2 when present, else T_ARG(0), else 1.0. Computed as one binary_add with a runtime
// common scale on the INPUT1 operand.
//

#include <helpers/MKLDNNStream.h>
#include <helpers/shape.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>

#include "mkldnnUtils.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
// z = alpha * y + x (x = INPUT0, y = INPUT1), f32.
static void axpyMKLDNN(NDArray* x, NDArray* y, float alpha, NDArray* z) {
  const auto rank = x->rankOf();
  dnnl::memory::dims shape(rank);
  for (int i = 0; i < rank; ++i) shape[i] = x->sizeAt(i);

  dnnl::memory::desc x_md(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, x_md);
  dnnl::memory::desc y_md(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*y));
  onednnUtils::setBlockStrides(*y, y_md);
  dnnl::memory::desc z_md(shape, dnnl::memory::data_type::f32, onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, z_md);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream stream(engine);

  // oneDNN binary runs in place only with dst == src0. z aliasing x: src0 = x, src1 = y scaled.
  // Otherwise src0 = y scaled, src1 = x (z aliasing y is then in place on src0).
  const bool zIsX = z->buffer() == x->buffer();
  NDArray* src0 = zIsX ? x : y;
  NDArray* src1 = zIsX ? y : x;
  const dnnl::memory::desc& src0_md = zIsX ? x_md : y_md;
  const dnnl::memory::desc& src1_md = zIsX ? y_md : x_md;
  const int scaledArg = zIsX ? DNNL_ARG_SRC_1 : DNNL_ARG_SRC_0;

  dnnl::primitive_attr attr;
  attr.set_scales_mask(scaledArg, 0);  // one common scale for the whole tensor

  // OneDNN 3.x API: binary::primitive_desc(engine, algorithm, src0_md, src1_md, dst_md, attr)
  dnnl::binary::primitive_desc add_prim_desc(engine, dnnl::algorithm::binary_add, src0_md, src1_md, z_md, attr);

  float scale = alpha;
  std::unordered_map<int, dnnl::memory> args;
  args[DNNL_ARG_SRC_0] = dnnl::memory(src0_md, engine, src0->buffer());
  args[DNNL_ARG_SRC_1] = dnnl::memory(src1_md, engine, src1->buffer());
  args[DNNL_ARG_DST] = dnnl::memory(z_md, engine, z->buffer());
  args[DNNL_ARG_ATTR_SCALES | scaledArg] =
      dnnl::memory(dnnl::memory::desc({1}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::x), engine,
                   &scale);

  dnnl::binary(add_prim_desc).execute(stream, args);

  stream.wait();
}

PLATFORM_IMPL(axpy, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  // Same alpha source as the generic op; the CHECK admitted only a scalar input 2. The generic op
  // hands alpha to the kernel cast to the op dtype (float here).
  const double alpha = block.width() > 2 ? INPUT_VARIABLE(2)->e<double>(0)
                                         : (block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0);

  REQUIRE_TRUE(x->rankOf() <= 6, 0, "AXPY_MKLDNN OP: rank must be <= 6, but got rank = %i", x->rankOf());
  REQUIRE_TRUE(x->isSameShape(y), 0, "AXPY_MKLDNN OP: x and y must have same shape");

  axpyMKLDNN(x, y, static_cast<float>(alpha), z);

  return sd::Status::OK;
}

PLATFORM_CHECK(axpy, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  // oneDNN in-place needs dst and src0 to share one memory desc; an output aliasing an input
  // through a different layout stays native.
  auto sameLayoutIfAliased = [z](NDArray* in) {
    return z->buffer() != in->buffer() || shape::haveSameShapeAndStrides(z->shapeInfo(), in->shapeInfo());
  };

  Requirements req("ONEDNN AXPY OP");
  req.expectTrue(makeInfoVariable(x->isSameShape(y), "SAME_SHAPE"), "x and y must have same shape") &&
      req.expectTrue(makeInfoVariable(z->isSameShape(x), "SAME_SHAPE_OUTPUT"), "z must have the shape of x") &&
      req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
      req.expectFalse(makeInfoVariable(y->isEmpty(), IS_EMPTY_MSG_INPUT1), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectEq(makeInfoVariable(x->dataType(), TYPE_MSG_INPUT0), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(y->dataType(), TYPE_MSG_INPUT1), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32) &&
      // the generic op requires the alpha input to be a scalar (and fails otherwise)
      req.expectTrue(makeInfoVariable(block.width() <= 2 || INPUT_VARIABLE(2)->isScalar(), "ALPHA_SCALAR"),
                     "alpha input must be a scalar") &&
      req.expectTrue(makeInfoVariable(sameLayoutIfAliased(x) && sameLayoutIfAliased(y), "ALIAS_LAYOUT"),
                     "an output aliasing an input must share its layout");
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
