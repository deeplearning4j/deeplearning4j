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
// OneDNN softplus (forward) and softplus_bp.
// Native forward (applyTransform(SoftPlus)): sd_softplus = max(0, x) + sd_log1p(sd_exp(-|x|)),
// log1p TRUE, accurate to ~1 ulp relative at every x including the e^x tail of negative x.
// Vendor eltwise_soft_relu (alpha = 1) writes y = n ln2 + r (|r| <= ln2 / 2) and evaluates
// n ln2 + ln(2^-n + e^r), in f32 for every storage type:
//   n >= 0 (x >= -0.3466): all terms non-negative, no cancellation: within a few oneDNN ulp of the
//          true softplus, < 1e-6 relative to native. x > 88.72 returns x, as native does
//          (x + log1p(e^-x) rounds to x).
//   n <= -1 (x < -0.3466): n ln2 and ln(2^-n + e^r) cancel; the error is a few ulp of the
//          ~|x|-sized terms over a result ~e^x: 3.8e-6 relative at x = -2, ~1e-5 at -3, and noise
//          by x ~ -17 (where native still returns e^x).
// Trusted, f32: -0.34 < x, zero or normal and finite (NaN, +-inf, subnormals go native).
// Trusted, bf16/f16 (f32 kernel, one rounding to storage): -3 < x: the f32 error there is
//   <= ~2e-5 relative, under a tenth of the f16 half-ulp (2.4e-4) and 1/100 of the bf16 one, so the
//   stored vendor value is the correctly rounded one (the native evaluates in storage precision
//   and is itself only within ~1 storage ulp of it).
// Every untrusted element is recomputed with simdOps::SoftPlus<T> in a fix-up pass (one extra read
// of x; writes only the untrusted elements). The CHECK proves the fix-up's operand requirements
// (legacyedges::fixupOperandsUsable): in-place / aliased calls run native.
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
// Get OneDNN data type from NDArray
static dnnl::memory::data_type getOneDnnDataType(DataType dt) {
  switch (dt) {
    case DataType::FLOAT32:
      return dnnl::memory::data_type::f32;
    case DataType::BFLOAT16:
      return dnnl::memory::data_type::bf16;
    case DataType::HALF:
      return dnnl::memory::data_type::f16;
    default:
      return dnnl::memory::data_type::f32;
  }
}

//////////////////////////////////////////////////////////////////////
// Check if data type is supported by OneDNN eltwise operations (runtime ISA detection)
static bool isSupportedEltwiseType(DataType dt) {
  if (dt == DataType::FLOAT32) return true;
  if (dt == DataType::BFLOAT16) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    return (isa >= dnnl_cpu_isa_avx512_core_bf16);
  }
  if (dt == DataType::HALF) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    return (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
  }
  return false;
}

//////////////////////////////////////////////////////////////////////
static void softplusMKLDNN(NDArray* x, NDArray* z) {
  dnnl::memory::dims shape = *x->getShapeAsFlatVector();

  // Use actual input data type - OneDNN supports f32, bf16, f16 for eltwise operations
  auto dataType = getOneDnnDataType(x->dataType());

  dnnl::memory::desc x_mkl_md, x_user_md, z_mkl_md, z_user_md;

  x_user_md = x_mkl_md = dnnl::memory::desc(shape, dataType, onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, x_user_md);

  // z
  z_user_md = z_mkl_md = dnnl::memory::desc(shape, dataType, onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, z_user_md);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // Create attributes
  dnnl::primitive_attr attr;

  // operation primitive description - soft_relu is softplus: log(1 + exp(x))
  // OneDNN 3.x API: primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta)
  // OneDNN soft_relu: log(1 + exp(alpha * x)) / alpha
  // alpha=1.0 gives standard softplus: log(1 + exp(x))
  // alpha=0.0 causes division by zero → +inf output
  dnnl::eltwise_forward::primitive_desc op_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                      algorithm::eltwise_soft_relu, x_mkl_md, z_mkl_md, 1.f, 0.f);

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  dnnl::stream stream(engine);

  // provide memory buffers and check whether reorder is required
  // input
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, op_prim_desc.src_desc(), args[DNNL_ARG_SRC]);

  // z
  auto z_user_mem =
      onednnUtils::loadDataToMklStream(*z, engine, stream, z_user_md, op_prim_desc.dst_desc(), args[DNNL_ARG_DST]);

  // run calculations
  dnnl::eltwise_forward(op_prim_desc).execute(stream, args);

  // reorder outputs if necessary
  if (op_prim_desc.dst_desc() != z_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DST], z_user_mem).execute(stream, args[DNNL_ARG_DST], z_user_mem);

  stream.wait();
}

// Trusted lower bounds (see the header comment for the derivation).
static constexpr float kSoftplusF32LowerBound = -0.34f;
static constexpr float kSoftplusLowPrecisionLowerBound = -3.0f;

template <typename T>
static void softplusFixup(NDArray& x, NDArray& z, float lowerBound) {
  legacyedges::fixupEdges<T>(
      x, z,
      [lowerBound](T v) {
        const float f = static_cast<float>(v);
        return f > lowerBound && legacyedges::zeroOrNormalFinite(f);
      },
      [](T v) { return simdOps::SoftPlus<T>::op(v, nullptr); });
}

// Storage types whose fix-up is instantiated in this build (selective rendering).
static bool softplusFixupTypeCompiled(DataType dt) {
  if (dt == DataType::FLOAT32) return true;
#if defined(HAS_BFLOAT16)
  if (dt == DataType::BFLOAT16) return true;
#endif
#if defined(HAS_FLOAT16)
  if (dt == DataType::HALF) return true;
#endif
  return false;
}

PLATFORM_IMPL(softplus, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const sd::LongType rank = input->rankOf();
  REQUIRE_TRUE(rank <= 6, 0, "SOFTPLUS_MKLDNN OP: the rank of input must be less or equal 6, but got rank = %i instead !",
               rank);

  softplusMKLDNN(input, output);

  switch (input->dataType()) {
#if defined(HAS_BFLOAT16)
    case DataType::BFLOAT16:
      softplusFixup<bfloat16>(*input, *output, kSoftplusLowPrecisionLowerBound);
      break;
#endif
#if defined(HAS_FLOAT16)
    case DataType::HALF:
      softplusFixup<float16>(*input, *output, kSoftplusLowPrecisionLowerBound);
      break;
#endif
    default:
      softplusFixup<float>(*input, *output, kSoftplusF32LowerBound);
      break;
  }

  return sd::Status::OK;
}

PLATFORM_CHECK(softplus, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN SOFTPLUS OP");
  req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectTrue(makeInfoVariable(isSupportedEltwiseType(x->dataType()), TYPE_MSG_INPUT),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectTrue(makeInfoVariable(isSupportedEltwiseType(z->dataType()), TYPE_MSG_OUTPUT),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectEq(makeInfoVariable(x->dataType(), TYPE_MSG_INPUT),
                   makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT)) &&
      req.expectTrue(makeInfoVariable(softplusFixupTypeCompiled(x->dataType()), TYPE_MSG_INPUT), EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(x, z), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////
static void softplusBpMKLDNN(NDArray* x, NDArray* dLdz, NDArray* dLdx) {
  dnnl::memory::dims shape = *x->getShapeAsFlatVector();

  auto dataType = getOneDnnDataType(x->dataType());

  dnnl::memory::desc x_mkl_md, x_user_md, dLdx_mkl_md, dLdx_user_md, dLdz_mkl_md, dLdz_user_md;

  // x
  x_user_md = x_mkl_md = dnnl::memory::desc(shape, dataType, onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, x_user_md);

  // dLdz
  dLdz_user_md = dLdz_mkl_md = dnnl::memory::desc(shape, dataType, onednnUtils::getFormat(*dLdz));
  onednnUtils::setBlockStrides(*dLdz, dLdz_user_md);

  // dLdx
  dLdx_user_md = dLdx_mkl_md = dnnl::memory::desc(shape, dataType, onednnUtils::getFormat(*dLdx));
  onednnUtils::setBlockStrides(*dLdx, dLdx_user_md);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  dnnl::stream stream(engine);

  // operation primitive description
  // OneDNN 3.x API for forward hint: primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta)
  // alpha=1.0 for standard softplus: log(1 + exp(x))
  dnnl::eltwise_forward::primitive_desc op_ff_prim_desc(engine, dnnl::prop_kind::forward_training,
                                                         algorithm::eltwise_soft_relu, x_mkl_md, x_mkl_md, 1.f, 0.f);

  // OneDNN 3.x API for backward: primitive_desc(engine, algorithm, diff_src_md, diff_dst_md, data_md, alpha, beta, hint_fwd_pd)
  dnnl::eltwise_backward::primitive_desc op_prim_desc(engine, algorithm::eltwise_soft_relu,
                                                       dLdx_mkl_md, dLdz_mkl_md, x_mkl_md, 1.f, 0.f, op_ff_prim_desc);

  // provide memory buffers and check whether reorder is required for forward
  // input
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, op_prim_desc.src_desc(), args[DNNL_ARG_SRC]);

  // dLdz
  onednnUtils::loadDataToMklStream(*dLdz, engine, stream, dLdz_user_md, op_prim_desc.diff_dst_desc(),
                                   args[DNNL_ARG_DIFF_DST]);

  // dLdx
  auto dLdx_user_mem = onednnUtils::loadDataToMklStream(*dLdx, engine, stream, dLdx_user_md,
                                                        op_prim_desc.diff_src_desc(), args[DNNL_ARG_DIFF_SRC]);

  // run calculations backward
  dnnl::eltwise_backward(op_prim_desc).execute(stream, args);

  // reorder outputs if necessary
  if (op_prim_desc.diff_src_desc() != dLdx_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DIFF_SRC], dLdx_user_mem).execute(stream, args[DNNL_ARG_DIFF_SRC], dLdx_user_mem);

  stream.wait();
}

PLATFORM_IMPL(softplus_bp, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  const sd::LongType rank = input->rankOf();
  const sd::LongType dLdzRank = dLdz->rankOf();

  REQUIRE_TRUE(rank <= 6 && dLdzRank <= 6, 0,
               "SOFTPLUS_BP_MKLDNN OP: the rank of input and dLdz must be less or equal 6, but got input rank = %i and dLdz "
               "rank = %i instead !",
               rank, dLdzRank);

  softplusBpMKLDNN(input, dLdz, dLdx);

  return sd::Status::OK;
}

PLATFORM_CHECK(softplus_bp, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto dLdz = INPUT_VARIABLE(1);
  auto dLdx = OUTPUT_VARIABLE(0);

  Requirements req("ONEDNN SOFTPLUS BP OP");
  req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
      req.expectFalse(makeInfoVariable(dLdz->isEmpty(), IS_EMPTY_MSG_INPUT1), EXPECTED_FALSE) &&
      req.expectLess(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 7) &&
      req.expectGreater(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 0) &&
      req.expectTrue(makeInfoVariable(isSupportedEltwiseType(x->dataType()), TYPE_MSG_INPUT0),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectTrue(makeInfoVariable(isSupportedEltwiseType(dLdz->dataType()), TYPE_MSG_INPUT1),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectTrue(makeInfoVariable(isSupportedEltwiseType(dLdx->dataType()), TYPE_MSG_OUTPUT),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectEq(makeInfoVariable(x->dataType(), TYPE_MSG_INPUT0),
                   makeInfoVariable(dLdz->dataType(), TYPE_MSG_INPUT1)) &&
      req.expectEq(makeInfoVariable(x->dataType(), TYPE_MSG_INPUT0),
                   makeInfoVariable(dLdx->dataType(), TYPE_MSG_OUTPUT));
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
