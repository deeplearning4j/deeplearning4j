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
//  @author Oleg Semeniv <oleg.semeniv@gmail.com>
//
//
#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>

#include "mkldnnUtils.h"
#if HAVE_ONEDNN
#include <dnnl.h>
#endif

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
static dnnl::memory::data_type getOneDNNDataType(DataType dt) {
  switch (dt) {
    case DataType::FLOAT32: return dnnl::memory::data_type::f32;
    case DataType::BFLOAT16: return dnnl::memory::data_type::bf16;
    case DataType::HALF: return dnnl::memory::data_type::f16;
    case DataType::INT8: return dnnl::memory::data_type::s8;
    case DataType::UINT8: return dnnl::memory::data_type::u8;
    case DataType::INT32: return dnnl::memory::data_type::s32;
    default: return dnnl::memory::data_type::f32;
  }
}

//////////////////////////////////////////////////////////////////////
// Native xw_plus_b flattens a rank>2 x / z to [prod(leading dims), last dim] (row-major fold of
// the leading dims). Returns the element stride between consecutive rows of that fold, or -1 when
// the leading dims do not fold into one strided dimension.
static sd::LongType foldedRowStride(NDArray& a) {
  const int r = a.rankOf();
  sd::LongType rowStride = -1;  // stride of the innermost non-unit leading dim
  sd::LongType expected = -1;   // stride the next outer non-unit leading dim must have
  for (int i = r - 2; i >= 0; --i) {
    if (a.sizeAt(i) == 1) continue;
    if (expected >= 0 && a.strideAt(i) != expected) return -1;
    if (rowStride < 0) rowStride = a.strideAt(i);
    expected = a.strideAt(i) * a.sizeAt(i);
  }
  // Every leading dim is 1: a single row, so its stride never addresses memory.
  return rowStride < 0 ? a.sizeAt(-1) * a.strideAt(-1) : rowStride;
}

// [rows, cols] user memory desc over a's buffer, rows = folded leading dims, cols = last dim.
static dnnl::memory::desc foldedUserMd(NDArray& a, sd::LongType rows, sd::LongType cols,
                                       dnnl::memory::data_type type) {
  return dnnl::memory::desc(dnnl::memory::dims({rows, cols}), type,
                            dnnl::memory::dims({foldedRowStride(a), a.strideAt(-1)}));
}

static void xwPlusBiasMKLDNN(NDArray* x, NDArray* weights, NDArray* bias, NDArray* z,
                             const bool bShouldTransp) {
  // mkl works with following
  // [M,K]     x [N,K]^T  + [N]   = [M,N]
  // x and z of rank > 2 are folded to [M,K] / [M,N] with M = product of the leading dims, as the
  // native op does; the CHECK admitted only layouts where that fold is a strided view.
  const sd::LongType K = x->sizeAt(-1);  // K == wK
  const sd::LongType N = z->sizeAt(-1);
  const sd::LongType M = K > 0 ? x->lengthOf() / K : 0;

  dnnl::memory::dims xShape = dnnl::memory::dims({M, K});
  dnnl::memory::dims wShape = dnnl::memory::dims({N, K});
  dnnl::memory::dims zShape = dnnl::memory::dims({M, N});
  dnnl::memory::dims bShape = dnnl::memory::dims({N});

  // Data types: the CHECK admits F32, BF16 and F16 with all four arrays of one type.
  dnnl::memory::data_type xType = getOneDNNDataType(x->dataType());
  dnnl::memory::data_type wType = getOneDNNDataType(weights->dataType());
  dnnl::memory::data_type bType = getOneDNNDataType(bias->dataType());
  dnnl::memory::data_type zType = getOneDNNDataType(z->dataType());

  // memory descriptors for arrays
  // x
  dnnl::memory::desc x_mkl_md = dnnl::memory::desc(xShape, xType, dnnl::memory::format_tag::any);
  dnnl::memory::desc x_user_md = foldedUserMd(*x, M, K, xType);

  // weights
  dnnl::memory::desc weights_mkl_md = dnnl::memory::desc(wShape, wType, dnnl::memory::format_tag::any);
  dnnl::memory::desc weights_user_md = dnnl::memory::desc(wShape, wType, onednnUtils::getFormat(*weights));
  onednnUtils::setBlockStrides(*weights, weights_user_md,
                               bShouldTransp ? std::vector<int>({1, 0}) : std::vector<int>());

  // bias
  dnnl::memory::desc bias_mkl_md = dnnl::memory::desc(bShape, bType, dnnl::memory::format_tag::a);
  dnnl::memory::desc bias_user_md = dnnl::memory::desc(bShape, bType, dnnl::memory::format_tag::a);
  onednnUtils::setBlockStrides(*bias, bias_user_md);

  // z
  dnnl::memory::desc z_mkl_md = dnnl::memory::desc(zShape, zType, dnnl::memory::format_tag::any);
  dnnl::memory::desc z_user_md = foldedUserMd(*z, M, N, zType);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // operation primitive description (OneDNN 3.x API)
  dnnl::inner_product_forward::primitive_desc op_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                            x_mkl_md, weights_mkl_md, bias_mkl_md, z_mkl_md);

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  dnnl::stream stream(engine);

  // provide memory buffers and check whether reorder is required

  // input
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, op_prim_desc.src_desc(), args[DNNL_ARG_SRC]);

  // weights
  onednnUtils::loadDataToMklStream(*weights, engine, stream, weights_user_md, op_prim_desc.weights_desc(),
                                   args[DNNL_ARG_WEIGHTS]);

  // bias
  auto bias_mkl_mem = dnnl::memory(bias_mkl_md, engine, const_cast<void*>(bias->buffer()));
  args[DNNL_ARG_BIAS] = bias_mkl_mem;

  // z
  auto z_user_mem =
      onednnUtils::loadDataToMklStream(*z, engine, stream, z_user_md, op_prim_desc.dst_desc(), args[DNNL_ARG_DST]);

  // run calculations
  dnnl::inner_product_forward(op_prim_desc).execute(stream, args);

  // reorder outputs if necessary
  if (op_prim_desc.dst_desc() != z_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DST], z_user_mem).execute(stream, args[DNNL_ARG_DST], z_user_mem);

  stream.wait();
}

//////////////////////////////////////////////////////////////////////
static void xwPlusBiasBp(NDArray* x, NDArray* weights, NDArray* bias, NDArray* dLdz,
                         NDArray* dLdx, NDArray* dLdw, NDArray* dLdb, const bool bShouldTransp) {
  // mkl works with following
  // [M,K]     x [N,K]^T  + [N]   = [M,N]
  const auto xRank = x->rankOf();

  // [M,K] x [K,N] = [M,N]
  const sd::LongType M = x->sizeAt(0);
  const sd::LongType K = x->sizeAt(1);  // K == wK
  const sd::LongType N = dLdz->sizeAt(1);
  // input dims
  dnnl::memory::dims xShape = dnnl::memory::dims({M, K});
  dnnl::memory::dims wShape = dnnl::memory::dims({N, K});
  dnnl::memory::dims dLdzShape = dnnl::memory::dims({M, N});

  dnnl::memory::dims bShape = dnnl::memory::dims({N});

  // output dims
  dnnl::memory::dims dLdxShape = xShape;
  dnnl::memory::dims dLdwShape = wShape;

  // Get data type from input - supports F32, BF16, F16
  dnnl::memory::data_type dataType = getOneDNNDataType(x->dataType());

  // memory descriptors for arrays
  // x
  dnnl::memory::desc x_mkl_md = dnnl::memory::desc(xShape, dataType, dnnl::memory::format_tag::any);
  dnnl::memory::desc x_user_md = dnnl::memory::desc(xShape, dataType, onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, x_user_md);

  // weights
  dnnl::memory::desc weights_mkl_md = dnnl::memory::desc(wShape, dataType, dnnl::memory::format_tag::any);
  dnnl::memory::desc weights_user_md = dnnl::memory::desc(wShape, dataType, onednnUtils::getFormat(*weights));
  onednnUtils::setBlockStrides(*weights, weights_user_md,
                               bShouldTransp ? std::vector<int>({1, 0}) : std::vector<int>());

  // bias
  dnnl::memory::desc bias_mkl_md = dnnl::memory::desc(bShape, dataType, dnnl::memory::format_tag::any);
  dnnl::memory::desc bias_user_md = dnnl::memory::desc(bShape, dataType, onednnUtils::getFormat(*bias));
  onednnUtils::setBlockStrides(*bias, bias_user_md);

  // dLdz
  dnnl::memory::desc dLdz_mkl_md = dnnl::memory::desc(dLdzShape, dataType, dnnl::memory::format_tag::any);
  dnnl::memory::desc dLdz_user_md = dnnl::memory::desc(dLdzShape, dataType, onednnUtils::getFormat(*dLdz));
  onednnUtils::setBlockStrides(*dLdz, dLdz_user_md);

  // dLdw
  dnnl::memory::desc dLdw_mkl_md = dnnl::memory::desc(wShape, dataType, dnnl::memory::format_tag::any);
  dnnl::memory::desc dLdw_user_md = dnnl::memory::desc(wShape, dataType, onednnUtils::getFormat(*dLdw));
  onednnUtils::setBlockStrides(*dLdw, dLdw_user_md, bShouldTransp ? std::vector<int>({1, 0}) : std::vector<int>());

  // dLdb
  dnnl::memory::desc dLdb_mkl_md = dnnl::memory::desc(bShape, dataType, dnnl::memory::format_tag::any);
  dnnl::memory::desc dLdb_user_md = dnnl::memory::desc(bShape, dataType, onednnUtils::getFormat(*dLdb));
  onednnUtils::setBlockStrides(*dLdb, dLdb_user_md);

  // dLdx
  dnnl::memory::desc dLdx_mkl_md = dnnl::memory::desc(xShape, dataType, dnnl::memory::format_tag::any);
  dnnl::memory::desc dLdx_user_md = dnnl::memory::desc(xShape, dataType, onednnUtils::getFormat(*dLdx));
  onednnUtils::setBlockStrides(*dLdx, dLdx_user_md);

  // create engine
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // forward primitive description (OneDNN 3.x API) - used as hint for backward
  dnnl::inner_product_forward::primitive_desc op_ff_prim_desc(engine, dnnl::prop_kind::forward_inference,
                                                               x_mkl_md, weights_mkl_md, bias_mkl_md, dLdz_mkl_md);

  // backprob dLdw (OneDNN 3.x API)
  auto op_bpdw_prim_desc = inner_product_backward_weights::primitive_desc(engine, x_mkl_md, dLdw_mkl_md,
                                                                           dLdb_mkl_md, dLdz_mkl_md, op_ff_prim_desc);

  // backprob dLdx (OneDNN 3.x API)
  auto op_bpdx_prim_desc = inner_product_backward_data::primitive_desc(engine, dLdx_mkl_md, weights_mkl_md,
                                                                        dLdz_mkl_md, op_ff_prim_desc);

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> argsDw, argsDx;

  dnnl::stream stream(engine);

  // dLdz dw
  onednnUtils::loadDataToMklStream(*dLdz, engine, stream, dLdz_user_md, op_bpdw_prim_desc.diff_dst_desc(),
                                   argsDw[DNNL_ARG_DIFF_DST]);

  // dLdz - dx
  onednnUtils::loadDataToMklStream(*dLdz, engine, stream, dLdz_user_md, op_bpdx_prim_desc.diff_dst_desc(),
                                   argsDx[DNNL_ARG_DIFF_DST]);

  // input x for dw
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, op_bpdw_prim_desc.src_desc(), argsDw[DNNL_ARG_SRC]);

  // weights - dx
  onednnUtils::loadDataToMklStream(*weights, engine, stream, weights_user_md, op_bpdx_prim_desc.weights_desc(),
                                   argsDx[DNNL_ARG_WEIGHTS]);

  // dLdw
  auto dLdw_user_mem = onednnUtils::loadDataToMklStream(
      *dLdw, engine, stream, dLdw_user_md, op_bpdw_prim_desc.diff_weights_desc(), argsDw[DNNL_ARG_DIFF_WEIGHTS]);

  // dLdx
  auto dLdx_user_mem = onednnUtils::loadDataToMklStream(*dLdx, engine, stream, dLdx_user_md,
                                                        op_bpdx_prim_desc.diff_src_desc(), argsDx[DNNL_ARG_DIFF_SRC]);

  // dLdb
  auto dLdb_user_mem = onednnUtils::loadDataToMklStream(*dLdb, engine, stream, dLdb_user_md,
                                                        op_bpdw_prim_desc.diff_bias_desc(), argsDw[DNNL_ARG_DIFF_BIAS]);

  // run calculations dw
  dnnl::inner_product_backward_weights(op_bpdw_prim_desc).execute(stream, argsDw);
  // run calculations dx
  dnnl::inner_product_backward_data(op_bpdx_prim_desc).execute(stream, argsDx);

  // reorder outputs if necessary
  if (op_bpdx_prim_desc.diff_src_desc() != dLdx_user_mem.get_desc())
    dnnl::reorder(argsDx[DNNL_ARG_DIFF_SRC], dLdx_user_mem).execute(stream, argsDx[DNNL_ARG_DIFF_SRC], dLdx_user_mem);

  if (op_bpdw_prim_desc.diff_weights_desc() != dLdw_user_mem.get_desc())
    dnnl::reorder(argsDw[DNNL_ARG_DIFF_WEIGHTS], dLdw_user_mem)
        .execute(stream, argsDw[DNNL_ARG_DIFF_WEIGHTS], dLdw_user_mem);

  if (op_bpdw_prim_desc.diff_bias_desc() != dLdb_user_mem.get_desc())
    dnnl::reorder(argsDw[DNNL_ARG_DIFF_BIAS], dLdb_user_mem).execute(stream, argsDw[DNNL_ARG_DIFF_BIAS], dLdb_user_mem);

  stream.wait();
}

PLATFORM_IMPL(xw_plus_b, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto b = INPUT_VARIABLE(2);
  auto z = OUTPUT_VARIABLE(0);

  if (x->isEmpty() || w->isEmpty() || b->isEmpty()) return sd::Status::OK;

  const int xRank = x->rankOf();
  const int wRank = w->rankOf();
  const int zRank = z->rankOf();

  // INT_ARG(1) is bTranspose (weight transpose); native treats only the value 1 as "transposed".
  // OneDNN inner_product expects weights as [N,K]. Without bTranspose the user weights are [K,N]
  // and are described to oneDNN through permuted strides; with bTranspose they already are [N,K].
  const bool bShouldTransp = block.getIArguments()->size() > 1
                                 ? (INT_ARG(1) != 1)
                                 : true;  // [M,K] * [K,N] -> [M, N], mkl -> [M,K] * [N, K]^T -> [M, N]

  // Native folds a rank > 2 x / z to 2-D over the leading dims; the CHECK admitted only layouts
  // where that fold is a strided view.
  REQUIRE_TRUE(xRank >= 2, 0, "xw_plus_b MKL: Input x array should have rank >= 2, but got instead %i!", xRank);
  REQUIRE_TRUE(wRank == 2, 0, "xw_plus_b MKL: Input weights array should have rank equal 2, but got instead %i!",
               wRank);
  REQUIRE_TRUE(zRank == xRank, 0, "xw_plus_b MKL: Output rank %i should equal input x rank %i!", zRank, xRank);

  REQUIRE_TRUE(1 == b->rankOf() && b->lengthOf() == z->sizeAt(-1), 0,
               "xw_plus_b MKL: Input bias vector should be 1D and have proper dimension 1x%i."
               " But got rank %i, and got length %i instead %i.",
               z->sizeAt(-1), b->rankOf(), b->lengthOf(), z->sizeAt(-1));

  // mkldnnInerPorductss
  xwPlusBiasMKLDNN(x, w, b, z, bShouldTransp);

  return sd::Status::OK;
}

PLATFORM_CHECK(xw_plus_b, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto b = INPUT_VARIABLE(2);
  auto z = OUTPUT_VARIABLE(0);

  const auto numI = block.getIArguments()->size();
  // Native flags (generic/nn/xw_plus_b.cpp): only the value 1 enables a transpose.
  const bool aTranspose = numI > 0 && INT_ARG(0) == 1;
  const bool bTranspose = numI > 1 && INT_ARG(1) == 1;
  const bool cTranspose = numI > 2 && INT_ARG(2) == 1;

  // z keeps x's leading dims (the rows of the 2-D fold)
  bool leadingDimsMatch = z->rankOf() == x->rankOf();
  for (int i = 0; leadingDimsMatch && i < x->rankOf() - 1; ++i) leadingDimsMatch = z->sizeAt(i) == x->sizeAt(i);

  Requirements req("ONEDNN XW_PLUS_B OP");

      // The IMPL computes z = x * w + b only: transposed x or transposed z stay native.
      req.expectFalse(makeInfoVariable(aTranspose, "aTranspose (INT_ARG 0)"), EXPECTED_FALSE) &&
      req.expectFalse(makeInfoVariable(cTranspose, "cTranspose (INT_ARG 2)"), EXPECTED_FALSE) &&
      // x [.., K] (rank >= 2), w 2-D, z [.., N] with the rank of x
      req.expectGreaterEq(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 2) &&
      req.expectEq(makeInfoVariable(w->rankOf(), RANK_MSG_INPUT1), 2) &&
      req.expectEq(makeInfoVariable(z->rankOf(), RANK_MSG_OUTPUT), x->rankOf()) &&
      req.expectTrue(makeInfoVariable(leadingDimsMatch, "z leading dims == x leading dims"), EXPECTED_TRUE) &&
      // K and N agree across x, w and z
      req.expectEq(makeInfoVariable(x->sizeAt(-1), "x K"), bTranspose ? w->sizeAt(1) : w->sizeAt(0)) &&
      req.expectEq(makeInfoVariable(z->sizeAt(-1), "z N"), bTranspose ? w->sizeAt(0) : w->sizeAt(1)) &&
      // native also takes a 2-D bias (plain broadcast add); oneDNN's bias is the 1-D [N] vector
      req.expectEq(makeInfoVariable(b->rankOf(), RANK_MSG_INPUT2), 1) &&
      req.expectEq(makeInfoVariable(b->lengthOf(), "bias length"), z->sizeAt(-1)) &&
      // the 2-D fold of the leading dims of x and z must be a strided view (native writes z
      // through such a view)
      req.expectTrue(makeInfoVariable(x->lengthOf() == 0 || foldedRowStride(*x) >= 0, "x leading dims fold"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(z->lengthOf() == 0 || foldedRowStride(*z) >= 0, "z leading dims fold"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(
                         [x, w, b, z] {
                           const DataType xType = x->dataType();
                           const DataType wType = w->dataType();
                           const DataType bType = b->dataType();
                           const DataType zType = z->dataType();

                           // FLOAT32 - full precision
                           bool isFloat32 = (xType == DataType::FLOAT32 && wType == DataType::FLOAT32 &&
                                             bType == DataType::FLOAT32 && zType == DataType::FLOAT32);

                           // BFLOAT16 - requires AVX512_BF16 or AMX hardware
                           bool isBFloat16 = false;
                           if (xType == DataType::BFLOAT16 && wType == DataType::BFLOAT16 &&
                               bType == DataType::BFLOAT16 && zType == DataType::BFLOAT16) {
#if HAVE_ONEDNN
                             dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
                             isBFloat16 = (isa >= dnnl_cpu_isa_avx512_core_bf16);
#endif
                           }

                           // FLOAT16 - requires AMX_FP16 hardware
                           bool isFloat16 = false;
                           if (xType == DataType::HALF && wType == DataType::HALF &&
                               bType == DataType::HALF && zType == DataType::HALF) {
#if HAVE_ONEDNN
                             dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
                             isFloat16 = (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
#endif
                           }

                           // No integer (s8/u8) admission: native outputs are float-only, the
                           // bias is cast to x's type, and oneDNN's saturating int8 inner product
                           // does not compute what native computes.
                           return isFloat32 || isBFloat16 || isFloat16;
                         },
                         TYPECHECK_MSG),
                     NO_MSG);
  req.logTheSuccess();
  return req;
}

PLATFORM_IMPL(xw_plus_b_bp, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto b = INPUT_VARIABLE(2);
  auto dLdz = INPUT_VARIABLE(3);

  auto dLdx = OUTPUT_VARIABLE(0);
  auto dLdw = OUTPUT_VARIABLE(1);
  auto dLdb = OUTPUT_VARIABLE(2);

  if (x->isEmpty() || w->isEmpty() || b->isEmpty() || dLdz->isEmpty()) return sd::Status::OK;

  const int xRank = x->rankOf();
  const int wRank = w->rankOf();
  const int dLdzRank = dLdz->rankOf();

  // INT_ARG(1) is bTranspose (weight transpose) — see forward pass comment.
  const bool bShouldTransp = block.getIArguments()->size() > 1
                                 ? (INT_ARG(1) != 1)
                                 : true;  // [M,K] * [K,N] -> [M, N], mkl -> [M,K] * [N, K]^T -> [M, N]

  REQUIRE_TRUE(x->rankOf() == 2, 0, "xw_plus_b BP MKL: Input x array should have rank equal 2, but got instead %i!",
               x->rankOf());
  REQUIRE_TRUE(w->rankOf() == 2, 0,
               "xw_plus_b BP MKL: Input weights array should have rank equal 2, but got instead %i!", w->rankOf());
  REQUIRE_TRUE(dLdz->rankOf() == 2, 0, "xw_plus_b BP MKL: Output array should have rank equal 2, but got instead %i!",
               dLdz->rankOf());
  REQUIRE_TRUE(1 == b->rankOf() && b->lengthOf() == dLdz->sizeAt(1), 0,
               "xw_plus_b BP MKL: Input bias vector should be 1D and have proper dimension 1x%i."
               " But got rank %i, and got length %i instead %i.",
               dLdz->sizeAt(1), b->rankOf(), b->lengthOf(), dLdz->sizeAt(1));

  xwPlusBiasBp(x, w, b, dLdz, dLdx, dLdw, dLdb, bShouldTransp);

  return sd::Status::OK;
}

PLATFORM_CHECK(xw_plus_b_bp, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto b = INPUT_VARIABLE(2);
  auto dLdz = INPUT_VARIABLE(3);

  auto dLdx = OUTPUT_VARIABLE(0);
  auto dLdw = OUTPUT_VARIABLE(1);
  auto dLdb = OUTPUT_VARIABLE(2);

  // Native bp transposes x (and dLdx) when INT_ARG(0) == 1; the IMPL has no such path.
  const bool aTranspose = block.getIArguments()->size() > 0 && INT_ARG(0) == 1;

  Requirements req("ONEDNN XW_PLUS_B_BP OP");

      req.expectFalse(makeInfoVariable(aTranspose, "aTranspose (INT_ARG 0)"), EXPECTED_FALSE) &&
      // OneDNN inner_product only supports rank-2 inputs (batch x features)
      req.expectEq(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 2) &&
      req.expectEq(makeInfoVariable(w->rankOf(), RANK_MSG_INPUT1), 2) &&
      req.expectEq(makeInfoVariable(dLdz->rankOf(), RANK_MSG_INPUT), 2) &&
      // oneDNN's bias gradient is the 1-D [N] vector
      req.expectEq(makeInfoVariable(b->rankOf(), RANK_MSG_INPUT2), 1) &&
      req.expectEq(makeInfoVariable(b->lengthOf(), "bias length"), dLdz->sizeAt(1)) &&
      req.expectTrue(makeInfoVariable(
                         [x, w, b, dLdz, dLdx, dLdw, dLdb] {
                           const DataType xType = x->dataType();
                           const DataType wType = w->dataType();
                           const DataType bType = b->dataType();
                           const DataType dLdzType = dLdz->dataType();
                           const DataType dLdxType = dLdx->dataType();
                           const DataType dLdwType = dLdw->dataType();
                           const DataType dLdbType = dLdb->dataType();

                           // All types must match - FLOAT32
                           bool isFloat32 = (xType == DataType::FLOAT32 && wType == DataType::FLOAT32 &&
                                             bType == DataType::FLOAT32 && dLdzType == DataType::FLOAT32 &&
                                             dLdbType == DataType::FLOAT32 && dLdxType == DataType::FLOAT32 &&
                                             dLdwType == DataType::FLOAT32);

                           // All types must match - BFLOAT16 (requires AVX512_BF16 or AMX)
                           bool isBFloat16 = false;
                           if (xType == DataType::BFLOAT16 && wType == DataType::BFLOAT16 &&
                               bType == DataType::BFLOAT16 && dLdzType == DataType::BFLOAT16 &&
                               dLdbType == DataType::BFLOAT16 && dLdxType == DataType::BFLOAT16 &&
                               dLdwType == DataType::BFLOAT16) {
#if HAVE_ONEDNN
                             dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
                             isBFloat16 = (isa >= dnnl_cpu_isa_avx512_core_bf16);
#endif
                           }

                           // All types must match - FLOAT16 (requires AMX_FP16)
                           bool isFloat16 = false;
                           if (xType == DataType::HALF && wType == DataType::HALF &&
                               bType == DataType::HALF && dLdzType == DataType::HALF &&
                               dLdbType == DataType::HALF && dLdxType == DataType::HALF &&
                               dLdwType == DataType::HALF) {
#if HAVE_ONEDNN
                             dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
                             isFloat16 = (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
#endif
                           }

                           return isFloat32 || isBFloat16 || isFloat16;
                         },
                         TYPECHECK_MSG),
                     NO_MSG);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
