/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>

#include <numeric>

#include "mkldnnUtils.h"
#if HAVE_ONEDNN
#include <dnnl.h>
#endif

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
static void matmulMKLDNN(NDArray* x, NDArray* y, NDArray* z, const bool transX, const bool transY,
                         float alpha = 1.f, float beta = 0.f) {
  // mkl works with following
  // [M,K]     x [K,N]     = [M,N]
  // [bS, M,K] x [bS, K,N] = [bS, M,N]

  // possible input cases not supported by mkl, however we'll perform permut/reshape procedures in order to fit
  // requirements [4]          x [4]          = [1]          --> [1,4]     x [4,1]     = [1,1] [4]          x [4,5] =
  // [5]          --> [1,4]     x [4,5]     = [1,5] [4,5]        x [5]          = [4]          --> [4,5]     x [5,1] =
  // [4,1] [2,3, 4,5]   x [2,3, 5,4]   = [2,3, 4,4]   --> [6, 4,5]  x [6, 5,4]  = [6, 4,4] [2,2,3, 4,5] x [2,2,3, 5,4] =
  // [2,2,3, 4,4] --> [12, 4,5] x [12, 5,4] = [12, 4,4]

  const auto xRank = x->rankOf();
  const auto yRank = y->rankOf();
  const auto zRank = z->rankOf();

  std::vector<sd::LongType> permut;

  // fill permutation vector appropriately if transposition is required
  if ((transX && xRank > 1) || (transY && yRank > 1)) {
    const int rank = xRank >= yRank ? xRank : yRank;
    permut.resize(rank);
    std::iota(std::begin(permut), std::end(permut), 0);
    permut[rank - 2] = rank - 1;
    permut[rank - 1] = rank - 2;
  }

  NDArray* xT = (transX && xRank > 1) ? x->permute(permut, false, false) : x;  // permute() already returns NDArray*
  NDArray* yT = (transY && yRank > 1) ? y->permute(permut, false, false) : y;

  // For rank > 3, the reshape to 3D uses applyTransform(Assign) which has a bug
  // when copying from a higher-rank non-contiguous source to a lower-rank target.
  // Ensure inputs are contiguous before reshaping.
  NDArray* xTContiguous = nullptr;
  NDArray* yTContiguous = nullptr;
  if (xRank > 3 && !shape::strideDescendingCAscendingF(xT->shapeInfo())) {
    // dup() already returns a freshly allocated, populated NDArray*; take ownership of
    // it directly. Wrapping it in `new NDArray(xT->dup(...))` invokes NDArray's
    // other-pointer constructor, which (post Phase-0 aliasing fix) allocates its own
    // *uninitialized* storage and never copies dup()'s data -- xTContiguous would then
    // be empty/zero-filled and dup()'s real result would leak.
    xTContiguous = xT->dup(xT->ordering());
    xT = xTContiguous;
  }
  if (yRank > 3 && !shape::strideDescendingCAscendingF(yT->shapeInfo())) {
    // Same fix as above; also this condition previously (incorrectly) tested xRank
    // instead of yRank.
    yTContiguous = yT->dup(yT->ordering());
    yT = yTContiguous;
  }

  std::vector<sd::LongType> shapeOne =  {xT->lengthOf() / (xT->sizeAt(-2) * xT->sizeAt(-1)),
                                        xT->sizeAt(-2), xT->sizeAt(-1)};
  NDArray* xTR =
      xRank <= 3 ? xT
                 : xT->reshape(xT->ordering(),shapeOne);  // reshape() already returns NDArray*
 std::vector<sd::LongType> shapeTwo =  {yT->lengthOf() / (yT->sizeAt(-2) * yT->sizeAt(-1)),
                                        yT->sizeAt(-2), yT->sizeAt(-1)};
  NDArray* yTR =
      xRank <= 3 ? yT
                 : yT->reshape(yT->ordering(),shapeTwo);  // reshape() already returns NDArray*
  std::vector<sd::LongType> shapeThree = {z->lengthOf() / (z->sizeAt(-2) * z->sizeAt(-1)),
                                          z->sizeAt(-2), z->sizeAt(-1)};
  NDArray* zR = xRank <= 3 ? z
                           : z->reshape(z->ordering(), shapeThree);  // reshape() already returns NDArray*

  // [M,K] x [K,N] = [M,N]
  const sd::LongType M = (xRank > 1) ? xTR->sizeAt(-2) : 1;
  const sd::LongType K = (xRank > 1) ? xTR->sizeAt(-1) : xTR->lengthOf();
  const sd::LongType N = (yRank > 1) ? yTR->sizeAt(-1) : 1;
  const sd::LongType bS = (xRank > 2) ? xTR->sizeAt(0) : 1;  // [bS, M,K] x [bS, K,N] = [bS, M,N]

  dnnl::memory::dims xShape = xRank < 3 ? dnnl::memory::dims({M, K}) : dnnl::memory::dims({bS, M, K});
  dnnl::memory::dims yShape = xRank < 3 ? dnnl::memory::dims({K, N}) : dnnl::memory::dims({bS, K, N});
  dnnl::memory::dims zShape = xRank < 3 ? dnnl::memory::dims({M, N}) : dnnl::memory::dims({bS, M, N});

  // x type
  dnnl::memory::data_type xType;
  if (x->dataType() == DataType::FLOAT32)
    xType = dnnl::memory::data_type::f32;
  else if (x->dataType() == DataType::HALF)
    xType = dnnl::memory::data_type::f16;
  else if (x->dataType() == DataType::BFLOAT16)
    xType = dnnl::memory::data_type::bf16;
  else if (x->dataType() == DataType::UINT8)
    xType = dnnl::memory::data_type::u8;
  else
    xType = dnnl::memory::data_type::s8;

  // y type
  dnnl::memory::data_type yType = xType;
  if (y->dataType() == DataType::UINT8)
    yType = dnnl::memory::data_type::u8;
  else if (y->dataType() == DataType::INT8)
    yType = dnnl::memory::data_type::s8;

  // z type
  dnnl::memory::data_type zType = xType;
  if (z->dataType() == DataType::FLOAT32)
    zType = dnnl::memory::data_type::f32;
  else if (z->dataType() == DataType::HALF)
    zType = dnnl::memory::data_type::f16;
  else if (z->dataType() == DataType::BFLOAT16)
    zType = dnnl::memory::data_type::bf16;
  else if (z->dataType() == DataType::INT32)
    zType = dnnl::memory::data_type::s32;
  else if (z->dataType() == DataType::UINT8)
    zType = dnnl::memory::data_type::u8;
  else if (z->dataType() == DataType::INT8)
    zType = dnnl::memory::data_type::s8;

  const auto xFormat = xRank == 1 ? dnnl::memory::format_tag::ab : onednnUtils::getFormat(*xTR);
  const auto yFormat = yRank == 1 ? dnnl::memory::format_tag::ab : onednnUtils::getFormat(*yTR);
  const auto zFormat = zRank == 1 ? dnnl::memory::format_tag::ab : onednnUtils::getFormat(*zR);

  // memory descriptors for arrays
  dnnl::memory::desc x_mkl_md, x_user_md, y_mkl_md, y_user_md, z_mkl_md, z_user_md;

  // x - OneDNN 3.x: use strides-based memory descriptor constructor
  x_mkl_md = dnnl::memory::desc(xShape, xType, xFormat);
  {
    dnnl::memory::dims x_strides(xRank);
    x_strides[0] = xRank == 1 ? 1 : xTR->strideAt(0);
    x_strides[1] = xRank == 1 ? xTR->strideAt(0) : xTR->strideAt(1);
    if (xRank > 2) x_strides[2] = xTR->strideAt(2);
    x_user_md = dnnl::memory::desc(xShape, xType, x_strides);
  }

  // y - OneDNN 3.x: use strides-based memory descriptor constructor
  y_mkl_md = dnnl::memory::desc(yShape, yType, yFormat);
  {
    dnnl::memory::dims y_strides(yRank);
    y_strides[0] = yRank == 1 ? 1 : yTR->strideAt(0);
    y_strides[1] = yRank == 1 ? yTR->strideAt(0) : yTR->strideAt(1);
    if (yRank > 2) y_strides[2] = yTR->strideAt(2);
    y_user_md = dnnl::memory::desc(yShape, yType, y_strides);
  }

  // z - OneDNN 3.x: use strides-based memory descriptor constructor
  z_mkl_md = dnnl::memory::desc(zShape, zType, zFormat);
  {
    dnnl::memory::dims z_strides(zRank);
    z_strides[0] = zRank == 1 ? 1 : zR->strideAt(0);
    z_strides[1] = zRank == 1 ? zR->strideAt(0) : zR->strideAt(1);
    if (zRank > 2) z_strides[2] = zR->strideAt(2);
    z_user_md = dnnl::memory::desc(zShape, zType, z_strides);
  }

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // Create attributes (to handle alpha and beta if necessary)
  // OneDNN 3.x: use post_ops for both alpha scaling and beta sum
  dnnl::primitive_attr attr;
  dnnl::post_ops po;
  if (alpha != 1.f) {
    // In OneDNN 3.x, output scaling is done via eltwise linear post-op: dst = alpha * dst
    po.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.f);
  }
  if (beta != 0.f) {
    po.append_sum(beta);
  }
  if (alpha != 1.f || beta != 0.f) {
    attr.set_post_ops(po);
  }

  // operation primitive description (OneDNN 3.x API)
  dnnl::matmul::primitive_desc op_prim_desc(engine, x_mkl_md, y_mkl_md, z_mkl_md, attr);

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  dnnl::stream stream(engine);

  // provide memory buffers and check whether reorder is required

  // input
  onednnUtils::loadDataToMklStream(*xTR, engine, stream, x_user_md, op_prim_desc.src_desc(), args[DNNL_ARG_SRC]);

  // y
  onednnUtils::loadDataToMklStream(*yTR, engine, stream, y_user_md, op_prim_desc.weights_desc(),
                                   args[DNNL_ARG_WEIGHTS]);

  // z
  auto z_user_mem =
      onednnUtils::loadDataToMklStream(*zR, engine, stream, z_user_md, op_prim_desc.dst_desc(), args[DNNL_ARG_DST]);

  // run calculations
  dnnl::matmul(op_prim_desc).execute(stream, args);

  // reorder outputs if necessary
  if (op_prim_desc.dst_desc() != z_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DST], z_user_mem).execute(stream, args[DNNL_ARG_DST], z_user_mem);

  stream.wait();

  if (zR->buffer() != z->buffer()) z->assign(zR);

  if (zR != z) delete zR;
  if (xTR != xT) delete xTR;
  if (xT != x && xT != xTContiguous) delete xT;
  if (yTR != yT) delete yTR;
  if (yT != y && yT != yTContiguous) delete yT;
  delete xTContiguous;
  delete yTContiguous;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(matmul, ENGINE_ONEDNN) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  if (x->isEmpty() || y->isEmpty()) return sd::Status::OK;

  sd::LongType iSize = (sd::LongType)block.getIArguments()->size();
  int transX = iSize > 0 ? INT_ARG(0) : 0;
  int transY = iSize > 1 ? INT_ARG(1) : 0;
  const int transZ = iSize > 2 ? INT_ARG(2) : 0;

  // optional use alpha nad beta
  iSize = (sd::LongType)block.getTArguments()->size();
  float alpha = iSize > 0 ? T_ARG(0) : 1.0;
  float beta = iSize > 1 ? T_ARG(1) : 0.0;

  const sd::LongType xRank = x->rankOf();
  const sd::LongType yRank = y->rankOf();
  const sd::LongType zRank = z->rankOf();

  if (transZ) {
    x = INPUT_VARIABLE(1);
    y = INPUT_VARIABLE(0);
    bool temp = transX;
    transX = !transY;
    transY = !temp;
  }

  const sd::LongType xLastDim = transX ? -2 : -1;
  const sd::LongType yLastDim = transY ? -2 : -1;
  const sd::LongType xLastButOneDim = transX ? -1 : -2;
  const sd::LongType yLastButOneDim = transY ? -1 : -2;

  // ******* input validation ******* //
  REQUIRE_TRUE(xRank > 0 && yRank > 0, 0,
               "MATMUL MKLDNN OP: input arrays must have rank bigger than 0 (should not be scalars), but got instead: "
               "x rank = %i, y rank = %i !",
               xRank, yRank);

  if (xRank == 1 && yRank == 1) {  // dot case, output is scalar (or vector with length = 1)
    REQUIRE_TRUE(x->lengthOf() == y->lengthOf(), 0,
                 "MATMUL MKLDNN OP: since input arrays are vectors they must have the same length, but got x length = "
                 "%i, y length = %i !",
                 x->lengthOf(), y->lengthOf());
  } else if (xRank == 1 && yRank == 2) {  // vector x matrix, i.e. [4] x [4,5] = [5], output is vector
    REQUIRE_TRUE(x->lengthOf() == y->sizeAt(yLastButOneDim), 0,
                 "MATMUL MKLDNN OP: input arrays have inconsistent shapes for vector-matrix product: x %s, y %s !",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());
  } else if (xRank == 2 && yRank == 1) {  // matrix x vector , i.e. [4,5] x [5] = [4], output is vector
    REQUIRE_TRUE(x->sizeAt(xLastDim) == y->lengthOf(), 0,
                 "MATMUL MKLDNN OP: input arrays have inconsistent shapes for matrix-vector product: x %s, y %s !",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());
  } else {
    REQUIRE_TRUE(xRank == yRank && yRank == zRank, 0,
                 "MATMUL MKLDNN OP: input and output arrays must have the same rank, but got instead: x rank = %i, y "
                 "rank = %i, z rank = %i !",
                 xRank, yRank, zRank);
    REQUIRE_TRUE(
        x->sizeAt(xLastDim) == y->sizeAt(yLastButOneDim) && x->sizeAt(xLastButOneDim) == z->sizeAt(-2) &&
            y->sizeAt(yLastDim) == z->sizeAt(-1),
        0, "MATMUL MKLDNN OP: input/output arrays have inconsistent shapes for matrix product: x %s, y %s, z %s !",
        ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
        ShapeUtils::shapeAsString(z).c_str());

    if (xRank > 2)  // outer dims must be the same
      for (int i = 0; i < xRank - 2; ++i)
        REQUIRE_TRUE(
            x->sizeAt(i) == y->sizeAt(i) && y->sizeAt(i) == z->sizeAt(i), 0,
            "MATMUL MKLDNN OP: input/output arrays have inconsistent shapes for matrix product: x %s, y %s, z %s !",
            ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
            ShapeUtils::shapeAsString(z).c_str());
  }
  // ******* end of input validation ******* //

  matmulMKLDNN(x, y, z, transX, transY, alpha, beta);

  return sd::Status::OK;
}
//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(matmul, ENGINE_ONEDNN) {
  if (block.getIArguments()->size() > 3 && INT_ARG(3) != 0) return false;
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  const auto xType = x->dataType();
  const auto yType = y->dataType();
  const auto zType = z->dataType();

  Requirements req("ONEDNN MATMUL OP");

  // Use OneDNN for all supported types and ranks - no size threshold needed
  // OneDNN is well-optimized and competitive with OpenBLAS for all matrix sizes

      req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
      req.expectFalse(makeInfoVariable(y->isEmpty(), IS_EMPTY_MSG_INPUT1), EXPECTED_FALSE);

  // OneDNN matmul requires matching ranks (or vector cases handled below).
  // For rank-mismatched cases like x[batch, M, K] @ y[K, N] (ONNX broadcast),
  // fall through to the generic matmul which reshapes before calling MmulHelper.
  auto xRank = x->rankOf();
  auto yRank = y->rankOf();
  if (xRank > 2 && yRank != xRank) {
    req.expectTrue(makeInfoVariable(false, "ONEDNN MATMUL: rank mismatch x>2, need generic broadcast path"), NO_MSG);
  }
  if (yRank > 2 && xRank != yRank) {
    req.expectTrue(makeInfoVariable(false, "ONEDNN MATMUL: rank mismatch y>2, need generic broadcast path"), NO_MSG);
  }

  // OneDNN matmul supports:
  // - f32 x f32 -> f32
  // - f16 x f16 -> f16 or f32
  // - bf16 x bf16 -> bf16 or f32
  // - int8 x int8 -> int8, int32, or f32
  req.expectTrue(
      makeInfoVariable(
          [xType, yType, zType] {
            bool isFloat32 = (xType == DataType::FLOAT32 && yType == DataType::FLOAT32 && zType == DataType::FLOAT32);

            bool isBFloat16 = false;
            if (xType == DataType::BFLOAT16 && yType == DataType::BFLOAT16 &&
                (zType == DataType::BFLOAT16 || zType == DataType::FLOAT32)) {
#if HAVE_ONEDNN
              dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
              isBFloat16 = (isa >= dnnl_cpu_isa_avx512_core_bf16);
#endif
            }

            bool isFloat16 = false;
            if (xType == DataType::HALF && yType == DataType::HALF &&
                (zType == DataType::HALF || zType == DataType::FLOAT32)) {
#if HAVE_ONEDNN
              dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
              isFloat16 = (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
#endif
            }

            bool isQuantized = ((xType == DataType::UINT8 || xType == DataType::INT8) &&
                     (yType == DataType::UINT8 || yType == DataType::INT8) &&
                     (zType == DataType::UINT8 || zType == DataType::INT8 || zType == DataType::INT32 ||
                      zType == DataType::FLOAT32));

            return isFloat32 || isBFloat16 || isFloat16 || isQuantized;
          },
          TYPECHECK_MSG),
      NO_MSG);

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
