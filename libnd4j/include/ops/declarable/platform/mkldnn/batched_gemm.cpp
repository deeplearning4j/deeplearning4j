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
// OneDNN implementation of batched_gemm operation
// Uses DNNL's native matmul for each batch element
//
// Contract (generic/blas/batched_gemm.cpp + helpers/cpu/batched_gemm.cpp):
//   inputs : alpha, beta (empty, one value, or one value per entry), A_0..A_{b-1}, B_0..B_{b-1}
//   outputs: C_0..C_{b-1}, C_e = alpha_e * op(A_e) op(B_e) + beta_e * C_e, each [M, N]
//   iargs  : transA, transB (0/1)
// Every operand is its LOGICAL [rows, cols] matrix whatever its order (the native CPU helper copies
// a layout it cannot read in place to F order), and C is not read when beta is zero. Here each
// operand is described to oneDNN by its own strides, so C order, F order and views with one unit
// stride run in place; any other layout is declined to the native helper.
// alpha == 0 is declined: native follows reference BLAS and does not form the product then, while
// the alpha post-op would turn a non-finite product into NaN.
//

#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>

#include "mkldnnUtils.h"
#if HAVE_ONEDNN
#include <dnnl.h>
#endif

namespace sd {
namespace ops {
namespace platforms {

namespace {
// one matmul per distinct (alpha, beta, operand layouts); the usual batch shares a single one
struct BatchedGemmPrimitive {
  float alpha;
  float beta;
  dnnl::memory::desc a, b, c;
  dnnl::matmul primitive;
};
}  // namespace

static dnnl::memory::data_type batchedGemmDnnlType(DataType type) {
  switch (type) {
    case DataType::HALF:
      return dnnl::memory::data_type::f16;
    case DataType::BFLOAT16:
      return dnnl::memory::data_type::bf16;
    case DataType::FLOAT32:
      return dnnl::memory::data_type::f32;
    default:
      THROW_EXCEPTION("ONEDNN batched_gemm: only FLOAT32, BFLOAT16 and HALF matrices are admitted");
  }
  return dnnl::memory::data_type::undef;
}

// op(arr) as an oneDNN [rows, cols] descriptor over the array's own strides (a transpose swaps both)
static dnnl::memory::desc batchedGemmOperand(NDArray* arr, bool transposed) {
  const dnnl::memory::dim rows = arr->sizeAt(0), cols = arr->sizeAt(1);
  const dnnl::memory::dim rowStride = arr->strideAt(0), colStride = arr->strideAt(1);
  const auto type = batchedGemmDnnlType(arr->dataType());
  return transposed ? dnnl::memory::desc({cols, rows}, type, {colStride, rowStride})
                    : dnnl::memory::desc({rows, cols}, type, {rowStride, colStride});
}

// row major or column major with a leading dimension: the layouts the GEMM kernels read in place
static bool batchedGemmReadableLayout(NDArray* arr) {
  if (arr->rankOf() != 2) return false;
  const LongType rows = arr->sizeAt(0), cols = arr->sizeAt(1);
  const LongType rowStride = arr->strideAt(0), colStride = arr->strideAt(1);
  if (rowStride <= 0 || colStride <= 0) return false;
  const bool rowMajor = (cols == 1 || colStride == 1) && (rows == 1 || rowStride >= cols);
  const bool columnMajor = (rows == 1 || rowStride == 1) && (cols == 1 || colStride >= rows);
  return rowMajor || columnMajor;
}

static float batchedGemmScalar(NDArray* values, int entry, float defaultValue) {
  if (values->lengthOf() == 0) return defaultValue;
  return values->e<float>(values->lengthOf() == 1 ? 0 : entry);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(batched_gemm, ENGINE_ONEDNN) {
  // the CHECK admitted only valid transposes, shapes, dtypes, layouts and alpha/beta lengths
  const bool transA = INT_ARG(0) == 1;
  const bool transB = INT_ARG(1) == 1;
  const int batchSize = (block.width() - 2) / 2;
  auto alphas = INPUT_VARIABLE(0);
  auto betas = INPUT_VARIABLE(1);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream stream(engine);

  std::vector<BatchedGemmPrimitive> primitives;
  for (int e = 0; e < batchSize; e++) {
    NDArray* a = INPUT_VARIABLE(2 + e);
    NDArray* b = INPUT_VARIABLE(2 + batchSize + e);
    NDArray* c = OUTPUT_VARIABLE(e);
    const float alpha = batchedGemmScalar(alphas, e, 1.f);
    const float beta = batchedGemmScalar(betas, e, 0.f);
    const dnnl::memory::desc aMd = batchedGemmOperand(a, transA);
    const dnnl::memory::desc bMd = batchedGemmOperand(b, transB);
    const dnnl::memory::desc cMd = batchedGemmOperand(c, false);

    int index = -1;
    for (size_t p = 0; p < primitives.size(); p++) {
      const auto& candidate = primitives[p];
      if (candidate.alpha == alpha && candidate.beta == beta && candidate.a == aMd && candidate.b == bMd &&
          candidate.c == cMd) {
        index = static_cast<int>(p);
        break;
      }
    }
    if (index < 0) {
      // dst = alpha * (A.B), then + beta * dst; without the sum post-op the destination is never read
      dnnl::post_ops po;
      if (alpha != 1.f) po.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.f);
      if (beta != 0.f) po.append_sum(beta);
      dnnl::primitive_attr attr;
      attr.set_post_ops(po);
      dnnl::matmul::primitive_desc pd(engine, aMd, bMd, cMd, attr);
      primitives.push_back({alpha, beta, aMd, bMd, cMd, dnnl::matmul(pd)});
      index = static_cast<int>(primitives.size()) - 1;
    }

    std::unordered_map<int, dnnl::memory> args;
    args[DNNL_ARG_SRC] = dnnl::memory(aMd, engine, a->buffer());
    args[DNNL_ARG_WEIGHTS] = dnnl::memory(bMd, engine, b->buffer());
    args[DNNL_ARG_DST] = dnnl::memory(cMd, engine, c->buffer());
    primitives[index].primitive.execute(stream, args);
  }

  stream.wait();
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(batched_gemm, ENGINE_ONEDNN) {
  Requirements req("ONEDNN BATCHED_GEMM OP");
  const int width = static_cast<int>(block.width());
  if (!req.expectTrue(makeInfoVariable(width >= 4 && (width - 2) % 2 == 0, "alpha, beta and two equal matrix lists")) ||
      !req.expectTrue(makeInfoVariable(block.getIArguments()->size() >= 2, "transA and transB arguments")))
    return req;
  const auto transAArg = INT_ARG(0), transBArg = INT_ARG(1);
  if (!req.expectTrue(makeInfoVariable((transAArg == 0 || transAArg == 1) && (transBArg == 0 || transBArg == 1),
                                       "transA and transB are 0 or 1")))
    return req;
  const bool transA = transAArg == 1, transB = transBArg == 1;
  const int batchSize = (width - 2) / 2;

  auto alphas = INPUT_VARIABLE(0);
  auto betas = INPUT_VARIABLE(1);
  const bool scalarCounts = (alphas->lengthOf() <= 1 || alphas->lengthOf() == batchSize) &&
                            (betas->lengthOf() <= 1 || betas->lengthOf() == batchSize);
  if (!req.expectTrue(makeInfoVariable(scalarCounts, "alpha and beta hold one value or one per entry"))) return req;
  bool alphaNonZero = true;
  for (LongType p = 0; p < alphas->lengthOf(); p++)
    if (alphas->e<float>(p) == 0.f) alphaNonZero = false;
  if (!req.expectTrue(makeInfoVariable(alphaNonZero, "alpha is non-zero"))) return req;

  auto firstA = INPUT_VARIABLE(2);
  auto firstB = INPUT_VARIABLE(2 + batchSize);
  const auto type = firstA->dataType();
  bool supportedType = type == DataType::FLOAT32;
#if HAVE_ONEDNN
  if (type == DataType::BFLOAT16) supportedType = dnnl_get_effective_cpu_isa() >= dnnl_cpu_isa_avx512_core_bf16;
  if (type == DataType::HALF) supportedType = dnnl_get_effective_cpu_isa() >= dnnl_cpu_isa_avx512_core_amx_fp16;
#endif
  if (!req.expectTrue(makeInfoVariable(supportedType, TYPE_MSG_INPUT), "Must be FLOAT32, BF16, or FP16") ||
      !req.expectEq(makeInfoVariable(firstA->rankOf(), RANK_MSG_INPUT0), 2) ||
      !req.expectEq(makeInfoVariable(firstB->rankOf(), RANK_MSG_INPUT1), 2))
    return req;

  const LongType M = transA ? firstA->sizeAt(1) : firstA->sizeAt(0);
  const LongType K = transA ? firstA->sizeAt(0) : firstA->sizeAt(1);
  const LongType kB = transB ? firstB->sizeAt(1) : firstB->sizeAt(0);
  const LongType N = transB ? firstB->sizeAt(0) : firstB->sizeAt(1);
  if (!req.expectTrue(makeInfoVariable(M > 0 && N > 0 && K > 0 && K == kB, "non-empty matching M, N, K")))
    return req;

  // every entry has the first entry's shapes and dtype and a layout the matmul reads in place
  bool entriesMatch = true;
  for (int e = 0; e < batchSize && entriesMatch; e++) {
    auto a = INPUT_VARIABLE(2 + e);
    auto b = INPUT_VARIABLE(2 + batchSize + e);
    auto c = OUTPUT_VARIABLE(e);
    entriesMatch = a->isSameShape(firstA) && b->isSameShape(firstB) && a->dataType() == type &&
                   b->dataType() == type && c->dataType() == type && c->rankOf() == 2 && c->sizeAt(0) == M &&
                   c->sizeAt(1) == N && batchedGemmReadableLayout(a) && batchedGemmReadableLayout(b) &&
                   batchedGemmReadableLayout(c);
  }
  req.expectTrue(makeInfoVariable(entriesMatch, "every entry matches the first in shape and dtype, in a GEMM layout"));
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
