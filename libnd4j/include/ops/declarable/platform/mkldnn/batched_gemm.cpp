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
// oneDNN CONTRACT_LIST/1 vendor primitive: batched_gemm through dnnl::matmul, one primitive per
// distinct (alpha, beta, operand layouts), registered by onednnOps.cpp (ADR-0159 Section 5 G5). The
// hand PLATFORM_IMPL/CHECK(batched_gemm, ENGINE_ONEDNN) pair this file used to hold is gone: the
// common core projects the operand-list contraction (RowDispatch.cpp's MATMUL case) and the
// primitive reads pairs, extents, transposes and the alpha/beta positions from
// kernelspec::decodeContractListRegion(call) -- never an iArg or the input width.
//
// Contract (generic/blas/batched_gemm.cpp + helpers/cpu/batched_gemm.cpp):
//   operands: A_0..A_{p-1}, B_0..B_{p-1}, alpha, beta (alpha/beta empty, one value, or one per pair)
//   results : C_0..C_{p-1}, C_e = alpha_e * op(A_e) op(B_e) + beta_e * 0, each [M, N]
// Every operand is its LOGICAL [rows, cols] matrix whatever its order (the native CPU helper copies
// a layout it cannot read in place to F order). Each operand is described to oneDNN by its own
// strides, so C order, F order and views with one unit stride run in place; any other layout is
// declined. A pair whose alpha == 0 never reaches dnnl::matmul: native follows reference BLAS and
// does not form the product then, and since batched_gemm has no C input (each output's C is an
// implicit zero), alpha_e == 0 makes C_e == 0 * anything + beta_e * 0 == 0 exactly, with no read of
// A_e/B_e and so no risk of a non-finite product turning into NaN under the alpha post-op. run()
// writes that pair's output directly (nullify) and skips building a primitive for it; capability()
// admits alpha == 0 rather than declining the whole call.
//

#include <graph/kernelspec/ContractRegion.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <helpers/MKLDNNStream.h>

#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "mkldnnUtils.h"
#include "onednnPrimitives.h"
#if HAVE_ONEDNN
#include <dnnl.h>
#endif

namespace sd {
namespace ops {
namespace platforms {

namespace {

// one matmul per distinct (alpha, beta, operand layouts); the usual batch shares a single one
struct BatchedGemmEntry {
  float alpha;
  float beta;
  dnnl::memory::desc a, b, c;
  dnnl::matmul primitive;
};

// op(arr) as an oneDNN [rows, cols] descriptor over the array's own strides (a transpose swaps both)
dnnl::memory::desc batchedGemmOperand(NDArray* arr, bool transposed) {
  const dnnl::memory::dim rows = arr->sizeAt(0), cols = arr->sizeAt(1);
  const dnnl::memory::dim rowStride = arr->strideAt(0), colStride = arr->strideAt(1);
  const auto type = onednnUtils::storageType(arr->dataType());
  return transposed ? dnnl::memory::desc({cols, rows}, type, {colStride, rowStride})
                    : dnnl::memory::desc({rows, cols}, type, {rowStride, colStride});
}

// Whether the double v survives a round trip through float unchanged: the only values oneDNN's float
// alpha (eltwise_linear) and beta (sum scale) attributes carry as native applies them. NaN and +-inf narrow
// to themselves; a finite value outside the float range is rejected before any cast (which would be
// undefined for it), and a finite value below the float range or between two floats is not exact.
bool batchedGemmScalarExactInFloat(double v) {
  if (v != v || std::isinf(v)) return true;
  if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) return false;
  return static_cast<double>(static_cast<float>(v)) == v;
}

// The float attribute for a scalar capability() already proved exact; reaching run() with another value
// is a broken contract, never a value to narrow.
float batchedGemmFloatScalar(double v) {
  if (!batchedGemmScalarExactInFloat(v))
    THROW_EXCEPTION("oneDNN batched_gemm: an alpha/beta value is not exactly representable in float; capability() must have declined it");
  return static_cast<float>(v);
}

// row major or column major with a leading dimension: the layouts the GEMM kernels read in place
bool batchedGemmReadableLayout(NDArray* arr) {
  if (arr->rankOf() != 2) return false;
  const LongType rows = arr->sizeAt(0), cols = arr->sizeAt(1);
  const LongType rowStride = arr->strideAt(0), colStride = arr->strideAt(1);
  if (rowStride <= 0 || colStride <= 0) return false;
  const bool rowMajor = (cols == 1 || colStride == 1) && (rows == 1 || rowStride >= cols);
  const bool columnMajor = (rows == 1 || rowStride == 1) && (cols == 1 || colStride >= rows);
  return rowMajor || columnMajor;
}

// The contract-list region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::ContractListRegion& batchedGemmRegion(const kernelspec::ResolvedProgramCall& call,
                                                        kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::ContractListRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeContractListRegion(c); });
}

class OneDnnBatchedGemmPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDnnBatchedGemm"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::contractListAttributeReads();
  }

  // Admits only what run() computes exactly like the native helper: every pair's matrices of the
  // registered storage type (FLOAT32, or HALF/BFLOAT16 where the ISA computes them -- the rows are
  // registered only then), rank 2, logically [M, K] x [K, N] -> [M, N] after the transposes, in a
  // layout the matmul reads in place; alpha/beta holding one value or one per pair. A pair whose
  // alpha == 0 is admitted (run() writes that pair's output as zero directly, see the file header).
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::ContractListRegion& region = batchedGemmRegion(call, state);
    if (!region.ok()) return region.reason;
    if (inputs.size() != static_cast<size_t>(2 * region.pairs + 2) ||
        outputs.size() != static_cast<size_t>(region.pairs))
      return "the operand-list call binds another operand count";
    NDArray* alphas = inputs[static_cast<size_t>(region.alphaInput)];
    NDArray* betas = inputs[static_cast<size_t>(region.betaInput)];
    std::string reason = kernelspec::contractListScalarsReason(alphas, region.pairs, "alpha");
    if (reason.empty()) reason = kernelspec::contractListScalarsReason(betas, region.pairs, "beta");
    if (!reason.empty()) return reason;
    // oneDNN reads alpha and beta as float attributes. Native applies them in promote(AccT, their own
    // dtype), so a DOUBLE scalar that float cannot hold exactly (out of range, below the subnormal range, or
    // between two floats) would be narrowed here and disagree with native: decline it. The values are the
    // host values the value-baked gates already admit (ContractRegion.h value_baked_inputs).
    NDArray::preparePrimaryUse({}, {alphas, betas});
    std::string scalarReason;
    for (int p = 0; p < region.pairs && scalarReason.empty(); ++p) {
      if (!batchedGemmScalarExactInFloat(kernelspec::contractListScalar(alphas, p, 1.0)))
        scalarReason = "an alpha value is not exactly representable in oneDNN's float attribute; native applies it in its own type";
      else if (!batchedGemmScalarExactInFloat(kernelspec::contractListScalar(betas, p, 0.0)))
        scalarReason = "a beta value is not exactly representable in oneDNN's float attribute; native applies it in its own type";
    }
    NDArray::registerPrimaryUse({}, {alphas, betas});
    if (!scalarReason.empty()) return scalarReason;
    if (!(region.m > 0 && region.k > 0 && region.n > 0)) return "an extent is empty";

    const DataType type = inputs[0]->dataType();
    if (!kernelspec::oneDnnIsaComputes(type, kernelspec::OneDnnTypeCheck::DATA_TYPE))
      return "this host's oneDNN ISA does not compute the matrices' type";
    const std::vector<LongType> aShape = region.transposeA ? std::vector<LongType>{region.k, region.m}
                                                           : std::vector<LongType>{region.m, region.k};
    const std::vector<LongType> bShape = region.transposeB ? std::vector<LongType>{region.n, region.k}
                                                           : std::vector<LongType>{region.k, region.n};
    const std::vector<LongType> cShape = {region.m, region.n};
    for (int p = 0; p < region.pairs; ++p) {
      NDArray* a = inputs[static_cast<size_t>(region.leftInput(p))];
      NDArray* b = inputs[static_cast<size_t>(region.rightInput(p))];
      NDArray* c = outputs[static_cast<size_t>(region.output(p))];
      if (a == nullptr || b == nullptr || c == nullptr) return "a pair operand is absent";
      if (a->dataType() != type || b->dataType() != type || c->dataType() != type)
        return "every pair's matrices and result share one type";
      if (!a->isSameShape(aShape) || !b->isSameShape(bShape) || !c->isSameShape(cShape))
        return "a pair's matrices do not have the region's [M, K] x [K, N] -> [M, N] shapes";
      if (!batchedGemmReadableLayout(a) || !batchedGemmReadableLayout(b) || !batchedGemmReadableLayout(c))
        return "a pair operand is neither row- nor column-major with a leading dimension";
    }
    return "";
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::ContractListRegion& region = batchedGemmRegion(call, state);
    if (!region.ok()) THROW_EXCEPTION(("oneDNN batched_gemm: " + region.reason).c_str());
    NDArray* alphas = inputs[static_cast<size_t>(region.alphaInput)];
    NDArray* betas = inputs[static_cast<size_t>(region.betaInput)];

    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    // One stream per thread per engine, owned centrally (ADR-0155 Section 5).
    dnnl::stream& stream = onednnUtils::threadStream();

    std::vector<BatchedGemmEntry> entries;
    for (int p = 0; p < region.pairs; ++p) {
      NDArray* a = inputs[static_cast<size_t>(region.leftInput(p))];
      NDArray* b = inputs[static_cast<size_t>(region.rightInput(p))];
      NDArray* c = outputs[static_cast<size_t>(region.output(p))];
      // capability() declined every alpha/beta float cannot hold exactly, so these conversions change no value
      const float alpha = batchedGemmFloatScalar(kernelspec::contractListScalar(alphas, p, 1.0));
      const float beta = batchedGemmFloatScalar(kernelspec::contractListScalar(betas, p, 0.0));
      // alpha == 0 forms no product (reference BLAS); with no C input every output's C is an
      // implicit zero, so C_e == 0 regardless of beta. Writing it directly here never reads a/b,
      // so a non-finite a/b can never turn into NaN through the (unused) alpha post-op.
      if (alpha == 0.f) {
        c->nullify();
        continue;
      }
      const dnnl::memory::desc aMd = batchedGemmOperand(a, region.transposeA);
      const dnnl::memory::desc bMd = batchedGemmOperand(b, region.transposeB);
      const dnnl::memory::desc cMd = batchedGemmOperand(c, false);

      int index = -1;
      for (size_t e = 0; e < entries.size(); e++) {
        const auto& candidate = entries[e];
        if (candidate.alpha == alpha && candidate.beta == beta && candidate.a == aMd && candidate.b == bMd &&
            candidate.c == cMd) {
          index = static_cast<int>(e);
          break;
        }
      }
      if (index < 0) {
        // dst = alpha * (A.B), then + beta * dst; without the sum post-op the destination is never read
        dnnl::post_ops po;
        if (alpha != 1.f) po.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.f);
        if (beta != 0.f) po.append_sum(beta);
        dnnl::primitive_attr attr = kernelspec::oneDnnStrictAttr();
        attr.set_post_ops(po);
        dnnl::matmul::primitive_desc pd(engine, aMd, bMd, cMd, attr);
        entries.push_back({alpha, beta, aMd, bMd, cMd, dnnl::matmul(pd)});
        index = static_cast<int>(entries.size()) - 1;
      }

      // batched_gemm has no C input: each output is an implicit zero C (the native op nullifies every
      // output). The sum post-op above only reads the destination when beta != 0, so zero it first --
      // otherwise a freshly allocated output buffer's contents would be read as the prior C.
      if (beta != 0.f) c->nullify();

      std::unordered_map<int, dnnl::memory> args;
      args[DNNL_ARG_SRC] = dnnl::memory(aMd, engine, a->buffer());
      args[DNNL_ARG_WEIGHTS] = dnnl::memory(bMd, engine, b->buffer());
      args[DNNL_ARG_DST] = dnnl::memory(cMd, engine, c->buffer());
      entries[static_cast<size_t>(index)].primitive.execute(stream, args);
    }

    stream.wait();
    return Status::OK;
  }
};

}  // namespace

kernelspec::VendorPrimitive& oneDnnBatchedGemmPrimitive() {
  static OneDnnBatchedGemmPrimitive primitive;
  return primitive;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
