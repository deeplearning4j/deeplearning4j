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
// Apple Accelerate framework - batched_gemm via vecLib CBLAS, as CONTRACT_LIST/1 delegation rows
// (ADR-0159 Section 5 G5). The hand PLATFORM_IMPL/CHECK(batched_gemm, ENGINE_ACCELERATE) pair is
// gone: the common core projects the operand-list contraction (RowDispatch.cpp's MATMUL case) and
// AccelerateBatchedGemmPrimitive reads pairs, extents, transposes and the alpha/beta positions from
// kernelspec::decodeContractListRegion(call) -- never an iArg or the input width.
//
// UNVERIFIED on this host: no Apple toolchain. The CBLAS calls are the deleted hand helper's,
// verbatim.
//
// Contract (generic/blas/batched_gemm.cpp + helpers/cpu/batched_gemm.cpp):
//   operands: A_0..A_{p-1}, B_0..B_{p-1}, alpha, beta (alpha/beta empty, one value, or one per pair)
//   results : C_0..C_{p-1}, C_e = alpha_e * op(A_e) op(B_e) + beta_e * 0, each [M, N]
// Every operand is its logical [rows, cols] matrix and, as in reference BLAS, C is not read when
// beta == 0. capability() admits only 'f'-packed operands, which CBLAS reads column-major with
// lda = A.sizeAt(0), ldb = B.sizeAt(0), ldc = M; C is zeroed first when beta != 0 (the native op
// nullifies every output: batched_gemm has no C input).
//

#include <graph/kernelspec/ContractRegion.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/MatmulContract.h>

#include "acceleratePrimitives.h"
#include "accelerateUtils.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {
namespace accelerate {

namespace {

// Whether the double v survives a round trip through float unchanged: the only values cblas_sgemm's float
// alpha/beta carry as native applies them (native scales in promote(AccT, the scalars' dtype), so a DOUBLE
// scalar is applied in DOUBLE). NaN and +-inf narrow to themselves; a finite value outside the float range is
// rejected before any cast, which would be undefined for it.
bool scalarExactInFloat(double v) {
  if (v != v || std::isinf(v)) return true;
  if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) return false;
  return static_cast<double>(static_cast<float>(v)) == v;
}

template <typename T>
void batchedGemmAccelerateT(const kernelspec::ContractListRegion& region, const std::vector<NDArray*>& inputs,
                            const std::vector<NDArray*>& outputs) {
  const int M = static_cast<int>(region.m);
  const int K = static_cast<int>(region.k);
  const int N = static_cast<int>(region.n);
  const CBLAS_TRANSPOSE opA = region.transposeA ? CblasTrans : CblasNoTrans;
  const CBLAS_TRANSPOSE opB = region.transposeB ? CblasTrans : CblasNoTrans;
  NDArray* alphas = inputs[static_cast<size_t>(region.alphaInput)];
  NDArray* betas = inputs[static_cast<size_t>(region.betaInput)];

  for (int p = 0; p < region.pairs; p++) {
    NDArray* aArray = inputs[static_cast<size_t>(region.leftInput(p))];
    NDArray* bArray = inputs[static_cast<size_t>(region.rightInput(p))];
    NDArray* cArray = outputs[static_cast<size_t>(region.output(p))];
    const int lda = static_cast<int>(aArray->sizeAt(0));
    const int ldb = static_cast<int>(bArray->sizeAt(0));
    const int ldc = M;
    // capability() declined every alpha/beta T cannot hold exactly (float matrices), so these conversions
    // change no value
    const T alpha = static_cast<T>(kernelspec::contractListScalar(alphas, p, 1.0));
    const T beta = static_cast<T>(kernelspec::contractListScalar(betas, p, 0.0));
    // batched_gemm has no C input: CBLAS reads C when beta != 0, and it must read native's zero.
    if (beta != static_cast<T>(0)) cArray->nullify();
    const T* a = aArray->bufferAsT<T>();
    const T* b = bArray->bufferAsT<T>();
    T* c = cArray->bufferAsT<T>();
    if constexpr (std::is_same_v<T, float>)
      cblas_sgemm(CblasColMajor, opA, opB, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
    else
      cblas_dgemm(CblasColMajor, opA, opB, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
  }
}

// The CONTRACT_LIST region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::ContractListRegion& batchedGemmRegion(const kernelspec::ResolvedProgramCall& call,
                                                        kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::ContractListRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeContractListRegion(c); });
}

class AccelerateBatchedGemmPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "accelerate.batched_gemm"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::contractListAttributeReads();
  }

  // The deleted PLATFORM_CHECK, decline-for-decline, over the decoded region instead of the op's
  // own inputs: AccelerateFamily::VECTOR matrices sharing one type, every pair [M, K] x [K, N] -> [M, N] after
  // the transposes, every operand 'f'-packed, no output overlapping its pair's operands, extents
  // within CBLAS's int, alpha/beta holding one value or one per pair, and no zero alpha (native
  // forms no product then; Accelerate does not document that it skips it). An empty alpha/beta is
  // the BLAS default 1 / 0 (contractListScalar), which CBLAS takes as a value.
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
    for (int p = 0; p < region.pairs; p++)
      if (kernelspec::contractListScalar(alphas, p, 1.0) == 0.0)
        return "alpha == 0: native forms no product (reference BLAS); Accelerate does not document skipping it";

    // cblas_sgemm takes float alpha/beta: a scalar float cannot hold exactly would be narrowed in run(), where
    // native applies it in its own (wider) type. DOUBLE matrices take double scalars, always exact.
    if (inputs[0]->dataType() == DataType::FLOAT32)
      for (int p = 0; p < region.pairs; p++) {
        if (!scalarExactInFloat(kernelspec::contractListScalar(alphas, p, 1.0)))
          return "an alpha value is not exactly representable in cblas_sgemm's float; native applies it in its own type";
        if (!scalarExactInFloat(kernelspec::contractListScalar(betas, p, 0.0)))
          return "a beta value is not exactly representable in cblas_sgemm's float; native applies it in its own type";
      }

    const DataType type = inputs[0]->dataType();
    if (!accelerateUtils::isAccelerateSupported(type))
      return "Accelerate CBLAS takes " + accelerateUtils::accelerateFamilyTypeNames(accelerateUtils::AccelerateFamily::VECTOR) +
             " matrices";
    constexpr LongType kIntMax = std::numeric_limits<int>::max();
    if (region.m <= 0 || region.n <= 0 || region.k <= 0) return "an extent is empty";
    if (region.m * region.n > kIntMax || region.m * region.k > kIntMax || region.k * region.n > kIntMax)
      return "a matrix does not fit CBLAS's int extents";

    const std::vector<LongType> aShape = region.transposeA ? std::vector<LongType>{region.k, region.m}
                                                           : std::vector<LongType>{region.m, region.k};
    const std::vector<LongType> bShape = region.transposeB ? std::vector<LongType>{region.n, region.k}
                                                           : std::vector<LongType>{region.k, region.n};
    const std::vector<LongType> cShape = {region.m, region.n};
    const auto packedF = [](NDArray* x) { return x->ordering() == 'f' && isPackedLegacyShape(x->shapeInfo()); };
    const auto overlaps = [](NDArray* x, NDArray* y) {
      const auto lo1 = reinterpret_cast<uintptr_t>(x->buffer());
      const auto lo2 = reinterpret_cast<uintptr_t>(y->buffer());
      const auto hi1 = lo1 + static_cast<uintptr_t>(x->lengthOf() * x->sizeOfT());
      const auto hi2 = lo2 + static_cast<uintptr_t>(y->lengthOf() * y->sizeOfT());
      return lo1 < hi2 && lo2 < hi1;
    };
    for (int p = 0; p < region.pairs; p++) {
      NDArray* a = inputs[static_cast<size_t>(region.leftInput(p))];
      NDArray* b = inputs[static_cast<size_t>(region.rightInput(p))];
      NDArray* c = outputs[static_cast<size_t>(region.output(p))];
      if (a == nullptr || b == nullptr || c == nullptr) return "a pair operand is absent";
      if (a->dataType() != type || b->dataType() != type || c->dataType() != type)
        return "every pair's matrices and result share one type";
      if (!a->isSameShape(aShape) || !b->isSameShape(bShape) || !c->isSameShape(cShape))
        return "a pair's matrices do not have the region's [M, K] x [K, N] -> [M, N] shapes";
      if (!packedF(a) || !packedF(b) || !packedF(c)) return "CBLAS column-major reads need 'f'-packed operands";
      if (overlaps(c, a) || overlaps(c, b)) return "an output overlaps its pair's operands";
    }
    return "";
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::ContractListRegion& region = batchedGemmRegion(call, state);
    if (!region.ok()) THROW_EXCEPTION(("Accelerate batched_gemm: " + region.reason).c_str());
    if (inputs[0]->dataType() == DataType::FLOAT32)
      batchedGemmAccelerateT<float>(region, inputs, outputs);
    else
      batchedGemmAccelerateT<double>(region, inputs, outputs);
    return Status::OK;
  }
};

AccelerateBatchedGemmPrimitive& batchedGemmPrimitive() {
  static AccelerateBatchedGemmPrimitive primitive;
  return primitive;
}

}  // namespace

std::vector<kernelspec::DelegatedOp> accelerateBatchedGemmRows() {
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : accelerateUtils::accelerateFamilyStorage(accelerateUtils::AccelerateFamily::VECTOR))
    rows.push_back(kernelspec::delegate(
        kernelspec::contractListMapping("accelerate.matmul", "MatMulList", 1, storage,
                                        kernelspec::matmulGemmAccumulator(storage, storage, storage)),
        batchedGemmPrimitive()));
  return rows;
}

}  // namespace accelerate
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
