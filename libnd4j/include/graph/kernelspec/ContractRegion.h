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

#ifndef LIBND4J_KERNELSPEC_CONTRACTREGION_H
#define LIBND4J_KERNELSPEC_CONTRACTREGION_H

#include <array/NDArray.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// The CONTRACT/1 mapping an eager delegation vendor's GEMM implements for the
// region dispatchProgramMetadata's MATMUL case projects (a bare contraction:
// two operands, one result, the row's own storage at both boundaries, `compute`
// accumulation). This is the eager counterpart of denseContractMapping, which
// matches the graph lanes' canonical presentation (resolveContractRegions:
// left_storage / right_storage / initial); the eager region carries transpose,
// parameters, rounding, axes, extent, the per-role addresses and the operand
// descriptors instead, and every one of them is consumed here.
//
// `transposes` false pins transpose = {0, 0}; true passes the flags through for
// a vendor that presents a transposed operand (DelegationBackend.h's
// transposedLastTwo adapter turns it into a strided view). The contract tuple
// offered is native's own (association TILED_DOT, NATIVE_DOT rounding, result
// in storage, STORAGE_ROUND narrowing when storage != compute); a vendor GEMM is
// held to MatmulContractionBound, not bit-exactness (ADR-0155 Section 8).
ProgramApiMapping eagerContractMapping(const char* api, const char* entry, int revision, DataType storage,
                                       DataType compute, bool transposes,
                                       std::vector<ProgramAttributeMap> abiAttributes = {});

// The same mapping for a mixed-storage contraction: `left` x `right` operands
// accumulated in `compute`, stored as `result` (e.g. BFLOAT16 x BFLOAT16 ->
// FLOAT32, INT8 x INT8 -> FLOAT32). The contract tuple is native's own for that
// combination (helpers/matmul.h mixedGemmComputeType: FLOAT32 compute whenever
// any boundary is floating, an integer accumulator otherwise); a vendor offers
// a combination only where it computes in that same `compute`. storage_type is
// the result's storage.
ProgramApiMapping eagerContractMapping(const char* api, const char* entry, int revision, DataType left,
                                       DataType right, DataType result, DataType compute, bool transposes,
                                       std::vector<ProgramAttributeMap> abiAttributes = {});

// The CONTRACT_EPILOGUE/1 mappings a fused vendor GEMM (oneDNN post-ops, ACL
// NEFullyConnectedLayer, cuBLASLt epilogues, MPS) implements for the region
// dispatchProgramMetadata's MATMUL case projects when the contraction's
// epilogue is exactly one EpilogueFamily (xw_plus_b's bias, matmul + bias +
// activation, alpha/beta LINEAR). One mapping per accepted family, all on the
// same `entry`: epilogue_family is an equality constraint, and a BIAS* family
// binds the bias as API operand 2 (input_storage_2 pinned to `storage`). The
// contraction half is eagerContractMapping's, verbatim. epilogue_linear /
// epilogue_activation / epilogue_parameters / epilogue_numerics /
// epilogue_pick / epilogue_residual pass through for the vendor primitive's
// capability check and build (a vendor that cannot express a residual or a
// clamp tie rule rejects it there, from the central attribute, not from the
// op). A family is accepted only if the vendor fuses it; the vendor's
// DelegatedOp bindings cover operands 0/1 and leave the bias unadapted.
std::vector<ProgramApiMapping> eagerContractEpilogueMappings(const char* api, const char* entry, int revision,
                                                             DataType storage, DataType compute, bool transposes,
                                                             const std::vector<EpilogueFamily>& families,
                                                             std::vector<ProgramAttributeMap> abiAttributes = {});

// The same mappings for every family `profile` (the vendor's declared
// EpilogueConsumerProfile, also DelegatedOp::epilogue) fuses at `storage`: BIAS when it applies a bias, each
// declared activation alone and after the bias, LINEAR when it applies after
// alpha/beta. Empty when `storage` is not one of the profile's. The vendor
// declares what it fuses once, in the profile; per-call admission (parameters,
// pick rules, numerics) still runs against the same profile.
std::vector<ProgramApiMapping> eagerContractEpilogueMappings(const char* api, const char* entry, int revision,
                                                             DataType storage, DataType compute, bool transposes,
                                                             const EpilogueConsumerProfile& profile,
                                                             std::vector<ProgramAttributeMap> abiAttributes = {});

// The inverse of EpilogueContracts.h's epilogueProgramAttributes over a
// resolved CONTRACT_EPILOGUE/1 call: false when the call carries no
// epilogue_family (a bare contraction), else the region's own descriptor.
// Throws when an epilogue attribute is missing or short, or when the decoded
// descriptor's family disagrees with epilogue_family -- the mapping projected
// an incomplete or inconsistent epilogue.
bool decodeContractEpilogue(const ResolvedProgramCall& call, EpilogueDescriptor& descriptor);

// ── CONTRACT_LIST/1 (ADR-0159 Section 5 G5) ─────────────────────────────────────
// The CONTRACT region whose batch is an operand LIST rather than a strided batch axis:
// MatmulArgSpec::operandLists rows (batched_gemm: [alpha, beta, A_0..A_{p-1}, B_0..B_{p-1}],
// one output per pair). Each pair p is one bare [M, K] x [K, N] contraction of its own two
// arrays into output p -- the same ContractSignature tuple CONTRACT/1 states, offered once for
// every pair -- scaled by that pair's alpha and finished with beta * C over an implicit zero C
// (generic/blas/batched_gemm.cpp nullifies every output). Every operand is its LOGICAL
// [rows, cols] matrix whatever its strides (helpers/cpu/batched_gemm.cpp copies a layout it
// cannot read in place), so a vendor reads each operand's own strides from the call's operand
// descriptors (ResolvedProgramCall::operands / NDArray strides) or declines that layout.
//
// dispatchProgramMetadata's MATMUL case projects it (RowDispatch.cpp). The region binds, in
// order: the p left operands, the p right operands, then alpha and beta (variadic on both
// sides -- the pair count varies per call). Attributes:
//   transpose        {transposeA, transposeB} (0/1), applied to every pair;
//   extent           {pairs, M, K, N}: the batch count and every pair's logical extents;
//   contract_list    {pairs, alpha position, beta position} in the call's operand order;
//   contraction_order the contract's association (constrained TILED_DOT below);
//   value_baked_inputs {alpha, beta}: their HOST values are read (an empty array is the BLAS
//                    default 1 / 0, one value applies to every pair, else one per pair), so the
//                    shared value-baked gates admit the call (host-current; stable under a capture
//                    whose replay never re-runs host code, via value_stable_inputs).
// A CONTRACT_LIST/1 region never claims a downstream epilogue chain (it has p results), unlike
// CONTRACT/1.
ProgramApiMapping contractListMapping(const char* api, const char* entry, int revision, DataType storage,
                                      DataType compute);

// The attributes decodeContractListRegion reads through the throwing accessors: every
// CONTRACT_LIST/1 VendorPrimitive returns this from attributeReads(), the same list
// contractListMapping passes through (the registration audit checks both sides agree).
const std::vector<const char*>& contractListAttributeReads();

struct ContractListRegion {
  std::string reason;
  bool ok() const { return reason.empty(); }
  int pairs = 0;
  LongType m = 0, k = 0, n = 0;
  bool transposeA = false, transposeB = false;
  // Positions in the call's operand order (ResolvedProgramCall::inputs / the vendor's `inputs`).
  int alphaInput = -1, betaInput = -1;
  int leftInput(int pair) const { return pair; }
  int rightInput(int pair) const { return pairs + pair; }
  int output(int pair) const { return pair; }
};

// The one shared decode every CONTRACT_LIST/1 primitive calls (decodeWindowRegion's shape): a
// non-empty `reason` means the call does not state a complete operand-list region.
ContractListRegion decodeContractListRegion(const ResolvedProgramCall& call);

// Pair `pair`'s alpha (defaultValue 1) or beta (defaultValue 0), read from the host exactly as
// helpers/cpu/batched_gemm.cpp's gemmScalars reads it: an empty array is the default, one value
// applies to every pair, otherwise the pair's own value. The caller has already admitted the
// array through the value-baked gates and contractListScalarsReason.
double contractListScalar(NDArray* values, int pair, double defaultValue);
// Non-empty when `values` holds a count native rejects (neither 0, 1 nor `pairs`), or is not a
// host-readable numeric array.
std::string contractListScalarsReason(NDArray* values, int pairs, const char* name);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONTRACTREGION_H
