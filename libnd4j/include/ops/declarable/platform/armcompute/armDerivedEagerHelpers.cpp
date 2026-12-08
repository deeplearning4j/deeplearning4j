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
// ADR-0155 Section 4, "Lane-backed vendors", under ADR-0184: ACL is a DELEGATION lane -- the vendor op list of
// AclLaneMetadata.h's SD_ACL_EXPR_TRANSLATIONS / SD_ACL_TENSOR_TRANSLATIONS plus the central translation of a call
// onto it (AclKernelExprLane.cpp's emitAclKernelExprSlot) -- and its eager helpers are that same lane reached from
// the eager dispatch (armKernelExprUsable / runArmKernelExpr, armcomputeUtils.cpp). This file is MlirEagerHelper /
// MlirEagerLegacyHelper / registerDerivedMlirHelpers (platform/mlir/mlirUtils.cpp) generalized onto that lane for
// ACL: `eagerRowsAdmittedOnLane(kEngineAcl, device, families)` enumerates every row the sealed lane admits, and one
// AclEagerHelper / AclEagerLegacyHelper is registered per row -- UNLESS an earlier helper already claimed that
// (hash, engine) / (family, opNum, engine) (OpRegistrator::registerHelper / registerHelperLegacy throws on a
// duplicate). The acl.* VendorPrimitive rows of aclOps.cpp (over the primitive classes of aclPrimitives.cpp,
// aclLayoutPrimitives.cpp and aclResamplePrimitives.cpp) register first, because their provider runs in an earlier
// phase than this LANE_COVERAGE one; a row they carry is recorded in aclDerivedEagerSkippedRows and left to them. No
// hand-written PLATFORM_IMPL / PLATFORM_TRANSFORM_*_IMPL helper remains in this directory: every ENGINE_ARM helper
// is one of those two kinds.
//
// A helper runs a call as the lane's one translation: each primitive is one function the list names, and a body that
// reaches a primitive the list has no vendor op for (a REJECT, or a composite whose composition reaches one) is
// declined at admission, with the vendor's reason, and the dispatcher runs the native op. The lane runs no native
// region and supplies no native kernel.
//
// Profitability exclusions (ADR-0155 Section 1's "exclusion... keyed by
// central vocabulary", the same shape as oneDNN's REDUCE MAX/MIN exclusion,
// mkldnn/reductions.cpp), decided once per row at provider
// registration from the row's own KernelSpec body and the registered ACL
// lane's own translation answers -- never an op name. The lane evaluates a
// body as a chain of arm_compute::IFunctions, one pass per primitive;
// native evaluates the same body in one fused pass. So:
//   - a body reaching a primitive the lane does not translate is excluded:
//     the lane cannot run it, so the row would decline on every call;
//   - a body over a single tensor is excluded: native already runs it at
//     bandwidth, and ACL pays its per-call setup plus at least one pass per
//     primitive. armcomputeUtils.h's "Typed legacy transforms" comment
//     records exactly this for
//     Abs, Neg, Sqrt, RSqrt, Floor, Rint and Reciprocal (RSqrt and
//     Reciprocal have no ExprOp of their own, so the rule is the body's
//     shape, not a per-ExprOp list).
// A body over two or more tensors that the lane translates end to end is
// outside both rules and is left to the central admission.
//

#include "armcomputeUtils.h"

#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RowDispatch.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/PlatformHelperLegacy.h>
#include <ops/declarable/PlatformHelperProviders.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN
namespace {

// The legacy families OpRegistrator has a dispatch hook for
// (tryInvokeHelperLegacy / tryInvokeHelperLegacyReduce3): the hook is
// backend-agnostic (keyed by family/opNum/engine, OpRegistrator.cpp), so the
// same families apply to ACL. Read from the one shared table
// (PlatformHelperLegacy.h's hookedLegacyFamilies/hookedLegacyFamilyCodes)
// platform/mlir/mlirUtils.cpp also reads, instead of a second hand-copied
// list that only a comment kept in sync with it.

// The file header's two profitability rules over `row`'s own KernelSpec body
// and `lane`'s translation answers. A bodyless row (REDUCE/WINDOW/LAYOUT/
// CONTRACT kinds) is left entirely to the central admission
// armKernelExprUsable runs. A BOUNDED_LOOP node is never translated by this
// lane (REJECT in SD_ACL_EXPR_TRANSLATIONS), so its nested body needs no walk.
bool rowExcludedFromAclDerivedEager(const kernelspec::EagerLaneRow& row, const kernelspec::RegisteredLaneTables& lane) {
  if (row.row == nullptr) return false;
  if (!row.row->hasBody) {
    // ADR-0184: bodyless NORMALIZATION rows not already claimed by acl.norm/acl.lrn
    // (layer_norm, l2_normalize) expand to multi-pass chains of ACL functions rather
    // than one vendor primitive and must stay native.
    return row.row->category == kernelspec::KernelCategory::NORMALIZATION;
  }
  int32_t tensorInput = -1;
  bool singleTensor = true;
  for (const auto& node : row.row->body.nodes()) {
    const kernelspec::PrimitiveTranslation translation = lane.exprPrimitive(lane.accessor, node.op);
    if (translation == kernelspec::PrimitiveTranslation::NOT_TRANSLATED ||
        translation == kernelspec::PrimitiveTranslation::SUPPLIED)
      return true;
    if (node.op != kernelspec::ExprOp::INPUT) continue;
    if (tensorInput >= 0 && node.index != tensorInput) singleTensor = false;
    tensorInput = node.index;
  }
  return singleTensor && tensorInput >= 0;
}

// Rows/tuples excluded above (aclDerivedEagerExcludedRows' backing storage).
std::vector<kernelspec::EagerLaneRow>& aclDerivedEagerExcludedRowsStorage() {
  static std::vector<kernelspec::EagerLaneRow> excluded;
  return excluded;
}

// Rows/tuples this provider found already claimed by an earlier-registered
// acl.* helper (aclDerivedEagerSkippedRows' backing storage). Populated only from
// registerDerivedAclHelpers, which runs at most once per process (guarded by
// runDeferredHelperProviders' own pending-queue consumption).
std::vector<kernelspec::EagerLaneRow>& aclDerivedEagerSkippedRowsStorage() {
  static std::vector<kernelspec::EagerLaneRow> skipped;
  return skipped;
}

// One ENGINE_ARM helper per canonical row the ACL kernel-expr lane admits
// that no earlier helper already claims. armKernelExprUsable /
// runArmKernelExpr already run the full central admission stack (identity,
// region, mapping, operand, capability -- ADR-0155 Section 3 steps 1-5) for
// output 0; ArmBoundExpr::bind (armcomputeUtils.cpp) resolves every other
// output itself from the live Context.
class AclEagerHelper final : public PlatformHelper {
  kernelspec::EagerIdentity _identity;

 public:
  explicit AclEagerHelper(const kernelspec::EagerLaneRow& row)
      : PlatformHelper(row.opName.c_str(), samediff::ENGINE_ARM), _identity(kernelspec::eagerOpIdentity(row.opHash)) {
    // Keyed by the descriptor hash the op dispatches under (identical to the
    // name hash PlatformHelper's own constructor just computed, for every op
    // registered by name).
    _hash = row.opHash;
    // NEVER throw here. This constructor runs synchronously inside
    // registerDerivedAclHelpers, itself called from a deferred provider
    // (PlatformHelperProviders.h): a throw mid-walk sets
    // runDeferredHelperProviders' sticky failure, which then poisons EVERY
    // later helper lookup in the process (every op, every engine), not just
    // this row. An unresolved identity instead leaves _identity.rejection
    // non-empty, and isUsable() below declines every call for it: the
    // dispatcher runs the native op, never a thrown defect.
  }

  bool isUsable(graph::Context& block) override {
    if (!_identity.rejection.empty()) return false;
    // An eager helper replaces the WHOLE op; it must write every declared
    // output. ArmBoundExpr::bind resolves outputs 1..N-1 from the live
    // Context for the central dispatch's own operand count, but
    // emitAclKernelExprSlot evaluates one ExprGraph root into one tensor, so
    // a row with more than one declared output cannot be fully written by
    // this helper. Decline rather than let invokeHelper's
    // "result.size() != outputs.size()" check turn into a thrown
    // mid-dispatch failure after some other candidate was already passed
    // over in this helper's favor.
    if (_identity.op == nullptr || _identity.op->getOpDescriptor() == nullptr ||
        _identity.op->getOpDescriptor()->getNumberOfOutputs() != 1)
      return false;
    NDArray* output = getZ(block, 0);
    if (output == nullptr) return false;
    return armKernelExprUsable(block, _hash, output);
  }

  Status invokeHelper(graph::Context& block) override {
    NDArray* output = getZ(block, 0);
    if (output == nullptr)
      throw std::runtime_error("ACL derived eager invocation lost its admitted output: " + _identity.opName);
    return runArmKernelExpr(block, _hash, output);
  }
};

// One ENGINE_ARM legacy helper per native legacy tuple of a hooked family
// whose row the lane admits and no earlier helper already claims. The hook's
// Context carries the operand(s) as input(s) and output 0, exactly as the
// canonical helper above.
// The ACL kernel-expr lane stages each operand from its shape alone (runArmKernelExpr), so an element-wise legacy
// call is admitted the way OpRegistrator::tryInvokeHelperLegacy used to admit every one before it began offering
// order-differing packed operands and the exact in-place alias to the helpers: x and z of one order, their buffers
// disjoint (the hook already proved both packed and one shape).
static bool aclLegacyOperandsSameOrderDisjoint(NDArray* x, NDArray* z) {
  if (x == nullptr || z == nullptr || x->ordering() != z->ordering()) return false;
  const LongType bytes = x->lengthOf() * std::max(x->sizeOfT(), z->sizeOfT());
  return !legacyBuffersOverlap(x->buffer(), z->buffer(), bytes) &&
         !legacyBuffersOverlap(x->specialBuffer(), z->specialBuffer(), bytes);
}

class AclEagerLegacyHelper final : public PlatformHelperLegacy {
  kernelspec::EagerIdentity _identity;

 public:
  AclEagerLegacyHelper(const std::string& name, LegacyOpFamily family, const kernelspec::EagerLaneRow& row)
      : PlatformHelperLegacy(name.c_str(), family, row.legacyOpNum, samediff::ENGINE_ARM),
        _identity(kernelspec::eagerLegacyIdentity(row.legacyFamily, row.legacyOpNum)) {
    // NEVER throw here -- same reasoning as AclEagerHelper's constructor
    // above: this runs inside the deferred provider's own registration walk,
    // and a throw here would poison every later helper lookup in the
    // process, not just this tuple. isUsable() below declines instead.
  }

  bool isUsable(graph::Context& block) override {
    if (!_identity.rejection.empty()) return false;
    // Every hooked legacy family (TRANSFORM_SAME/FLOAT/STRICT, REDUCE3) is
    // structurally single-output (NativeOpExecutioner's tryInvokeHelperLegacy
    // / tryInvokeHelperLegacyReduce3 hooks take exactly one hZ pointer), so
    // the multi-output guard AclEagerHelper::isUsable applies does not need
    // repeating here.
    NDArray* output = getZ(block, 0);
    if (output == nullptr) return false;
    if (getEntry().family != LegacyOpFamily::REDUCE3 && !aclLegacyOperandsSameOrderDisjoint(block.array(0), output))
      return false;
    // hash() is this helper's own name-derived diagnostic hash (PlatformHelper's
    // ctor, HashHelper::getLongHash on the diagnostic name below):
    // ArmBoundExpr::bind never resolves a DeclarableOp from it once
    // legacyFamily is set (the legacy tuple's identity comes from
    // legacyFamily/legacyOpNum, not this value).
    return armKernelExprUsable(block, hash(), output, _identity.legacyFamily, _identity.legacyOpNum);
  }

  Status invokeHelper(graph::Context& block) override {
    NDArray* output = getZ(block, 0);
    if (output == nullptr)
      throw std::runtime_error("ACL derived eager legacy invocation lost its admitted output: " + _identity.opName);
    return runArmKernelExpr(block, hash(), output, _identity.legacyFamily, _identity.legacyOpNum);
  }
};

// The deferred provider: enumerate the central rows the ACL kernel-expr lane
// admits on the host ACL device profile, and register one helper per row
// not already claimed by an earlier-registered acl.* helper.
void registerDerivedAclHelpers() {
  kernelspec::DeviceProfile device;
  // Ordinal 0: AclGraphBackend.cpp registers its one ACL/NEON device profile
  // at ordinal 0 (buildAclDeviceProfile's own comment: "the host has exactly
  // one ACL/NEON device"), the same concrete ordinal
  // platform/mlir/mlirUtils.cpp's registerDerivedMlirHelpers resolves for its
  // own single host device, rather than ordinal -1 ("auto", resolved per call
  // by the eager helpers above through AffinityManager::currentDeviceId()).
  const std::string missing = kernelspec::findDeviceProfile(kernelspec::kEngineAcl, 0, device);
  if (!missing.empty()) THROW_EXCEPTION(("ACL eager helper registration: " + missing).c_str());
  // AclKernelExprLane.cpp registers the real lane in every build this file
  // compiles in, so a missing table is a build defect, like the profile above.
  kernelspec::RegisteredLaneTables lane;
  if (!kernelspec::findLaneTables(kernelspec::kEngineAcl, lane) || lane.exprPrimitive == nullptr)
    THROW_EXCEPTION("ACL eager helper registration: the ACL lane tables are not registered");

  const std::vector<int> families = hookedLegacyFamilyCodes();
  size_t hookedCount = 0;
  const HookedLegacyFamily* hookedFamilies = hookedLegacyFamilies(hookedCount);
  auto& registrator = OpRegistrator::getInstance();
  auto& skipped = aclDerivedEagerSkippedRowsStorage();
  auto& excluded = aclDerivedEagerExcludedRowsStorage();
  for (const auto& row : kernelspec::eagerRowsAdmittedOnLane(kernelspec::kEngineAcl, device, families)) {
    if (rowExcludedFromAclDerivedEager(row, lane)) {
      excluded.push_back(row);
      continue;
    }
    // Rows the acl.* VendorPrimitive rows of aclOps.cpp claim are already
    // registered when this runs: that provider is MAPPED_DELEGATION and this
    // one is LANE_COVERAGE, so the hasHelper / getPlatformHelperLegacy checks
    // below skip them like any other claimed row.
    if (row.legacyFamily == graph::LEGACY_NOT_SET) {
      // An eager helper replaces the WHOLE op and must write every declared
      // output; emitAclKernelExprSlot evaluates one ExprGraph root into one
      // tensor (AclEagerHelper::isUsable's own comment), so a canonical row
      // declaring more than one output can only ever be partially covered.
      // Exclude it here too (not just at isUsable time) so it is visible in
      // aclDerivedEagerExcludedRows rather than silently never firing.
      auto* op = registrator.getOperation(row.opHash);
      if (op == nullptr || op->getOpDescriptor() == nullptr || op->getOpDescriptor()->getNumberOfOutputs() != 1) {
        excluded.push_back(row);
        continue;
      }
      // registerHelper throws on a duplicate (hash, engine), so a row an
      // earlier helper already owns is skipped here and recorded
      // (aclDerivedEagerSkippedRows).
      if (registrator.hasHelper(row.opHash, samediff::ENGINE_ARM)) {
        skipped.push_back(row);
        continue;
      }
      registrator.registerHelper(new AclEagerHelper(row));
      continue;
    }
    for (size_t i = 0; i < hookedCount; ++i) {
      const auto& hooked = hookedFamilies[i];
      if (hooked.code != row.legacyFamily) continue;
      if (registrator.getPlatformHelperLegacy(hooked.family, row.legacyOpNum, samediff::ENGINE_ARM) != nullptr) {
        skipped.push_back(row);
        continue;
      }
      const std::string name =
          std::string(hooked.prefix) + "_" + std::to_string(row.legacyOpNum) + "_" + row.opName + "_ENGINE_ARM_DERIVED";
      registrator.registerHelperLegacy(new AclEagerLegacyHelper(name, hooked.family, row));
    }
  }
}

// Registered from this translation unit's static initializer, in the
// LANE_COVERAGE phase: after the MAPPED_DELEGATION providers (aclOps.cpp's
// acl.* rows) have registered theirs.
[[maybe_unused]] const bool aclEagerProviderRegistered =
    registerDeferredHelperProvider("ACL eager helpers (derived)", &registerDerivedAclHelpers,
                                   DeferredHelperPhase::LANE_COVERAGE);

}  // namespace

std::vector<kernelspec::EagerLaneRow> aclDerivedEagerSkippedRows() {
  runDeferredHelperProviders();
  return aclDerivedEagerSkippedRowsStorage();
}

std::vector<kernelspec::EagerLaneRow> aclDerivedEagerExcludedRows() {
  runDeferredHelperProviders();
  return aclDerivedEagerExcludedRowsStorage();
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
