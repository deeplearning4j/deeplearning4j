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

// The central dispatcher's family stage hooks.
//
// The program kinds below have no built-in stage body in RowDispatchTemplates.h.
// The dispatcher reaches every one of them through these four hooks, and
// visitFamilyKind is the one list of them:
//
//   familyStages      stage plan (RowDispatchStages.cpp dispatchStages)
//   familyLaneTypes   per-stage LaneTypes override (dispatchLaneTypes)
//   admitFamilyStage  admission of one stage (row_dispatch::admitStage)
//   emitFamilyStage   emission of one stage (row_dispatch::emitMemberStage)
//
// The default overloads here are what an unprovided family answers. Stage
// planning and admission give back row_dispatch::missingCentralProgramReason(K),
// so the op runs NATIVE with that reason. Emission throws, because emission is
// only reached after admission succeeded. familyLaneTypes keeps the row's own
// compute/storage types.
//
// A family provides its hooks as more specialized overloads in namespace
// sd::kernelspec, taking FamilyTag<RowProgramKind::X> in place of FamilyTag<K>:
//
//   KernelStages familyStages(FamilyTag<RowProgramKind::X>, const RowDispatch&, const LaneTableTraits&);
//   void familyLaneTypes(FamilyTag<RowProgramKind::X>, const RowDispatch&, const KernelStage&, LaneTypes&);
//   template <typename Lane>
//   std::string admitFamilyStage(FamilyTag<RowProgramKind::X>, Lane&, const KernelLane<Lane>&,
//                                const RowDispatch&, const KernelStages&, size_t stage);
//   template <typename Lane>
//   void emitFamilyStage(FamilyTag<RowProgramKind::X>, Lane&, const KernelLane<Lane>&, const RowDispatch&,
//                        const KernelStages&, size_t stage, DispatchIO<Lane>& io,
//                        const std::function<void()>& epilogue);
//
// familyStages / familyLaneTypes are plain functions, declared in the family's
// hook header and defined in a .cpp. admitFamilyStage / emitFamilyStage are
// templates and must be defined in the header, because lanes are
// anonymous-namespace types. Admission follows the RowDispatchTemplates.h
// contract: it reads only the lane's tables/traits and its bindTypes answer,
// and a "no" comes back as a reason, never as an exception. Emission stores
// through storeMemberRegion, so a lanes > 1 stage stores (and runs the range
// epilogue) in its leader region.
//
// Each family's hook header is listed once in FamilyStageHooks.h, the hook
// registry. Family owners edit that file, not this one. Every TU that reaches
// RowDispatch.h then sees the same overload set.
//
// Included only from RowDispatchTemplates.h, at namespace scope, after the
// row_dispatch helpers (memberName, memberIO, coordinatesOf, emitPosition, ...)
// and missingCentralProgramReason, and before admitStage.

#ifndef LIBND4J_KERNELSPEC_FAMILY_STAGE_DISPATCH_H
#define LIBND4J_KERNELSPEC_FAMILY_STAGE_DISPATCH_H

#ifndef LIBND4J_KERNELSPEC_ROW_DISPATCH_TEMPLATES_H
#error "FamilyStageDispatch.h is included only from RowDispatchTemplates.h"
#endif

#include <functional>
#include <string>
#include <utility>

namespace sd {
namespace kernelspec {

template <RowProgramKind K>
struct FamilyTag {
  static constexpr RowProgramKind kind = K;
};

// The one list of hook-dispatched families. Calls `family(FamilyTag<K>{})`
// for a listed kind and `otherwise()` for any other kind. Both callables
// return the same type.
template <typename Family, typename Otherwise>
decltype(auto) visitFamilyKind(RowProgramKind kind, Family&& family, Otherwise&& otherwise) {
  switch (kind) {
    case RowProgramKind::LOSS_REDUCTION: return family(FamilyTag<RowProgramKind::LOSS_REDUCTION>{});
    case RowProgramKind::SCAN: return family(FamilyTag<RowProgramKind::SCAN>{});
    case RowProgramKind::ORDER: return family(FamilyTag<RowProgramKind::ORDER>{});
    case RowProgramKind::ATTENTION: return family(FamilyTag<RowProgramKind::ATTENTION>{});
    case RowProgramKind::RECURRENT_SCAN: return family(FamilyTag<RowProgramKind::RECURRENT_SCAN>{});
    case RowProgramKind::ROTATION: return family(FamilyTag<RowProgramKind::ROTATION>{});
    case RowProgramKind::POSITION_BIAS: return family(FamilyTag<RowProgramKind::POSITION_BIAS>{});
    case RowProgramKind::ONE_HOT: return family(FamilyTag<RowProgramKind::ONE_HOT>{});
    case RowProgramKind::SEQUENCE_MASK: return family(FamilyTag<RowProgramKind::SEQUENCE_MASK>{});
    case RowProgramKind::BROADCAST_SHAPE: return family(FamilyTag<RowProgramKind::BROADCAST_SHAPE>{});
    case RowProgramKind::REDUCTION_SHAPE: return family(FamilyTag<RowProgramKind::REDUCTION_SHAPE>{});
    case RowProgramKind::TOKEN_FILTER: return family(FamilyTag<RowProgramKind::TOKEN_FILTER>{});
    case RowProgramKind::TOKEN_SAMPLER: return family(FamilyTag<RowProgramKind::TOKEN_SAMPLER>{});
    case RowProgramKind::ATTENTION_BP: return family(FamilyTag<RowProgramKind::ATTENTION_BP>{});
    case RowProgramKind::WINDOW: return family(FamilyTag<RowProgramKind::WINDOW>{});
    case RowProgramKind::EINSUM: return family(FamilyTag<RowProgramKind::EINSUM>{});
    case RowProgramKind::TRIANGULAR_SOLVE: return family(FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>{});
    case RowProgramKind::DENSE_RECURRENCE: return family(FamilyTag<RowProgramKind::DENSE_RECURRENCE>{});
    case RowProgramKind::COMPACTION: return family(FamilyTag<RowProgramKind::COMPACTION>{});
    case RowProgramKind::SCATTER_UPDATE: return family(FamilyTag<RowProgramKind::SCATTER_UPDATE>{});
    case RowProgramKind::OPTIMIZER_UPDATER: return family(FamilyTag<RowProgramKind::OPTIMIZER_UPDATER>{});
    case RowProgramKind::RANDOM_GENERATION: return family(FamilyTag<RowProgramKind::RANDOM_GENERATION>{});
    case RowProgramKind::SCATTER_INDEX: return family(FamilyTag<RowProgramKind::SCATTER_INDEX>{});
    // LINALG's factorizations are central carried programs (CarriedStageHooks.h), and so is CTC's forward-backward
    // lattice (CtcStageHooks.h, ADR-0184 decision 3). A listed kind whose family provides no hooks takes the default
    // overloads below on every lane and declines with missingCentralProgramReason.
    case RowProgramKind::LINALG: return family(FamilyTag<RowProgramKind::LINALG>{});
    case RowProgramKind::CTC: return family(FamilyTag<RowProgramKind::CTC>{});
    case RowProgramKind::SPATIAL_TRANSFORM: return family(FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>{});
    case RowProgramKind::KV_CACHE_UPDATE: return family(FamilyTag<RowProgramKind::KV_CACHE_UPDATE>{});
    case RowProgramKind::KV_SCATTER: return family(FamilyTag<RowProgramKind::KV_SCATTER>{});
    case RowProgramKind::KV_SCATTER_DYNAMIC: return family(FamilyTag<RowProgramKind::KV_SCATTER_DYNAMIC>{});
    case RowProgramKind::PAGED_KV_APPEND: return family(FamilyTag<RowProgramKind::PAGED_KV_APPEND>{});
    case RowProgramKind::VISION_EMBEDDING_MERGE: return family(FamilyTag<RowProgramKind::VISION_EMBEDDING_MERGE>{});
    case RowProgramKind::TAD_SLOT_MOVE: return family(FamilyTag<RowProgramKind::TAD_SLOT_MOVE>{});
    case RowProgramKind::INDEPENDENT_COPY: return family(FamilyTag<RowProgramKind::INDEPENDENT_COPY>{});
    default: return otherwise();
  }
}

inline bool isFamilyKind(RowProgramKind kind) {
  return visitFamilyKind(kind, [](auto) { return true; }, []() { return false; });
}

// ── default hooks: the family has no central program ───────────────────────

template <RowProgramKind K>
KernelStages familyStages(FamilyTag<K>, const RowDispatch&, const LaneTableTraits&) {
  KernelStages result;
  result.rejection = row_dispatch::missingCentralProgramReason(K);
  return result;
}

// Default: the stage keeps dispatchLaneTypes' row compute/storage/scalars.
template <RowProgramKind K>
void familyLaneTypes(FamilyTag<K>, const RowDispatch&, const KernelStage&, LaneTypes&) {}

template <typename Lane, RowProgramKind K>
RouteVerdict admitFamilyStage(FamilyTag<K>, Lane&, const KernelLane<Lane>&, const RowDispatch&, const KernelStages&,
                             size_t) {
  return row_dispatch::missingCentralProgramReason(K);
}

template <typename Lane, RowProgramKind K>
void emitFamilyStage(FamilyTag<K>, Lane&, const KernelLane<Lane>&, const RowDispatch&, const KernelStages&, size_t,
                     DispatchIO<Lane>&, const std::function<void()>&) {
  const std::string message = "RowDispatch: " + row_dispatch::missingCentralProgramReason(K);
  THROW_EXCEPTION(message.c_str());
}

namespace row_dispatch {

// Runs a member's store, then the range epilogue, in the region that owns
// the stored value: the whole operand, or the leader region of the stage's
// row (every lane's leader() runs the region unconditionally when
// stage.lanes <= 1, and additionally emits a row barrier when stage.lanes >
// 1). Always routing through leader() -- rather than only for lanes > 1 --
// keeps the "this region holds one row's value" fact in the program's
// presentation (DispatchIO::leader's leaderPresentation, ADR 0162) even for a
// single-lane stage, so a lanes == 1 producer's epilogue cannot be mistaken
// for a multi-element map fill. This is a no-op change in control flow for every lane whose
// leader() is a bare body() passthrough when stage.lanes <= 1.
template <typename Lane>
void storeMemberRegion(const KernelStage& stage, DispatchIO<Lane>& io, const std::function<void()>& store,
                       const std::function<void()>& epilogue) {
  const auto region = [&]() {
    store();
    if (epilogue) epilogue();
  };
  if constexpr (LaneWholeSpace<Lane>::value) region();
  else io.leader(region);
}

}  // namespace row_dispatch

}  // namespace kernelspec
}  // namespace sd

#include <graph/kernelspec/FamilyStageHooks.h>

#endif  // LIBND4J_KERNELSPEC_FAMILY_STAGE_DISPATCH_H
