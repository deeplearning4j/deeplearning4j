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

#ifndef LIBND4J_KERNELSPEC_KVCACHEPOSITIONTEMPLATES_H
#define LIBND4J_KERNELSPEC_KVCACHEPOSITIONTEMPLATES_H

#include <graph/kernelspec/KernelLaneTables.h>

#include <cstdint>
#include <string>
#include <vector>

// kv_cache_update (ops/declarable/generic/nn/llm_ops.cpp): out_c = cache_c
// everywhere, except rows [startPosition, startPosition + newSteps) of the
// sequence axis (axis 1), which instead come from fresh_c's own rows
// [0, newSteps) (same batch/head/head-dim coordinate). One copy per cache
// (key, value); native derives numHeads/headDim from the new-rows operand
// alone and reuses them for the cache/output side too, so this contract
// requires fresh's batch/head/head-dim extents (axes 0, 2, 3) to already
// equal the cache's own -- native does not check this either, but silently
// reuses the wrong extents if it does not hold, so this is the one place
// that distinction is made explicit instead of inherited by accident.
//
// Bit-exact match to the native memcpy (llm_ops.cpp kv_cache_update and its
// CUDA/helpers counterpart): both copy the new row's raw storage bits into
// the cache row at startPosition + i over a DENSE, C-order [B, S, H, D]
// buffer -- neither native implementation addresses through a strided view,
// so this program never invents one either; a non-dense operand is a
// backend admission concern (shape/dtype facts only reach this file),
// not something this contract reinterprets.
//
// ADR-0141: one declared program, no per-backend recipe. This header owns
// only the plain-data facts/admission/stage-count (admitKvCacheUpdate,
// kvCacheUpdateStagesOf) -- shape/dtype in, a decline reason or a resolved
// KvCacheUpdateProgram out, no Lane type involved. The per-element body
// (OUTPUT_COORD along axis 1, windowed against [startPosition,
// startPosition + newSteps), INPUT_GATHER of fresh at the shifted/clamped
// coordinate, SELECT against cache's own pass-through read) is
// RowProgramKind::KV_CACHE_UPDATE's family hooks in KvCacheStageHooks.h,
// dispatched through FamilyStageDispatch.h/FamilyStageHooks.h exactly like
// every other family (OPTIMIZER_UPDATER, SCATTER_INDEX, ...): one
// admitFamilyStage/emitFamilyStage pair, instantiated against every lane's
// own KernelExprLane through the shared kernel_templates::Emitter<Lane>, not
// a bespoke per-backend "ScalarLane" (no such type exists in this tree --
// CpuScalarLane/VulkanScalarLane were an earlier, abandoned design this
// comment used to point at; the real mechanism is the family-hook one every
// other staged contract already uses). kv_scatter's single-position write
// (admitKvScatter below) shares the same per-element shape with one
// candidate position instead of a window.
namespace sd {
namespace kernelspec {

// One copy's plain shape facts, already extracted from whatever backend
// operand representation exists at admission time (NDArray* shapeOf(),
// mlir::MemRefType::getShape()). Rank is reported, not assumed, so the
// caller's own rank-4 facts are verified here rather than trusted blindly.
struct KvCacheUpdateCopyFacts {
  std::vector<LongType> cacheShape;   // cache's own [B, cacheSteps, H, D]
  std::vector<LongType> freshShape;   // new rows' own [B, newSteps, H, D]
  std::vector<LongType> outputShape;  // output's own shape
  DataType cacheType = DataType::UNKNOWN;
  DataType freshType = DataType::UNKNOWN;
  DataType outputType = DataType::UNKNOWN;
};

// One copy's resolved facts: the cache/new-rows/output triple is admitted,
// and newSteps/cacheSteps are pulled out once so `emitKvCacheUpdateCopy`
// and the caller's own stage-element count never re-derive them from the
// shape vectors.
struct KvCacheUpdateCopy {
  LongType cacheSteps = 0;
  LongType newSteps = 0;
  LongType outputElements = 0;
  DataType cacheType = DataType::UNKNOWN;
  DataType freshType = DataType::UNKNOWN;
  DataType outputType = DataType::UNKNOWN;
};

struct KvCacheUpdateProgram {
  std::vector<KvCacheUpdateCopy> copies;
  LongType startPosition = 0;
  std::string reason;
  bool ok() const { return reason.empty(); }
};

// Admission: every copy's cache/new-rows/output share rank 4; cache, fresh
// and output dtypes are independently recorded, with output retaining its
// cache's storage dtype; output's shape equals the cache's own; the new rows share
// the cache's batch/head/head-dim extents (axes 0, 2, 3); startPosition is
// in [0, cacheSteps - newSteps] for EVERY copy (key and value may have
// different cacheSteps/newSteps in principle even though every current
// caller keeps them equal). Declines with an exact reason otherwise --
// this never guesses a clamp or a reinterpretation for an invalid input.
inline KvCacheUpdateProgram admitKvCacheUpdate(const std::vector<KvCacheUpdateCopyFacts>& copies,
                                                LongType startPosition) {
  KvCacheUpdateProgram program;
  program.startPosition = startPosition;
  if (copies.empty()) {
    program.reason = "kv_cache_update requires at least one cache/new-rows/output copy";
    return program;
  }
  if (startPosition < 0) {
    program.reason = "kv_cache_update start position is negative";
    return program;
  }
  for (const KvCacheUpdateCopyFacts& facts : copies) {
    if (facts.cacheShape.size() != 4 || facts.freshShape.size() != 4 || facts.outputShape.size() != 4) {
      program.reason = "kv_cache_update requires rank-4 [B, S, H, D] caches";
      return program;
    }
    if (!DataTypeUtils::isR(facts.cacheType) || !DataTypeUtils::isR(facts.freshType) ||
        !DataTypeUtils::isR(facts.outputType) || facts.cacheType != facts.outputType) {
      program.reason = "kv_cache_update requires floating cache/fresh/output types and output type equal to cache type";
      return program;
    }
    if (facts.outputShape != facts.cacheShape) {
      program.reason = "kv_cache_update output shape must equal the cache shape";
      return program;
    }
    if (facts.freshShape[0] != facts.cacheShape[0] || facts.freshShape[2] != facts.cacheShape[2] ||
        facts.freshShape[3] != facts.cacheShape[3]) {
      program.reason =
          "kv_cache_update requires the new rows to share the cache's batch, head and head-dim extents";
      return program;
    }
    const LongType cacheSteps = facts.cacheShape[1];
    const LongType newSteps = facts.freshShape[1];
    // newSteps == 0 has no valid fresh row to gather at all (axis 1 has zero
    // elements, so even a clamped-to-0 fallback coordinate would be out of
    // range); the window predicate would always be false anyway, so this
    // degenerate case declines rather than emitting an unsafe INPUT_GATHER
    // coordinate -- it still runs correctly as the native op.
    if (newSteps < 1 || startPosition + newSteps > cacheSteps) {
      program.reason = "kv_cache_update new rows exceed the cache capacity at this start position";
      return program;
    }
    LongType outputElements = 1;
    for (LongType extent : facts.outputShape) outputElements *= extent;
    program.copies.push_back(KvCacheUpdateCopy{cacheSteps, newSteps, outputElements, facts.cacheType,
                                               facts.freshType, facts.outputType});
  }
  return program;
}

// One positions stage per copy, over that copy's own output element count
// (KernelTemplates.h's contractionStagesOf precedent: independent outputs
// are independent dispatches, never fused into one -- a device with no
// grid-wide barrier runs them in launch order, each only ever reading what
// an earlier stage already wrote, which key/value's own independent copies
// never need anyway).
inline KernelStages kvCacheUpdateStagesOf(const KvCacheUpdateProgram& program) {
  KernelStages plan;
  plan.staged = program.copies.size() > 1;
  for (size_t part = 0; part < program.copies.size(); ++part) {
    const LongType elements = program.copies[part].outputElements;
    if (elements < 0) {
      plan.rejection = "kv_cache_update stage has a negative element count";
      return plan;
    }
    plan.stages.push_back(KernelStage{static_cast<int>(part), -1, elements, 0, {}});
  }
  return plan;
}

// kv_scatter (ops/declarable/generic/nn/kv_scatter.cpp, single-pair mode):
// out[b, h, s, d] = present[b, h, lastPos, d] when s == cachePos, else
// static[b, h, s, d] -- static's own axis order is [B, H, S, D] (axis 2 is
// the sequence axis cachePos indexes), NOT kv_cache_update's [B, S, H, D];
// the two ops' KernelSpec facts stay separate structs so neither's axis
// convention leaks into the other's admission. present's own last position
// (present.sizeAt(2) - 1) is a plain shape fact, baked as a true constant
// (no startPosition-style per-call dynamism): the shape-keyed plan cache
// already recompiles when present's shape changes. cachePos (IArg 0) is
// a real per-call value (one native call per decode step); admitKvScatter
// below takes it as its own `cachePos` parameter (not a KvScatterFacts
// field) for the one-time, representative admission check only.
// KvCacheStageHooks.h's RowProgramKind::KV_SCATTER family hook reads it
// fresh from d.slot.iArgs[0] on every call, the same way
// OptimizerUpdaterContract's Walk reads d.slot.iArgs[0] for Adam's
// iteration -- never baked into an ExprGraph CONST_F, which every lane's
// admitted program would otherwise replay unchanged after the first call.
struct KvScatterFacts {
  std::vector<LongType> staticShape;   // output's own [B, H, cacheSteps, D] (== input 0's)
  std::vector<LongType> presentShape;  // input 1's own [B, H, newSteps, D]
  DataType staticType = DataType::UNKNOWN;
  DataType presentType = DataType::UNKNOWN;
};

struct KvScatterProgram {
  LongType cachePos = 0;
  LongType lastPresentPos = 0;
  std::string reason;
  bool ok() const { return reason.empty(); }
};

// Admission: both operands rank 4, one shared storage dtype, batch/heads/dim
// (axes 0, 1, 3) equal, present has at least one sequence row, cachePos in
// [0, static's own cacheSteps). Declines with an exact reason otherwise.
inline KvScatterProgram admitKvScatter(const KvScatterFacts& facts, LongType cachePos) {
  KvScatterProgram program;
  program.cachePos = cachePos;
  if (facts.staticShape.size() != 4 || facts.presentShape.size() != 4) {
    program.reason = "kv_scatter requires rank-4 [B, H, S, D] operands";
    return program;
  }
  if (facts.staticType == DataType::UNKNOWN || facts.staticType != facts.presentType) {
    program.reason = "kv_scatter requires one storage dtype shared by the static buffer and present";
    return program;
  }
  if (facts.presentShape[0] != facts.staticShape[0] || facts.presentShape[1] != facts.staticShape[1] ||
      facts.presentShape[3] != facts.staticShape[3]) {
    program.reason = "kv_scatter requires present to share the static buffer's batch, heads and dim extents";
    return program;
  }
  if (facts.presentShape[2] < 1) {
    program.reason = "kv_scatter requires present to carry at least one sequence row";
    return program;
  }
  if (cachePos < 0 || cachePos >= facts.staticShape[2]) {
    program.reason = "kv_scatter cachePos is outside the static buffer's sequence extent";
    return program;
  }
  program.lastPresentPos = facts.presentShape[2] - 1;
  return program;
}

// kv_scatter_dynamic (mode 0, "scatter"): numPairs independent (static,
// present) groups, each of one storage dtype of any class (the scatter moves
// cache rows and computes nothing on them). As in the native op, a group's
// own pair shares a dtype and two groups need not: each group is its own
// stage, bound to its own cache's storage (KvCacheStageHooks.h
// familyLaneTypes).
// groups/staticLimit/lastPresentPos are plain per-call shape facts (safe to
// bake: the shape-keyed plan cache already recompiles when they change);
// the per-call dynamic position TENSOR value is never snapshotted here --
// KvCacheStageHooks.h's family hook reads it fresh via INPUT_GATHER on
// every admission/emission call, the same reason KV_SCATTER's cachePos
// above is read fresh from d.slot.iArgs rather than trusted from this
// struct.
struct KvScatterDynamicFacts {
  std::vector<std::vector<LongType>> staticShapes;   // per group, [B, H, cacheSteps_g, D] (mode 0) or BSHD [B, S, H(, D)] (mode 2)
  std::vector<std::vector<LongType>> presentShapes;  // per group, [B, H, newSteps_g, D] (mode 0) or BSHD [B, W, H(, D)] (mode 2)
  std::vector<DataType> dtypes;                      // per group, shared by its static/present
  bool bshdWindow = false;                           // mode 2: BSHD axis-1 window scatter (rank 3 or 4, window W >= 1)
};

struct KvScatterDynamicProgram {
  int groups = 0;
  std::vector<LongType> staticLimit;     // per group, staticShapes[g][seqAxis]
  std::vector<LongType> lastPresentPos;  // per group, presentShapes[g][seqAxis] - 1
  std::string reason;
  bool ok() const { return reason.empty(); }
};

inline KvScatterDynamicProgram admitKvScatterDynamic(const KvScatterDynamicFacts& facts) {
  KvScatterDynamicProgram program;
  const size_t groups = facts.staticShapes.size();
  if (groups == 0 || facts.presentShapes.size() != groups || facts.dtypes.size() != groups) {
    program.reason = "kv_scatter_dynamic requires at least one static/present group";
    return program;
  }
  for (DataType dtype : facts.dtypes) {
    if (dtype == DataType::UNKNOWN) {
      program.reason = "kv_scatter_dynamic requires a storage dtype for every group";
      return program;
    }
  }
  program.groups = static_cast<int>(groups);
  for (size_t g = 0; g < groups; ++g) {
    const std::vector<LongType>& st = facts.staticShapes[g];
    const std::vector<LongType>& pr = facts.presentShapes[g];
    if (facts.bshdWindow) {
      if ((st.size() != 3 && st.size() != 4) || pr.size() != st.size()) {
        program.reason = "kv_scatter_dynamic mode 2 requires matching rank-3 or rank-4 BSHD operands";
        return program;
      }
      for (size_t ax = 0; ax < st.size(); ++ax) {
        if (ax != 1 && pr[ax] != st[ax]) {
          program.reason = "kv_scatter_dynamic mode 2 requires present and static to share non-sequence extents";
          return program;
        }
      }
      if (pr[1] < 1) {
        program.reason = "kv_scatter_dynamic mode 2 requires present to carry at least one window row";
        return program;
      }
      program.staticLimit.push_back(st[1]);
      program.lastPresentPos.push_back(pr[1] - 1);
    } else {
      if (st.size() != 4 || pr.size() != 4) {
        program.reason = "kv_scatter_dynamic requires rank-4 [B, H, S, D] operands for every group";
        return program;
      }
      if (pr[0] != st[0] || pr[1] != st[1] || pr[3] != st[3]) {
        program.reason =
            "kv_scatter_dynamic requires present to share the static buffer's batch, heads and dim extents";
        return program;
      }
      if (pr[2] < 1) {
        program.reason = "kv_scatter_dynamic requires present to carry at least one sequence row";
        return program;
      }
      program.staticLimit.push_back(st[2]);
      program.lastPresentPos.push_back(pr[2] - 1);
    }
  }
  return program;
}

}  // namespace kernelspec
}  // namespace sd
#endif
