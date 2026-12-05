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

// ADR-0126 / RowDispatch.h section 2b defines the ONE meaning of a
// RUNTIME_STATE operand's bytes (runtimeStateBytes) and of the advance one
// execution implies (advanceRuntimeState). This header is the ONE staging
// POLICY around that ABI: how a host-side execution path -- one that must
// produce every drawing row's bytes before the underlying kernel/program
// runs, and must not let a failed execution touch the real stream -- stages
// those bytes.
//
// The policy, in force everywhere before this type existed and now
// centralized instead of hand-copied per backend (MlirCpuGraphBackend,
// MlxIRBuilder/MlxGraphBackend, NnapiGraphBackend, AclGraphBackend, Vulkan's
// VulkanSegmentRecorder, LevelZeroReplayHandle, and the plan-side Metal
// refresh/mark lambdas in NativeDynamicShapePlan.cpp):
//
//   For one execution, for each dispatch member in dispatch (record) order:
//     for each RUNTIME_STATE operand, in operand order:
//       - GENERATOR content draws from a per-execution STAGED copy of the
//         live generator (randomStateSyncToHost(live) exactly once, the
//         first time that live pointer is staged in this execution);
//       - STEP_SEED / GENERATED_OFFSET content draws straight from the
//         caller's live IArgs -- scalars are plain per-call values, never
//         staged, never generator state.
//     after the member's last operand, advance the STAGED copy
//     (advanceRuntimeState) so the next member's draw on the same generator
//     sees the state this member's draw left behind -- exactly the
//     sequential ordering real execution would produce.
//   After the whole execution/segment this object was bound against
//   succeeds, publish every staged copy to its live generator
//   (randomStateAssign). A failed execution never calls commit(): every
//   staged copy is simply discarded with this object, and the live
//   generator is exactly as it was before bind() was ever called.
//
// Device-resident lanes (CUDA's GpuRuntimeStateBinding/RandomStateLease) keep
// their own device-side lease/advance primitive and do not use this type:
// their contract is "nothing is staged from the host and nothing
// synchronizes" (GpuRuntimeStateBinding.h), which is a different mechanism
// built on the same central RowDispatch fields, not a staging policy over
// the host-byte ABI this type centralizes. Capture/replay lanes that defer
// success confirmation past the point bytes must be computed (Vulkan,
// LevelZero) use this type for the host-side word computation during
// refresh/prepare, and keep their own device upload and replay-success
// generator re-arm (recomputing the deterministic advance directly on the
// live generator once enqueue succeeds) as lane-specific glue around it --
// that is a genuine device/replay constraint, not a divergent policy.

#ifndef LIBND4J_KERNELSPEC_RUNTIME_STATE_STAGING_H
#define LIBND4J_KERNELSPEC_RUNTIME_STATE_STAGING_H

#include <graph/RandomGenerator.h>
#include <graph/kernelspec/RowDispatch.h>
#include <system/common.h>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace sd {
namespace kernelspec {

// Whether any of `member`'s RUNTIME_STATE operands is GENERATOR content --
// the one predicate every staging call site used to re-derive inline
// (MLX's drawsGeneratorState, NNAPI/ACL's "generatorRead" loops). A member
// with no RUNTIME_STATE operands trivially returns false.
inline bool runtimeStateMemberNeedsGenerator(const RowDispatch& member) {
  for (size_t state = 0; state < member.runtimeState.size(); ++state)
    if (runtimeStateContent(member, state) == RuntimeStateContent::GENERATOR) return true;
  return false;
}

// One execution's (or one capture/replay segment's) runtime-state staging.
// Not copyable: it owns the only staged copies a `commit()` may publish.
class SD_LIB_EXPORT RuntimeStateStaging {
 public:
  RuntimeStateStaging() = default;
  RuntimeStateStaging(const RuntimeStateStaging&) = delete;
  RuntimeStateStaging& operator=(const RuntimeStateStaging&) = delete;
  // Movable: a caller (e.g. MlxIRBuilder::MlxGraph) may build this object
  // inside a value it returns or relocates. A moved-from object is empty
  // (as if freshly constructed) and must not be bound or committed again.
  RuntimeStateStaging(RuntimeStateStaging&&) = default;
  RuntimeStateStaging& operator=(RuntimeStateStaging&&) = default;

  // Binds one dispatch member's RUNTIME_STATE operands, in declared operand
  // order, returning each operand's bytes (runtimeStateBytes). `live` is the
  // plan-bound generator the member's slot carries; pass nullptr when the
  // member declares no GENERATOR operand (a scalar-only or stateless
  // member) -- passing nullptr while a GENERATOR operand is present throws,
  // exactly as the central ABI does. `liveIArgs` are this execution's
  // CURRENT IArgs (never a recording/compile-time snapshot).
  //
  // A GENERATOR operand's bytes come from this object's staged copy of
  // `live` (created and host-synced on first use via stagedGeneratorFor).
  // After the last operand, the staged copy advances exactly as
  // advanceRuntimeState would advance `live` itself -- `live` is never
  // touched here. Call bind() once per member, in dispatch (record) order,
  // for consecutive draws on one generator to see sequential state.
  std::vector<std::vector<uint8_t>> bind(const RowDispatch& member, graph::RandomGenerator* live,
                                         const std::vector<LongType>& liveIArgs);
  // The same with this execution's CURRENT tArgs (SlotArgs::runtimeTArgs): the
  // only form that stages a BOUND_WORDS operand (ADR-0194); the form above
  // throws for one by name.
  std::vector<std::vector<uint8_t>> bind(const RowDispatch& member, graph::RandomGenerator* live,
                                         const std::vector<LongType>& liveIArgs,
                                         const std::vector<double>& liveTArgs);

  // The staged copy a native-supplied region must read instead of `live`
  // when it draws from the generator directly, outside the RUNTIME_STATE
  // byte ABI (e.g. a lane's own stateful-op emitter): creates the copy
  // (randomStateSyncToHost(live) once) if `live` has no staged copy yet in
  // this execution, otherwise returns the existing one. `live` must not be
  // nullptr.
  graph::RandomGenerator* stagedGeneratorFor(graph::RandomGenerator* live);

  // Whether `live` already has a staged copy in this execution. Lanes that
  // must order a native-supplied draw against later central bind() calls on
  // the same generator (MLX's evaluationDrawn admission rule) use this to
  // tell "already drawn by something else this execution" apart from "not
  // touched yet".
  bool hasStaged(const graph::RandomGenerator* live) const;

  // Publishes every staged copy to its live generator (randomStateAssign).
  // Call ONLY after the whole execution/segment this object was bound
  // against has fully succeeded. Never call before success -- there is no
  // undo. Commit once, then discard the object: a later commit would rewind
  // a live generator that has advanced since.
  void commit();

 private:
  std::vector<std::vector<uint8_t>> bindOf(const RowDispatch& member, graph::RandomGenerator* live,
                                           const std::vector<LongType>& liveIArgs,
                                           const std::vector<double>* liveTArgs);

 public:

  bool empty() const { return staged_.empty(); }

 private:
  std::unordered_map<graph::RandomGenerator*, graph::RandomGenerator> staged_;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RUNTIME_STATE_STAGING_H
