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

#ifndef LIBND4J_GRAPH_NATIVESLOTREGION_H
#define LIBND4J_GRAPH_NATIVESLOTREGION_H

#include <graph/Context.h>
#include <graph/NativeDynamicShapePlan.h>
#include <ops/declarable/DeclarableOp.h>
#include <system/common.h>

#include <string>
#include <vector>

// A slot's native op, run as one node of a backend graph (ADR-0141 §7.3).
//
// A lane supplies an ExprOp from the native kernel (ExprLaneTable::supply)
// when the backend has no exact primitive for it. A slot whose KernelSpec
// body or program reaches such an op (slotSuppliedOp, KernelTemplates.h) is
// a native slot region: the backend graph holds one node for the slot, and
// that node runs the slot's own native op -- the registered declarable op or
// the plan's legacy wrapper, with the slot's frozen arguments -- on the
// graph's own buffers. The segment stays one backend graph, and every value
// the region writes is the native op's.
//
// The same op resolution and argument binding serve the plan's slot-by-slot
// execution (newLegacySlotOp, setSlotArguments), so a region and a slot
// cannot disagree about which op runs or what it is told.

namespace sd {
namespace graph {

// The plan's wrapper for the legacy op (family, opNum), its descriptor
// stamped with legacyOpIdentityHash; null for a family with no wrapper. The
// caller owns the result.
SD_LIB_EXPORT ops::DeclarableOp* newLegacySlotOp(int legacyOpType, int legacyOpNum);

// The inverse of newLegacySlotOp's family switch: the LEGACY_* code of the
// legacy wrapper class `op` is exactly, or LEGACY_NOT_SET when `op` is null or
// not one of those wrappers. A legacy wrapper's descriptor carries no
// registered identity (newLegacySlotOp stamps legacyOpIdentityHash, which no
// OpRegistrator entry holds), so an executor that resolves operations by
// descriptor hash must take the (family, opNum) entry for it instead.
SD_LIB_EXPORT int legacySlotOpType(const ops::DeclarableOp* op);

// Binds `args` to `ctx`: iArgs, tArgs, bArgs, dArgs and sArgs, and for a
// legacy family that reads its dimensions from the axis list, the iArgs
// mirrored there.
SD_LIB_EXPORT void setSlotArguments(Context& ctx, const SlotArgs& args, int legacyOpType);

// Everything a region needs to run the slot's op, by value: what the
// backend serializes into its graph (and its model cache) and reads back.
struct SD_LIB_EXPORT NativeSlotRegionSpec {
  std::string opName;
  int legacyOpType = 0;
  int legacyOpNum = -1;
  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<bool> bArgs;
  std::vector<DataType> dArgs;
  std::vector<std::string> sArgs;
  // The storage types the native op reads and writes, by operand.
  std::vector<DataType> inputTypes;
  std::vector<DataType> outputTypes;
  std::vector<std::vector<LongType>> outputShapes;
  // The op reads its output before writing every element of it
  // (NativeSlot::needsZeroedOutput: a beta-reading GEMM, a partial writer).
  // The plan hands such an op a zeroed output (ADR-0131); a backend's own
  // buffer holds whatever its graph left there, so the region zeroes it.
  bool zeroOutputs = false;
};

// Empty when `slot` runs as a region, otherwise why not: a control-flow slot
// has no op to run; a random op (OP_TRAIT_STATEFUL, resolved per-call by
// NativeSlot::resolveArgumentGatedRandomState) draws from the context
// generator, which NativeSlotRegion::execute() only binds when the CALLER
// passes a live RandomGenerator* -- so a caller must pass
// `callerBindsRandomGenerator = true` here (and thread
// slot.runtimeRandomGenerator, resolved at its own actual-execution point,
// into execute()'s generator parameter) before this stops declining a
// stateful slot; see execute()'s binding contract below and
// NativeSlotRegion.cpp's rejection comment. An op the plan cannot resolve has
// nothing to run.
SD_LIB_EXPORT std::string nativeSlotRegionRejection(const NativeSlot& slot,
                                                    bool callerBindsRandomGenerator = false);

// The region of `slot` with its operands' native storage types and its
// outputs' shapes.
SD_LIB_EXPORT NativeSlotRegionSpec nativeSlotRegionSpec(const NativeSlot& slot,
                                                        const std::vector<DataType>& inputTypes,
                                                        const std::vector<DataType>& outputTypes,
                                                        const std::vector<std::vector<LongType>>& outputShapes);

// One operand: a dense C-order host buffer of `shape` in `type`. A type
// other than the region's native one is converted on the way in (an input)
// or out (an output).
struct SD_LIB_EXPORT NativeSlotRegionOperand {
  void* data = nullptr;
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
};

class SD_LIB_EXPORT NativeSlotRegion {
 public:
  // Throws when the spec names no op the plan resolves.
  explicit NativeSlotRegion(const NativeSlotRegionSpec& spec);
  ~NativeSlotRegion();
  NativeSlotRegion(const NativeSlotRegion&) = delete;
  NativeSlotRegion& operator=(const NativeSlotRegion&) = delete;

  const NativeSlotRegionSpec& spec() const { return spec_; }

  // Runs the op over `inputs` into `outputs` (one per spec input / output).
  // Throws when the op does not complete. `generator`: non-null only for a
  // slot the caller already resolved as OP_TRAIT_STATEFUL-consuming
  // (nativeSlotRegionRejection's callerBindsRandomGenerator contract); binds
  // it to this call's scratch Context the same way the plan's slot-by-slot
  // executor binds its own (Context::bindRandomGenerator), so the native op
  // draws from and advances the caller's live generator instead of this
  // Context's own disconnected, default-seeded one. The caller must resolve
  // `generator` at its OWN actual-execution point (e.g. a stable
  // `const NativeSlot*` dereferenced fresh inside a deferred callback, or a
  // live slot reference read directly at synchronous call time) -- never a
  // pointer captured once when the island was compiled, or a reseed between
  // calls (ADR-0126) would never reach it. On a thrown exception or a
  // non-OK return, `*generator` is restored to its pre-call value before
  // this throws, so a caller-driven retry of this exact logical execution
  // redraws the identical sequence instead of compounding draws.
  void execute(const std::vector<NativeSlotRegionOperand>& inputs,
               const std::vector<NativeSlotRegionOperand>& outputs,
               RandomGenerator* generator = nullptr) const;

 private:
  NativeSlotRegionSpec spec_;
  SlotArgs args_;
  ops::DeclarableOp* op_ = nullptr;
  bool ownsOp_ = false;
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_NATIVESLOTREGION_H
