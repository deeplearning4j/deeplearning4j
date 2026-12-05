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

#include <array/DataTypeUtils.h>
#include <execution/LaunchContext.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeSlotRegion.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ShapeBuilders.h>
#include <ops/declarable/LegacyBroadcastBoolOp.h>
#include <ops/declarable/LegacyBroadcastOp.h>
#include <ops/declarable/LegacyIndexReduceOp.h>
#include <ops/declarable/LegacyPairwiseTransformBoolOp.h>
#include <ops/declarable/LegacyPairwiseTransformOp.h>
#include <ops/declarable/LegacyRandomOp.h>
#include <ops/declarable/LegacyReduce3Op.h>
#include <ops/declarable/LegacyReduceBoolOp.h>
#include <ops/declarable/LegacyReduceFloatOp.h>
#include <ops/declarable/LegacyReduceLongOp.h>
#include <ops/declarable/LegacyReduceSameOp.h>
#include <ops/declarable/LegacyScalarBoolOp.h>
#include <ops/declarable/LegacyScalarOp.h>
#include <ops/declarable/LegacyStatsOp.h>
#include <ops/declarable/LegacyTransformAnyOp.h>
#include <ops/declarable/LegacyTransformBoolOp.h>
#include <ops/declarable/LegacyTransformFloatOp.h>
#include <ops/declarable/LegacyTransformSameOp.h>
#include <ops/declarable/LegacyTransformStrictOp.h>
#include <ops/declarable/OpRegistrator.h>

#include <algorithm>
#include <cstdint>
#include <typeinfo>
#include <utility>

namespace sd {
namespace graph {

namespace {

// The plan's own test for a slot the Java compiler classified as legacy
// (NativeDynamicShapePlan::fromSerializedPlan). LEGACY_NOT_SET is the only
// non-legacy code: the integer families (LEGACY_SCALAR_INT and friends) are
// negative.
bool isLegacySlotOp(int legacyOpType, int legacyOpNum) {
  return legacyOpType != LEGACY_NOT_SET && legacyOpNum >= 0;
}

template <typename T>
T* copiedArgs(const std::vector<T>& values) {
  if (values.empty()) return nullptr;
  T* copy = new T[values.size()];
  std::copy(values.begin(), values.end(), copy);
  return copy;
}

// An array of `shape` in `type` that holds no elements (ARRAY_EMPTY), the form
// the native op reads as an output it must not produce -- the slot executor's
// placeholder for an elided optional output (NativeDynamicShapePlan_slotexec.cpp,
// makeOptionalOutputPlaceholder), which keeps its logical extents.
NDArray* emptyRegionArray(std::vector<LongType> shape, DataType type, LaunchContext* launch) {
  LongType* shapeInfo = ShapeBuilders::emptyShapeInfoWithShape(type, shape, nullptr);
  NDArray* array = new NDArray(nullptr, shapeInfo, launch, false, 0);
  delete[] shapeInfo;
  return array;
}

// The operand's buffer as an array, without a copy. A null `data` is the
// operand of an array that holds no elements (makeDenseNativeRegionInput/
// Output), presented to the op as that same empty array, never as a buffer-less
// array the op would write through.
NDArray* wrapRegionOperand(const NativeSlotRegionOperand& operand, LaunchContext* launch) {
  if (operand.data == nullptr) return emptyRegionArray(operand.shape, operand.type, launch);
  std::vector<LongType> shape = operand.shape;
  return new NDArray(operand.data, 'c', shape, operand.type, launch, false);
}

// The operand's dense byte range, for the alias check below. A region's
// inputs/outputs are always "a dense host buffer of `shape` in `type`"
// (NativeSlotRegionOperand's own contract), so length-in-bytes is exactly
// element-count * sizeOf(type) with no offset/stride to account for.
std::pair<const uint8_t*, const uint8_t*> operandByteRange(const NativeSlotRegionOperand& operand) {
  const auto* begin = static_cast<const uint8_t*>(operand.data);
  LongType length = 1;
  for (LongType d : operand.shape) length *= d;
  const size_t bytes = static_cast<size_t>(length) * DataTypeUtils::sizeOf(operand.type);
  return {begin, begin + bytes};
}

bool operandsOverlap(const NativeSlotRegionOperand& a, const NativeSlotRegionOperand& b) {
  if (a.data == nullptr || b.data == nullptr) return false;
  const auto rangeA = operandByteRange(a);
  const auto rangeB = operandByteRange(b);
  return rangeA.first < rangeB.second && rangeB.first < rangeA.second;
}

}  // namespace

ops::DeclarableOp* newLegacySlotOp(int legacyOpType, int legacyOpNum) {
  ops::DeclarableOp* op = nullptr;
  switch (legacyOpType) {
    case LEGACY_TRANSFORM_SAME: op = new ops::LegacyTransformSameOp(legacyOpNum); break;
    case LEGACY_TRANSFORM_ANY: op = new ops::LegacyTransformAnyOp(legacyOpNum); break;
    case LEGACY_TRANSFORM_STRICT: op = new ops::LegacyTransformStrictOp(legacyOpNum); break;
    case LEGACY_TRANSFORM_FLOAT: op = new ops::LegacyTransformFloatOp(legacyOpNum); break;
    case LEGACY_TRANSFORM_BOOL: op = new ops::LegacyTransformBoolOp(legacyOpNum); break;
    case LEGACY_SCALAR: op = new ops::LegacyScalarOp(legacyOpNum); break;
    case LEGACY_PAIRWISE_TRANSFORM: op = new ops::LegacyPairwiseTransformOp(legacyOpNum); break;
    case LEGACY_SCALAR_BOOL: op = new ops::LegacyScalarBoolOp(legacyOpNum); break;
    case LEGACY_REDUCE_FLOAT: op = new ops::LegacyReduceFloatOp(legacyOpNum); break;
    case LEGACY_REDUCE_SAME: op = new ops::LegacyReduceSameOp(legacyOpNum); break;
    case LEGACY_REDUCE_BOOL: op = new ops::LegacyReduceBoolOp(legacyOpNum); break;
    case LEGACY_REDUCE_LONG: op = new ops::LegacyReduceLongOp(legacyOpNum); break;
    case LEGACY_REDUCE3: op = new ops::LegacyReduce3Op(legacyOpNum); break;
    case LEGACY_STATS: op = new ops::LegacyStatsOp(legacyOpNum); break;
    case LEGACY_INDEX_REDUCE: op = new ops::LegacyIndexReduceOp(legacyOpNum); break;
    case LEGACY_BROADCAST: op = new ops::LegacyBroadcastOp(legacyOpNum); break;
    case LEGACY_BROADCAST_BOOL: op = new ops::LegacyBroadcastBoolOp(legacyOpNum); break;
    case LEGACY_RANDOM: op = new ops::LegacyRandomOp(legacyOpNum); break;
    case LEGACY_PAIRWISE_BOOL: op = new ops::LegacyPairwiseTransformBoolOp(legacyOpNum); break;
    default: return nullptr;
  }
  op->getOpDescriptor()->setHash(legacyOpIdentityHash(legacyOpType, legacyOpNum));
  return op;
}

// Exact dynamic types, never dynamic_cast to a family base: the switch above
// constructs exactly these classes, and an exact match cannot mistake one
// family's wrapper for another's should one wrapper ever derive from another.
int legacySlotOpType(const ops::DeclarableOp* op) {
  if (op == nullptr) return LEGACY_NOT_SET;
  const std::type_info& type = typeid(*op);
  if (type == typeid(ops::LegacyTransformSameOp)) return LEGACY_TRANSFORM_SAME;
  if (type == typeid(ops::LegacyTransformAnyOp)) return LEGACY_TRANSFORM_ANY;
  if (type == typeid(ops::LegacyTransformStrictOp)) return LEGACY_TRANSFORM_STRICT;
  if (type == typeid(ops::LegacyTransformFloatOp)) return LEGACY_TRANSFORM_FLOAT;
  if (type == typeid(ops::LegacyTransformBoolOp)) return LEGACY_TRANSFORM_BOOL;
  if (type == typeid(ops::LegacyScalarOp)) return LEGACY_SCALAR;
  if (type == typeid(ops::LegacyPairwiseTransformOp)) return LEGACY_PAIRWISE_TRANSFORM;
  if (type == typeid(ops::LegacyScalarBoolOp)) return LEGACY_SCALAR_BOOL;
  if (type == typeid(ops::LegacyReduceFloatOp)) return LEGACY_REDUCE_FLOAT;
  if (type == typeid(ops::LegacyReduceSameOp)) return LEGACY_REDUCE_SAME;
  if (type == typeid(ops::LegacyReduceBoolOp)) return LEGACY_REDUCE_BOOL;
  if (type == typeid(ops::LegacyReduceLongOp)) return LEGACY_REDUCE_LONG;
  if (type == typeid(ops::LegacyReduce3Op)) return LEGACY_REDUCE3;
  if (type == typeid(ops::LegacyStatsOp)) return LEGACY_STATS;
  if (type == typeid(ops::LegacyIndexReduceOp)) return LEGACY_INDEX_REDUCE;
  if (type == typeid(ops::LegacyBroadcastOp)) return LEGACY_BROADCAST;
  if (type == typeid(ops::LegacyBroadcastBoolOp)) return LEGACY_BROADCAST_BOOL;
  if (type == typeid(ops::LegacyRandomOp)) return LEGACY_RANDOM;
  if (type == typeid(ops::LegacyPairwiseTransformBoolOp)) return LEGACY_PAIRWISE_BOOL;
  return LEGACY_NOT_SET;
}

void setSlotArguments(Context& ctx, const SlotArgs& args, int legacyOpType) {
  if (args.numIArgs > 0) ctx.setIArguments(args.iArgs, args.numIArgs);
  if (args.numTArgs > 0) ctx.setTArguments(args.tArgs, args.numTArgs);
  if (args.numBArgs > 0) ctx.setBArguments(args.bArgs, args.numBArgs);
  if (args.numDArgs > 0) ctx.setDArguments(args.dArgs, args.numDArgs);
  ctx.getSArguments()->clear();
  if (args.numSArgs > 0) {
    ctx.getSArguments()->insert(ctx.getSArguments()->end(), args.sArgs, args.sArgs + args.numSArgs);
  }
  // Legacy reduce/broadcast ops read reduction dims from block.getAxis(), not iArgs.
  // The Java compiler packs dims into iArgs; mirror them into axis for these op types.
  if (legacyOpReadsAxisFromIArgs(legacyOpType)) {
    ctx.getAxis()->clear();
    for (int i = 0; i < args.numIArgs; i++) {
      ctx.getAxis()->emplace_back(static_cast<LongType>(args.iArgs[i]));
    }
  }
}

std::string nativeSlotRegionRejection(const NativeSlot& slot, bool callerBindsRandomGenerator) {
  if (slot.cf.controlFlowType != CF_NONE) return "a control-flow slot routes data and has no op to run";
  // NativeSlotRegion::execute() runs the slot's native op in a scratch
  // Context. A caller that does not pass a live RandomGenerator* into
  // execute() leaves that Context unbound, so ctx.randomGenerator() resolves
  // to a fresh, default-seeded generator (ContextPrototype.h) completely
  // disconnected from the caller's seeded Nd4j.getRandom() and from the
  // plan's own generator state (planRandomState_) -- wrong numbers, not a
  // missing feature. `callerBindsRandomGenerator` is the caller's own
  // assertion that it resolves slot.runtimeRandomGenerator fresh at its own
  // actual-execution point (never captured at island-compile time -- see
  // MlxKernelExprLane.cpp's and AclKernelExprLane.cpp's stable `const
  // NativeSlot*` capture, and OneDnnGraphBackend.cpp's direct live-slot read)
  // and threads it into execute()'s generator parameter, which binds it the
  // same way the plan's slot-by-slot executor binds its own Context
  // (Context::bindRandomGenerator -- NativeDynamicShapePlan.h's
  // bindRandomGenerator loop: "every slot context binds to the plan-owned
  // planRandomState_"). OneDNN, ACL, MLX, and OpenVINO all implement this now:
  // the CPU plugin evaluates its own clones of OpenVINO's NativeSlotRegionOp
  // (a cloned, cache-loaded or topology-shared model), which no pointer set at
  // build time reaches, so a stateful region there reads the generator state
  // as a data input and returns the advanced state as an output;
  // OpenVinoGraphBackend::executeSegment stages slot.runtimeRandomGenerator
  // into that input every call and commits the output after it. A caller that has not
  // wired this yet passes the default `false` and gets the old, safe decline
  // for ANY op whose call actually draws from the generator, instead of
  // silently running it against an unbound, stray generator. OP_TRAIT_STATEFUL
  // is the generic, central signal for "draws
  // now": every slot producer resolves the argument-gated case (dropout,
  // attention dropout) via NativeSlot::resolveArgumentGatedRandomState before
  // a slot ever reaches backend admission (NativePlanCompiler, plan
  // deserialization, EagerDispatch), so by the time this runs,
  // hasOpTrait(OP_TRAIT_STATEFUL) means exactly "this call consumes the
  // context RandomGenerator now" -- the same predicate
  // OpDescriptor::consumesRandomState backs, covering every KernelSpec-derived
  // random op (random_poisson, gamma, multinomial, normal, uniform,
  // exponential, bernoulli, dropout, ...) as well as legacy LEGACY_RANDOM
  // (LegacyRandomOp also declares OP_TRAIT_STATEFUL, and reads the same
  // ctx.randomGenerator() accessor through block.randomGenerator(), so it
  // needs no separate name-based check once a caller binds correctly).
  if (!callerBindsRandomGenerator && slot.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL))
    return "a random op draws from the native generator, and this backend's native-slot-region path "
           "does not bind the caller's live generator into it yet";
  if (slot.ident.op == nullptr) {
    // Typed KernelSpec probes carry the native legacy identity, not a plan's
    // already-instantiated wrapper. Test the SAME constructor the region uses
    // instead of falsely declining a realizable native supplier in the registry.
    if (isLegacySlotOp(slot.legacy.legacyOpType, slot.legacy.legacyOpNum)) {
      ops::DeclarableOp* wrapper = newLegacySlotOp(slot.legacy.legacyOpType, slot.legacy.legacyOpNum);
      const bool resolved = wrapper != nullptr;
      delete wrapper;
      if (resolved) return "";
    }
    return "the plan resolved no op for '" + slot.ident.opName + "'";
  }
  return "";
}

NativeSlotRegionSpec nativeSlotRegionSpec(const NativeSlot& slot, const std::vector<DataType>& inputTypes,
                                          const std::vector<DataType>& outputTypes,
                                          const std::vector<std::vector<LongType>>& outputShapes) {
  NativeSlotRegionSpec spec;
  spec.opName = slot.ident.opName;
  spec.legacyOpType = slot.legacy.legacyOpType;
  spec.legacyOpNum = slot.legacy.legacyOpNum;
  const SlotArgs& args = slot.args;
  spec.iArgs.assign(args.iArgs, args.iArgs + args.numIArgs);
  spec.tArgs.assign(args.tArgs, args.tArgs + args.numTArgs);
  spec.bArgs.assign(args.bArgs, args.bArgs + args.numBArgs);
  spec.dArgs.assign(args.dArgs, args.dArgs + args.numDArgs);
  spec.sArgs.assign(args.sArgs, args.sArgs + args.numSArgs);
  spec.inputTypes = inputTypes;
  spec.outputTypes = outputTypes;
  spec.outputShapes = outputShapes;
  spec.zeroOutputs = slot.needsZeroedOutput();
  return spec;
}

// The op resolves as the plan resolves it (fromSerializedPlan): a legacy slot
// is its wrapper, any other slot the registered op of its name.
NativeSlotRegion::NativeSlotRegion(const NativeSlotRegionSpec& spec) : spec_(spec) {
  if (isLegacySlotOp(spec_.legacyOpType, spec_.legacyOpNum)) {
    op_ = newLegacySlotOp(spec_.legacyOpType, spec_.legacyOpNum);
    ownsOp_ = op_ != nullptr;
  } else {
    std::string name = spec_.opName;
    op_ = ops::OpRegistrator::getInstance().getOperation(name);
  }
  if (op_ == nullptr) {
    const std::string message = "NativeSlotRegion: no native op resolves for '" + spec_.opName + "' (legacy type " +
                                std::to_string(spec_.legacyOpType) + ", op number " +
                                std::to_string(spec_.legacyOpNum) + ")";
    THROW_EXCEPTION(message.c_str());
  }
  args_.numIArgs = static_cast<int>(spec_.iArgs.size());
  args_.iArgs = copiedArgs(spec_.iArgs);
  args_.numTArgs = static_cast<int>(spec_.tArgs.size());
  args_.tArgs = copiedArgs(spec_.tArgs);
  args_.numBArgs = static_cast<int>(spec_.bArgs.size());
  if (args_.numBArgs > 0) {
    args_.bArgs = new bool[spec_.bArgs.size()];
    for (size_t i = 0; i < spec_.bArgs.size(); ++i) args_.bArgs[i] = spec_.bArgs[i];
  }
  args_.numDArgs = static_cast<int>(spec_.dArgs.size());
  args_.dArgs = copiedArgs(spec_.dArgs);
  args_.numSArgs = static_cast<int>(spec_.sArgs.size());
  args_.sArgs = copiedArgs(spec_.sArgs);
}

NativeSlotRegion::~NativeSlotRegion() {
  if (ownsOp_) delete op_;
}

void NativeSlotRegion::execute(const std::vector<NativeSlotRegionOperand>& inputs,
                               const std::vector<NativeSlotRegionOperand>& outputs,
                               RandomGenerator* generator) const {
  if (inputs.size() != spec_.inputTypes.size() || outputs.size() != spec_.outputTypes.size()) {
    const std::string message = "NativeSlotRegion: '" + spec_.opName + "' takes " +
                                std::to_string(spec_.inputTypes.size()) + " inputs and " +
                                std::to_string(spec_.outputTypes.size()) + " outputs, the backend passed " +
                                std::to_string(inputs.size()) + " and " + std::to_string(outputs.size());
    THROW_EXCEPTION(message.c_str());
  }
  LaunchContext* launch = LaunchContext::defaultContext();
  // Every array this call creates; an output the backend holds in another
  // type is written by the op in its native type, then stored converted.
  std::vector<NDArray*> created;
  std::vector<std::pair<NDArray*, NDArray*>> stores;
  Context ctx(1);
  Status status = Status::OK;
  // Bind the SAME live generator the plan's slot-by-slot executor binds to
  // every slot's own Context (Context::bindRandomGenerator, ContextPrototype.h
  // -- the identical call NativeDynamicShapePlan::bindRandomGenerator makes
  // for contextPool_[i]), so block.randomGenerator() inside the native op
  // resolves to it instead of this scratch Context's own fresh,
  // default-seeded member. `generator` is non-null only when the caller
  // resolved slot.runtimeRandomGenerator at its OWN actual-execution point
  // (nativeSlotRegionRejection's callerBindsRandomGenerator contract); a
  // caller that cannot do that yet passes nullptr and never reaches here for
  // a stateful op (admission already declined it). RandomGenerator is a
  // trivial 16-byte value (RandomGenerator.h), so snapshotting it is cheap:
  // on a thrown exception or a non-OK status (the op may have drawn some
  // values before failing), restore the pre-call state so a caller-driven
  // retry of this exact logical execution (e.g. OneDNN's output-size
  // mismatch path) redraws the identical sequence instead of compounding
  // draws -- only a SUCCESSFUL call's advance is kept, mirroring
  // MlirCpuGraphBackend.cpp's shadow-copy/advance/commit-on-success pattern
  // for the compiled lane.
  RandomGenerator preCallState;
  const bool haveGenerator = generator != nullptr;
  if (haveGenerator) {
    ctx.bindRandomGenerator(generator);
    preCallState = *generator;
  }
  try {
    for (size_t i = 0; i < inputs.size(); ++i) {
      NDArray* wrapped = wrapRegionOperand(inputs[i], launch);
      created.push_back(wrapped);
      NDArray* native = wrapped;
      if (inputs[i].type != spec_.inputTypes[i]) {
        native = wrapped->cast(spec_.inputTypes[i]);
        created.push_back(native);
      }
      ctx.setInputArray(static_cast<int>(i), native);
    }
    for (size_t k = 0; k < outputs.size(); ++k) {
      // An output holding no elements is handed to the op empty, in the op's
      // own type: nothing is produced into it, so there is nothing to store.
      if (outputs[k].data == nullptr) {
        NDArray* empty = emptyRegionArray(outputs[k].shape, spec_.outputTypes[k], launch);
        created.push_back(empty);
        ctx.setOutputArray(static_cast<int>(k), empty);
        continue;
      }
      NDArray* wrapped = wrapRegionOperand(outputs[k], launch);
      created.push_back(wrapped);
      // A graph backend's own in-place/edge-sharing decision (made below this
      // call, invisible to the native op and to this region) can hand this
      // output the exact same buffer as one of the region's inputs -- e.g.
      // OpenVINO's CPU plugin zero-copy-retargeting a Parameter's memory onto
      // a directly-downstream Result for a Parameter -> NativeSlotRegionOp ->
      // Result island (assign/identity_bp/cast-style ops whose own shape
      // function returns an input's descriptor, see ADR-0131). The native op
      // was never asked whether it tolerates running with that exact output
      // aliased onto that exact input, so it must not be handed that buffer
      // directly: run it into independent scratch storage and copy the
      // result into the real (possibly aliased) destination afterward, the
      // same indirection already used below for a representational dtype
      // mismatch.
      bool aliasesInput = false;
      for (size_t i = 0; i < inputs.size() && !aliasesInput; ++i) {
        aliasesInput = operandsOverlap(outputs[k], inputs[i]);
      }
      NDArray* native = wrapped;
      if (outputs[k].type != spec_.outputTypes[k] || aliasesInput) {
        std::vector<LongType> shape = outputs[k].shape;
        native = new NDArray('c', shape, spec_.outputTypes[k], launch);
        created.push_back(native);
        stores.emplace_back(wrapped, native);
      }
      if (spec_.zeroOutputs) native->nullify();
      ctx.setOutputArray(static_cast<int>(k), native);
    }
    setSlotArguments(ctx, args_, spec_.legacyOpType);
    ctx.setShapeFunctionOverride(true);
    status = op_->execute(&ctx);
    if (status == Status::OK) {
      for (const auto& store : stores) store.first->assign(store.second);
    }
  } catch (...) {
    if (haveGenerator) *generator = preCallState;
    for (NDArray* array : created) delete array;
    throw;
  }
  for (NDArray* array : created) delete array;
  if (status != Status::OK) {
    if (haveGenerator) *generator = preCallState;
    const std::string message = "NativeSlotRegion: native op '" + spec_.opName + "' failed with status " +
                                std::to_string(static_cast<int>(status));
    THROW_EXCEPTION(message.c_str());
  }
}

}  // namespace graph
}  // namespace sd
