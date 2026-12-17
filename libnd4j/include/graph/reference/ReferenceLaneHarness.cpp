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

#include <config.h>
#include <graph/reference/ReferenceLaneHarness.h>

#include <graph/reference/DelegationValueSweep.h>
#include <graph/reference/ReferenceArithmetic.h>
#include <graph/reference/ReferenceKernelLane.h>
#include <graph/reference/ReferenceSampleInstance.h>
#include <graph/reference/ReferenceTruthVerdict.h>
#include <graph/reference/ReferenceValue.h>

#include <graph/Context.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeSlotRegion.h>
#include <graph/kernelspec/ApproximateLeaves.h>
#include <graph/kernelspec/ContractionUlpBounds.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/dispatch/SlotBinding.h>
#include <graph/kernelspec/EagerLaneHelperEngines.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/kernelspec/ExprNodeCopy.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OptimizerUpdaterTemplates.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/FoldFamilyOfRow.h>
#include <graph/kernelspec/FoldUlpBounds.h>
#include <graph/kernelspec/TranscendentalUlpBounds.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/OrderContract.h>
#include <graph/kernelspec/ProgramPrimitives.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/RowGraphDispatch.h>
#include <graph/kernelspec/RowGraphWalk.h>
#include <graph/kernelspec/RuntimeScalar.h>
// Already pulled in unconditionally by RowDispatch.h (every lane's TU gets
// it this way, CUDA ones included); included explicitly here too so this
// file's own dependency on the template bodies (admitDispatch/emitDispatch)
// is visible without having to trace it through RowDispatch.h.
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <array/DataTypeUtils.h>
#include <array/ShapeList.h>
#include <execution/EngineNames.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/profiling/OpTimingTracker.h>
#include <helpers/BlasHelper.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/shape.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/PlatformHelperProviders.h>
#include <system/Environment.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

namespace {

// `array` (one of buildReferenceSampleInstance's own C-contiguous NDArrays)
// read into a whole-tensor RefValue, element by element through NDArray's
// own typed accessor (never a raw byte copy: NDArray::e<T> already applies
// the array's storage conversion).
//
// `operand`, when given and a storage view (SlotOperand::liveType set: an
// equal-width bitcast's integer view over a float/BOOL array), makes the value
// the array's RAW STORAGE BITS read as operand->type: no numeric conversion,
// the bytes of each logical element become the integer view element. An
// array the operand does not bind (operandBindsLive) is a contract break.
// Without a view operand the array is read at its own dtype as before.
RefValue refValueFromArray(NDArray* array, const SlotOperand* operand = nullptr) {
  RefValue v;
  const bool view = operand != nullptr && operand->liveType != DataType::UNKNOWN;
  if (view && !operandBindsLive(*operand, array->dataType()))
    throw RefContractViolation("a storage-view operand (" + DataTypeUtils::asString(operand->type) + " over " +
                               DataTypeUtils::asString(operand->liveType) + ") cannot bind an array stored as " +
                               DataTypeUtils::asString(array->dataType()));
  v.type = view ? operand->type : array->dataType();
  v.role = RefRole::STORAGE;
  const int rank = array->rankOf();
  v.tile.assign(array->shapeOf(), array->shapeOf() + rank);
  const LongType n = array->lengthOf();
  v.bits.resize(static_cast<size_t>(n));
  if (view) {
    // Equal storage width (operandBindsLive): each element's bytes, zero-extended
    // little-endian, are exactly refEncodeInt's storage word for the integer view.
    const size_t width = static_cast<size_t>(DataTypeUtils::sizeOf(array->dataType()));
    if (width == 0 || width > sizeof(uint64_t))
      throw RefContractViolation("a storage-view operand binds an array whose element is " + std::to_string(width) +
                                 " byte(s)");
    NDArray::preparePrimaryUse({}, {array});
    NDArray::registerPrimaryUse({}, {array});
    for (LongType i = 0; i < n; ++i) {
      // getOffset(i) is absolute (view offset included); bufferWithOffset starts from the shifted buffer().
      const auto* bytes = static_cast<const uint8_t*>(array->bufferWithOffset(array->getOffset(i) - array->offset()));
      uint64_t word = 0;
      for (size_t b = 0; b < width; ++b) word |= static_cast<uint64_t>(bytes[b]) << (b * 8);
      v.bits[static_cast<size_t>(i)] = word;
    }
    return v;
  }
  const bool integral = refIsIntegralType(v.type);
  for (LongType i = 0; i < n; ++i) {
    v.bits[static_cast<size_t>(i)] =
        integral ? refEncodeInt(array->e<int64_t>(i), v.type) : refEncodeFloat(array->e<double>(i), v.type);
  }
  return v;
}

// The generator every sample-driven harness execution (the catalog sweep, the
// conformance probes) draws from: native's Context (runNativeWith) and both
// reference lanes' RUNTIME_STATE operands (refValueFromRuntimeState) start each
// execution from this same state, so a drawing row is compared draw for draw. An
// eager call that carries its own generator (evaluateEagerCallOnReferenceLane)
// starts from THAT generator instead: the one its native and compiled
// counterparts draw from.
const graph::RandomGenerator& referenceGenerator() {
  static const graph::RandomGenerator generator(static_cast<LongType>(0x5DEECE66DULL),
                                                static_cast<LongType>(0x9E3779B97F4A7C15ULL));
  return generator;
}

// The device every reference evaluation is described and admitted on: host memory, no ordinal.
// DeviceProfile::unrestricted() ("no capability is withheld") requires BOTH engine and deviceId
// empty; naming the engine "reference" (for readable decline/error text, e.g. deviceTypeRejection's
// "device reference lacks STORAGE8") makes this a NAMED profile, so DeviceProfile::has() fails closed
// on the capabilities that gate on unrestricted(). The reference lanes hold any storage width, so
// STORAGE8 is claimed explicitly, or every I8/U8 row would decline with a false "lacks STORAGE8".
DeviceProfile referenceLaneDevice() {
  DeviceProfile device;
  device.engine = "reference";
  device.hostMemory = true;
  device.ordinal = -1;
  device.storage8 = true;
  return device;
}

// dispatch.runtimeState[stateIndex] as a whole-tensor RefValue: the
// little-endian bytes kernelspec::runtimeStateBytes stages for every real lane
// (GENERATOR UINT32[4], STEP_SEED INT64[1], GENERATED_OFFSET INT32[1], a
// SHAPE_TABLE's INT32/INT64 words, or a floating content's storage words),
// regrouped into operand.shape.front() elements of operand.type.
// `generator` is read, never advanced.
RefValue refValueFromRuntimeState(const RowDispatch& dispatch, size_t stateIndex,
                                  const graph::RandomGenerator& generator) {
  const SlotOperand& operand = dispatch.runtimeState[stateIndex];
  const bool integral = refIsIntegralType(operand.type);
  const std::vector<uint8_t> bytes =
      kernelspec::runtimeStateBytes(dispatch, stateIndex, &generator, dispatch.slot.iArgs, dispatch.slot.tArgs);
  const size_t elements = static_cast<size_t>(operand.shape.front());
  if (elements == 0 || bytes.size() % elements != 0)
    THROW_EXCEPTION("refValueFromRuntimeState: runtimeStateBytes does not tile the operand's extent");
  const size_t elementBytes = bytes.size() / elements;
  RefValue v;
  v.type = operand.type;
  v.role = RefRole::STORAGE;
  v.tile = operand.shape;
  v.bits.resize(elements);
  for (size_t i = 0; i < elements; ++i) {
    uint64_t word = 0;
    for (size_t b = 0; b < elementBytes; ++b) word |= static_cast<uint64_t>(bytes[i * elementBytes + b]) << (b * 8);
    // A floating element's word IS its storage encoding, the bits RefValue holds for that type (refEncodeFloat's
    // form, refValueFromArray's storage read); an integral one is canonicalized to its width.
    v.bits[i] = integral ? refEncodeInt(static_cast<int64_t>(word), v.type) : word;
  }
  return v;
}

// Two same-typed elements hold the same value: equal bits, or -- a floating
// storage -- both NaN. A NaN's sign and payload are not part of any op's
// contract (IEEE-754 leaves them to the implementation: x86 SSE produces the
// negative default NaN, a libm call the positive one), so they never decide a
// verdict. Every other value, signed zeros included, compares bit-exact.
bool elementsEqual(DataType type, uint64_t x, uint64_t y) {
  if (x == y) return true;
  if (refIsIntegralType(type)) return false;
  return std::isnan(refDecodeFloat(x, type)) && std::isnan(refDecodeFloat(y, type));
}

bool bitsEqual(const RefValue& a, const RefValue& b) {
  if (a.type != b.type) return false;
  if (a.bits.size() != b.bits.size()) return false;
  for (size_t i = 0; i < a.bits.size(); ++i)
    if (!elementsEqual(a.type, a.bits[i], b.bits[i])) return false;
  return true;
}

// What a declared native divergence (KernelSpec::nativeDivergenceReason) never
// excuses, whatever its reason says. The ledger accepts a rounding difference
// between two correct formulas; the bounded-numerics policy
// (NumericsPermission.h) names every difference of value CLASS significant.
// True when each element pair is one class: an integral or BOOL element
// bit-equal; a floating element both NaN, the same infinity, the same signed
// zero, or two finite nonzero values. A zero against a nonzero (a subnormal
// native keeps and the lane flushed, an underflow), a signed-zero difference
// or a non-finite against a finite value stays a MISMATCH on a declared row.
bool sameValueClasses(const RefValue& a, const RefValue& b) {
  if (a.type != b.type) return false;
  if (a.bits.size() != b.bits.size()) return false;
  const bool integral = refIsIntegralType(a.type);
  for (size_t i = 0; i < a.bits.size(); ++i) {
    if (elementsEqual(a.type, a.bits[i], b.bits[i])) continue;
    if (integral) return false;
    const double x = refDecodeFloat(a.bits[i], a.type);
    const double y = refDecodeFloat(b.bits[i], b.type);
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    if (x == 0.0 || y == 0.0) return false;
  }
  return true;
}

// Runs `row`'s own native op over `instance` (Context + setOutputArray +
// op->execute, exactly RowDispatchDescribe.cpp's own sample-build pattern,
// now actually executing instead of only asking for output shapes).
//
// buildKernelCoverageProbeSlot (KernelLaneCoverage.cpp) leaves
// instance.slot.ident.op null whenever the row's descriptorHash is 0 -- the
// legacy-identity case, where the row resolves purely through
// slot.legacy.legacyOpType/legacyOpNum. That is NOT "no native ground
// truth": it is the exact situation nativeSlotRegionRejection
// (NativeSlotRegion.cpp) and NativeSlotRegion's own constructor already
// handle for a plan's legacy slot, by resolving the SAME wrapper
// (newLegacySlotOp) the plan's slot-by-slot executor runs
// (NativeDynamicShapePlan_cuda_stubs.cpp's platformExecuteSlot calls
// `slot.ident.op->execute(&context)` on exactly this wrapper for a CPU
// legacy slot). Resolve it here too instead of declining; the wrapper is a
// real DeclarableOp, so everything below (setOutputArray,
// setShapeFunctionOverride(false), execute()) runs unchanged.
// runNative's body over caller-chosen `inputs`/`sampleOutputs` (the instance's
// own, or the fp64 truth run's widened copies of them): the instance supplies
// the op identity and its args.
//
// `helpersAllowed` false is that native run. True runs the same call the way a caller does, a
// platform helper taking it when one admits it (DelegationValueSweep.h); `helperRan` then receives
// whether one did.

// Whether a platform helper took the op run inside this scope, or an op nested in it: the op-timing
// tracker's own mark (DeclarableOp::execute sets it whenever a helper is invoked), read one level
// above the op so the op's own bookkeeping does not clear it first.
class HelperRunProbe {
 public:
  HelperRunProbe() : _tracker(graph::getIndirectHelperTracker()), _depth(_tracker.depth) {
    _tracker.anyHelperUsed = false;
    _tracker.enter();
  }
  ~HelperRunProbe() { end(); }
  bool end() {
    if (_ended) return _ran;
    _ended = true;
    _ran = _tracker.anyHelperUsed;
    _tracker.anyHelperUsed = false;
    _tracker.depth = _depth;
    return _ran;
  }
  HelperRunProbe(const HelperRunProbe&) = delete;
  HelperRunProbe& operator=(const HelperRunProbe&) = delete;

 private:
  graph::IndirectHelperTracker& _tracker;
  int _depth;
  bool _ended = false;
  bool _ran = false;
};

bool runSampleUnderThreadDelegation(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& sampleOutputs, bool helpersAllowed, bool* helperRan,
                                    std::string& error) {
  if (helperRan != nullptr) *helperRan = false;
  ops::DeclarableOp* op = instance.slot.ident.op;
  ops::DeclarableOp* legacyWrapper = nullptr;
  if (op == nullptr) {
    const int legacyType = instance.slot.legacy.legacyOpType;
    const int legacyNum = instance.slot.legacy.legacyOpNum;
    if (legacyType != graph::LEGACY_NOT_SET && legacyNum >= 0) {
      legacyWrapper = graph::newLegacySlotOp(legacyType, legacyNum);
    }
    op = legacyWrapper;
  }
  if (op == nullptr) {
    error = "row has no declarable op (a legacy identity)";
    return false;
  }
  std::vector<NDArray*> nativeShapedOutputs;
  auto release = [&]() {
    for (NDArray* view : nativeShapedOutputs) delete view;
    delete legacyWrapper;
  };
  try {
    Context ctx(1);
    const int n = static_cast<int>(inputs.size());
    for (int i = 0; i < n; ++i) ctx.setInputArray(i, inputs[static_cast<size_t>(i)]);
    if (ctx.fastpath_in().size() < static_cast<size_t>(n)) ctx.fastpath_in().resize(static_cast<size_t>(n), nullptr);
    graph::setSlotArguments(ctx, instance.slot.args, instance.slot.legacy.legacyOpType);
    ctx.setShapeFunctionOverride(false);
    ctx.allowHelpers(helpersAllowed);
    // A legacy identity's sample outputs keep the dispatch's index-space
    // shape (buildRowSampleInstance), which the op itself does not accept:
    // a legacy reduction's own shape function produces the scalar or reduced
    // shape. The op writes through a view of the same buffer in that shape;
    // the element order is the same C order, so the comparison below reads
    // the sample array unchanged. A different element count is a real
    // sample/op disagreement, reported, never reshaped around.
    std::vector<NDArray*> outputs = sampleOutputs;
    if (legacyWrapper != nullptr) {
      // The caller-provided outputs are installed before the shape function
      // runs, as for a plan slot: a generator call with no input (Linspace)
      // takes its shape from them. The native-shaped views replace them below.
      for (size_t k = 0; k < outputs.size(); ++k) ctx.setOutputArray(static_cast<int>(k), outputs[k]);
      ShapeList inShapes;
      for (NDArray* input : inputs) inShapes.push_back(const_cast<LongType*>(input->shapeInfo()));
      ShapeList* nativeShapes = op->calculateOutputShape(&inShapes, ctx);
      const size_t produced = nativeShapes == nullptr ? 0 : static_cast<size_t>(nativeShapes->size());
      if (produced != outputs.size()) {
        delete nativeShapes;
        error = "the legacy op's shape function produces " + std::to_string(produced) +
                " output(s), the row sample has " + std::to_string(outputs.size());
        release();
        return false;
      }
      for (size_t k = 0; k < outputs.size(); ++k) {
        const LongType* nativeInfo = nativeShapes->at(static_cast<int>(k));
        NDArray* sample = outputs[k];
        if (shape::equalsSoft(nativeInfo, sample->shapeInfo())) continue;
        if (shape::length(nativeInfo) != sample->lengthOf()) {
          error = "the legacy op's shape function sizes output " + std::to_string(k) + " at " +
                  std::to_string(shape::length(nativeInfo)) + " elements, the row sample at " +
                  std::to_string(sample->lengthOf());
          delete nativeShapes;
          release();
          return false;
        }
        const int rank = shape::rank(nativeInfo);
        std::vector<LongType> extents(shape::shapeOf(nativeInfo), shape::shapeOf(nativeInfo) + rank);
        LongType* viewInfo = rank == 0 ? ShapeBuilders::createScalarShapeInfo(sample->dataType())
                                       : ShapeBuilders::createShapeInfo(sample->dataType(), 'c', extents);
        // The view shares the sample's DataBuffer, host and device sides both. Wrapping only
        // sample->buffer() (the host pointer) made a second DataBuffer: on a device backend the
        // op wrote that buffer's device side, which died with the view, and the sample's host
        // side this comparison reads kept its initial zeros (every legacy reduction read
        // native=0 on CUDA). The constructor caches its own copy of viewInfo.
        NDArray* view = new NDArray(sample->dataBuffer(), viewInfo, sample->getContext(), sample->offset());
        delete[] viewInfo;
        nativeShapedOutputs.push_back(view);
        outputs[k] = view;
      }
      delete nativeShapes;
    }
    for (size_t k = 0; k < outputs.size(); ++k) ctx.setOutputArray(static_cast<int>(k), outputs[k]);
    // A validation status (e.g. BAD_DIMENSIONS from validateInputDimensionsMatch)
    // is native rejecting the instance: its outputs were never written, so they
    // are not a baseline to compare a lane against.
    // A drawing row draws from the same generator the lanes' RUNTIME_STATE
    // operands are staged from.
    ctx.setRandomGenerator(referenceGenerator());
    HelperRunProbe helperProbe;
    const Status status = op->execute(&ctx);
    if (helperRan != nullptr) *helperRan = helperProbe.end();
    release();
    if (status != Status::OK) {
      error = "native execution returned status " + std::to_string(static_cast<int>(status));
      return false;
    }
    return true;
  } catch (std::exception& e) {
    error = e.what();
    release();
    return false;
  } catch (...) {
    error = "native execution threw a non-std::exception";
    release();
    return false;
  }
}

bool runSampleWith(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                   const std::vector<NDArray*>& sampleOutputs, bool helpersAllowed, bool* helperRan,
                   std::string& error) {
  if (helpersAllowed) {
    return runSampleUnderThreadDelegation(instance, inputs, sampleOutputs, true, helperRan, error);
  }
  // The baseline is libnd4j's own kernel. A platform helper (oneDNN, ACL,
  // cuDNN) or an external BLAS is a delegation with its own association,
  // tested native vs helper, never the oracle the catalog lanes are held to.
  // The scope is held for the native run only: it withdraws platform helpers
  // on the thread (env_helpersAllowed), whatever the Context allows, so a run
  // that is to reach a helper cannot be inside it.
  const BlasHelper::ThreadDelegationOff ownGemm;
  return runSampleUnderThreadDelegation(instance, inputs, sampleOutputs, false, helperRan, error);
}

bool runNativeWith(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                   const std::vector<NDArray*>& sampleOutputs, std::string& error) {
  return runSampleWith(instance, inputs, sampleOutputs, /*helpersAllowed=*/false, nullptr, error);
}

bool runNative(const RowSampleInstance& instance, std::string& error) {
  return runNativeWith(instance, instance.inputs, instance.outputs, error);
}

// Admits + emits `dispatch` on a freshly default-constructed `Lane`, feeding
// `inputs` through the harness's own data channel (RefLaneCore::suppliedInputs
// -- outside the documented per-lane interface, RefWholeLane/RefStreamedLane's
// only extension of it). Returns "" and the emitted outputs, or a non-empty
// `error` (REFERENCE_DECLINES / a RefContractViolation / any other exception
// -- NATIVE_THREW's reference-lane analogue has no separate name because an
// unadmitted or throwing lane is always this function's only failure path).
// `inputs` is positionally whatever the caller built it from (a
// RowSampleInstance's own canned sample, or an arbitrary EagerInvocation's
// real operands) -- this function has no sample-building opinion of its own.
// `scratch`, when given, receives the lane's plan-owned scratch after the
// dispatch (one RefValue per ordinal, typed d.compute).
// `generator` is where the dispatch's RUNTIME_STATE operands start: the sample
// sweep's fixed referenceGenerator(), or an eager call's own generator. Read,
// never advanced, so both reference lanes of one evaluation see the same state.
// `written`, when given, receives every input the dispatch wrote in place
// (RefLaneCore::storeInputTensor): its ordinal and the whole array as the lane
// left it, the in-place write native performs on that input's own buffer.
// The oracle is libnd4j's own kernel (runSampleWith runs native the same way),
// so admission and emission run with platform helpers and external BLAS
// withdrawn on this thread: a registered helper is a delegation tested against
// that kernel separately, and never decides whether any lane presents a call
// (ADR-0201 Decision 4.4).
// `priorOutputs`, when given, is what each output array held BEFORE the call
// (snapshotOutputs): the lane starts from it, as native's kernel starts from its
// output buffers -- kv_scatter_dynamic's status output is read-modify-write
// (kvRecordOutOfRange keeps the first recorded failure). Without it, an output is
// content-less and reading it before a stage writes it THROWs
// (RefLaneCore::loadOutputTensor).
template <typename Lane>
bool runLane(const KernelLane<Lane>& table, const RowDispatch& dispatch, const std::vector<NDArray*>& inputs,
             std::vector<RefValue>& outputs, std::string& error, std::vector<RefValue>* scratch = nullptr,
             const graph::RandomGenerator& generator = referenceGenerator(),
             std::vector<std::pair<size_t, RefValue>>* written = nullptr,
             const std::vector<RefValue>* priorOutputs = nullptr,
             const std::vector<RefValue>* suppliedValues = nullptr) {
  const BlasHelper::ThreadDelegationOff ownKernel;
  Lane admission;
  const std::string declineWhy = admitDispatch(admission, table, dispatch).text();
  if (!declineWhy.empty()) {
    error = "REFERENCE_DECLINES:" + declineWhy;
    return false;
  }
  try {
    Lane lane;
    lane.suppliedInputs.clear();
    if (suppliedValues != nullptr) {
      // The inputs as values the caller already holds (foldOnReferenceLane: a plan-time description's known
      // operand values), one per kernel operand, instead of arrays.
      if (suppliedValues->size() != dispatch.slot.inputs.size())
        throw RefContractViolation("the supplied values are " + std::to_string(suppliedValues->size()) +
                                   " for a dispatch of " + std::to_string(dispatch.slot.inputs.size()) + " input(s)");
      lane.suppliedInputs = *suppliedValues;
    }
    lane.suppliedInputs.reserve(lane.suppliedInputs.size() + inputs.size() + dispatch.runtimeState.size());
    // Each input is read as its kernel operand (DispatchKernel::inputs[i] is
    // dispatch.slot.inputs[i]): a storage-view operand reads the array's raw
    // storage bits as the operand's integer type, never numerically.
    for (size_t i = 0; suppliedValues == nullptr && i < inputs.size(); ++i)
      lane.suppliedInputs.push_back(
          refValueFromArray(inputs[i], i < dispatch.slot.inputs.size() ? &dispatch.slot.inputs[i] : nullptr));
    // DispatchKernel::inputs is slot.inputs + runtimeState, in that order;
    // suppliedInputs matches it positionally for every kind that carries state.
    for (size_t state = 0; state < dispatch.runtimeState.size(); ++state)
      lane.suppliedInputs.push_back(refValueFromRuntimeState(dispatch, state, generator));
    if (priorOutputs != nullptr) {
      // beginKernelCore keeps a seeded output whose element count matches the kernel's (and re-allocates, unwritten,
      // one that does not), so a stage's read of it returns the prior content native's kernel would read.
      lane.stageOutputs = *priorOutputs;
      lane.stageOutputWritten.assign(priorOutputs->size(), 1);
    }
    emitDispatch(lane, table, dispatch);
    outputs = lane.stageOutputs;
    if (scratch != nullptr) *scratch = lane.stageScratch;
    if (written != nullptr) {
      std::vector<int> ordinals = lane.writtenInputs;
      std::sort(ordinals.begin(), ordinals.end());
      for (const int input : ordinals) written->emplace_back(static_cast<size_t>(input), lane.suppliedInputs.at(static_cast<size_t>(input)));
    }
    return true;
  } catch (const RefContractViolation& e) {
    error = std::string("CONTRACT_VIOLATION:") + e.what();
    return false;
  } catch (const std::exception& e) {
    error = std::string("LANE_THREW:") + e.what();
    return false;
  } catch (...) {
    error = "LANE_THREW: a non-std::exception";
    return false;
  }
}

struct CellResult {
  bool ok = false;
  std::vector<RefValue> outputs;
  // The kernel operands `outputs` are typed by (dispatch.slot.outputs): a
  // native array is read as its operand (a storage view reads raw bits as the
  // integer view type) wherever it is compared with `outputs`.
  std::vector<SlotOperand> outputOperands;
  // The inputs the dispatch wrote in place (RefLaneCore::storeInputTensor), ascending by input ordinal: the whole
  // array as the lane left it, typed by `inputOperands` (dispatch.slot.inputs) like an output is by outputOperands.
  std::vector<std::pair<size_t, RefValue>> writtenInputs;
  std::vector<SlotOperand> inputOperands;
  std::string error;
};

// The k-th lane output's operand, or null when the cell carries none.
const SlotOperand* outputOperandOf(const CellResult& lane, size_t k) {
  return k < lane.outputOperands.size() ? &lane.outputOperands[k] : nullptr;
}

// The k-th kernel input's operand, or null when the cell carries none.
const SlotOperand* inputOperandOf(const CellResult& lane, size_t k) {
  return k < lane.inputOperands.size() ? &lane.inputOperands[k] : nullptr;
}

// What each of `outputs` holds now, read as its kernel operand (dispatch.slot.outputs) the way a native output is
// read for comparison: runLane's `priorOutputs`. Taken BEFORE native runs over the same arrays. "" or the reason the
// arrays cannot be read (a storage-view operand that does not bind the array).
std::string snapshotOutputs(const std::vector<NDArray*>& outputs, const RowDispatch& dispatch,
                            std::vector<RefValue>& into) {
  into.clear();
  try {
    for (size_t k = 0; k < outputs.size(); ++k) {
      if (outputs[k] == nullptr) return "output " + std::to_string(k) + " has no array to start from";
      into.push_back(refValueFromArray(outputs[k], k < dispatch.slot.outputs.size() ? &dispatch.slot.outputs[k] : nullptr));
    }
  } catch (const std::exception& e) {
    into.clear();
    return std::string("CONTRACT_VIOLATION:") + e.what();
  }
  return "";
}

template <typename Lane>
CellResult evaluateLane(const KernelLane<Lane>& table, const RowDispatch& dispatch,
                        const std::vector<NDArray*>& inputs,
                        const graph::RandomGenerator& generator = referenceGenerator(),
                        const std::vector<RefValue>* priorOutputs = nullptr,
                        const std::vector<RefValue>* suppliedValues = nullptr) {
  CellResult result;
  result.ok = runLane<Lane>(table, dispatch, inputs, result.outputs, result.error, nullptr, generator,
                            &result.writtenInputs, priorOutputs, suppliedValues);
  result.outputOperands = dispatch.slot.outputs;
  result.inputOperands = dispatch.slot.inputs;
  return result;
}

// Inverse of refValueFromArray above: writes `value`'s decoded elements into
// `array` (already shaped/dtype'd by the caller -- this never resizes or
// retypes it) through NDArray's own typed accessor (NDArray::p<T>, never a
// raw byte copy, matching the read side's own contract exactly). Throws
// RefContractViolation on an element-count mismatch instead of silently
// truncating/padding: a caller-supplied output that does not match what the
// reference lane produced is a contract break, not a shape to coerce.
//
// `operand` is the kernel operand `value` was produced for. A storage view
// (SlotOperand::liveType set) is written back as RAW STORAGE BITS: each
// element's integer view word goes into the array's element bytes unchanged
// (the inverse of refValueFromArray's view read), never through p<>.
void refValueIntoArray(const RefValue& value, NDArray* array, const SlotOperand* operand = nullptr) {
  const LongType n = array->lengthOf();
  if (static_cast<size_t>(n) != value.bits.size()) {
    throw RefContractViolation("reference lane output holds " + std::to_string(value.bits.size()) +
                               " element(s), the caller's output array holds " + std::to_string(n));
  }
  if (operand != nullptr && operand->liveType != DataType::UNKNOWN) {
    if (value.type != operand->type || !operandBindsLive(*operand, array->dataType()))
      throw RefContractViolation("a storage-view output (" + DataTypeUtils::asString(operand->type) + " over " +
                                 DataTypeUtils::asString(operand->liveType) + ") holds a " +
                                 DataTypeUtils::asString(value.type) + " value for an array stored as " +
                                 DataTypeUtils::asString(array->dataType()));
    const size_t width = static_cast<size_t>(DataTypeUtils::sizeOf(array->dataType()));
    if (width == 0 || width > sizeof(uint64_t))
      throw RefContractViolation("a storage-view output binds an array whose element is " + std::to_string(width) +
                                 " byte(s)");
    NDArray::preparePrimaryUse({array}, {});
    for (LongType i = 0; i < n; ++i) {
      auto* bytes = static_cast<uint8_t*>(array->bufferWithOffset(array->getOffset(i) - array->offset()));
      const uint64_t word = value.bits[static_cast<size_t>(i)];
      for (size_t b = 0; b < width; ++b) bytes[b] = static_cast<uint8_t>(word >> (b * 8));
    }
    NDArray::registerPrimaryUse({array}, {});
    return;
  }
  const bool integral = refIsIntegralType(value.type);
  for (LongType i = 0; i < n; ++i) {
    if (integral) {
      array->p<int64_t>(i, refDecodeInt(value.bits[static_cast<size_t>(i)], value.type));
    } else {
      writeDoubleElement(array, i, refDecodeFloat(value.bits[static_cast<size_t>(i)], value.type));
    }
  }
}

// `nativeInputs` are the arrays native ran over: an input the dispatch wrote in place is compared with the array native
// left in that buffer, exactly as an output is (a row that writes no input never reads them).
std::string verdictAgainstNative(const CellResult& lane, bool nativeOk, const std::string& nativeError,
                                 const std::vector<NDArray*>& nativeOutputs,
                                 const std::vector<NDArray*>& nativeInputs = {}) {
  if (!lane.ok) {
    // The admission rejection text (runLane's declineWhy) is free-form --
    // stage/row-name-qualified prose such as batched_gemm's own
    // "stage 0: batched_gemm: an operand-list contraction addresses each
    // (left, right) pair itself" -- and emitCell's REFERENCE_CELL line packs
    // the verdict into one whitespace-free field
    // (KernelSpecCatalogConsistencyTest's REFERENCE_CELL regex, and its own
    // verdictKey split on the FIRST colon, both assume that). Collapse to
    // the fixed token here, exactly like CONTRACT_VIOLATION right below, and
    // let the caller attach the real reason as a separate
    // REFERENCE_CELL_DETAIL line (referenceDeclineDetail) instead of
    // embedding arbitrary prose inside a single-token field.
    if (lane.error.rfind("REFERENCE_DECLINES:", 0) == 0) return "REFERENCE_DECLINES";
    if (lane.error.rfind("CONTRACT_VIOLATION:", 0) == 0) return "CONTRACT_VIOLATION";
    return "LANE_THREW";
  }
  // nativeError is an e.what() string -- free-form prose, same as declineWhy
  // above -- so the verdict is the bare token and the caller attaches the
  // text as a REFERENCE_CELL_DETAIL line.
  if (!nativeOk) return "NATIVE_THREW";
  if (lane.outputs.size() != nativeOutputs.size()) return "MISMATCH:output-count";
  for (size_t k = 0; k < lane.outputs.size(); ++k) {
    // Native's array is read as the kernel operand the lane output was produced
    // for: a storage view compares raw storage bits at the integer view type.
    const RefValue nativeValue = refValueFromArray(nativeOutputs[k], outputOperandOf(lane, k));
    if (!bitsEqual(lane.outputs[k], nativeValue)) return "MISMATCH";
  }
  for (const auto& written : lane.writtenInputs) {
    if (written.first >= nativeInputs.size() || nativeInputs[written.first] == nullptr) return "MISMATCH";
    const RefValue nativeValue = refValueFromArray(nativeInputs[written.first], inputOperandOf(lane, written.first));
    if (!bitsEqual(written.second, nativeValue)) return "MISMATCH";
  }
  return "MATCH";
}

// MODE_DIVERGENCE's own detail: the first output element where `whole` and
// `streamed` disagree (repeating bitsEqual's per-bit scan to find *which*
// element), that element's whole/streamed value and, when native itself ran,
// its own value at the same position -- so these cells (previously evidence-
// free: no REFERENCE_CELL_DETAIL line ever fired for MODE_DIVERGENCE, see
// formatKernelReferenceLaneReport's own history) are diagnosable. Decodes
// through the same typed accessor refValueFromArray uses for native (never a
// raw bit dump): refDecodeInt for an integral RefValue, refDecodeFloat
// otherwise. Empty only when `whole`/`streamed` hold the same bits in every
// output (the caller already required equal output counts before calling
// this, so a real MODE_DIVERGENCE always finds a differing element).
// One element of a RefValue as the detail lines print it: the decoded value at
// round-trip precision (17 significant digits, so two values that differ in
// their last bit never print alike) and its raw storage bits.
std::string refElementText(const RefValue& value, size_t i) {
  std::ostringstream text;
  if (refIsIntegralType(value.type)) {
    text << refDecodeInt(value.bits[i], value.type);
  } else {
    text << std::setprecision(17) << refDecodeFloat(value.bits[i], value.type);
  }
  text << "(0x" << std::hex << value.bits[i] << ")";
  return text.str();
}

std::string modeDivergenceDetail(const CellResult& wholeResult, const CellResult& streamedResult, bool nativeOk,
                                 const std::vector<NDArray*>& nativeOutputs) {
  const size_t outputs = std::min(wholeResult.outputs.size(), streamedResult.outputs.size());
  for (size_t k = 0; k < outputs; ++k) {
    const RefValue& w = wholeResult.outputs[k];
    const RefValue& s = streamedResult.outputs[k];
    const size_t n = std::min(w.bits.size(), s.bits.size());
    for (size_t i = 0; i < n; ++i) {
      if (w.type == s.type && elementsEqual(w.type, w.bits[i], s.bits[i])) continue;
      std::ostringstream detail;
      detail << "output " << k << "[" << i << "]: whole=" << refElementText(w, i)
             << " streamed=" << refElementText(s, i);
      if (nativeOk && k < nativeOutputs.size()) {
        const RefValue nativeValue = refValueFromArray(nativeOutputs[k], outputOperandOf(wholeResult, k));
        if (i < nativeValue.bits.size()) detail << " native=" << refElementText(nativeValue, i);
      }
      // How far the divergence spreads: every differing element, and the rows
      // (last-axis slices) holding one -- a whole row differing names a per-row
      // statistic (a pass value), scattered elements an elementwise step.
      const size_t rowLength = w.tile.empty() || w.tile.back() <= 0 ? n : static_cast<size_t>(w.tile.back());
      size_t differing = 0;
      std::vector<size_t> rows;
      std::vector<size_t> perRow;
      for (size_t j = i; j < n; ++j) {
        if (w.type == s.type && elementsEqual(w.type, w.bits[j], s.bits[j])) continue;
        ++differing;
        const size_t row = j / rowLength;
        if (rows.empty() || rows.back() != row) {
          rows.push_back(row);
          perRow.push_back(0);
        }
        ++perRow.back();
      }
      detail << " differing=" << differing << "/" << n << " rows=[";
      for (size_t r = 0; r < rows.size(); ++r)
        detail << (r == 0 ? "" : ",") << rows[r] << ":" << perRow[r] << "/" << rowLength;
      detail << "]";
      return detail.str();
    }
  }
  return "";
}

// MISMATCH's own detail: the first output element where this lane and native
// disagree, both values (and their storage types when those differ, which
// bitsEqual also counts as a mismatch), plus every input of the output's
// length at the same index, so an elementwise disagreement names the operand
// value it came from. Empty when the lane matched native.
std::string mismatchDetail(const CellResult& lane, const std::vector<NDArray*>& nativeOutputs,
                           const std::vector<NDArray*>& inputs) {
  if (!lane.ok || lane.outputs.size() != nativeOutputs.size()) return "";
  for (size_t k = 0; k < lane.outputs.size(); ++k) {
    const RefValue& mine = lane.outputs[k];
    const RefValue nativeValue = refValueFromArray(nativeOutputs[k], outputOperandOf(lane, k));
    if (bitsEqual(mine, nativeValue)) continue;
    std::ostringstream detail;
    detail << "output " << k;
    if (mine.type != nativeValue.type)
      detail << " type lane=" << DataTypeUtils::asString(mine.type)
             << " native=" << DataTypeUtils::asString(nativeValue.type);
    if (mine.bits.size() != nativeValue.bits.size()) {
      detail << " length lane=" << mine.bits.size() << " native=" << nativeValue.bits.size();
      return detail.str();
    }
    for (size_t i = 0; i < mine.bits.size(); ++i) {
      if (mine.type == nativeValue.type && elementsEqual(mine.type, mine.bits[i], nativeValue.bits[i])) continue;
      detail << "[" << i << "]: lane=" << refElementText(mine, i) << " native=" << refElementText(nativeValue, i);
      for (size_t j = 0; j < inputs.size(); ++j) {
        if (inputs[j] == nullptr || static_cast<size_t>(inputs[j]->lengthOf()) != mine.bits.size()) continue;
        detail << " in" << j << "=" << refElementText(refValueFromArray(inputs[j]), i);
      }
      return detail.str();
    }
    return detail.str();
  }
  // An input the dispatch wrote in place, against the array native left in that buffer.
  for (const auto& written : lane.writtenInputs) {
    std::ostringstream detail;
    detail << "written input " << written.first;
    if (written.first >= inputs.size() || inputs[written.first] == nullptr) {
      detail << " has no native array";
      return detail.str();
    }
    const RefValue& mine = written.second;
    const RefValue nativeValue = refValueFromArray(inputs[written.first], inputOperandOf(lane, written.first));
    if (bitsEqual(mine, nativeValue)) continue;
    if (mine.type != nativeValue.type)
      detail << " type lane=" << DataTypeUtils::asString(mine.type)
             << " native=" << DataTypeUtils::asString(nativeValue.type);
    if (mine.bits.size() != nativeValue.bits.size()) {
      detail << " length lane=" << mine.bits.size() << " native=" << nativeValue.bits.size();
      return detail.str();
    }
    for (size_t i = 0; i < mine.bits.size(); ++i) {
      if (mine.type == nativeValue.type && elementsEqual(mine.type, mine.bits[i], nativeValue.bits[i])) continue;
      detail << "[" << i << "]: lane=" << refElementText(mine, i) << " native=" << refElementText(nativeValue, i);
      return detail.str();
    }
    return detail.str();
  }
  return "";
}

void countVerdict(std::map<std::string, int>& totals, const std::string& verdict) {
  const size_t colon = verdict.find(':');
  const std::string key = colon == std::string::npos ? verdict : verdict.substr(0, colon);
  ++totals[key];
}

void emitCell(std::ostringstream& out, std::map<std::string, int>& totals, const std::string& row,
             const std::string& dtypeName, const std::string& variant, const char* mode, const std::string& verdict,
             RowProgramKind kind) {
  out << "REFERENCE_CELL " << row << " " << dtypeName << " " << variant << " " << mode << " " << verdict
      << " kind=" << rowProgramKindName(kind) << "\n";
  countVerdict(totals, verdict);
}

// The RefContractViolation::what() text runLane folded into the bare
// "CONTRACT_VIOLATION:" prefix of lane.error (verdictAgainstNative collapses
// it further, to just "CONTRACT_VIOLATION", for the verdict token). Empty
// unless this cell actually threw one.
std::string contractViolationDetail(const CellResult& lane) {
  static const std::string kPrefix = "CONTRACT_VIOLATION:";
  if (lane.ok || lane.error.rfind(kPrefix, 0) != 0) return "";
  return lane.error.substr(kPrefix.size());
}

// The admission decline text (runLane's declineWhy) verdictAgainstNative
// collapsed to the bare "REFERENCE_DECLINES" token -- same split as
// contractViolationDetail above, for the same reason: declineWhy is
// free-form prose (op/stage-name-qualified, e.g. batched_gemm's own
// "stage 0: batched_gemm: an operand-list contraction addresses each (left,
// right) pair itself") that would otherwise land, unparseable, inside the
// REFERENCE_CELL line's single-token verdict field. Empty unless this cell
// actually declined.
std::string referenceDeclineDetail(const CellResult& lane) {
  static const std::string kPrefix = "REFERENCE_DECLINES:";
  if (lane.ok || lane.error.rfind(kPrefix, 0) != 0) return "";
  return lane.error.substr(kPrefix.size());
}

// Keep free-form diagnostics separate from the fixed REFERENCE_CELL line parsed by platform-tests.
void emitCellDetail(std::ostringstream& out, const std::string& row, const std::string& dtypeName,
                    const std::string& variant, const char* mode, const std::string& message) {
  out << "REFERENCE_CELL_DETAIL " << row << " " << dtypeName << " " << variant << " " << mode << " " << message
      << "\n";
}

// Record the selected plan for a sample with an FP8 input. The invocation describes the plan that was admitted;
// the carried candidate below is a separate query and does not assert that admission tried or selected it.
void emitFp8PlanDetail(std::ostringstream& out, const KernelSpec& rowSpec, const std::string& dtypeName,
                       const std::string& variant, const RowDispatch& dispatch, const RowSampleInstance& instance) {
  const auto typeNames = [](const std::vector<DataType>& types) {
    std::string text;
    for (size_t i = 0; i < types.size(); ++i) {
      if (i > 0) text += ",";
      text += DataTypeUtils::asString(types[i]);
    }
    return text;
  };
  std::ostringstream message;
  if (dispatch.kind != RowProgramKind::MAP || dispatch.map.invocation.spec == nullptr) {
    message << "no-map-invocation kind=" << rowProgramKindName(dispatch.kind);
  } else {
    const KernelExprInvocation& invocation = dispatch.map.invocation;
    message << "spec=" << invocation.spec->name << " storage=" << DataTypeUtils::asString(invocation.storage)
            << " valueStorage=" << DataTypeUtils::asString(invocation.valueStorage)
            << " compute=" << DataTypeUtils::asString(invocation.compute)
            << " convertInputsToOutput=" << (invocation.convertInputsToOutput ? 1 : 0) << " inputs="
            << typeNames(invocation.inputs) << " outputs=" << typeNames(invocation.outputs) << " carriedOutput="
            << (fp8CarriedOutput(invocation) ? 1 : 0);
    if (invocation.signature == nullptr) {
      message << " signature=none";
    } else {
      message << " signature.compute=" << static_cast<int>(invocation.signature->compute) << " signature.outputRule="
              << static_cast<int>(invocation.signature->outputRule) << " signature.sameInputTypes="
              << (invocation.signature->sameInputTypes ? 1 : 0) << " signature.output="
              << invocation.signature->output << " signature.inputs=";
      for (size_t i = 0; i < invocation.signature->inputs.size(); ++i) {
        if (i > 0) message << ",";
        message << invocation.signature->inputs[i];
      }
    }
  }
  // Describe a carried candidate over the slot tuple. A restated MAP can have different invocation operands;
  // those are reported separately above.
  std::vector<DataType> inputTypes;
  for (const SlotOperand& operand : dispatch.slot.inputs) inputTypes.push_back(operand.type);
  std::vector<DataType> outputTypes;
  for (const SlotOperand& operand : dispatch.slot.outputs) outputTypes.push_back(operand.type);
  std::vector<DataType> carriedInputs;
  DataType carriedOutput = DataType::UNKNOWN;
  std::string carryReason;
  const auto callMode = slotFp8CallMode(instance.descriptor);
  const bool carried = fp8CarriedTuple(rowSpec, inputTypes, outputTypes.empty() ? DataType::UNKNOWN : outputTypes[0],
                                      callMode, carriedInputs, carriedOutput, carryReason);
  message << " row=" << rowSpec.name << " carriedCandidate=" << (carried ? 1 : 0) << " callMode="
          << static_cast<int>(callMode) << " slotInputs=" << typeNames(inputTypes)
          << " slotOutputs=" << typeNames(outputTypes) << " carriedInputs=" << typeNames(carriedInputs)
          << " carriedOutputType=" << DataTypeUtils::asString(carriedOutput) << " carryReason=[" << carryReason << "]";
  emitCellDetail(out, rowSpec.name, dtypeName, variant, "both", "fp8-plan " + message.str());
}

// Same split as contractViolationDetail/referenceDeclineDetail above, for
// runLane's "LANE_THREW:" + e.what() (its catch (const std::exception&)
// branch) and "LANE_THREW: a non-std::exception" (its catch (...) branch).
// Before this, verdictAgainstNative's collapse to the bare "LANE_THREW"
// token discarded e.what() entirely -- the real exception text (the one
// piece of evidence that distinguishes one LANE_THREW cell's root cause
// from another's) never reached the report at all. Empty unless this cell
// actually threw.
std::string laneThrewDetail(const CellResult& lane) {
  static const std::string kPrefix = "LANE_THREW:";
  if (lane.ok || lane.error.rfind(kPrefix, 0) != 0) return "";
  return lane.error.substr(kPrefix.size());
}

// A cell whose sample instance could not be built (the row's native shape
// function threw, or the instance carries a rejection such as "every output
// is empty"). No slot descriptor exists, so dispatchSlot never ran and there
// is no RowProgramKind to name: the line keeps emitCell's fixed
// "<row> <dtype> <variant> <mode> <verdict> kind=<kind>" shape with the bare
// SAMPLE_INVALID token and kind=n/a (the report's own "not applicable"
// rendering), and the free-form reason goes on a REFERENCE_CELL_DETAIL line
// -- the same split REFERENCE_DECLINES / CONTRACT_VIOLATION use, so prose
// never lands inside the single-token verdict field.
void emitSampleInvalidCell(std::ostringstream& out, std::map<std::string, int>& totals, const std::string& row,
                           const std::string& dtypeName, const std::string& variant, const std::string& reason) {
  out << "REFERENCE_CELL " << row << " " << dtypeName << " " << variant << " both SAMPLE_INVALID kind=n/a\n";
  countVerdict(totals, "SAMPLE_INVALID");
  emitCellDetail(out, row, dtypeName, variant, "both", reason);
}

// ── RowGraph faithfulness: the native op is the baseline ────────────────────
// A RowGraph (ADR-0156) claims to be native's own program: each node names
// the row native calls at that step. Executing every node through its OWN
// row's native op, in declared order, must therefore reproduce the composite
// native op bit-for-bit. This holds or fails before any lane is involved: a
// graph that fails it is not native's program, and a lane mismatch on a
// faithful graph is the materializer's or the lane's own bug. Every declared
// graph is checked, wired (KernelSpec::composite) or not, so a graph proves
// itself against native before it is registered.
struct GraphReplayStore {
  std::vector<NDArray*> arrays;
  std::vector<LongType*> shapeInfos;
  ~GraphReplayStore() {
    for (NDArray* array : arrays) delete array;
    for (LongType* info : shapeInfos) delete[] info;
  }
};

// One node's row, run natively over `operands` exactly as runNative runs a
// row (libnd4j's own kernel: platform helpers and external BLAS off). Its
// `count` results -- 1 for a single-result node, 1 + moreResults for a
// multi-result one (ADR-0184 D2) -- are allocated from the row's own shape
// function, in output order, and owned by `store`. Empty, with `error`, when
// the call fails or the row returns a different number of results.
std::vector<NDArray*> runRowNativelyResults(const std::string& rowName, const std::vector<NDArray*>& operands,
                                            const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                            const std::vector<bool>& bArgs, size_t count, GraphReplayStore& store,
                                            std::string& error) {
  std::vector<NDArray*> results;
  SlotDescriptor call;
  if (!rowCallSlot(rowName, iArgs, tArgs, bArgs, call, error)) return results;
  const bool legacyCall = call.legacyFamily != graph::LEGACY_NOT_SET && call.legacyOpNum >= 0;
  ops::DeclarableOp* legacyWrapper = legacyCall ? graph::newLegacySlotOp(call.legacyFamily, call.legacyOpNum) : nullptr;
  ops::DeclarableOp* op =
      legacyCall ? legacyWrapper
                 : (call.opHash != 0 ? ops::OpRegistrator::getInstance().getOperation(call.opHash) : nullptr);
  if (op == nullptr) {
    error = rowName + " has neither a declarable op nor a legacy wrapper";
    return results;
  }
  try {
    Context ctx(1);
    ShapeList shapes;
    const int n = static_cast<int>(operands.size());
    for (int i = 0; i < n; ++i) {
      ctx.setInputArray(i, operands[static_cast<size_t>(i)]);
      shapes.push_back(const_cast<LongType*>(operands[static_cast<size_t>(i)]->shapeInfo()));
    }
    if (ctx.fastpath_in().size() < static_cast<size_t>(n)) ctx.fastpath_in().resize(static_cast<size_t>(n), nullptr);
    bindSlotArguments(ctx, call);
    ctx.setShapeFunctionOverride(false);
    ctx.allowHelpers(false);
    const BlasHelper::ThreadDelegationOff ownGemm;
    ShapeList* inferred = op->calculateOutputShape(&shapes, ctx);
    const int produced = inferred == nullptr ? 0 : inferred->size();
    if (produced != static_cast<int>(count)) {
      delete inferred;
      delete legacyWrapper;
      error = rowName + "'s shape function gives " + std::to_string(produced) + " results, the node declares " +
              std::to_string(count);
      return results;
    }
    for (int k = 0; k < produced; ++k) {
      const LongType* resultInfo = inferred->at(k);
      const DataType type = ArrayOptions::dataType(resultInfo);
      const int rank = shape::rank(resultInfo);
      std::vector<LongType> extents(shape::shapeOf(resultInfo), shape::shapeOf(resultInfo) + rank);
      LongType* info = rank == 0 ? ShapeBuilders::createScalarShapeInfo(type)
                                 : ShapeBuilders::createShapeInfo(type, 'c', extents);
      store.shapeInfos.push_back(info);
      NDArray* result = new NDArray(info, type, false, LaunchContext::defaultContext(), true);
      store.arrays.push_back(result);
      ctx.setOutputArray(k, result);
      results.push_back(result);
    }
    delete inferred;
    const Status status = op->execute(&ctx);
    if (status != Status::OK) {
      error = rowName + " returned native status " + std::to_string(static_cast<int>(status));
      results.clear();
    }
  } catch (const std::exception& e) {
    error = rowName + " threw natively: " + e.what();
    results.clear();
  }
  delete legacyWrapper;
  return results;
}

// A single-result node's row call (runRowNativelyResults with one result).
NDArray* runRowNatively(const std::string& rowName, const std::vector<NDArray*>& operands,
                        const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                        const std::vector<bool>& bArgs, GraphReplayStore& store, std::string& error) {
  const std::vector<NDArray*> results = runRowNativelyResults(rowName, operands, iArgs, tArgs, bArgs, 1, store, error);
  return results.empty() ? nullptr : results.front();
}

// ADR-0204 (f): a CALL node's run-time tArg, element 0 of real input `index` as a double -- the value native's own
// op reads (batched_gemm_bp's alpha: one element of a floating type, or INT64).
bool readTArgInputScalar(const std::vector<NDArray*>& inputs, int index, double& value, std::string& why) {
  if (index < 0 || static_cast<size_t>(index) >= inputs.size() || inputs[static_cast<size_t>(index)] == nullptr) {
    why = "a run-time tArg names a real input the call does not hold";
    return false;
  }
  NDArray* input = inputs[static_cast<size_t>(index)];
  if (!input->isR() && input->dataType() != DataType::INT64) {
    why = "a run-time tArg names an input that is neither floating nor INT64";
    return false;
  }
  if (input->lengthOf() != 1) {
    why = "a run-time tArg names an input holding " + std::to_string(input->lengthOf()) + " elements, not one";
    return false;
  }
  value = input->e<double>(0);
  return true;
}

void writeStoreElement(NDArray* target, LongType dstOffset, const RefValue& decoded, size_t srcIdx) {
  const bool srcInt = refIsIntegralType(decoded.type);
  if (refIsIntegralType(target->dataType())) {
    const int64_t val =
        srcInt ? refDecodeInt(decoded.bits[srcIdx], decoded.type)
               : static_cast<int64_t>(refDecodeFloat(decoded.bits[srcIdx], decoded.type));
    target->p<int64_t>(dstOffset, val);
  } else {
    const double val =
        srcInt ? static_cast<double>(refDecodeInt(decoded.bits[srcIdx], decoded.type))
               : refDecodeFloat(decoded.bits[srcIdx], decoded.type);
    writeDoubleElement(target, dstOffset, val);
  }
}

int storeSliceAxis(const RowGraphNode& n) {
  for (size_t c = 0; c < n.storeCoords.size(); ++c) {
    if (rowGraphBindingUsesRoundOrdinal(n.storeCoords[c])) return static_cast<int>(c);
  }
  return -1;
}

bool resolveStoreOffsets(NDArray* value, NDArray* target, const std::vector<LongType>& coords, int sliceAxis,
                         std::vector<LongType>& dstOffsets, std::string& why) {
  if (value == nullptr) {
    why = "no value";
    return false;
  }
  if (coords.size() != static_cast<size_t>(target->rankOf())) {
    why = "a STORE_AT node's coordinates do not name one element of the output";
    return false;
  }
  if (sliceAxis >= 0) {
    std::vector<LongType> valueShape;
    std::vector<LongType> targetShape;
    for (int a = 0; a < value->rankOf(); ++a) valueShape.push_back(value->sizeAt(a));
    for (int a = 0; a < target->rankOf(); ++a) targetShape.push_back(target->sizeAt(a));
    if (!rowGraphSliceMatchesOutput(valueShape, targetShape, sliceAxis)) {
      why = "a slice STORE_AT node's value shape does not match the output's slice on the ordinal axis";
      return false;
    }
    for (size_t a = 0; a < coords.size(); ++a) {
      if (static_cast<int>(a) == sliceAxis) {
        if (coords[a] < 0 || coords[a] >= targetShape[a]) {
          why = "a STORE_AT slice coordinate lies outside the output";
          return false;
        }
      } else if (coords[a] != 0) {
        why = "a STORE_AT slice node's non-ordinal coordinate must be 0";
        return false;
      }
    }
    const LongType sliceDim = targetShape[static_cast<size_t>(sliceAxis)];
    LongType strideAfter = 1;
    for (int a = sliceAxis + 1; a < target->rankOf(); ++a) strideAfter *= targetShape[static_cast<size_t>(a)];
    const LongType sliceCoord = coords[static_cast<size_t>(sliceAxis)];
    const LongType count = value->lengthOf();
    dstOffsets.resize(static_cast<size_t>(count));
    for (LongType e = 0; e < count; ++e) {
      const LongType outer = e / strideAfter;
      const LongType inner = e % strideAfter;
      dstOffsets[static_cast<size_t>(e)] = (outer * sliceDim + sliceCoord) * strideAfter + inner;
    }
    return true;
  }
  LongType offset = 0;
  for (int axis = 0; axis < target->rankOf(); ++axis) {
    const LongType dim = target->sizeAt(axis);
    const LongType coord = coords[static_cast<size_t>(axis)];
    if (coord < 0 || coord >= dim) {
      why = "a STORE_AT coordinate lies outside the output";
      return false;
    }
    offset = offset * dim + coord;
  }
  dstOffsets.assign(1, offset);
  return true;
}

// The harness's RowGraph node action: each node's own row, run natively
// (runRowNatively), its result held by `store`.
struct NativeReplayPolicy {
  using Value = NDArray*;
  const std::vector<NDArray*>& inputs;
  const std::vector<NDArray*>& outputs;
  GraphReplayStore& store;
  std::vector<RefValue>* nodeValues;
  // ADR-0184 D2: each multi-result node's intermediate results 1..R-1 ([node][k - 1]; empty for a result written
  // to a real output), sized by the caller; null when not collected.
  std::vector<std::vector<RefValue>>* moreNodeValues = nullptr;
  // The call whose declared real outputs name each output's shape when the replay holds no output arrays of its own
  // (runRowGraphNatively: a composition probe's outputs are the walk's results, so `outputs` is the vector the walk
  // fills and clears, RowGraphWalk.h). Null when `outputs` holds the call's real output arrays (the row-sample replay).
  const SlotDescriptor* declaredOutputs = nullptr;
  // With `declaredOutputs`: each STORE_AT's target real output, allocated once from the call's declared operand and
  // held by `store` (storeAt). Indexed by real output; empty until a store needs one.
  std::vector<NDArray*> storeTargets{};
  // ADR-0205: enclosing policy (non-null inside a LOOP body walk) and current round ordinal.
  NativeReplayPolicy* parent = nullptr;
  bool hasRoundOrdinal = false;
  LongType roundOrdinalValue = 0;
  // `liftRank` (RowGraphWalk.h) is unused here: a liftable real input is
  // replayed exactly as the test instance provides it, whatever its rank --
  // native itself never reshapes the raw operand either (RowGraph.h's
  // RowValue::liftRank doc; describeRowGraph's own resolveInputOperand is
  // the same no-op). The graph's own "reshape" node normalizes it before
  // any other node reads the result.
  bool input(int index, bool /*liftRank*/, Value& out, std::string& why) {
    if (index < 0 || static_cast<size_t>(index) >= inputs.size() || inputs[static_cast<size_t>(index)] == nullptr) {
      why = "an operand has no value yet";
      return false;
    }
    out = inputs[static_cast<size_t>(index)];
    return true;
  }
  bool shapeOf(const Value& value, std::vector<LongType>& shape, std::string& why) {
    if (value == nullptr) {
      why = "no value";
      return false;
    }
    shape.clear();
    for (int axis = 0; axis < value->rankOf(); ++axis) shape.push_back(value->sizeAt(axis));
    return true;
  }
  bool outputShape(int output, std::vector<LongType>& shape, std::string& why) {
    if (declaredOutputs != nullptr) {
      // The call's declared shape, as describeRowGraph's lowering policy reads it (RowDispatchSelect.cpp's
      // outputShape): the output a dimsOfOutput node writes is never already held when that node runs.
      if (output < 0 || static_cast<size_t>(output) >= declaredOutputs->outputs.size()) {
        why = "names a real output the call does not declare";
        return false;
      }
      shape = declaredOutputs->outputs[static_cast<size_t>(output)].shape;
      return true;
    }
    if (output < 0 || static_cast<size_t>(output) >= outputs.size() ||
        outputs[static_cast<size_t>(output)] == nullptr) {
      why = "names a real output the instance does not hold";
      return false;
    }
    const Value value = outputs[static_cast<size_t>(output)];
    shape.clear();
    for (int axis = 0; axis < value->rankOf(); ++axis) shape.push_back(value->sizeAt(axis));
    return true;
  }
  bool call(size_t node, const RowGraphNode& n, const std::vector<Value>& operands, const RowGraphNodeArgs& args,
            int realOutput, Value& result, std::string& why) {
    result = runRowNatively(n.rowName, operands, args.iArgs, args.tArgs, args.bArgs, store, why);
    if (result == nullptr) return false;
    if (realOutput < 0 && nodeValues != nullptr) (*nodeValues)[node] = refValueFromArray(result);
    return true;
  }
  // ADR-0184 D2, the multi-result node's native semantics: ONE native call of the row, every result it writes.
  bool callResults(size_t node, const RowGraphNode& n, const std::vector<Value>& operands,
                   const RowGraphNodeArgs& args, const std::vector<int>& realOutputs, std::vector<Value>& results,
                   std::string& why) {
    results = runRowNativelyResults(n.rowName, operands, args.iArgs, args.tArgs, args.bArgs, realOutputs.size(),
                                    store, why);
    if (results.empty()) return false;
    if (realOutputs[0] < 0 && nodeValues != nullptr) (*nodeValues)[node] = refValueFromArray(results[0]);
    if (moreNodeValues != nullptr && node < moreNodeValues->size())
      for (size_t k = 1; k < results.size() && k - 1 < (*moreNodeValues)[node].size(); ++k)
        if (realOutputs[k] < 0) (*moreNodeValues)[node][k - 1] = refValueFromArray(results[k]);
    return true;
  }

  // ── The three ADR-0184 building blocks, reference implementations (U7
  // rowgraph-loop). Each is the NATIVE semantics the harness self-proves a
  // declared graph against -- never a lowering. ──

  // INPUT_SCALAR: element 0 of the named real input, read as the INT64 the
  // graph's OperandExtentCheck required (RowGraph.h). The reference reads the
  // element; a lowering policy lowers the load instead.
  bool scalarInput(int index, LongType& value, std::string& why) {
    if (index < 0 || static_cast<size_t>(index) >= inputs.size() || inputs[static_cast<size_t>(index)] == nullptr) {
      why = "names a real input the call does not hold";
      return false;
    }
    const Value input = inputs[static_cast<size_t>(index)];
    if (input->dataType() != DataType::INT64) {
      why = "names an input scalar of a dtype other than INT64 (the graph's extent rule must require it)";
      return false;
    }
    if (input->lengthOf() < 1) {
      why = "names an empty input as its scalar trip count";
      return false;
    }
    value = input->e<LongType>(0);
    return true;
  }

  // ADR-0204 (f): a GEMM node's run-time alpha, read as native reads it; the node then runs natively at that value.
  bool tArgInput(int index, double& value, std::string& why) { return readTArgInputScalar(inputs, index, value, why); }

  // LOOP: run the body PER ORDINAL, reentrant through walkRowGraph itself --
  // every body node is that node's own native row call, exactly as a CALL
  // node's is, so the harness's self-proving loop (declaredRowGraphs replay
  // == composite native op bits) covers the loop with no second execution
  // path. The body is SELF-CONTAINED (RowGraph.h's LOOP doc): its RowValues
  // name only its own inputs/nodes/outputs, and its real inputs are the
  // node's operands -- [0, carriedInputs) the carried state, then the
  // parent-passed values -- plus the ordinal scalar the policy materializes
  // once per round at `ordinalInput`. A child policy carries those as its
  // `inputs`; the store and nodeValues are the parent's own (a body node's
  // row call is the same native call either side would make).
  bool loop(size_t /*node*/, const RowGraphNode& n, const RowGraph& body, const SlotDescriptor& call,
            const std::vector<Value>& operands, int carriedInputs, int carriedOutputs, int ordinalInput,
            LongType trips, LongType /*maxTrips*/, Value& result, std::string& why) {
    if (static_cast<size_t>(carriedInputs) > operands.size()) {
      why = "a LOOP node names more carried inputs than it has operands";
      return false;
    }
    std::vector<Value> carried(operands.begin(), operands.begin() + carriedInputs);
    std::vector<Value> passed(operands.begin() + carriedInputs, operands.end());
    for (LongType round = 0; round < trips; ++round) {
      // The body's real inputs: the carried state, the parent-passed values,
      // and the ordinal scalar at its declared position.
      std::vector<NDArray*> bodyInputs = carried;
      bodyInputs.insert(bodyInputs.end(), passed.begin(), passed.end());
      NDArray* ordinal = nullptr;
      if (ordinalInput >= 0) {
        // The file's own allocation idiom (runRowNatively's, :872-876): a
        // shape info the store owns, an NDArray the store frees.
        LongType* info = ShapeBuilders::createShapeInfo(DataType::INT64, 'c', {1});
        store.shapeInfos.push_back(info);
        ordinal = new NDArray(info, DataType::INT64, false, LaunchContext::defaultContext(), true);
        store.arrays.push_back(ordinal);
        ordinal->p(0, round);
        if (static_cast<size_t>(ordinalInput) >= bodyInputs.size())
          bodyInputs.resize(static_cast<size_t>(ordinalInput) + 1, nullptr);
        bodyInputs[static_cast<size_t>(ordinalInput)] = ordinal;
      }
      const size_t declared = static_cast<size_t>(body.realInputs);
      if (bodyInputs.size() < declared) bodyInputs.resize(declared, nullptr);
      std::vector<NDArray*> bodyOutputs(static_cast<size_t>(body.realOutputs), nullptr);
      // The child shares THIS store: every array a body node's native call
      // allocates (and the ordinal above) is store-owned and freed by the
      // store's owner -- no per-array deletes here, which would double-free.
      NativeReplayPolicy child{bodyInputs, bodyOutputs, store, nullptr};
      child.parent = this;
      child.hasRoundOrdinal = ordinalInput >= 0;
      child.roundOrdinalValue = round;
      const RowGraphWalkResult walk = walkRowGraph(body, call, child, bodyOutputs);
      if (!walk.ok()) {
        why = "a LOOP body round failed: " + walk.reason;
        return false;
      }
      // The next carried state is the body's real outputs [0, carriedOutputs).
      if (static_cast<size_t>(carriedOutputs) > bodyOutputs.size()) {
        why = "a LOOP body declares fewer outputs than its node carries";
        return false;
      }
      carried.assign(bodyOutputs.begin(), bodyOutputs.begin() + carriedOutputs);
    }
    if (carriedOutputs < 1 || carried.empty()) {
      why = "a LOOP node carries no value out of its body";
      return false;
    }
    result = carried.front();
    return true;
  }

  bool roundOrdinal(LongType& value, std::string& why) const {
    if (!hasRoundOrdinal) {
      why = "ROUND_ORDINAL evaluated outside a LOOP body with an ordinal input";
      return false;
    }
    value = roundOrdinalValue;
    return true;
  }

  NativeReplayPolicy* rootPolicy() {
    NativeReplayPolicy* cur = this;
    while (cur->parent != nullptr) cur = cur->parent;
    return cur;
  }

  bool ensureStoreTarget(int realOutput, Value& target, std::string& why) {
    if (declaredOutputs != nullptr) {
      if (realOutput < 0 || static_cast<size_t>(realOutput) >= declaredOutputs->outputs.size()) {
        why = "names a real output the call does not declare";
        return false;
      }
      if (storeTargets.size() < declaredOutputs->outputs.size())
        storeTargets.resize(declaredOutputs->outputs.size(), nullptr);
      NDArray*& held = storeTargets[static_cast<size_t>(realOutput)];
      if (held == nullptr) {
        const SlotOperand& declared = declaredOutputs->outputs[static_cast<size_t>(realOutput)];
        LongType* info = declared.shape.empty() ? ShapeBuilders::createScalarShapeInfo(declared.type)
                                                : ShapeBuilders::createShapeInfo(declared.type, 'c', declared.shape);
        store.shapeInfos.push_back(info);
        held = new NDArray(info, declared.type, false, LaunchContext::defaultContext(), true);
        store.arrays.push_back(held);
      }
      target = held;
      return true;
    }
    if (realOutput < 0 || static_cast<size_t>(realOutput) >= outputs.size() ||
        outputs[static_cast<size_t>(realOutput)] == nullptr) {
      why = "names a real output the instance does not hold";
      return false;
    }
    target = outputs[static_cast<size_t>(realOutput)];
    return true;
  }

  bool parentSliceOutput(int realOutput, Value& out, std::string& why) {
    return rootPolicy()->ensureStoreTarget(realOutput, out, why);
  }

  bool storeAt(size_t /*node*/, const RowGraphNode& n, const Value& value, const std::vector<LongType>& coords,
               int realOutput, Value& written, std::string& why) {
    if (value == nullptr) {
      why = "no value";
      return false;
    }
    const int sliceAxis = storeSliceAxis(n);
    NativeReplayPolicy* owner = sliceAxis >= 0 ? rootPolicy() : this;
    Value target = nullptr;
    if (!owner->ensureStoreTarget(realOutput, target, why)) return false;
    written = target;
    std::vector<LongType> dstOffsets;
    if (!resolveStoreOffsets(value, target, coords, sliceAxis, dstOffsets, why)) return false;
    const RefValue decoded = refValueFromArray(value);
    for (size_t e = 0; e < dstOffsets.size(); ++e) writeStoreElement(target, dstOffsets[e], decoded, e);
    return true;
  }

  // KEYED_FOLD: the ascending serial fold over the elements whose key equals
  // each class -- the SERIAL association every lowering of the node serves
  // (TensorOp::TREE_FOLD's {1, 0} tree; RowGraph.h's KEYED_FOLD doc). The
  // reference runs the fold natively in the node's accumulator: DOUBLE,
  // each value widened to it, or the one iArgs[2] states, whose values are
  // already of that type (FLOAT32 rounds at every add, INT64 wraps modulo
  // 2^64). It adds in ascending index order and stores each class's sum in
  // the result row, which has the accumulator's type. keys/values stay raw
  // operands -- the row's own graph states their dtypes.
  bool keyedFold(size_t /*node*/, const RowGraphNode& n, const std::vector<Value>& operands,
                 const RowGraphNodeArgs& args, Value& result, std::string& why) {
    if (operands.size() < 2) {
      why = "a KEYED_FOLD node names no key stream";
      return false;
    }
    if (args.iArgs.size() < 2) {
      why = "a KEYED_FOLD node states no key axis or class count";
      return false;
    }
    const Value values = operands.front();
    const Value keys = operands.back();
    const LongType keyAxis = args.iArgs[1];
    const LongType classCount = args.iArgs[0];
    if (values == nullptr || keys == nullptr) {
      why = "an operand has no value yet";
      return false;
    }
    if (keyAxis < 0 || keyAxis >= keys->rankOf()) {
      why = "a KEYED_FOLD node names no key axis of its key stream";
      return false;
    }
    DataType accumulator = DataType::DOUBLE;
    if (operands.size() == 2 && args.iArgs.size() > 2) {
      accumulator = static_cast<DataType>(args.iArgs[2]);
      if (!rowGraphKeyedFoldAccumulator(accumulator)) {
        why = "a KEYED_FOLD node accumulates in DOUBLE, FLOAT32 or INT64, not " + DataTypeUtils::asString(accumulator);
        return false;
      }
      if (values->dataType() != accumulator) {
        why = "a KEYED_FOLD node stating its accumulator (" + DataTypeUtils::asString(accumulator) +
              ") folds values of that type, not " + DataTypeUtils::asString(values->dataType());
        return false;
      }
    }
    const LongType keyExtent = keys->sizeAt(static_cast<int>(keyAxis));
    // The class axis folds away: every other axis keeps its extent.
    std::vector<LongType> shape;
    for (int axis = 0; axis < values->rankOf(); ++axis) shape.push_back(values->sizeAt(axis));
    if (shape.empty() || static_cast<size_t>(shape.back()) != static_cast<size_t>(keyExtent)) {
      why = "a KEYED_FOLD node's values' last extent does not match its key stream";
      return false;
    }
    shape.pop_back();
    shape.push_back(classCount);
    // The file's own allocation idiom; the result row has the accumulator's type, which the caller narrows to its
    // own dtype through the node's normal row calls.
    LongType* info = ShapeBuilders::createShapeInfo(accumulator, 'c', shape);
    store.shapeInfos.push_back(info);
    NDArray* folded = new NDArray(info, accumulator, false, LaunchContext::defaultContext(), true);
    store.arrays.push_back(folded);
    const LongType inner = keyExtent;
    LongType outer = 1;
    for (const LongType dim : shape) outer *= dim;
    outer /= classCount;
    for (LongType row = 0; row < outer; ++row) {
      for (LongType k = 0; k < classCount; ++k) {
        if (accumulator == DataType::INT64) {
          // Unsigned adds, so the sum wraps as the lanes' two's-complement adds do.
          uint64_t sum = 0;
          for (LongType e = 0; e < inner; ++e)
            if (keys->e<LongType>(row * inner + e) == k) sum += static_cast<uint64_t>(values->e<LongType>(row * inner + e));
          folded->p(row * classCount + k, static_cast<LongType>(sum));
          continue;
        }
        if (accumulator == DataType::FLOAT32) {
          float sum = 0.0f;
          bool first = true;
          for (LongType e = 0; e < inner; ++e) {
            if (keys->e<LongType>(row * inner + e) != k) continue;
            const float value = values->e<float>(row * inner + e);
            sum = first ? value : sum + value;
            first = false;
          }
          folded->p(row * classCount + k, first ? 0.0f : sum);
          continue;
        }
        double sum = 0.0;
        bool first = true;
        for (LongType e = 0; e < inner; ++e) {
          if (keys->e<LongType>(row * inner + e) != k) continue;
          const double value = values->e<double>(row * inner + e);
          sum = first ? value : sum + value;
          first = false;
        }
        folded->p(row * classCount + k, first ? 0.0 : sum);
      }
    }
    result = folded;
    return true;
  }
};

// The graph this instance's call runs (rowGraphForCall, RowGraph.h): where
// the composite native op converts a VALUE input to its output type before
// its body, the graph casts that input first, as describeRowGraph's lowering
// of the same call does.
RowGraph instanceRowGraph(const RowGraph& declared, const RowSampleInstance& instance) {
  std::vector<DataType> inputTypes;
  inputTypes.reserve(instance.inputs.size());
  for (NDArray* input : instance.inputs)
    inputTypes.push_back(input != nullptr ? input->dataType() : DataType::UNKNOWN);
  const DataType outputType = instance.outputs.empty() || instance.outputs.front() == nullptr
                                  ? DataType::UNKNOWN
                                  : instance.outputs.front()->dataType();
  return rowGraphForCall(declared, instance.descriptor, inputTypes, outputType);
}

// Replays the call's graph (instanceRowGraph of `declared`) node by node (via
// walkRowGraph, RowGraphWalk.h) through native ops over the instance's
// inputs, every node run natively including reshape, and compares every real
// output with the composite native op's (`nativeOutputs`, already executed by
// runNative). "" when faithful, else the first disagreement (or the node
// whose native replay failed). `nodeValues`, when given, receives each
// intermediate node's native value (empty for a node writing a real output),
// indexed by the call graph's node positions; `moreNodeValues` (ADR-0184 D2)
// each multi-result node's intermediate results 1..R-1 the same way.
std::string rowGraphNativeReplayDisagreement(const RowGraph& declared, const RowSampleInstance& instance,
                                             const std::vector<NDArray*>& nativeOutputs, bool& replayFailed,
                                             std::vector<RefValue>* nodeValues = nullptr,
                                             std::vector<std::vector<RefValue>>* moreNodeValues = nullptr) {
  const RowGraph graph = instanceRowGraph(declared, instance);
  replayFailed = false;
  if (nodeValues != nullptr) nodeValues->assign(graph.nodes.size(), RefValue{});
  if (moreNodeValues != nullptr) {
    moreNodeValues->assign(graph.nodes.size(), {});
    for (size_t i = 0; i < graph.nodes.size(); ++i)
      (*moreNodeValues)[i].assign(graph.nodes[i].moreResults.size(), RefValue{});
  }
  GraphReplayStore store;
  NativeReplayPolicy policy{instance.inputs, instance.outputs, store, nodeValues, moreNodeValues};
  std::vector<NDArray*> outputs;
  const RowGraphWalkResult walk = walkRowGraph(graph, instance.descriptor, policy, outputs);
  if (walk.nodeFailed) {
    replayFailed = true;
    return walk.reason;
  }
  if (nativeOutputs.size() != outputs.size())
    return "the graph declares " + std::to_string(outputs.size()) + " outputs, native produces " +
           std::to_string(nativeOutputs.size());
  if (!walk.ok()) return walk.reason;
  for (size_t k = 0; k < outputs.size(); ++k) {
    if (outputs[k] == nullptr) return "no node writes real output " + std::to_string(k);
    const RefValue replayed = refValueFromArray(outputs[k]);
    const RefValue native = refValueFromArray(nativeOutputs[k]);
    if (replayed.type != native.type)
      return "output " + std::to_string(k) + " replays as " + DataTypeUtils::asString(replayed.type) +
             ", native stores " + DataTypeUtils::asString(native.type);
    if (replayed.bits.size() != native.bits.size())
      return "output " + std::to_string(k) + " replays " + std::to_string(replayed.bits.size()) +
             " elements, native has " + std::to_string(native.bits.size());
    for (size_t e = 0; e < replayed.bits.size(); ++e)
      if (!elementsEqual(native.type, replayed.bits[e], native.bits[e]))
        return "output " + std::to_string(k) + "[" + std::to_string(e) + "]: replay=" + refElementText(replayed, e) +
               " native=" + refElementText(native, e);
  }
  return "";
}

}  // namespace

// runRowGraphNatively is declared in ReferenceLaneHarness.h, so it is defined
// outside this file's anonymous namespace (external linkage); it still uses the
// NativeReplayPolicy/GraphReplayStore helpers declared above.
// runRowGraphNatively's own vectors double as NativeReplayPolicy's inputs/
// outputs (the same struct rowGraphNativeReplayDisagreement uses above, now
// generalized off plain vectors instead of a RowSampleInstance): a
// composition probe has no registered row's sample to hold them. Never a
// second "run a row natively" implementation.
std::string runRowGraphNatively(const RowGraph& graph, const SlotDescriptor& call,
                                const std::vector<NDArray*>& inputs, std::vector<NDArray*>& outputs) {
  // The graph THIS call runs (rowGraphForCall, RowGraph.h), exactly as describeRowGraph lowers it and instanceRowGraph
  // replays it: its DTYPE bindings bound from the call's own operand types (a quantizer's accumulator casts), then the
  // VALUE-input casts of its op. Walking the declared graph left a DTYPE binding unbound, so the walk declined a probe
  // the lane side ran. A graph of no registered op holding no DTYPE binding is returned unchanged.
  std::vector<DataType> inputTypes;
  inputTypes.reserve(inputs.size());
  for (NDArray* input : inputs) inputTypes.push_back(input != nullptr ? input->dataType() : DataType::UNKNOWN);
  const DataType outputType = call.outputs.empty() ? DataType::UNKNOWN : call.outputs.front().type;
  const RowGraph called = rowGraphForCall(graph, call, inputTypes, outputType);
  GraphReplayStore store;
  // `outputs` is the vector the walk fills (it clears it first), so real-output shapes come from the call itself.
  NativeReplayPolicy policy{inputs, outputs, store, nullptr, nullptr, &call};
  const RowGraphWalkResult walk = walkRowGraph(called, call, policy, outputs);
  if (!walk.ok()) {
    outputs.clear();
    return walk.reason;
  }
  // Every real output currently aliases a pointer store also holds (it was
  // produced by runRowNatively into store.arrays); excise exactly those
  // pointers before `store` goes out of scope so its destructor frees only
  // the intermediate scratch results, never a real output the caller now owns.
  for (NDArray* out : outputs) {
    auto& arrays = store.arrays;
    arrays.erase(std::remove(arrays.begin(), arrays.end(), out), arrays.end());
  }
  return "";
}

namespace {

// For a lane disagreeing with native on a wired RowGraph: the first node whose
// streamed-lane scratch differs from that node's own native value. A FAITHFUL
// graph makes every native node value the baseline its node must reproduce,
// so this localizes a materialization defect (describeRowGraph or a staged
// part's emission) to one node instead of the final output.
std::string rowGraphFirstDivergentNode(const RowGraph& declared, const RowSampleInstance& instance,
                                       const KernelLane<RefStreamedLane>& table, const RowDispatch& dispatch,
                                       const std::vector<RefValue>& priorOutputs) {
  // The call's own graph (instanceRowGraph): the replay below and the lane's dispatch both ran it, so node
  // positions and scratch ordinals are read off it, not off the declared graph.
  const RowGraph graph = instanceRowGraph(declared, instance);
  std::vector<RefValue> nativeNodes;
  std::vector<std::vector<RefValue>> nativeMore;
  bool replayFailed = false;
  const std::string replay =
      rowGraphNativeReplayDisagreement(declared, instance, instance.outputs, replayFailed, &nativeNodes, &nativeMore);
  if (replayFailed) return "node bisect: the native replay failed: " + replay;
  std::vector<RefValue> outputs;
  std::vector<RefValue> scratch;
  std::string error;
  if (!runLane<RefStreamedLane>(table, dispatch, instance.inputs, outputs, error, &scratch, referenceGenerator(), nullptr,
                                &priorOutputs))
    return "node bisect: the streamed lane did not run: " + error;
  int scratchCount = 0;
  const std::vector<int> ordinals = rowGraphScratchOrdinals(graph, scratchCount);
  // ADR-0184 D2: each multi-result node's later results, numbered after every result-0 ordinal (the same rule
  // describeRowGraph assigns them by).
  const std::vector<std::vector<int>> moreOrdinals = rowGraphMoreResultScratchOrdinals(graph, scratchCount);
  // The first element where `held` is not `native` widened exactly into the
  // compute-typed scratch, read in C order or (a rank-2 native) transposed;
  // -1 when it holds that value throughout.
  const auto firstMismatch = [](const RefValue& held, const RefValue& native, bool transposed) -> LongType {
    if (held.bits.size() != native.bits.size()) return 0;
    if (transposed && native.tile.size() != 2) return 0;
    const bool integral = refIsIntegralType(native.type) || refIsIntegralType(held.type);
    const LongType cols = transposed ? native.tile[1] : 1;
    const LongType rows = transposed ? native.tile[0] : 1;
    for (size_t e = 0; e < held.bits.size(); ++e) {
      // Held element e of the transposed [cols, rows] layout is native (e % rows, e / rows).
      const size_t source = transposed ? static_cast<size_t>((static_cast<LongType>(e) % rows) * cols +
                                                             static_cast<LongType>(e) / rows)
                                       : e;
      const uint64_t expected = integral ? native.bits[source]
                                         : refEncodeFloat(refDecodeFloat(native.bits[source], native.type), held.type);
      if (held.bits[e] != expected) return static_cast<LongType>(e);
    }
    return -1;
  };
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    // Result 0 at the node's own ordinal, then (ADR-0184 D2) each later result of a multi-result node at its own.
    std::vector<std::pair<int, const RefValue*>> results{{ordinals[i], &nativeNodes[i]}};
    if (i < moreOrdinals.size() && i < nativeMore.size())
      for (size_t k = 0; k < moreOrdinals[i].size() && k < nativeMore[i].size(); ++k)
        results.emplace_back(moreOrdinals[i][k], &nativeMore[i][k]);
    for (size_t r = 0; r < results.size(); ++r) {
    const int ordinal = results[r].first;
    const RefValue& native = *results[r].second;
    if (ordinal < 0 || native.bits.empty()) continue;
    const std::string where = "node bisect: node " + std::to_string(i) + " (" + graph.nodes[i].rowName + ")" +
                              (r == 0 ? std::string() : " result " + std::to_string(r));
    if (static_cast<size_t>(ordinal) >= scratch.size())
      return where + ": the lane holds no scratch ordinal " + std::to_string(ordinal);
    const RefValue& held = scratch[static_cast<size_t>(ordinal)];
    if (held.bits.size() != native.bits.size())
      return where + ": the lane's scratch holds " + std::to_string(held.bits.size()) + " elements, native " +
             std::to_string(native.bits.size());
    const LongType e = firstMismatch(held, native, false);
    if (e < 0) continue;
    // What the slot holds instead: a later stage that wrote another node's
    // value (as is, or transposed) into this node's scratch after its readers
    // ran is a scratch-liveness defect, not this node's arithmetic.
    std::string occupant = "no other node's native value";
    for (size_t j = 0; j < graph.nodes.size(); ++j) {
      if (j == i || nativeNodes[j].bits.empty()) continue;
      if (firstMismatch(held, nativeNodes[j], false) < 0) { occupant = "node " + std::to_string(j) + "'s value"; break; }
      if (firstMismatch(held, nativeNodes[j], true) < 0) {
        occupant = "node " + std::to_string(j) + "'s value transposed";
        break;
      }
    }
    return where + " first diverges at [" + std::to_string(e) + "]: lane=" +
           refElementText(held, static_cast<size_t>(e)) + " native=" + refElementText(native, static_cast<size_t>(e)) +
           "; scratch " + std::to_string(ordinal) + " holds " + occupant;
    }
  }
  return "node bisect: every intermediate node matches native; the divergence is in the real-output write";
}

// One REFERENCE_GRAPH line per (row, dtype, variant, graph) -- every graph
// declaredRowGraphs() holds that shares this row's name (ADR-0156 Decision
// 1: row->composite and every row->compositeAlternatives entry, plus any
// declared graph no row wires, reported wired=0):
//   REFERENCE_GRAPH <row> <dtype> <variant> FAITHFUL|UNFAITHFUL|REPLAY_FAILED|NATIVE_THREW|OUT_OF_DOMAIN|DOMAIN_CONTRADICTS_ADMISSION wired=<0|1> graph=<id>
// followed, when not FAITHFUL, by its REFERENCE_CELL_DETAIL-style reason.
void emitGraphFaithfulness(std::ostringstream& out, std::map<std::string, int>& totals, const KernelSpec& row,
                           const RowGraph& graph, uint32_t dtypeBit, const std::string& dtypeName,
                           const std::string& variant, const RowSampleInstance& instance) {
  std::string nativeError;
  std::string verdict;
  std::string detail;
  // The graph's own domain rule (RowGraph::operandExtent), evaluated by the same rowGraphOperandRejection
  // describeRowGraph declines with. A call outside it never runs the graph: native runs it.
  // - The row's body-described signatures do NOT admit this dtype (kernelSpecBodyDescribedDtypes): the decline is
  //   the row's own non-admission stated as a typed reason. Reported OUT_OF_DOMAIN, never replayed, never FAITHFUL.
  // - They DO admit it: the domain rule contradicts the row's admission, a defect in the row and never a pass.
  //   Reported DOMAIN_CONTRADICTS_ADMISSION, a hard failure like UNFAITHFUL/REPLAY_FAILED
  //   (KernelSpecCatalogConsistencyTest's referenceLaneHardFailures).
  // The graph's own sample is held separately by KernelSpecConsistency.cpp's crossCheckRowGraphs
  // (ROW_GRAPH_SAMPLE_OUT_OF_DOMAIN), which fails catalog registration.
  const std::string domain = rowGraphOperandRejection(graph, instance.descriptor);
  if (!domain.empty()) {
    const bool admitted = (kernelSpecBodyDescribedDtypes(row) & dtypeBit) != 0;
    verdict = admitted ? "DOMAIN_CONTRADICTS_ADMISSION" : "OUT_OF_DOMAIN";
    detail = admitted ? "the row's body-described signatures admit " + dtypeName +
                            ", but the graph's domain rule declines the cell: " + domain
                      : domain;
  } else if (!runNative(instance, nativeError)) {
    verdict = "NATIVE_THREW";
    detail = nativeError;
  } else {
    bool replayFailed = false;
    detail = rowGraphNativeReplayDisagreement(graph, instance, instance.outputs, replayFailed);
    verdict = detail.empty() ? "FAITHFUL" : (replayFailed ? "REPLAY_FAILED" : "UNFAITHFUL");
  }
  // `graph`'s position in row.composite/compositeAlternatives (ADR-0156
  // Decision 1, rowGraphCandidates): "0" for the primary composite,
  // "alt<i>" for compositeAlternatives[i], or "unwired" for a graph
  // declaredRowGraphs() holds that is not (yet) wired into this row at all
  // (the pre-existing staging-step behavior `wired=0` already reported).
  // Lets a row with more than one declared graph (every compositeAlternatives
  // row) tell its REFERENCE_GRAPH lines apart; every pre-existing single-
  // graph row still emits exactly one line per (row, dtype, variant), now
  // with graph=0 appended.
  const std::vector<const RowGraph*> candidates = rowGraphCandidates(row);
  const auto found = std::find(candidates.begin(), candidates.end(), &graph);
  const bool wired = found != candidates.end();
  const std::string graphId = !wired ? std::string("unwired")
                              : found == candidates.begin() ? std::string("0")
                                                             : "alt" + std::to_string(found - candidates.begin() - 1);
  out << "REFERENCE_GRAPH " << row.name << " " << dtypeName << " " << variant << " " << verdict
      << " wired=" << (wired ? 1 : 0) << " graph=" << graphId << "\n";
  countVerdict(totals, "GRAPH_" + verdict);
  if (!detail.empty()) out << "REFERENCE_GRAPH_DETAIL " << row.name << " " << dtypeName << " " << variant << " "
                           << detail << "\n";
}

// ── A disagreeing cell against the native baseline ──────────────────────────
// Two questions, in order (the native op is the specification):
//  1. Is native correct? nativeBaselineDetail measures native and the lane as
//     their largest ULP distance, in each output's own storage type, from an
//     fp64 truth: the same native op over the cell's own inputs widened exactly to DOUBLE,
//     its result rounded back. Native is the baseline unless it loses about
//     half its dtype's mantissa (the signature of an intermediate narrowed to
//     a smaller type), and only then is native the side to fix -- by widening.
//  2. Which ONE central lane trait, flipped, makes the spec reproduce native?
//     traitBisection re-evaluates the cell on a variant of the lane's own
//     table that differs from it in exactly that trait.

// A float's storage bits as a monotonic integer (sign-magnitude folded), so
// two same-type values' ULP distance is a plain difference. `width` <= 32.
LongType orderedFloatBits(uint64_t bits, int width) {
  const uint64_t sign = uint64_t{1} << (width - 1);
  const auto magnitude = static_cast<LongType>(bits & (sign - 1));
  return (bits & sign) != 0 ? -magnitude : magnitude;
}

// The narrowing signature: half the dtype's explicit mantissa bits, in ULPs.
LongType narrowingUlpThreshold(DataType dtype) { return LongType{1} << (elementTypeInfo(dtype).mantissaBits / 2); }

std::string nativeBaselineDetail(const RowSampleInstance& instance, DataType dtype, const CellResult& lane) {
  // The truth is the same native op over its inputs widened exactly to DOUBLE. Each output is measured in
  // its OWN storage type, so a row whose dtype is not a float (an INT32 input with a FLOAT32 output) still
  // has a truth for that output. An input that is a native float narrower than DOUBLE is widened; any
  // other input (integer, BOOL, DOUBLE) is already exact and is passed as is.
  // FLOAT8 / FLOAT8_E5M2 are native floats narrower than DOUBLE as well: their output is measured (a
  // one-rounding FLOAT32 -> FP8 store) and their input is widened exactly, so an FP8-output cell is judged.
  auto narrowFloat = [](DataType type) {
    const bool fp8 = type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2;
    return (isNativeFloatStorage(type) || fp8) &&
           elementTypeInfo(type).storageBits < elementTypeInfo(DataType::DOUBLE).storageBits;
  };
  bool anyMeasured = false;
  for (NDArray* output : instance.outputs) anyMeasured = anyMeasured || narrowFloat(output->dataType());
  if (!anyMeasured) return "truth: no output narrower than DOUBLE (row " + DataTypeUtils::asString(dtype) + ")";
  GraphReplayStore store;
  std::vector<NDArray*> inputs;
  for (NDArray* input : instance.inputs) {
    if (!narrowFloat(input->dataType())) {
      inputs.push_back(input);
      continue;
    }
    NDArray* widened = input->cast(DataType::DOUBLE);
    store.arrays.push_back(widened);
    inputs.push_back(widened);
  }
  std::vector<NDArray*> outputs;
  for (NDArray* output : instance.outputs) {
    // A measured output is computed in DOUBLE; any other output keeps its own type, so native runs with
    // every output it declares.
    const DataType truthType = narrowFloat(output->dataType()) ? DataType::DOUBLE : output->dataType();
    const int rank = output->rankOf();
    std::vector<LongType> extents(output->shapeOf(), output->shapeOf() + rank);
    LongType* info = rank == 0 ? ShapeBuilders::createScalarShapeInfo(truthType)
                               : ShapeBuilders::createShapeInfo(truthType, 'c', extents);
    store.shapeInfos.push_back(info);
    NDArray* wide = new NDArray(info, truthType, false, LaunchContext::defaultContext(), true);
    store.arrays.push_back(wide);
    outputs.push_back(wide);
  }
  std::string error;
  if (!runNativeWith(instance, inputs, outputs, error)) return "truth: native does not run widened (" + error + ")";
  // The worst measured output decides the line: one past its own threshold first, then the most native ULPs.
  bool haveWorst = false;
  TruthUlps worst;
  DataType worstType = DataType::UNKNOWN;
  bool nonFinite = false;
  for (size_t k = 0; k < outputs.size(); ++k) {
    NDArray* native = instance.outputs[k];
    if (!narrowFloat(native->dataType())) continue;
    // The lane output is typed by its kernel operand; it holds this output's values when the output's own
    // storage type binds that operand (operandBindsLive): a storage view holds the same raw bits at the
    // integer view type.
    const SlotOperand* laneOperand = outputOperandOf(lane, k);
    const bool laneHas = lane.ok && k < lane.outputs.size() && laneOperand != nullptr &&
                         operandBindsLive(*laneOperand, native->dataType()) &&
                         lane.outputs[k].bits.size() == static_cast<size_t>(native->lengthOf());
    const TruthUlps measured = truthUlpsForOutput(native, outputs[k], laneHas ? &lane.outputs[k].bits : nullptr);
    if (!measured.compared) continue;
    nonFinite = nonFinite || measured.nonFinite;
    const bool exceeds = measured.nativeUlps > narrowingUlpThreshold(native->dataType());
    const bool worstExceeds = haveWorst && worst.nativeUlps > narrowingUlpThreshold(worstType);
    if (!haveWorst || (exceeds && !worstExceeds) ||
        (exceeds == worstExceeds && measured.nativeUlps > worst.nativeUlps)) {
      worst = measured;
      worstType = native->dataType();
      haveWorst = true;
    }
  }
  if (!haveWorst) return "truth: no output narrower than DOUBLE (row " + DataTypeUtils::asString(dtype) + ")";
  return truthVerdict(worst.nativeUlps, worst.laneUlps, worstType, nonFinite);
}

struct TraitFlip {
  const char* name;
  bool (*apply)(LaneTableTraits&);
};

// Each flip returns false when the lane already declares that value.
const std::vector<TraitFlip>& traitFlips() {
  static const std::vector<TraitFlip> flips = {
      {"foldOrder=DEVICE_BLOCK",
       [](LaneTableTraits& t) {
         if (t.foldOrder == LaneFoldOrder::DEVICE_BLOCK) return false;
         t.foldOrder = LaneFoldOrder::DEVICE_BLOCK;
         return true;
       }},
      {"foldOrder=HOST_CHUNKS",
       [](LaneTableTraits& t) {
         if (t.foldOrder == LaneFoldOrder::HOST_CHUNKS) return false;
         t.foldOrder = LaneFoldOrder::HOST_CHUNKS;
         return true;
       }},
      {"fmaPolicy=SEPARATE",
       [](LaneTableTraits& t) {
         if (t.fmaPolicy == NativeFmaPolicy::SEPARATE) return false;
         t.fmaPolicy = NativeFmaPolicy::SEPARATE;
         return true;
       }},
      {"fmaPolicy=CONTRACT_ONE_PRODUCT",
       [](LaneTableTraits& t) {
         if (t.fmaPolicy == NativeFmaPolicy::CONTRACT_ONE_PRODUCT) return false;
         t.fmaPolicy = NativeFmaPolicy::CONTRACT_ONE_PRODUCT;
         return true;
       }},
      {"contractTile=1",
       [](LaneTableTraits& t) {
         if (t.contractTile == 1) return false;
         t.contractTile = 1;
         return true;
       }},
      {"contractTile=32",
       [](LaneTableTraits& t) {
         if (t.contractTile == LaneTableTraits::kMaxContractTile) return false;
         t.contractTile = LaneTableTraits::kMaxContractTile;
         return true;
       }},
  };
  return flips;
}

template <typename Lane>
std::string traitBisection(const KernelLane<Lane>& base, const RowDispatch& dispatch,
                           const RowSampleInstance& instance, const std::vector<RefValue>& priorOutputs) {
  std::string matching;
  for (const TraitFlip& flip : traitFlips()) {
    LaneTableTraits traits = base.traits;
    if (!flip.apply(traits)) continue;
    try {
      const KernelLane<Lane> variant(base.exprs, base.tensors, traits);
      const CellResult result = evaluateLane<Lane>(variant, dispatch, instance.inputs, referenceGenerator(), &priorOutputs);
      if (verdictAgainstNative(result, true, "", instance.outputs, instance.inputs) == "MATCH")
        matching += (matching.empty() ? "" : ",") + std::string(flip.name);
    } catch (const std::exception&) {
      // A variant the lane's own registration refuses is not a candidate.
    }
  }
  return matching.empty() ? "bisect: no single lane-trait flip reproduces native"
                          : "bisect: native reproduced with " + matching;
}

}  // namespace

// ReferenceTruthVerdict.h: the fp64-truth measurement and verdict nativeBaselineDetail reports, at
// reference-namespace scope so KernelPrimitiveConformance.cpp's HARNESS_TRUTH_SELFCHECK lines witness the
// same functions on constructed inputs.
TruthUlps truthUlpsForOutput(NDArray* nativeOutput, NDArray* truth, const std::vector<uint64_t>* laneBits) {
  TruthUlps result;
  const DataType type = nativeOutput->dataType();
  // Measured for FLOAT8 / FLOAT8_E5M2 as well: the call site (nativeBaselineDetail's narrowFloat) admits
  // them, so this must too, or every FP8 output stays `compared = false` and the cell is left unjudged.
  const bool fp8 = type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2;
  if (!(isNativeFloatStorage(type) || fp8) ||
      elementTypeInfo(type).storageBits >= elementTypeInfo(DataType::DOUBLE).storageBits)
    return result;
  result.compared = true;
  const int width = static_cast<int>(DataTypeUtils::sizeOf(type)) * 8;
  const RefValue native = refValueFromArray(nativeOutput);
  for (size_t i = 0; i < native.bits.size(); ++i) {
    const double truthValue = truth->e<double>(static_cast<LongType>(i));
    const double nativeValue = refDecodeFloat(native.bits[i], type);
    if (!std::isfinite(truthValue) || !std::isfinite(nativeValue)) {
      result.nonFinite = true;
      continue;
    }
    const LongType truthBits = orderedFloatBits(refEncodeFloat(truthValue, type), width);
    result.nativeUlps = std::max(result.nativeUlps, std::abs(orderedFloatBits(native.bits[i], width) - truthBits));
    if (laneBits != nullptr && i < laneBits->size())
      result.laneUlps = std::max(result.laneUlps, std::abs(orderedFloatBits((*laneBits)[i], width) - truthBits));
  }
  return result;
}

std::string truthVerdict(LongType nativeUlps, LongType laneUlps, DataType outputDtype, bool nonFinite) {
  const LongType threshold = narrowingUlpThreshold(outputDtype);
  std::ostringstream text;
  text << "truth: native " << nativeUlps << " ulp, lane " << laneUlps << " ulp"
       << (nonFinite ? " (non-finite elements skipped)" : "") << " -> ";
  if (nativeUlps > threshold) {
    text << "native loses half its mantissa: check native for a narrowed intermediate";
    if (laneUlps > threshold) text << "; lane shares it (lane evaluates native's own scalar)";
  } else {
    text << "native is the baseline: the spec must change";
  }
  return text.str();
}

bool runReferenceNative(const RowSampleInstance& instance, std::string& error) {
  return runNative(instance, error);
}

namespace {

// One sample the reference report builds: an extent of referenceSampleVariants, at the reference
// fill (VALUES) or with the row's declared edges written over it (EDGES, named "<variant>/edges").
struct ReferenceReportSample {
  std::pair<std::string, ProbeExtents> variant;
  DelegationValueClass valueClass;
  // >= 0: the cell is the row at its alternative extent set of this index (KernelSpec::alternativeSampleInputShapes,
  // alternativeSampleRow); -1: the row's own sample.
  int alternative = -1;
};

// Every referenceSampleVariants extent of `row`, then each alternative extent set ("alt<i>", ADR-0194) at the probe
// extents of its own declared shapes, and each again at its edges when the row declares edges
// (KernelSpec::operandEdges) for `dtype`: the clamp or pole a row names is a reference cell, not left to the [-2, 2)
// fill that never reaches it.
std::vector<ReferenceReportSample> referenceReportSamples(const KernelSpec& row, DataType dtype) {
  std::vector<std::pair<std::string, ProbeExtents>> variants = referenceSampleVariants(row);
  std::vector<int> alternatives(variants.size(), -1);
  for (size_t a = 0; a < row.alternativeSampleInputShapes.size(); ++a) {
    variants.emplace_back("alt" + std::to_string(a), referenceProbeExtents());
    alternatives.push_back(static_cast<int>(a));
  }
  std::vector<ReferenceReportSample> samples;
  for (size_t v = 0; v < variants.size(); ++v)
    samples.push_back({variants[v], DelegationValueClass::VALUES, alternatives[v]});
  bool declaresEdges = false;
  for (const OperandEdges& edges : row.operandEdges)
    for (DataType type : edges.dtypes)
      if (type == dtype) declaresEdges = true;
  if (declaresEdges)
    for (size_t v = 0; v < variants.size(); ++v)
      samples.push_back(
          {{variants[v].first + "/edges", variants[v].second}, DelegationValueClass::EDGES, alternatives[v]});
  return samples;
}

// The REFERENCE_* text (ReferenceLaneHarness.h) of the registered rows `selected` names, or of every registered row
// when `selected` is null: the one cell loop behind both the whole-catalog report and a row selection, so a
// selection's cells are exactly the catalog's cells for those rows.
std::string renderReferenceLaneReport(const std::set<std::string>* selected) {
    std::ostringstream out;
    std::map<std::string, int> totals;
    registerBuiltinKernelSpecs();
    const DeviceProfile device = referenceLaneDevice();

    const KernelLane<RefWholeLane>& wholeTable = RefWholeLane::table();
    const KernelLane<RefStreamedLane>& streamedTable = RefStreamedLane::table();

    for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
      if (row == nullptr) continue;
      if (selected != nullptr && selected->count(row->name) == 0) continue;
      // The dtypes native itself admits for this row (NativeTypePolicy.h's single
      // source), never the row's own hand mask: a cell native rejects is not a cell.
      const uint32_t admitted = effectiveKernelSpecDtypes(row);
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((admitted & bit.first) == 0) continue;
        const DataType dtype = kernelDTypeBitToDataType(bit.first);
        if (dtype == DataType::UNKNOWN) continue;
        for (const ReferenceReportSample& sample : referenceReportSamples(*row, dtype)) {
          const std::pair<std::string, ProbeExtents>& variant = sample.variant;
          // An alternative extent set's cell is built from the row at that set (alternativeSampleRow); every other
          // cell from the row itself. Every verdict below reads only the instance, so both get the same rules.
          KernelSpec alternativeRow;
          if (sample.alternative >= 0)
            alternativeRow = alternativeSampleRow(*row, static_cast<size_t>(sample.alternative));
          const KernelSpec& sampleRow = sample.alternative >= 0 ? alternativeRow : *row;
          // Default-constructed in place (RowSampleInstance embeds a
          // NativeSlot and is therefore non-copyable/non-movable, never
          // heap-allocated): RAII cleanup runs when this loop iteration's
          // scope ends, on every exit path, exceptions included.
          RowSampleInstance instance;
          bool edgesWritten = true;
          try {
            if (sample.valueClass == DelegationValueClass::VALUES)
              buildReferenceSampleInstance(sampleRow, dtype, device, variant.second, instance);
            else
              buildReferenceSampleInstanceForValueClass(sampleRow, dtype, device, variant.second, nullptr,
                                                        sample.valueClass, edgesWritten, instance);
          } catch (const std::exception& e) {
            emitSampleInvalidCell(out, totals, row->name, bit.second, variant.first, e.what());
            continue;
          }
          // The row's edges name only operand storage types this sample does not hold: the cell
          // would repeat the plain one.
          if (!edgesWritten) continue;
          if (!instance.rejection.empty()) {
            emitSampleInvalidCell(out, totals, row->name, bit.second, variant.first, instance.rejection);
            continue;
          }

          // Before any lane: every graph this row declares -- row->composite
          // and each of row->compositeAlternatives (ADR-0156 Decision 1),
          // plus any graph sharing this row's name that is declared but not
          // yet wired to it -- must be native's own program. An alternative
          // is deliberately admitted at a DIFFERENT real-input rank/shape
          // than this row's own sampleInputShapes (the `instance` built
          // above for the dtype/variant loop), so each graph below is
          // materialized at ITS OWN sample (rowGraphSampleRow) instead of
          // reusing `instance`.
          for (const RowGraph* graph : declaredRowGraphs()) {
            // Checked once per extent, at the reference fill. A graph is materialized at its own sample, which an
            // alternative extent set of the row does not change: its check would repeat the row's own.
            if (sample.valueClass != DelegationValueClass::VALUES || sample.alternative >= 0) break;
            if (graph == nullptr || graph->opLabel != row->name) continue;
            RowSampleInstance graphInstance;
            const KernelSpec sampleRow = rowGraphSampleRow(*row, *graph);
            try {
              buildReferenceSampleInstance(sampleRow, dtype, device, variant.second, graphInstance);
            } catch (const std::exception& e) {
              emitSampleInvalidCell(out, totals, row->name, bit.second, variant.first, e.what());
              continue;
            }
            if (!graphInstance.rejection.empty()) {
              emitSampleInvalidCell(out, totals, row->name, bit.second, variant.first, graphInstance.rejection);
              continue;
            }
            emitGraphFaithfulness(out, totals, *row, *graph, bit.first, bit.second, variant.first, graphInstance);
          }

          RowDispatch dispatch = dispatchSlot(instance.descriptor);
          if (dispatch.kind == RowProgramKind::NATIVE) {
            emitCell(out, totals, row->name, bit.second, variant.first, "both", "NO_PROGRAM", dispatch.kind);
            continue;
          }

          // The accepted admission record of an FP8 cell (see emitFp8PlanDetail): after the NATIVE early-out,
          // so a line here means admission ACCEPTED the call.
          if (dispatch.row != nullptr &&
              std::any_of(instance.inputs.begin(), instance.inputs.end(),
                          [](NDArray* input) { return input != nullptr && isFp8StorageType(input->dataType()); })) {
            emitFp8PlanDetail(out, *dispatch.row, bit.second, variant.first, dispatch, instance);
          }

          // Native writes instance.outputs in place; the lanes start from what they held before it ran.
          std::vector<RefValue> priorOutputs;
          const std::string unreadable = snapshotOutputs(instance.outputs, dispatch, priorOutputs);
          if (!unreadable.empty()) {
            emitSampleInvalidCell(out, totals, row->name, bit.second, variant.first, unreadable);
            continue;
          }

          std::string nativeError;
          const bool nativeOk = runNative(instance, nativeError);

          const CellResult wholeResult =
              evaluateLane<RefWholeLane>(wholeTable, dispatch, instance.inputs, referenceGenerator(), &priorOutputs);
          const CellResult streamedResult =
              evaluateLane<RefStreamedLane>(streamedTable, dispatch, instance.inputs, referenceGenerator(), &priorOutputs);

          std::string wholeVerdict =
              verdictAgainstNative(wholeResult, nativeOk, nativeError, instance.outputs, instance.inputs);
          std::string streamedVerdict =
              verdictAgainstNative(streamedResult, nativeOk, nativeError, instance.outputs, instance.inputs);
          // Each lane's own disagreement with native, before MODE_DIVERGENCE or
          // a declared divergence relabels it: the cells the native-baseline
          // diagnostics below explain.
          const bool wholeDisagrees = nativeOk && wholeVerdict.rfind("MISMATCH", 0) == 0;
          const bool streamedDisagrees = nativeOk && streamedVerdict.rfind("MISMATCH", 0) == 0;

          // Whole vs streamed disagreement is the more specific signal: two
          // independently-written implementations of the same math producing
          // different bits is a reference-lane (or central-template) bug
          // regardless of which one happens to also match native. This check
          // must run, and must win, before the declared-divergence downgrade
          // below: nativeDivergenceReason only ever excuses native-vs-reference
          // disagreement, never the two reference lanes disagreeing with
          // each other.
          std::string modeDivergenceMessage;
          if (wholeResult.ok && streamedResult.ok && wholeResult.outputs.size() == streamedResult.outputs.size()) {
            bool divergent = false;
            for (size_t k = 0; k < wholeResult.outputs.size() && !divergent; ++k)
              if (!bitsEqual(wholeResult.outputs[k], streamedResult.outputs[k])) divergent = true;
            if (divergent) {
              wholeVerdict = "MODE_DIVERGENCE";
              streamedVerdict = "MODE_DIVERGENCE";
              modeDivergenceMessage = modeDivergenceDetail(wholeResult, streamedResult, nativeOk, instance.outputs);
            }
          }

          // ADR-0141's declared-divergence ledger (KernelSpec::
          // nativeDivergenceReason): a plain MISMATCH (native vs this row's
          // reference-lane result) this row's own builder declared and
          // accepted downgrades to DIVERGENT_DECLARED instead of failing
          // KernelSpecCatalogConsistencyTest#referenceLaneAgreesWithNative.
          // An undeclared MISMATCH, and every MODE_DIVERGENCE/
          // CONTRACT_VIOLATION/LANE_THREW above, is untouched -- this is an
          // opt-in ledger entry, never a general tolerance. Nor does it
          // excuse a difference of value class (sameValueClasses): a
          // declared row whose lane and native disagree on a NaN, an
          // infinity, a zero or an integer element stays a MISMATCH.
          const bool divergenceDeclared = !row->nativeDivergenceReason.empty();
          const auto declaredDivergenceHolds = [&instance](const CellResult& lane) {
            if (lane.outputs.size() != instance.outputs.size()) return false;
            for (size_t k = 0; k < lane.outputs.size(); ++k)
              if (!sameValueClasses(lane.outputs[k], refValueFromArray(instance.outputs[k], outputOperandOf(lane, k))))
                return false;
            return true;
          };
          if (divergenceDeclared) {
            if (wholeVerdict == "MISMATCH" && declaredDivergenceHolds(wholeResult)) wholeVerdict = "DIVERGENT_DECLARED";
            if (streamedVerdict == "MISMATCH" && declaredDivergenceHolds(streamedResult))
              streamedVerdict = "DIVERGENT_DECLARED";
          }
          const std::string divergenceNotExcused =
              "nativeDivergence is declared but does not excuse this cell: an element differs in value class "
              "(NaN, infinity, zero or an integer value)";

          emitCell(out, totals, row->name, bit.second, variant.first, "whole", wholeVerdict, dispatch.kind);
          const std::string wholeDetail = contractViolationDetail(wholeResult);
          if (!wholeDetail.empty())
            emitCellDetail(out, row->name, bit.second, variant.first, "whole", wholeDetail);
          const std::string wholeDecline = referenceDeclineDetail(wholeResult);
          if (!wholeDecline.empty())
            emitCellDetail(out, row->name, bit.second, variant.first, "whole", wholeDecline);
          const std::string wholeThrew = laneThrewDetail(wholeResult);
          if (!wholeThrew.empty())
            emitCellDetail(out, row->name, bit.second, variant.first, "whole", wholeThrew);
          if (wholeVerdict == "DIVERGENT_DECLARED")
            emitCellDetail(out, row->name, bit.second, variant.first, "whole",
                           "nativeDivergence: " + row->nativeDivergenceReason);
          if (wholeVerdict == "NATIVE_THREW")
            emitCellDetail(out, row->name, bit.second, variant.first, "whole", "nativeError: " + nativeError);
          if (wholeVerdict == "MODE_DIVERGENCE" && !modeDivergenceMessage.empty())
            emitCellDetail(out, row->name, bit.second, variant.first, "whole", modeDivergenceMessage);
          if (wholeVerdict == "MISMATCH")
            emitCellDetail(out, row->name, bit.second, variant.first, "whole",
                           "mismatch: " + mismatchDetail(wholeResult, instance.outputs, instance.inputs));
          if (wholeVerdict == "MISMATCH" && divergenceDeclared)
            emitCellDetail(out, row->name, bit.second, variant.first, "whole", divergenceNotExcused);
          if (wholeDisagrees) {
            emitCellDetail(out, row->name, bit.second, variant.first, "whole",
                           nativeBaselineDetail(instance, dtype, wholeResult));
            emitCellDetail(out, row->name, bit.second, variant.first, "whole",
                           traitBisection(wholeTable, dispatch, instance, priorOutputs));
          }
          emitCell(out, totals, row->name, bit.second, variant.first, "streamed", streamedVerdict, dispatch.kind);
          // `dispatch` above (dispatchSlot(instance.descriptor)) ran through
          // the real selectCompositeGraph, which may have picked any of
          // row->composite/compositeAlternatives for THIS instance -- never
          // assume it is row->composite (ADR-0156 Decision 1: a future row
          // could legally have its PRIMARY sample dispatch to an
          // alternative). selectedRowGraphFor reproduces that exact
          // selection so the node bisect below walks the graph `dispatch`
          // actually ran, not a hardcoded one.
          if (streamedDisagrees && row->composite != nullptr) {
            if (const RowGraph* selected = selectedRowGraphFor(*row, instance.descriptor))
              emitCellDetail(out, row->name, bit.second, variant.first, "streamed",
                             rowGraphFirstDivergentNode(*selected, instance, streamedTable, dispatch, priorOutputs));
          }
          const std::string streamedDetail = contractViolationDetail(streamedResult);
          if (!streamedDetail.empty())
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed", streamedDetail);
          const std::string streamedDecline = referenceDeclineDetail(streamedResult);
          if (!streamedDecline.empty())
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed", streamedDecline);
          const std::string streamedThrew = laneThrewDetail(streamedResult);
          if (!streamedThrew.empty())
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed", streamedThrew);
          if (streamedVerdict == "DIVERGENT_DECLARED")
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed",
                           "nativeDivergence: " + row->nativeDivergenceReason);
          if (streamedVerdict == "NATIVE_THREW")
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed", "nativeError: " + nativeError);
          if (streamedVerdict == "MODE_DIVERGENCE" && !modeDivergenceMessage.empty())
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed", modeDivergenceMessage);
          if (streamedVerdict == "MISMATCH")
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed",
                           "mismatch: " + mismatchDetail(streamedResult, instance.outputs, instance.inputs));
          if (streamedVerdict == "MISMATCH" && divergenceDeclared)
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed", divergenceNotExcused);
          if (streamedDisagrees) {
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed",
                           nativeBaselineDetail(instance, dtype, streamedResult));
            emitCellDetail(out, row->name, bit.second, variant.first, "streamed",
                           traitBisection(streamedTable, dispatch, instance, priorOutputs));
          }
        }
      }
    }

    for (const auto& entry : totals) out << "REFERENCE_TOTALS " << entry.first << " " << entry.second << "\n";
    return out.str();
}

}  // namespace

std::string formatKernelReferenceLaneReport() {
  // Built once, under a lock held across the build. `built` is set only after a build that returns, so a build that
  // throws leaves it unset and the next call builds again. std::call_once's own retry after a throw is not relied on:
  // libstdc++ before GCC 14 (PR 66146) breaks it on some targets.
  static std::mutex mutex;
  static bool built = false;
  static std::string cached;
  std::lock_guard<std::mutex> lock(mutex);
  if (!built) {
    std::string text = renderReferenceLaneReport(nullptr);
    cached = std::move(text);
    built = true;
  }
  return cached;
}

std::string formatKernelReferenceLaneRows(const std::set<std::string>& rows) {
  if (rows.empty()) THROW_EXCEPTION("formatKernelReferenceLaneRows: no row is named");
  registerBuiltinKernelSpecs();
  // A name no registered row carries (an alias, a misspelling) is an error, never an empty selection: an empty
  // report would read as a clean one.
  std::set<std::string> unknown = rows;
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all())
    if (row != nullptr) unknown.erase(row->name);
  if (!unknown.empty())
    THROW_EXCEPTION(("formatKernelReferenceLaneRows: '" + *unknown.begin() + "' is not a registered row").c_str());
  return renderReferenceLaneReport(&rows);
}

namespace {

// The verdict for a dispatch that runs native: no central program is evaluated.
// A row that declares none (its reason says so) or no row at all -- an op no
// KernelSpec row names, a slot that could not be described -- is NO_PROGRAM, a
// native-only row. Any other reason is the dispatcher declining THIS call: the
// row's describer rejected an operand, attribute or dtype its program does not
// cover (image_resize's host sin/exp span weights), and that reason is the
// verdict, as an admission decline's is.
std::string nativeDispatchVerdict(const RowDispatch& dispatch) {
  static const std::string kDeclaresNone = "declares no primitive program";
  const std::string& why = dispatch.nativeReason;
  const bool declaresNone = why.size() >= kDeclaresNone.size() &&
                            why.compare(why.size() - kDeclaresNone.size(), kDeclaresNone.size(), kDeclaresNone) == 0;
  if (dispatch.row == nullptr || why.empty() || declaresNone) return "NO_PROGRAM";
  return "REFERENCE_DECLINES:" + why;
}

// Whether `lane`'s decline of `dispatch` is the central program table's own
// statement: the lane's admission declined it AND the table declares the
// dispatch declined on the presentation `Lane` presents (programAnswer:
// PRESENTATION_DECLINES). Pooling and resize, for one, reach a whole-tensor lane
// only through its API mappings, a route the table does not state, so that lane
// holds no implementation of them: that is no failed evaluation, and the other
// lane alone is the oracle. Every other decline, and every other failure, is the
// call's verdict.
template <typename Lane>
bool declaredPresentationDecline(const CellResult& lane, const RowDispatch& dispatch) {
  if (lane.ok || referenceDeclineDetail(lane).empty()) return false;
  const ProgramLanePresentation presentation =
      Lane::wholeSpace ? ProgramLanePresentation::WHOLE : ProgramLanePresentation::POSITION;
  return programAnswer(dispatch, presentation, {}, ProgramLaneConditionProvider()).state ==
         ProgramAnswerState::PRESENTATION_DECLINES;
}

// evaluateOnReferenceLane over an explicit generator: where the dispatch's
// RUNTIME_STATE operands start (read, never advanced -- both reference lanes
// must see the same state).
std::string evaluateOnReferenceLaneFrom(const RowDispatch& dispatch, const std::vector<NDArray*>& inputs,
                                        std::vector<NDArray*>& outputs, const graph::RandomGenerator& generator) {
  if (dispatch.kind == RowProgramKind::NATIVE) return nativeDispatchVerdict(dispatch);

  registerBuiltinKernelSpecs();
  const KernelLane<RefWholeLane>& wholeTable = RefWholeLane::table();
  const KernelLane<RefStreamedLane>& streamedTable = RefStreamedLane::table();

  // A lane that declines or fails the call fails the evaluation, unless the
  // central program table itself declares that lane's presentation declined for
  // this program: that lane then has no implementation to compare, and the lane
  // that presents it is the oracle.
  // The caller's output arrays hold the call's prior output content (the status record kv_scatter_dynamic keeps):
  // both lanes start from it, as native's kernel does.
  std::vector<RefValue> priorOutputs;
  const std::string unreadable = snapshotOutputs(outputs, dispatch, priorOutputs);
  if (!unreadable.empty()) return unreadable;
  const CellResult wholeResult = evaluateLane<RefWholeLane>(wholeTable, dispatch, inputs, generator, &priorOutputs);
  const bool wholeAbsent = declaredPresentationDecline<RefWholeLane>(wholeResult, dispatch);
  if (!wholeResult.ok && !wholeAbsent) return wholeResult.error;
  const CellResult streamedResult =
      evaluateLane<RefStreamedLane>(streamedTable, dispatch, inputs, generator, &priorOutputs);
  const bool streamedAbsent = declaredPresentationDecline<RefStreamedLane>(streamedResult, dispatch);
  if (!streamedResult.ok && !streamedAbsent) return streamedResult.error;
  // Neither presentation presents the program: the call has no reference lane.
  if (wholeAbsent && streamedAbsent) return wholeResult.error;

  // Same self-check formatKernelReferenceLaneReport runs per catalog sample:
  // when both lanes present the program, the two independently-written
  // reference lanes must bit-exact agree with each other before either is
  // trusted as THE oracle value for the caller.
  const CellResult& oracle = wholeAbsent ? streamedResult : wholeResult;
  if (!wholeAbsent && !streamedAbsent) {
    if (wholeResult.outputs.size() != streamedResult.outputs.size()) return "MODE_DIVERGENCE";
    // The verdict carries the first differing element and the divergence's spread, the same detail the catalog
    // report prints for its own MODE_DIVERGENCE cells, so an eager caller's failure names where the lanes part.
    for (size_t k = 0; k < wholeResult.outputs.size(); ++k)
      if (!bitsEqual(wholeResult.outputs[k], streamedResult.outputs[k])) {
        const std::string detail = modeDivergenceDetail(wholeResult, streamedResult, false, {});
        return detail.empty() ? std::string("MODE_DIVERGENCE") : "MODE_DIVERGENCE:" + detail;
      }
    // The inputs each lane wrote in place agree bit for bit as the outputs do.
    if (wholeResult.writtenInputs.size() != streamedResult.writtenInputs.size()) return "MODE_DIVERGENCE";
    for (size_t k = 0; k < wholeResult.writtenInputs.size(); ++k)
      if (wholeResult.writtenInputs[k].first != streamedResult.writtenInputs[k].first ||
          !bitsEqual(wholeResult.writtenInputs[k].second, streamedResult.writtenInputs[k].second))
        return "MODE_DIVERGENCE";
  }

  if (oracle.outputs.size() != outputs.size()) {
    return "CONTRACT_VIOLATION:reference lane produced " + std::to_string(oracle.outputs.size()) +
           " output(s), caller supplied " + std::to_string(outputs.size());
  }

  try {
    for (size_t k = 0; k < oracle.outputs.size(); ++k)
      refValueIntoArray(oracle.outputs[k], outputs[k], outputOperandOf(oracle, k));
    // An input the dispatch wrote in place lands in the caller's own input array: the write native performs on that
    // buffer (dot_product_attention_v2's KV caches, kv_scatter_dynamic's static caches).
    for (const auto& written : oracle.writtenInputs) {
      if (written.first >= inputs.size() || inputs[written.first] == nullptr)
        return "CONTRACT_VIOLATION:reference lane wrote input " + std::to_string(written.first) +
               ", the caller supplied no such array";
      refValueIntoArray(written.second, inputs[written.first], inputOperandOf(oracle, written.first));
    }
  } catch (const RefContractViolation& e) {
    return std::string("CONTRACT_VIOLATION:") + e.what();
  }
  return "";
}

// Fast single-lane evaluation for internal sub-node execution inside composite envelope walks: evaluates RefWholeLane
// (falling back to RefStreamedLane only when RefWholeLane declares a presentation decline) without paying 2x CPU work
// on every sub-node of a multi-hundred-node RowGraph.
std::string evaluateOnSingleReferenceLane(const RowDispatch& dispatch, const std::vector<NDArray*>& inputs,
                                          std::vector<NDArray*>& outputs, const graph::RandomGenerator& generator) {
  if (dispatch.kind == RowProgramKind::NATIVE) return nativeDispatchVerdict(dispatch);
  registerBuiltinKernelSpecs();
  std::vector<RefValue> priorOutputs;
  const std::string unreadable = snapshotOutputs(outputs, dispatch, priorOutputs);
  if (!unreadable.empty()) return unreadable;

  const CellResult wholeResult =
      evaluateLane<RefWholeLane>(RefWholeLane::table(), dispatch, inputs, generator, &priorOutputs);
  const bool wholeAbsent = declaredPresentationDecline<RefWholeLane>(wholeResult, dispatch);
  if (!wholeResult.ok && !wholeAbsent) return wholeResult.error;

  CellResult streamedResult;
  if (wholeAbsent) {
    streamedResult = evaluateLane<RefStreamedLane>(RefStreamedLane::table(), dispatch, inputs, generator, &priorOutputs);
    if (!streamedResult.ok) return streamedResult.error;
  }
  const CellResult& oracle = wholeAbsent ? streamedResult : wholeResult;
  if (oracle.outputs.size() != outputs.size()) {
    return "CONTRACT_VIOLATION:reference lane produced " + std::to_string(oracle.outputs.size()) +
           " output(s), caller supplied " + std::to_string(outputs.size());
  }
  try {
    for (size_t k = 0; k < oracle.outputs.size(); ++k)
      refValueIntoArray(oracle.outputs[k], outputs[k], outputOperandOf(oracle, k));
    for (const auto& written : oracle.writtenInputs) {
      if (written.first >= inputs.size() || inputs[written.first] == nullptr)
        return "CONTRACT_VIOLATION:reference lane wrote input " + std::to_string(written.first) +
               ", the caller supplied no such array";
      refValueIntoArray(written.second, inputs[written.first], inputOperandOf(oracle, written.first));
    }
  } catch (const RefContractViolation& e) {
    return std::string("CONTRACT_VIOLATION:") + e.what();
  }
  return "";
}

}  // namespace

std::string evaluateOnReferenceLane(const RowDispatch& dispatch, const std::vector<NDArray*>& inputs,
                                    std::vector<NDArray*>& outputs) {
  return evaluateOnReferenceLaneFrom(dispatch, inputs, outputs, referenceGenerator());
}

std::string primitivesEmittedOnReferenceStreamedLane(const RowDispatch& dispatch, const std::vector<NDArray*>& inputs,
                                                     std::string& emitted) {
  emitted.clear();
  if (dispatch.kind == RowProgramKind::NATIVE) return nativeDispatchVerdict(dispatch);
  registerBuiltinKernelSpecs();
  // Each stage files the emitting thread's record into the dispatch's slot for it (EmissionEvidence.h's
  // rememberEmittedStage); the witness is their union, read right after the one emission.
  const CellResult result = evaluateLane<RefStreamedLane>(RefStreamedLane::table(), dispatch, inputs);
  if (!result.ok) return result.error.empty() ? std::string("reference_streamed did not emit the call") : result.error;
  const char* laneName = RefStreamedLane::table().tensors.laneName();
  if (laneName == nullptr) return "reference_streamed's tensor table is not sealed under a lane name";
  const EmittedWitness witness = emittedWitness(laneName, dispatch, "", 0);
  if (!witness.complete())
    return "reference_streamed emitted the call but filed no complete per-stage record of it (" +
           std::to_string(witness.unwitnessed.size()) + " of " + std::to_string(witness.stageCount) +
           " stages unfiled)";
  emitted = witness.primitives;
  return "";
}

std::string foldOnReferenceLane(const SlotDescriptor& call, std::vector<std::vector<double>>& outputValues) {
  outputValues.clear();
  registerBuiltinKernelSpecs();
  // A fold is host evaluation: the call is described and admitted on the reference lanes' own device,
  // whatever device the caller is describing for -- a lane's device facts (its compute and storage
  // types) never decide whether the host can evaluate a plan-time value.
  const DeviceProfile device = referenceLaneDevice();
  const AdmissionDeviceScope scope(device);
  SlotDescriptor onReference = call;
  onReference.device = device;
  const RowDispatch dispatch = dispatchSlot(onReference);
  if (dispatch.kind == RowProgramKind::NATIVE) return nativeDispatchVerdict(dispatch);
  if (dispatch.kind == RowProgramKind::SHAPE_METADATA) {
    // rank / size / size_at / shape_of: the value is the source's static shape, which the description's own
    // ShapeMetadataContract already resolved -- no operand value is read, so none need be known.
    const ShapeMetadataContract& metadata = dispatch.shapeMetadata;
    if (!metadata.ok()) return "REFERENCE_DECLINES:" + metadata.reason;
    std::vector<double> elements;
    if (metadata.kind == ConstantGenIotaKind::SHAPE_OF)
      elements.assign(metadata.shapeValues.begin(), metadata.shapeValues.end());
    else
      elements.push_back(static_cast<double>(metadata.scalarValue));
    outputValues.push_back(std::move(elements));
    return "";
  }
  // A SHAPE_TABLE is the plan's own extents (evaluateLane appends it after the supplied inputs); only a draw has no
  // plan-time value.
  if (kernelspec::dispatchDrawsRuntimeState(dispatch))
    return "REFERENCE_DECLINES:a call that draws run-time state has no plan-time value";
  std::vector<RefValue> supplied;
  supplied.reserve(dispatch.slot.inputs.size());
  for (size_t i = 0; i < dispatch.slot.inputs.size(); ++i) {
    const SlotOperand& operand = dispatch.slot.inputs[i];
    if (!operand.valuesKnown || static_cast<LongType>(operand.values.size()) != operand.elements())
      return "REFERENCE_DECLINES:input " + std::to_string(i) + "'s values are not known at plan time";
    if (operand.quantFormat != QuantFormat::NONE || operand.liveType != DataType::UNKNOWN ||
        DataTypeUtils::isS(operand.type))
      return "REFERENCE_DECLINES:input " + std::to_string(i) + " is not described by its logical values alone";
    // The operand's logical values at its own storage type, as refValueFromArray reads an array of that type.
    RefValue v;
    v.type = operand.type;
    v.role = RefRole::STORAGE;
    v.tile = operand.shape;
    v.bits.reserve(operand.values.size());
    const bool integral = refIsIntegralType(operand.type);
    for (const double value : operand.values)
      v.bits.push_back(integral ? refEncodeInt(static_cast<int64_t>(value), operand.type)
                                : refEncodeFloat(value, operand.type));
    supplied.push_back(std::move(v));
  }

  const std::vector<NDArray*> noArrays;
  // Both reference lanes, held to each other bit for bit, exactly as evaluateOnReferenceLaneFrom: a lane whose
  // presentation the central table declares declined leaves the other as the oracle.
  const CellResult whole =
      evaluateLane<RefWholeLane>(RefWholeLane::table(), dispatch, noArrays, referenceGenerator(), nullptr, &supplied);
  const bool wholeAbsent = declaredPresentationDecline<RefWholeLane>(whole, dispatch);
  if (!whole.ok && !wholeAbsent) return whole.error;
  const CellResult streamed = evaluateLane<RefStreamedLane>(RefStreamedLane::table(), dispatch, noArrays,
                                                            referenceGenerator(), nullptr, &supplied);
  const bool streamedAbsent = declaredPresentationDecline<RefStreamedLane>(streamed, dispatch);
  if (!streamed.ok && !streamedAbsent) return streamed.error;
  if (wholeAbsent && streamedAbsent) return whole.error;
  const CellResult& oracle = wholeAbsent ? streamed : whole;
  if (!wholeAbsent && !streamedAbsent) {
    if (whole.outputs.size() != streamed.outputs.size()) return "MODE_DIVERGENCE";
    for (size_t k = 0; k < whole.outputs.size(); ++k)
      if (!bitsEqual(whole.outputs[k], streamed.outputs[k])) {
        const std::string detail = modeDivergenceDetail(whole, streamed, false, {});
        return detail.empty() ? std::string("MODE_DIVERGENCE") : "MODE_DIVERGENCE:" + detail;
      }
  }
  // A folded value is the call's result alone: a call that writes an input in place is no constant.
  if (!oracle.writtenInputs.empty()) return "REFERENCE_DECLINES:the call writes an input in place";
  for (const RefValue& value : oracle.outputs) {
    std::vector<double> elements(value.bits.size());
    for (size_t e = 0; e < value.bits.size(); ++e) elements[e] = refElementAsDouble(value, e);
    outputValues.push_back(std::move(elements));
  }
  return "";
}

std::string evaluateEagerCallOnReferenceLane(const EagerInvocation& call) {
  registerBuiltinKernelSpecs();
  const DeviceProfile device = referenceLaneDevice();
  const RowDispatch dispatch = dispatchEager(device, call);
  std::vector<NDArray*> outputs = call.outputs;
  // A drawing row's RUNTIME_STATE operands start from the generator its native and
  // compiled counterparts draw from: the call's own (ADR-0126: the context's
  // generator, bound to the framework generator for a drawing op). A call that
  // carries none starts from the harness's fixed referenceGenerator(). Read, never
  // advanced.
  const graph::RandomGenerator& generator =
      call.slot.runtimeRandomGenerator != nullptr ? *call.slot.runtimeRandomGenerator : referenceGenerator();
  return evaluateOnReferenceLaneFrom(dispatch, call.inputs, outputs, generator);
}

// ---------------------------------------------------------------------------
// The vendor-helper value sweep (DelegationValueSweep.h).

bool runReferenceSample(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                        const std::vector<NDArray*>& outputs, bool helpersAllowed, bool* helperRan,
                        std::string& error) {
  return runSampleWith(instance, inputs, outputs, helpersAllowed, helperRan, error);
}

namespace {

// The process's disabled-helper-engine set for the lifetime of one sweep: every engine this
// artifact compiles in is disabled except the one a run names, and the caller's own set is put
// back when the sweep ends.
class HelperEngineSelection {
 public:
  HelperEngineSelection() : _previous(Environment::getInstance().disabledHelperEngines()) {
    const std::string compiledIn = Environment::getInstance().compiledInHelperEngines();
    std::string name;
    for (size_t at = 0; at <= compiledIn.size(); ++at) {
      if (at < compiledIn.size() && compiledIn[at] != ',') {
        if (!std::isspace(static_cast<unsigned char>(compiledIn[at]))) name += compiledIn[at];
        continue;
      }
      samediff::Engine engine = samediff::ENGINE_ANY;
      if (!name.empty() && samediff::tryParseEngineName(name, engine)) _engines.emplace_back(name, engine);
      name.clear();
    }
  }
  ~HelperEngineSelection() {
    try {
      Environment::getInstance().setDisabledHelperEngines(_previous);
    } catch (...) {
    }
  }
  HelperEngineSelection(const HelperEngineSelection&) = delete;
  HelperEngineSelection& operator=(const HelperEngineSelection&) = delete;

  const std::vector<std::pair<std::string, samediff::Engine>>& engines() const { return _engines; }

  // Disables every compiled-in helper engine but `only`; ENGINE_ANY disables them all, which
  // leaves libnd4j's own kernel for the op and for every op nested in it.
  void enableOnly(samediff::Engine only) {
    std::string disabled;
    for (const auto& engine : _engines) {
      if (engine.second == only) continue;
      if (!disabled.empty()) disabled += ",";
      disabled += engine.first;
    }
    Environment::getInstance().setDisabledHelperEngines(disabled);
  }

 private:
  std::string _previous;
  std::vector<std::pair<std::string, samediff::Engine>> _engines;
};

std::string oneLine(std::string text) {
  for (char& c : text)
    if (c == '\n' || c == '\r' || c == '\t') c = ' ';
  return text;
}

// A fresh, uninitialized C-order array of `sample`'s shape in `type`, owned by `store`.
NDArray* allocateLike(NDArray* sample, DataType type, GraphReplayStore& store) {
  const int rank = sample->rankOf();
  std::vector<LongType> extents(sample->shapeOf(), sample->shapeOf() + rank);
  LongType* info = rank == 0 ? ShapeBuilders::createScalarShapeInfo(type)
                             : ShapeBuilders::createShapeInfo(type, 'c', extents);
  store.shapeInfos.push_back(info);
  NDArray* array = new NDArray(info, type, false, LaunchContext::defaultContext(), true);
  store.arrays.push_back(array);
  return array;
}

// An output the helper is about to write holds a value no kernel computes from the sample, so an
// element the helper leaves unwritten, or accumulates into, cannot agree with native by chance.
void markUnwritten(NDArray* array) {
  const DataType type = array->dataType();
  if (DataTypeUtils::isS(type)) return;
  const LongType n = array->lengthOf();
  const bool integral = refIsIntegralType(type);
  for (LongType i = 0; i < n; ++i) {
    if (integral) {
      array->p<int64_t>(i, 77);
    } else {
      writeDoubleElement(array, i, 77.0);
    }
  }
}

bool readable(NDArray* array) { return array != nullptr && !DataTypeUtils::isS(array->dataType()); }

// The distance between two same-type floating storage values in units in the last place.
uint64_t ulpDistance(uint64_t a, uint64_t b, int width) {
  const uint64_t sign = uint64_t{1} << (width - 1);
  const uint64_t magnitudeA = a & (sign - 1);
  const uint64_t magnitudeB = b & (sign - 1);
  if (((a ^ b) & sign) == 0) return magnitudeA > magnitudeB ? magnitudeA - magnitudeB : magnitudeB - magnitudeA;
  const uint64_t sum = magnitudeA + magnitudeB;
  return sum < magnitudeA ? std::numeric_limits<uint64_t>::max() : sum;
}

// The one reassociation a delegated row may carry (ADR-0184, decision 5): a vendor GEMM chooses its own K
// order, and MatmulContractionBound is where a test states that parity. A reduction or a normalization owes
// native's own fold order, and MAX_POOL reassociates nothing, so none of them is one.
//
// A row is such a contraction by its own category (MATMUL, a CONVOLUTION whose expansion runs a GEMM) or because its
// declarative RowGraph (ADR-0156) runs one: a node naming a MATMUL row, the central "matmul" the ggml_qmatmul family
// contracts through (those rows are FUSED_LLM, not MATMUL), hands that node's K fold to the same vendor. Only the
// vendor verdict (compareHelperToNative) reads this. The reference lanes owe native its own bits whatever the row is
// (verdictAgainstNative), and a RowGraph replayed node by node through native's own ops owes the composite op the
// same (rowGraphNativeReplayDisagreement): both fold the contraction themselves, in native's serial ascending K
// order (the CPU helper; the CUDA ggml_qmatmul kernel reduces through warpReduceSum/blockReduceSum, an association
// contractLanes cannot state, so on that artifact a chain-folding lane is held bit for bit and RED until the tree is
// stated, ADR-0184 §5 -- never enveloped).
// The CONVOLUTION expansions that run a GEMM: im2col (or col2im) around a contraction whose K order a vendor chooses.
// Pooling folds a window or selects its maximum, im2col copies, and col2im sums overlapping columns, all with no GEMM
// (KernelSpec.h ConvolutionExpansion), so none of them is a contraction: a pooling or col2im fold owes native its own
// fold order, and a vendor's own window fold is held to the fold envelope instead (rowVendorFold).
bool convolutionExpansionRunsGemm(ConvolutionExpansion expansion) {
  switch (expansion) {
    case ConvolutionExpansion::CONV_IM2COL_GEMM:
    case ConvolutionExpansion::CONV_IM2COL_GEMM_BP:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP:
    case ConvolutionExpansion::SEPARABLE_IM2COL_GEMM:
    case ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP:
    case ConvolutionExpansion::DECONV_GEMM_COL2IM:
    case ConvolutionExpansion::DECONV_GEMM_COL2IM_BP:
      return true;
    default:
      return false;
  }
}

bool categoryIsVendorOrderedContraction(const KernelSpec& row) {
  if (row.category == KernelCategory::MATMUL) return true;
  return row.category == KernelCategory::CONVOLUTION && convolutionExpansionRunsGemm(row.convolutionExpansion);
}

// Whether a node of `graph` names a row that is itself a vendor-ordered contraction.
bool rowGraphContracts(const RowGraph& graph) {
  for (const RowGraphNode& node : graph.nodes) {
    const KernelSpec* nodeRow = KernelSpecRegistry::getInstance().find(node.rowName);
    if (nodeRow != nullptr && categoryIsVendorOrderedContraction(*nodeRow)) return true;
  }
  return false;
}

bool rowGraphIsLinear(const RowGraph& graph, std::set<const KernelSpec*>& visiting);

// How a node's radius follows from its operands'. Derived strictly from KernelSpec category, traits, expansions,
// and ExprGraph structure (never hardcoded op names); a row that matches none is rejected by name.
enum class EnvelopeRule : uint8_t {
  MOVE,             // every result element is one operand element or an exact zero
  MOVE_SELECTED,    // ternary condition-selected move: operand 0 decides, operands 1 and 2 move
  GENERATE,         // a value of its operand's shape alone (or constant fill)
  ONE_HOT,          // one-hot generation: exact 0/1 when the index operand is unperturbed
  ADD,              // binary addition or subtraction
  MULTIPLY,
  DIVIDE,
  EXTREMUM,         // binary maximum or minimum: exact
  CLAMP,            // exact clamp to ascending tArg bounds [tArg 0, tArg 1]
  SHIFT,            // scalar shift (x +/- c, c - x)
  SCALE,            // scalar multiply (x * c)
  INV_SCALE,        // scalar divide (x / c)
  RECIP_SCALE,      // reverse scalar divide (c / x)
  NEGATE,           // unary neg or abs: exact
  EXP,
  LOG,
  SQRT,
  TANH,
  SIGMOID,
  SOFTMAX,
  CAST,
  REDUCE_SUM,
  REDUCE_MEAN,
  REDUCE_EXTREMUM,  // max or min reduction / max-pool: exact
  CONTRACT,         // two-operand GEMM / tensor contraction
  SCATTER_SUM,      // scatter with additive monoid
  AVG_POOL,         // average pooling forward / backward
  BODY,             // an elementwise row none of the above names: its own expression body, walked over the radii
};

int32_t unwrapEnvelopeExpr(const ExprGraph& g, int32_t idx) {
  const auto& nodes = g.nodes();
  while (idx >= 0 && static_cast<size_t>(idx) < nodes.size() && nodes[static_cast<size_t>(idx)].op == ExprOp::STORAGE_ROUND)
    idx = nodes[static_cast<size_t>(idx)].a;
  return idx;
}

bool exprIsInput(const ExprGraph& g, int32_t idx, int32_t ordinal) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  return n.op == ExprOp::INPUT && n.index == ordinal;
}

bool exprIsConst(const ExprGraph& g, int32_t idx, double& outValue) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  if (n.op != ExprOp::CONST_F) return false;
  outValue = n.f;
  return true;
}

bool exprReadsOnlyInput0(const ExprGraph& g, int32_t idx) {
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  switch (n.op) {
    case ExprOp::INPUT:
      return n.index == 0;
    case ExprOp::CONST_F:
      return true;
    case ExprOp::STORAGE_ROUND:
    case ExprOp::TRUTH:
    case ExprOp::NOT:
      return exprReadsOnlyInput0(g, n.a);
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::AND:
    case ExprOp::OR:
      return exprReadsOnlyInput0(g, n.a) && exprReadsOnlyInput0(g, n.b);
    default:
      return false;
  }
}

bool exprIsClampedInput(const ExprGraph& g, int32_t idx, int32_t ordinal, bool& sawInput) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  if (n.op == ExprOp::INPUT) {
    if (n.index != ordinal) return false;
    sawInput = true;
    return true;
  }
  if (n.op == ExprOp::CONST_F) return true;
  if (n.op == ExprOp::MIN || n.op == ExprOp::MAX)
    return exprIsClampedInput(g, n.a, ordinal, sawInput) && exprIsClampedInput(g, n.b, ordinal, sawInput);
  if (n.op == ExprOp::SELECT) {
    const int32_t condIdx = unwrapEnvelopeExpr(g, n.a);
    if (condIdx < 0 || static_cast<size_t>(condIdx) >= g.nodes().size()) return false;
    const ExprNode& cond = g.nodes()[static_cast<size_t>(condIdx)];
    if (cond.op != ExprOp::CMP_LT && cond.op != ExprOp::CMP_LE && cond.op != ExprOp::CMP_GT &&
        cond.op != ExprOp::CMP_GE)
      return false;
    return exprIsClampedInput(g, cond.a, ordinal, sawInput) && exprIsClampedInput(g, cond.b, ordinal, sawInput) &&
           exprIsClampedInput(g, n.b, ordinal, sawInput) && exprIsClampedInput(g, n.c, ordinal, sawInput);
  }
  return false;
}

// Matches input 0 clamped between the scalar operand and its negation, select(x > y, y, select(x < -y, -y, x)):
// LstmClip. Its three pieces meet at the two bounds, so no two operand values end farther apart than they were and
// the result carries its operand's radius, as a clamp between two tArg bounds does.
bool exprIsSymmetricScalarClamp(const ExprGraph& g, int32_t idx) {
  const auto nodeAt = [&](int32_t at) -> const ExprNode* {
    at = unwrapEnvelopeExpr(g, at);
    return at < 0 || static_cast<size_t>(at) >= g.nodes().size() ? nullptr : &g.nodes()[static_cast<size_t>(at)];
  };
  const auto isNegatedBound = [&](int32_t at) {
    const ExprNode* n = nodeAt(at);
    return n != nullptr && n->op == ExprOp::NEG && exprIsInput(g, n->a, 1);
  };
  const ExprNode* outer = nodeAt(idx);
  if (outer == nullptr || outer->op != ExprOp::SELECT || !exprIsInput(g, outer->b, 1)) return false;
  const ExprNode* above = nodeAt(outer->a);
  if (above == nullptr || above->op != ExprOp::CMP_GT || !exprIsInput(g, above->a, 0) || !exprIsInput(g, above->b, 1))
    return false;
  const ExprNode* inner = nodeAt(outer->c);
  if (inner == nullptr || inner->op != ExprOp::SELECT || !isNegatedBound(inner->b) || !exprIsInput(g, inner->c, 0))
    return false;
  const ExprNode* below = nodeAt(inner->a);
  return below != nullptr && below->op == ExprOp::CMP_LT && exprIsInput(g, below->a, 0) && isNegatedBound(below->b);
}

bool exprIsSdExpOf(const ExprGraph& g, int32_t idx, int32_t targetArgIdx, bool negated) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  if (n.op != ExprOp::EXP) return false;
  if (!negated) {
    bool saw = false;
    return exprIsClampedInput(g, n.a, targetArgIdx, saw) && saw;
  }
  // For sigmoid: sdExp(-x) = exp(clamp(-x, -88, 88)) or exp(-x).
  std::function<bool(int32_t, bool&)> matchesNegArg = [&](int32_t cur, bool& sawNeg) -> bool {
    cur = unwrapEnvelopeExpr(g, cur);
    if (cur < 0 || static_cast<size_t>(cur) >= g.nodes().size()) return false;
    const ExprNode& cn = g.nodes()[static_cast<size_t>(cur)];
    if (cn.op == ExprOp::NEG && exprIsInput(g, cn.a, targetArgIdx)) {
      sawNeg = true;
      return true;
    }
    if (cn.op == ExprOp::CONST_F) return true;
    if (cn.op == ExprOp::MIN || cn.op == ExprOp::MAX)
      return matchesNegArg(cn.a, sawNeg) && matchesNegArg(cn.b, sawNeg);
    if (cn.op == ExprOp::SELECT) {
      const int32_t ci = unwrapEnvelopeExpr(g, cn.a);
      if (ci < 0 || static_cast<size_t>(ci) >= g.nodes().size()) return false;
      const ExprNode& cnd = g.nodes()[static_cast<size_t>(ci)];
      if (cnd.op != ExprOp::CMP_LT && cnd.op != ExprOp::CMP_LE && cnd.op != ExprOp::CMP_GT && cnd.op != ExprOp::CMP_GE)
        return false;
      return matchesNegArg(cnd.a, sawNeg) && matchesNegArg(cnd.b, sawNeg) && matchesNegArg(cn.b, sawNeg) &&
             matchesNegArg(cn.c, sawNeg);
    }
    return false;
  };
  bool sawNeg = false;
  return matchesNegArg(n.a, sawNeg) && sawNeg;
}

bool exprIsExpBody(const ExprGraph& g, int32_t idx) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  if (exprIsSdExpOf(g, idx, 0, false)) return true;
  // expEquation: select(eq(r, +inf), kHalfMax, r) where r = storageRound(sdExp(x))
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  if (n.op == ExprOp::SELECT) {
    const int32_t ci = unwrapEnvelopeExpr(g, n.a);
    double capVal = 0.0;
    if (ci >= 0 && static_cast<size_t>(ci) < g.nodes().size() && g.nodes()[static_cast<size_t>(ci)].op == ExprOp::CMP_EQ &&
        exprIsConst(g, n.b, capVal) && exprIsSdExpOf(g, n.c, 0, false)) {
      double infVal = 0.0;
      const ExprNode& eqNode = g.nodes()[static_cast<size_t>(ci)];
      if (unwrapEnvelopeExpr(g, eqNode.a) == unwrapEnvelopeExpr(g, n.c) && exprIsConst(g, eqNode.b, infVal) &&
          std::isinf(infVal) && infVal > 0.0)
        return true;
    }
  }
  return false;
}

bool exprIsLogBody(const ExprGraph& g, int32_t idx) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  if (n.op != ExprOp::LOG) return false;
  if (exprIsInput(g, n.a, 0)) return true;
  // logEquation: log(select(eq(x, 0.0), eps, x))
  const int32_t argIdx = unwrapEnvelopeExpr(g, n.a);
  if (argIdx < 0 || static_cast<size_t>(argIdx) >= g.nodes().size()) return false;
  const ExprNode& sel = g.nodes()[static_cast<size_t>(argIdx)];
  if (sel.op != ExprOp::SELECT || !exprIsInput(g, sel.c, 0)) return false;
  double eps = 0.0;
  if (!exprIsConst(g, sel.b, eps)) return false;
  const int32_t ci = unwrapEnvelopeExpr(g, sel.a);
  if (ci < 0 || static_cast<size_t>(ci) >= g.nodes().size()) return false;
  const ExprNode& eqNode = g.nodes()[static_cast<size_t>(ci)];
  double zero = 1.0;
  return eqNode.op == ExprOp::CMP_EQ && exprIsInput(g, eqNode.a, 0) && exprIsConst(g, eqNode.b, zero) && zero == 0.0;
}

bool exprIsSigmoidOfInput(const ExprGraph& g, int32_t idx, int32_t ordinal) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  double one = 0.0;
  if (n.op != ExprOp::DIV || !exprIsConst(g, n.a, one) || one != 1.0) return false;
  const int32_t denIdx = unwrapEnvelopeExpr(g, n.b);
  if (denIdx < 0 || static_cast<size_t>(denIdx) >= g.nodes().size()) return false;
  const ExprNode& den = g.nodes()[static_cast<size_t>(denIdx)];
  if (den.op != ExprOp::ADD) return false;
  double dOne = 0.0;
  return (exprIsConst(g, den.a, dOne) && dOne == 1.0 && exprIsSdExpOf(g, den.b, ordinal, true)) ||
         (exprIsConst(g, den.b, dOne) && dOne == 1.0 && exprIsSdExpOf(g, den.a, ordinal, true));
}

// Matches MAX/MIN or sdMax/sdMin(a, b) = select(a > b, a, b) / select(a < b, a, b) on INPUT(0) and INPUT(1) in either
// order. Sets `isMax` to true for max, false for min.
bool exprIsPairExtremum(const ExprGraph& g, int32_t idx, bool& isMax) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  auto pairInputs = [&](int32_t x, int32_t y) {
    return (exprIsInput(g, x, 0) && exprIsInput(g, y, 1)) || (exprIsInput(g, x, 1) && exprIsInput(g, y, 0));
  };
  if (n.op == ExprOp::MAX && pairInputs(n.a, n.b)) {
    isMax = true;
    return true;
  }
  if (n.op == ExprOp::MIN && pairInputs(n.a, n.b)) {
    isMax = false;
    return true;
  }
  if (n.op == ExprOp::SELECT && pairInputs(n.b, n.c)) {
    const int32_t ci = unwrapEnvelopeExpr(g, n.a);
    if (ci < 0 || static_cast<size_t>(ci) >= g.nodes().size()) return false;
    const ExprNode& cmp = g.nodes()[static_cast<size_t>(ci)];
    const bool sameOrder =
        unwrapEnvelopeExpr(g, cmp.a) == unwrapEnvelopeExpr(g, n.b) &&
        unwrapEnvelopeExpr(g, cmp.b) == unwrapEnvelopeExpr(g, n.c);
    const bool revOrder =
        unwrapEnvelopeExpr(g, cmp.a) == unwrapEnvelopeExpr(g, n.c) &&
        unwrapEnvelopeExpr(g, cmp.b) == unwrapEnvelopeExpr(g, n.b);
    if ((sameOrder && (cmp.op == ExprOp::CMP_GT || cmp.op == ExprOp::CMP_GE)) ||
        (revOrder && (cmp.op == ExprOp::CMP_LT || cmp.op == ExprOp::CMP_LE))) {
      isMax = true;
      return true;
    }
    if ((sameOrder && (cmp.op == ExprOp::CMP_LT || cmp.op == ExprOp::CMP_LE)) ||
        (revOrder && (cmp.op == ExprOp::CMP_GT || cmp.op == ExprOp::CMP_GE))) {
      isMax = false;
      return true;
    }
  }
  return false;
}

// True when a node only depends on shape/coordinate/argument metadata (no input tensor data values).
bool exprDependsOnlyOnCoordinates(const ExprGraph& g, int32_t idx) {
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  switch (n.op) {
    case ExprOp::INPUT:
    case ExprOp::INPUT_SHIFTED:
    case ExprOp::INPUT_GATHER:
    case ExprOp::INPUT_LAST_AXIS_AT:
      return false;
    case ExprOp::CONST_F:
    case ExprOp::SCALAR_PARAM:
    case ExprOp::SCALAR_INTEGRAL:
    case ExprOp::POSITION_WORD:
    case ExprOp::OUTPUT_COORD:
    case ExprOp::OUTPUT_EXTENT:
    case ExprOp::INPUT_EXTENT:
    case ExprOp::ARG_PARAM:
    case ExprOp::REDUCE_POSITION:
      return true;
    default: {
      const int arity = exprOpArity(n.op);
      if (arity >= 1 && !exprDependsOnlyOnCoordinates(g, n.a)) return false;
      if (arity >= 2 && !exprDependsOnlyOnCoordinates(g, n.b)) return false;
      if (arity >= 3 && !exprDependsOnlyOnCoordinates(g, n.c)) return false;
      return true;
    }
  }
}

// True when a SHAPE_MAPPED_ELEMENTWISE body only moves/gathers input elements verbatim or selects exact 0.0 under
// coordinate-only conditions (e.g. diagonal extraction, patchify with zero CLS row).
bool exprIsElementMoverValue(const ExprGraph& g, int32_t idx) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  if (n.op == ExprOp::INPUT || n.op == ExprOp::INPUT_GATHER || n.op == ExprOp::INPUT_SHIFTED ||
      n.op == ExprOp::INPUT_LAST_AXIS_AT)
    return true;
  if (n.op == ExprOp::CONST_F) return n.f == 0.0;
  if (n.op == ExprOp::SELECT)
    return exprDependsOnlyOnCoordinates(g, n.a) && exprIsElementMoverValue(g, n.b) && exprIsElementMoverValue(g, n.c);
  return false;
}

bool exprIsBinaryOfInputs(const ExprGraph& g, int32_t idx, ExprOp& opOut, bool& reversedOrder) {
  idx = unwrapEnvelopeExpr(g, idx);
  if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
  const ExprNode& n = g.nodes()[static_cast<size_t>(idx)];
  if (exprIsInput(g, n.a, 0) && exprIsInput(g, n.b, 1)) {
    opOut = n.op;
    reversedOrder = false;
    return true;
  }
  if (exprIsInput(g, n.a, 1) && exprIsInput(g, n.b, 0)) {
    opOut = n.op;
    reversedOrder = true;
    return true;
  }
  return false;
}

// Multi-output swish-mul backward pattern: (x, y, gradOut) -> (gradOut * y * s * (1 + x * (1 - s)), gradOut * x * s).
bool isSwishMulBpSpec(const KernelSpec& row) {
  if (row.category != KernelCategory::BINARY_ELEMENTWISE || (row.traits & ops::OP_TRAIT_BACKWARD) == 0 ||
      !row.hasBody || row.numInputs != 3 || row.body.outputCount() != 2)
    return false;
  const ExprGraph& g = row.body;
  const int32_t out1 = unwrapEnvelopeExpr(g, g.outputIndex(1));
  if (out1 < 0 || static_cast<size_t>(out1) >= g.nodes().size()) return false;
  const ExprNode& mul1 = g.nodes()[static_cast<size_t>(out1)];
  if (mul1.op != ExprOp::MUL) return false;
  auto isGradTimesX = [&](int32_t idx) {
    idx = unwrapEnvelopeExpr(g, idx);
    if (idx < 0 || static_cast<size_t>(idx) >= g.nodes().size()) return false;
    const ExprNode& m = g.nodes()[static_cast<size_t>(idx)];
    return m.op == ExprOp::MUL &&
           ((exprIsInput(g, m.a, 2) && exprIsInput(g, m.b, 0)) ||
            (exprIsInput(g, m.a, 0) && exprIsInput(g, m.b, 2)));
  };
  return (isGradTimesX(mul1.a) && exprIsSigmoidOfInput(g, mul1.b, 0)) ||
         (isGradTimesX(mul1.b) && exprIsSigmoidOfInput(g, mul1.a, 0));
}

bool isPackedWeightDecoderSpec(const KernelSpec& row) {
  if (row.category != KernelCategory::DATA_MOVEMENT || row.hasBody ||
      row.layoutExpansion != LayoutExpansion::NONE || row.sourceCoordKind != SourceCoordKind::AFFINE)
    return false;
  for (const IArgParamSpec& arg : row.iArgDefaults)
    if (arg.typeOfCode != nullptr) return true;
  return false;
}

bool classifyComparisonSpec(const KernelSpec& row, ExprOp& cmpOp, bool& isScalar) {
  if (row.category != KernelCategory::COMPARISON || !row.hasBody || row.body.outputCount() != 1) return false;
  ExprOp op{};
  bool reversed = false;
  if (!exprIsBinaryOfInputs(row.body, row.body.rootIndex(), op, reversed) || reversed) return false;
  if (op != ExprOp::CMP_GT && op != ExprOp::CMP_GE && op != ExprOp::CMP_LT && op != ExprOp::CMP_LE &&
      op != ExprOp::CMP_EQ)
    return false;
  cmpOp = op;
  isScalar = row.legacyFamily == graph::LEGACY_SCALAR_BOOL;
  return true;
}

bool classifyEnvelopeRule(const KernelSpec& row, EnvelopeRule& rule) {
  switch (row.category) {
    case KernelCategory::IDENTITY:
      rule = EnvelopeRule::MOVE;
      return true;
    case KernelCategory::CAST:
      rule = EnvelopeRule::CAST;
      return true;
    case KernelCategory::MATMUL:
      if (row.matmulExpansion == MatmulExpansion::GEMM && row.numInputs == 2 && row.matmulArgs.biasInput < 0 &&
          !row.matmulArgs.operandLists && row.matmulArgs.packedWeightFormatIArg < 0) {
        rule = EnvelopeRule::CONTRACT;
        return true;
      }
      return false;
    case KernelCategory::CONVOLUTION:
      if (row.convolutionExpansion == ConvolutionExpansion::AVG_POOL ||
          row.convolutionExpansion == ConvolutionExpansion::AVG_POOL_BP) {
        rule = EnvelopeRule::AVG_POOL;
        return true;
      }
      if (row.convolutionExpansion == ConvolutionExpansion::MAX_POOL ||
          row.convolutionExpansion == ConvolutionExpansion::MAX_POOL_BP) {
        rule = EnvelopeRule::REDUCE_EXTREMUM;
        return true;
      }
      return false;
    case KernelCategory::NORMALIZATION:
      if (row.normExpansion == NormExpansion::SOFTMAX) {
        rule = EnvelopeRule::SOFTMAX;
        return true;
      }
      return false;
    case KernelCategory::CONSTANT_GENERATION:
      if (row.constantGenExpansion == ConstantGenExpansion::FILL) {
        rule = EnvelopeRule::GENERATE;
        return true;
      }
      if (row.constantGenExpansion == ConstantGenExpansion::IOTA) {
        if (row.constantGenIotaKind == ConstantGenIotaKind::ONE_HOT) {
          rule = EnvelopeRule::ONE_HOT;
          return true;
        }
        switch (row.constantGenIotaKind) {
          case ConstantGenIotaKind::SIZE_AT_OF:
          case ConstantGenIotaKind::SIZE_OF:
          case ConstantGenIotaKind::RANK_OF:
          case ConstantGenIotaKind::SHAPE_OF:
          case ConstantGenIotaKind::DTYPE_LIMIT:
          case ConstantGenIotaKind::EYE:
            rule = EnvelopeRule::GENERATE;
            return true;
          default:
            return false;
        }
      }
      return false;
    case KernelCategory::SHAPE_MANIPULATION:
    case KernelCategory::DATA_MOVEMENT:
      if (row.sourceCoordKind == SourceCoordKind::INDIRECT) {
        if (row.indexMovement.direction == IndexDirection::SCATTER &&
            row.indexMovement.monoid == IndexMonoid::ADD) {
          rule = EnvelopeRule::SCATTER_SUM;
          return true;
        }
        if (row.indexMovement.direction == IndexDirection::GATHER) {
          rule = EnvelopeRule::MOVE;
          return true;
        }
        return false;
      }
      if (row.layoutExpansion != LayoutExpansion::NONE && !row.sliceWindowScatter && !row.layoutRawBytes &&
          row.layoutExpansion != LayoutExpansion::SPLIT && row.layoutExpansion != LayoutExpansion::SPLIT_V &&
          row.layoutExpansion != LayoutExpansion::UNSTACK &&
          row.blockRearrangeExpansion == BlockRearrangeExpansion::NONE &&
          row.colorSpaceExpansion == ColorSpaceExpansion::NONE && row.resizeExpansion == ResizeExpansion::NONE) {
        rule = EnvelopeRule::MOVE;
        return true;
      }
      return false;
    case KernelCategory::SHAPE_MAPPED_ELEMENTWISE:
      if (row.hasBody && row.body.outputCount() == 1 && exprIsElementMoverValue(row.body, row.body.rootIndex())) {
        rule = EnvelopeRule::MOVE;
        return true;
      }
      return false;
    case KernelCategory::REDUCTION: {
      if (!row.reduction.present || row.reduceArgs.expansion != ReduceExpansion::NONE ||
          row.reduction.dataStreams != 1 || !row.reduction.extras.empty())
        return false;
      ExprOp combineOp{};
      bool rev = false;
      double initVal = 0.0;
      if (exprIsBinaryOfInputs(row.reduction.combine, row.reduction.combine.rootIndex(), combineOp, rev) &&
          combineOp == ExprOp::ADD && exprIsConst(row.reduction.init, row.reduction.init.rootIndex(), initVal) &&
          initVal == 0.0) {
        if (exprIsInput(row.reduction.finalize, row.reduction.finalize.rootIndex(), 0)) {
          rule = EnvelopeRule::REDUCE_SUM;
          return true;
        }
        ExprOp finOp{};
        bool finRev = false;
        if (exprIsBinaryOfInputs(row.reduction.finalize, row.reduction.finalize.rootIndex(), finOp, finRev) &&
            finOp == ExprOp::DIV && !finRev) {
          rule = EnvelopeRule::REDUCE_MEAN;
          return true;
        }
        return false;
      }
      bool isMax = false;
      if (exprIsPairExtremum(row.reduction.combine, row.reduction.combine.rootIndex(), isMax) &&
          exprIsInput(row.reduction.finalize, row.reduction.finalize.rootIndex(), 0)) {
        rule = EnvelopeRule::REDUCE_EXTREMUM;
        return true;
      }
      return false;
    }
    case KernelCategory::TERNARY_ELEMENTWISE: {
      if (!row.hasBody || row.body.outputCount() != 1) return false;
      const int32_t root = unwrapEnvelopeExpr(row.body, row.body.rootIndex());
      if (root < 0 || static_cast<size_t>(root) >= row.body.nodes().size()) return false;
      const ExprNode& n = row.body.nodes()[static_cast<size_t>(root)];
      if (n.op == ExprOp::SELECT && exprReadsOnlyInput0(row.body, n.a) && exprIsInput(row.body, n.b, 1) &&
          exprIsInput(row.body, n.c, 2)) {
        rule = EnvelopeRule::MOVE_SELECTED;
        return true;
      }
      return false;
    }
    case KernelCategory::UNARY_ELEMENTWISE:
    case KernelCategory::BINARY_ELEMENTWISE: {
      if (row.tArgBoundsAscending) {
        rule = EnvelopeRule::CLAMP;
        return true;
      }
      if (!row.hasBody || row.body.outputCount() != 1) return false;
      const ExprGraph& g = row.body;
      const int32_t root = unwrapEnvelopeExpr(g, g.rootIndex());
      if (root < 0 || static_cast<size_t>(root) >= g.nodes().size()) return false;
      // A body none of the closed forms below names (an activation, its slope, a scalar threshold) is bounded by the
      // walk of the body itself (bodyRadius): the row states its own program, so no rule per function is written.
      if (row.legacyFamily == graph::LEGACY_SCALAR) {
        if (exprIsInput(g, root, 1)) {
          rule = EnvelopeRule::GENERATE;
          return true;
        }
        if (exprIsSymmetricScalarClamp(g, root)) {
          rule = EnvelopeRule::CLAMP;
          return true;
        }
        ExprOp op{};
        bool reversed = false;
        if (!exprIsBinaryOfInputs(g, root, op, reversed)) {
          rule = EnvelopeRule::BODY;
          return true;
        }
        if (op == ExprOp::ADD || op == ExprOp::SUB) {
          rule = EnvelopeRule::SHIFT;
          return true;
        }
        if (op == ExprOp::MUL) {
          rule = EnvelopeRule::SCALE;
          return true;
        }
        if (op == ExprOp::DIV) {
          rule = reversed ? EnvelopeRule::RECIP_SCALE : EnvelopeRule::INV_SCALE;
          return true;
        }
        rule = EnvelopeRule::BODY;
        return true;
      }
      if (row.numInputs == 2) {
        ExprOp op{};
        bool reversed = false;
        if (exprIsBinaryOfInputs(g, root, op, reversed) && !reversed) {
          if (op == ExprOp::ADD || op == ExprOp::SUB) {
            rule = EnvelopeRule::ADD;
            return true;
          }
          if (op == ExprOp::MUL) {
            rule = EnvelopeRule::MULTIPLY;
            return true;
          }
          if (op == ExprOp::DIV) {
            rule = EnvelopeRule::DIVIDE;
            return true;
          }
        }
        bool isMax = false;
        if (exprIsPairExtremum(g, root, isMax)) {
          rule = EnvelopeRule::EXTREMUM;
          return true;
        }
        rule = EnvelopeRule::BODY;
        return true;
      }
      if (row.numInputs == 1) {
        const ExprNode& n = g.nodes()[static_cast<size_t>(root)];
        if ((n.op == ExprOp::NEG || n.op == ExprOp::ABS) && exprIsInput(g, n.a, 0)) {
          rule = EnvelopeRule::NEGATE;
          return true;
        }
        if (n.op == ExprOp::SQRT && exprIsInput(g, n.a, 0)) {
          rule = EnvelopeRule::SQRT;
          return true;
        }
        if (n.op == ExprOp::TANH && exprIsInput(g, n.a, 0)) {
          rule = EnvelopeRule::TANH;
          return true;
        }
        if (exprIsExpBody(g, root)) {
          rule = EnvelopeRule::EXP;
          return true;
        }
        if (exprIsLogBody(g, root)) {
          rule = EnvelopeRule::LOG;
          return true;
        }
        if (exprIsSigmoidOfInput(g, root, 0)) {
          rule = EnvelopeRule::SIGMOID;
          return true;
        }
      }
      rule = EnvelopeRule::BODY;
      return true;
    }
    default:
      return false;
  }
}

// Trait- and AST-driven linearity test: true iff the node's own KernelSpec is a sum/product with non-negative
// structure (addition, product, scalar scale, sum/mean reduction, scatter-sum), an element mover (without
// arbitrary-constant padding/fill), a select by an exact mask, a cast, a fixed non-negative constant fill / one-hot,
// a packed-weight decoder, or a vendor-ordered contraction.
bool kernelSpecNodeIsLinear(const KernelSpec& row) {
  if (categoryIsVendorOrderedContraction(row)) return true;
  if (isPackedWeightDecoderSpec(row)) return true;
  EnvelopeRule rule{};
  if (!classifyEnvelopeRule(row, rule)) return false;
  switch (rule) {
    case EnvelopeRule::ADD: {
      // Addition is linear; subtraction is not.
      ExprOp op{};
      bool reversed = false;
      return row.hasBody && exprIsBinaryOfInputs(row.body, row.body.rootIndex(), op, reversed) && op == ExprOp::ADD;
    }
    case EnvelopeRule::MULTIPLY:
    case EnvelopeRule::SCALE:
    case EnvelopeRule::REDUCE_SUM:
    case EnvelopeRule::REDUCE_MEAN:
    case EnvelopeRule::SCATTER_SUM:
    case EnvelopeRule::MOVE_SELECTED:
    case EnvelopeRule::CAST:
    case EnvelopeRule::ONE_HOT:
      return true;
    case EnvelopeRule::MOVE:
      // Exclude constant-fill PAD and value-from-tArg BROADCAST (fill) whose constant may be negative.
      if (row.layoutExpansion == LayoutExpansion::PAD) return false;
      if (row.layoutExpansion == LayoutExpansion::BROADCAST && row.layoutDataInput != 0) return false;
      return true;
    case EnvelopeRule::GENERATE: {
      // Fixed non-negative constant body only (e.g. zeros_as / ones_as), never an arbitrary tArg fill.
      double c = -1.0;
      return row.category == KernelCategory::CONSTANT_GENERATION &&
             row.constantGenExpansion == ConstantGenExpansion::FILL && row.hasBody &&
             exprIsConst(row.body, row.body.rootIndex(), c) && c >= 0.0;
    }
    default:
      return false;
  }
}

// A node is linear when its KernelSpec has non-negative linear structure (kernelSpecNodeIsLinear) or its own composite
// graph is linear. A subtraction, a softmax, a log, a gate (sigmoid, tanh) or a loop is not: such a graph is held to
// the composite error envelope (rowUsesCompositeEnvelope). A LOOP, STORE_AT, KEYED_FOLD or multi-result node is never
// linear here.
bool rowGraphNodeIsLinear(const RowGraphNode& node, std::set<const KernelSpec*>& visiting) {
  if (node.nodeKind != RowGraphNode::Kind::CALL || !node.moreResults.empty()) return false;
  const KernelSpec* nodeRow = KernelSpecRegistry::getInstance().find(node.rowName);
  if (nodeRow == nullptr) return false;
  if (kernelSpecNodeIsLinear(*nodeRow)) return true;
  if (nodeRow->composite == nullptr && nodeRow->compositeAlternatives.empty()) return false;
  // A graph that names its own row (ggml_qmatmul's rank-3 alternative) is decided by the graphs already on the walk.
  if (visiting.count(nodeRow) != 0) return true;
  visiting.insert(nodeRow);
  bool linear = nodeRow->composite == nullptr || rowGraphIsLinear(*nodeRow->composite, visiting);
  for (const RowGraph* alternative : nodeRow->compositeAlternatives)
    linear = linear && (alternative == nullptr || rowGraphIsLinear(*alternative, visiting));
  visiting.erase(nodeRow);
  return linear;
}

bool rowGraphIsLinear(const RowGraph& graph, std::set<const KernelSpec*>& visiting) {
  for (const RowGraphNode& node : graph.nodes)
    if (!rowGraphNodeIsLinear(node, visiting)) return false;
  return true;
}

// A graph the composite error envelope holds: some node is outside the linear-node set. A contracting one always
// (the |inputs| contraction bound its re-run cannot give); a non-contracting one when its row declares no other
// bound (rowUsesCompositeEnvelope).
bool rowGraphNeedsCompositeEnvelope(const RowGraph* graph, bool contractingOnly,
                                    std::set<const KernelSpec*>& visiting) {
  if (graph == nullptr) return false;
  if (contractingOnly && !rowGraphContracts(*graph)) return false;
  return !rowGraphIsLinear(*graph, visiting);
}

bool rowOperandIsSelector(const KernelSpec& row, int operand, std::set<const KernelSpec*>& visiting);

// Whether every node of `graph` that reads real input `operand` reads it at a selector position of the node's own row;
// `read` is set when some node reads it. A node of another kind than CALL reads its operands by no row's declaration.
bool graphReadsOperandOnlyAsSelector(const RowGraph& graph, int operand, bool& read,
                                     std::set<const KernelSpec*>& visiting) {
  for (const RowGraphNode& node : graph.nodes) {
    for (size_t position = 0; position < node.operands.size(); ++position) {
      const RowValue& value = node.operands[position];
      if (value.kind != RowValue::Kind::INPUT || value.index != operand) continue;
      read = true;
      if (node.nodeKind != RowGraphNode::Kind::CALL) return false;
      const KernelSpec* nodeRow = KernelSpecRegistry::getInstance().find(node.rowName);
      if (nodeRow == nullptr || !rowOperandIsSelector(*nodeRow, static_cast<int>(position), visiting)) return false;
    }
  }
  return true;
}

// rowSelectorInputs' test for one input: the row's own index declarations, else (a composite) every graph's reads.
bool rowOperandIsSelector(const KernelSpec& row, int operand, std::set<const KernelSpec*>& visiting) {
  if (operand < 0) return false;
  if (row.indexMovement.indexOperand == operand) return true;
  for (const KernelTypeSignature& signature : row.signatures)
    if (operand < 32 && (signature.indexInputs & (1u << operand)) != 0) return true;
  if (row.constantGenIotaKind == ConstantGenIotaKind::ONE_HOT && operand == 0) return true;
  if (row.composite == nullptr && row.compositeAlternatives.empty()) return false;
  // A graph that names its own row decides nothing for it.
  if (!visiting.insert(&row).second) return false;
  bool read = false;
  bool selector = row.composite == nullptr || graphReadsOperandOnlyAsSelector(*row.composite, operand, read, visiting);
  for (const RowGraph* alternative : row.compositeAlternatives)
    selector = selector && (alternative == nullptr ||
                            graphReadsOperandOnlyAsSelector(*alternative, operand, read, visiting));
  visiting.erase(&row);
  return selector && read;
}

}  // namespace

// Declared in ReferenceLaneHarness.h (KernelSpec.cpp's CONTRACT_ROW inventory and evaluateContractionMagnitude read it).
std::vector<int> rowSelectorInputs(const KernelSpec& row) {
  int inputs = row.numInputs;
  if (row.composite != nullptr) inputs = std::max(inputs, row.composite->realInputs);
  for (const RowGraph* alternative : row.compositeAlternatives)
    if (alternative != nullptr) inputs = std::max(inputs, alternative->realInputs);
  std::vector<int> selectors;
  for (int operand = 0; operand < inputs; ++operand) {
    std::set<const KernelSpec*> visiting;
    if (rowOperandIsSelector(row, operand, visiting)) selectors.push_back(operand);
  }
  return selectors;
}

// Declared in ReferenceLaneHarness.h (KernelSpec.cpp's CONTRACT_ROW inventory reads it).
bool rowUsesCompositeEnvelope(const KernelSpec& row) {
  if (categoryIsVendorOrderedContraction(row)) return false;
  // A non-contracting composite is held to its envelope only when the row declares no other bound: a body row keeps
  // its vendor ULP and leaf envelope, a loss-reduction row its loss programs' vendor share, a vendor fold its fold
  // order. softmax_cross_entropy_loss_with_logits(+_grad) is such a row: REDUCTION-category, native's program node for
  // node, no body, no loss program, no NormProgram (so no CONTRACT_ROW_VENDOR_ULP reaches it).
  const bool contractingOnly =
      row.hasBody || row.lossReductionAuthored.present() || foldFamilyOfRow(row, nullptr);
  std::set<const KernelSpec*> visiting{&row};
  if (rowGraphNeedsCompositeEnvelope(row.composite, contractingOnly, visiting)) return true;
  for (const RowGraph* alternative : row.compositeAlternatives)
    if (rowGraphNeedsCompositeEnvelope(alternative, contractingOnly, visiting)) return true;
  return false;
}

// Declared in ReferenceLaneHarness.h (KernelSpec.cpp's CONTRACT_ROW inventory reads it), so it has
// external linkage: it sits outside the anonymous namespace that holds its helpers. A composite that contracts
// through a node outside the linear-node set is held to the composite error envelope instead, never to the
// |inputs| contraction bound its re-run cannot give.
bool rowIsVendorOrderedContraction(const KernelSpec& row) {
  if (categoryIsVendorOrderedContraction(row)) return true;
  if (rowUsesCompositeEnvelope(row)) return false;
  if (row.composite != nullptr && rowGraphContracts(*row.composite)) return true;
  for (const RowGraph* alternative : row.compositeAlternatives)
    if (alternative != nullptr && rowGraphContracts(*alternative)) return true;
  return false;
}

// ---------------------------------------------------------------------------
// The composite error envelope (ADR-0141, "Row-level bound"): the bound a lane is held to on a row whose RowGraph
// contracts and is not linear (rowUsesCompositeEnvelope).
//
// The row's own graph is walked node by node (walkRowGraph) through native's own row calls (runRowNatively, the
// faithful-graph replay's own calls), so every node has native's value z, and every node carries a radius r: a bound
// on |lane value - z| at each element, from its operands' radii and its own rounding. With u the unit roundoff of the
// node's storage dtype (contractionUlpUnit / 2) and eta that dtype's smallest subnormal (the absolute floor of one
// rounding):
//   - a rounding node rounds once on each side: r = D (1 + u) + 2u |z| / (1 - u) + 2 eta, where D is the operands'
//     propagation (add, subtract: ra + rb; multiply: |a| rb + ra |b| + ra rb; divide: (ra + |z| rb / (1 - u)) /
//     (|b| - rb); a scale by c: |c| ra; a shift: ra);
//   - a sum of n terms (a sum or mean reduction, each element of a matmul with its K bound, a scatter's hits) may be
//     associated differently on each side: r = D (1 + g_n) + 2 g_n sum|terms| + 2 n eta, g_n = n u / (1 - n u);
//   - a transcendental (exp, log, sqrt, tanh, sigmoid) is within kTranscendentalUlp* ULP of the exact function on
//     native's side, and within that plus the lane's declared vendor share (TranscendentalUlpBounds.h) on the
//     lane's, around the propagation D (exp: |f| expm1(ra); log: log1p(ra / (x - ra)); sqrt: ra / (sqrt x +
//     sqrt(x - ra)); tanh: ra; sigmoid: ra / 4);
//   - an exact node (an element mover, a maximum or minimum, neg, abs, a widening cast, a max or min reduction) moves
//     the radius, natively for a mover: its own row run over the radius;
//   - an elementwise row none of these names (an activation, its slope, a scalar threshold) is bounded by its own
//     body: the precision walk (precisionWalk) of the row's MAP program with each operand read within its radius and
//     the lane's vendor share at each transcendental leaf, around the body's exact value at native's operands
//     (bodyRadius). A comparison inside the body that the radii straddle is the walk's to decide or decline.
// Every rounding node carries its term even when its operands are exact, so a lane's FMA contraction or wider
// intermediate stays inside the radius. An integer or boolean result is exact on every lane and carries none.
//
// Non-finite elements, MatmulContractionBound.Tolerance's three cases carried through the graph:
//   - an element IEEE fixes on every lane has radius 0 and the lane must hold native's value class bit for bit: exact
//     operands (the same IEEE operation on the same operands; a result that overflows from exact finite operands too),
//     an exact NaN operand, an exact +-inf against an operand every lane reads finite (of one sign for a product or a
//     quotient), a maximum or minimum whose result is non-finite, and a contraction or sum with a non-finite term
//     whose finite terms cannot overflow (binaryReadsDetermined, contractRadius, reduceRadius);
//   - ADR-0141's case (3): an element of a sum whose FINITE terms alone can overflow its accumulator
//     (envelopeFiniteTermsOverflow, the C++ side of Tolerance#overflowMask) is marked, and the mark reaches every
//     element that element reaches. There a non-finite reading on either side is legitimate, and the radius (+inf
//     when nothing bounds it; a sigmoid's or a tanh's range bounds it again) bounds a finite one. Both verdicts read
//     the mark from the radius's sign bit (envelopeMarkCaseThree) and fail an output whose every element is marked:
//     such an output carries no evidence.
//
// Fail closed: a node with no rule, a guard that does not hold (divide |b| <= e_b, log or sqrt x <= e), a perturbed
// value that reaches a decision or an index, a contraction the rule does not describe (a third operand, beta != 0),
// a non-finite radius at an element that is not marked, a node kind whose hook the walk does not have (LOOP,
// STORE_AT, KEYED_FOLD), or a multi-result
// row with no rule (every one but swish_mul_bp) is a named rejection, never a pass. The vendor verdict (compositeEnvelopeVerdict) and the lane verdict
// platform-tests reads (compositeEnvelopeOfEagerCall) compute the same envelope.
namespace {

const char* const kCompositeEnvelopeRejects = "COMPOSITE_ENVELOPE_REJECTS:";

std::string compositeEnvelopeRejects(const std::string& reason) { return kCompositeEnvelopeRejects + reason; }

std::string envelopeNumber(double value) {
  std::ostringstream text;
  text.imbue(std::locale::classic());
  text << std::setprecision(17) << value;
  return text.str();
}

// A rule that rounds nothing: an exact operand gives an exact result on every lane.
bool envelopeRuleIsExact(EnvelopeRule rule) {
  switch (rule) {
    case EnvelopeRule::MOVE:
    case EnvelopeRule::MOVE_SELECTED:
    case EnvelopeRule::ONE_HOT:
    case EnvelopeRule::EXTREMUM:
    case EnvelopeRule::CLAMP:
    case EnvelopeRule::NEGATE:
    case EnvelopeRule::CAST:
    case EnvelopeRule::REDUCE_EXTREMUM:
      return true;
    default:
      return false;
  }
}

std::vector<LongType> envelopeExtents(NDArray* array) {
  std::vector<LongType> shape;
  for (int axis = 0; axis < array->rankOf(); ++axis) shape.push_back(array->sizeAt(axis));
  return shape;
}

// The elements in C order, read as DOUBLE (the file's own e<T>(i) idiom).
std::vector<double> envelopeElements(NDArray* array) {
  const LongType n = array->lengthOf();
  std::vector<double> elements(static_cast<size_t>(n));
  for (LongType i = 0; i < n; ++i) elements[static_cast<size_t>(i)] = array->e<double>(i);
  return elements;
}

std::vector<double> envelopeMagnitudes(NDArray* array) {
  std::vector<double> elements = envelopeElements(array);
  for (double& element : elements) element = std::fabs(element);
  return elements;
}

double precisionOverflowThreshold(DataType type);

// The smallest positive subnormal of a floating storage dtype: the absolute error floor of one rounding.
double envelopeSubnormal(DataType type) {
  switch (type) {
    case DataType::DOUBLE:
      return std::numeric_limits<double>::denorm_min();
    case DataType::FLOAT32:
      return static_cast<double>(std::numeric_limits<float>::denorm_min());
    case DataType::HALF:
      return std::ldexp(1.0, -24);
    case DataType::BFLOAT16:
      return std::ldexp(1.0, -133);
    case DataType::FLOAT8:
      return std::ldexp(1.0, -9);
    case DataType::FLOAT8_E5M2:
      return std::ldexp(1.0, -16);
    default:
      return 0.0;
  }
}

// One rounding on each side around a propagated distance `delta`.
double envelopeRoundedOnce(double delta, double value, double u, double eta) {
  return delta * (1.0 + u) + 2.0 * u * std::fabs(value) / (1.0 - u) + 2.0 * eta;
}

// g_n = n u / (1 - n u), a sum of n terms in any association; false when n u >= 1 (no bound exists).
bool envelopeGamma(double n, double u, double& gamma) {
  if (!(n * u < 1.0)) return false;
  gamma = n * u / (1.0 - n * u);
  return true;
}

// ADR-0141 case (3), this side's ONE test. MatmulContractionBound.Tolerance#overflowMask (platform-tests) is the Java
// side's, and the two agree term for term: a sum whose FINITE terms alone reach, in magnitude, past the largest finite
// value of its accumulator -- DOUBLE's for a storage whose unit roundoff u is below FLOAT32's 2^-24, FLOAT32's otherwise
// (MatmulContractionBound.accumulatorMax) -- may round a partial sum to +-inf in one association and not in another, so
// +-inf, NaN and a bounded finite value are all legitimate readings of it.
bool envelopeFiniteTermsOverflow(double finiteMagnitude, double u) {
  const double accumulatorMax = u < 0x1p-24 ? std::numeric_limits<double>::max()
                                            : static_cast<double>(std::numeric_limits<float>::max());
  return finiteMagnitude > accumulatorMax;
}

// The ONE encoding of a case-(3) element in an envelope result, read by compositeEnvelopeVerdict here and by
// KernelCatalogComparison#isCaseThreeRadius in platform-tests: the radius's sign bit (a radius is otherwise never
// negative, and -0 marks a radius of 0). Its magnitude bounds a finite reading only.
double envelopeMarkCaseThree(double radius) { return std::copysign(radius, -1.0); }
bool envelopeIsCaseThree(double radius) { return std::signbit(radius); }

// The magnitude a lane's finite reading of each element can reach: |x| plus its radius at a finite element, 0 at a
// non-finite one (MatmulContractionBound.finiteAbs, widened by the radius of a perturbed operand).
std::vector<double> envelopeFiniteReach(NDArray* array, const std::vector<double>& radius) {
  std::vector<double> elements = envelopeElements(array);
  for (size_t i = 0; i < elements.size(); ++i)
    elements[i] = std::isfinite(elements[i]) ? std::fabs(elements[i]) + (radius.empty() ? 0.0 : radius[i]) : 0.0;
  return elements;
}

// 1 at every non-finite element, 0 at every finite one; `any` says whether there is one.
std::vector<double> envelopeNonFinite(NDArray* array, bool& any) {
  std::vector<double> elements = envelopeElements(array);
  any = false;
  for (double& element : elements) {
    element = std::isfinite(element) ? 0.0 : 1.0;
    any = any || element != 0.0;
  }
  return elements;
}

// Whether one element of an elementwise binary node reads the same value on every lane although a non-finite value
// takes part, so that its radius is 0 (Tolerance's cases (1) and (2) where nothing reassociates): both operands exact
// (the same IEEE operation on the same operands, a result that overflows from exact finite operands included); a
// maximum or minimum whose result is non-finite and whose non-finite operands every lane reads exactly (it moves one
// of them); an exact NaN operand of an add, a product or a quotient (NaN whatever the other reads); an
// exact +-inf added to an operand every lane reads finite, or whose every reading has the infinity's own sign (an
// overflow of it is that same infinity); an exact +-inf multiplied by an operand whose reading keeps one sign
// (|b| > e_b: even an overflow of it is an infinity of that sign, so the product's sign is fixed); an exact +-inf
// divided by an operand every lane reads finite and of one sign; and an operand every lane reads finite and of one
// sign divided by an exact +-inf (a zero whose sign is fixed: a zero of either sign would turn a later 1/x into either
// infinity). Every other non-finite element keeps its rule's radius, which is not finite there, and the walk fails
// closed on it.
//
// "Every lane reads finite" is decided in the operand's OWN storage dtype `ta` / `tb`, the narrowest type a lane holds
// that operand in (a lane computing in a wider type only has more room): |v| + e strictly below
// DataTypeUtils::max(dtype), its largest finite value, where the radius e already bounds every rounding of the
// reading. A FLOAT32 b near FLT_MAX with e_b > 0 may read +inf on one lane, and (-inf) + b, inf / b and b / inf are
// then NaN there: such a b is no finite reading.
bool binaryReadsDetermined(EnvelopeRule rule, double a, double ea, DataType ta, double b, double eb, DataType tb,
                           double z) {
  if (std::isfinite(a) && std::isfinite(b) && std::isfinite(z)) return false;
  if (ea == 0.0 && eb == 0.0) return true;
  if (rule == EnvelopeRule::EXTREMUM)
    return !std::isfinite(z) && (std::isfinite(a) || ea == 0.0) && (std::isfinite(b) || eb == 0.0);
  if ((ea == 0.0 && std::isnan(a)) || (eb == 0.0 && std::isnan(b))) return true;
  const auto finiteReading = [](double v, double e, DataType type) {
    return std::isfinite(v) && std::isfinite(e) && std::fabs(v) + e < DataTypeUtils::max(type);
  };
  const auto ofOneSign = [](double v, double e) { return std::isfinite(v) && std::isfinite(e) && std::fabs(v) > e; };
  // Every reading of v has the sign of the infinity `inf`.
  const auto signOf = [](double inf, double v, double e) {
    return std::isfinite(v) && std::isfinite(e) && (inf > 0.0 ? v - e > 0.0 : v + e < 0.0);
  };
  const bool aInf = ea == 0.0 && std::isinf(a);
  const bool bInf = eb == 0.0 && std::isinf(b);
  switch (rule) {
    case EnvelopeRule::ADD:
      return (aInf && (finiteReading(b, eb, tb) || signOf(a, b, eb))) ||
             (bInf && (finiteReading(a, ea, ta) || signOf(b, a, ea)));
    case EnvelopeRule::MULTIPLY:
      return (aInf && ofOneSign(b, eb)) || (bInf && ofOneSign(a, ea));
    case EnvelopeRule::DIVIDE:
      return (aInf && finiteReading(b, eb, tb) && ofOneSign(b, eb)) ||
             (bInf && finiteReading(a, ea, ta) && ofOneSign(a, ea));
    default:
      return false;
  }
}

// For every element of a result of shape `to`, the C-order element of an operand of shape `from` it reads under
// trailing (numpy) broadcasting. False when `from` does not broadcast to `to`.
bool envelopeBroadcastSource(const std::vector<LongType>& from, const std::vector<LongType>& to,
                             std::vector<LongType>& source) {
  if (from.size() > to.size()) return false;
  const size_t lead = to.size() - from.size();
  for (size_t axis = 0; axis < from.size(); ++axis)
    if (from[axis] != to[lead + axis] && from[axis] != 1) return false;
  LongType total = 1;
  for (const LongType dim : to) total *= dim;
  source.assign(static_cast<size_t>(total), 0);
  std::vector<LongType> coord(to.size(), 0);
  for (LongType i = 0; i < total; ++i) {
    LongType rest = i;
    for (size_t axis = to.size(); axis-- > 0;) {
      coord[axis] = rest % to[axis];
      rest /= to[axis];
    }
    LongType offset = 0;
    for (size_t axis = 0; axis < from.size(); ++axis) {
      const LongType dim = from[axis];
      offset = offset * dim + (dim == 1 ? 0 : coord[lead + axis]);
    }
    source[static_cast<size_t>(i)] = offset;
  }
  return true;
}

// One value of the walk: native's own array and the radius around it.
struct EnvelopeValue {
  NDArray* value = nullptr;
  // One bound per element in C order; empty when every lane holds native's value exactly.
  std::vector<double> radius;
  // ADR-0141 case (3): 1 at every element a sum whose finite terms alone can overflow its accumulator
  // (envelopeFiniteTermsOverflow) reaches, at that sum and through every node after it. There a non-finite reading on
  // either side is legitimate and `radius` (+inf when nothing bounds it) bounds a finite one. Empty when no element is
  // marked; never set without `radius`.
  std::vector<uint8_t> caseThree;
  // Producing node provenance for coupled algebraic subgraphs (e.g. expanded softmax: reduce_max -> subtract -> exp ->
  // reduce_sum -> divide), null for external inputs and multi-result/loop outputs.
  const KernelSpec* producerSpec = nullptr;
  std::vector<const EnvelopeValue*> producerOperands;
  std::vector<LongType> producerIArgs;
  std::vector<double> producerTArgs;
  std::vector<bool> producerBArgs;
};

bool envelopeCaseThreeAt(const EnvelopeValue& value, size_t i) {
  return !value.caseThree.empty() && value.caseThree[i] != 0;
}

// Every lane reads the element as native holds it: no radius and no case-(3) mark.
bool envelopeExactAt(const EnvelopeValue& value, size_t i) {
  return (value.radius.empty() || value.radius[i] == 0.0) && !envelopeCaseThreeAt(value, i);
}

void envelopeMarkCaseThreeAt(std::vector<uint8_t>& marks, size_t length, size_t i) {
  if (marks.empty()) marks.assign(length, 0);
  marks[i] = 1;
}

// The marks as 0/1 values of the element count `length` (all 0 when none is marked), for a row run over them.
std::vector<double> envelopeMarksAsValues(const EnvelopeValue& value, size_t length) {
  std::vector<double> marks(length, 0.0);
  for (size_t i = 0; i < value.caseThree.size() && i < length; ++i) marks[i] = value.caseThree[i] != 0 ? 1.0 : 0.0;
  return marks;
}

// 1 at every non-finite element some lane may read otherwise (a radius above 0 there: a store that overflows from a
// perturbed value), 0 elsewhere; `any` says whether there is one. No rule takes such an element as fixed.
std::vector<double> envelopePerturbedNonFinite(const EnvelopeValue& value, bool& any) {
  std::vector<double> elements = envelopeElements(value.value);
  any = false;
  for (size_t i = 0; i < elements.size(); ++i) {
    const bool perturbed = !std::isfinite(elements[i]) && !value.radius.empty() && value.radius[i] > 0.0;
    elements[i] = perturbed ? 1.0 : 0.0;
    any = any || perturbed;
  }
  return elements;
}

std::vector<double> envelopeRadiusOrZeros(const EnvelopeValue& value) {
  return value.radius.empty() ? std::vector<double>(static_cast<size_t>(value.value->lengthOf()), 0.0)
                              : value.radius;
}

// How the lanes read one operand of a node whose body is walked (EnvelopeRule::BODY): each element within `radius`
// of native's, and its ADR-0141 case-(3) marks, both indexed as the operand's own e<T>(i). Null where the operand has
// none.
struct PrecisionOperandReach {
  const std::vector<double>* radius = nullptr;
  const std::vector<uint8_t>* caseThree = nullptr;
};

// The precision walk (precisionEnvelopeOfMap, below) of one node's own row call: `rowName` over `operands` and the
// node's arguments, native's result `z`, every operand read within its `reach` and every transcendental leaf given
// `laneEvaluator`'s declared share. "" with the body's exact value at native's operands (`centre`) and the walk's
// bound around it (`radius`, case-(3) marked by its sign), one per element of `z`; else why the walk declines.
std::string precisionEnvelopeOfNodeBody(const std::string& rowName, const std::vector<NDArray*>& operands,
                                        const std::vector<PrecisionOperandReach>& reach,
                                        const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                        const std::vector<bool>& bArgs, NDArray* z,
                                        TranscendentalEvaluator laneEvaluator, std::vector<double>& centre,
                                        std::vector<double>& radius);

// The RowGraph node action of the composite error envelope (RowGraphWalk.h's Policy contract): each node's own row,
// run natively as NativeReplayPolicy runs it, and the node's radius; a multi-result node's one native call and each
// result's radius (callResults); plus LOOP, ROUND_ORDINAL, STORE_AT, and scalarInput so recurrent loop RowGraphs
// propagate per-element error bounds across steps and into parent output slices. Only KEYED_FOLD has no hook here;
// a GEMM node's run-time alpha (tArgInput, ADR-0204) is read as NativeReplayPolicy reads it.
struct CompositeEnvelopePolicy {
  using Value = EnvelopeValue*;
  const std::vector<NDArray*>& inputs;
  const std::vector<NDArray*>& outputs;
  TranscendentalEvaluator evaluator;
  GraphReplayStore& store;
  // Stable addresses: a Value points into it for the whole walk.
  std::deque<EnvelopeValue>& values;
  // When non-empty (inside a LOOP body walk), input(index) yields the carried/passed EnvelopeValue directly so its
  // propagated radius and case-(3) marks survive across loop iterations.
  std::vector<EnvelopeValue*> envelopeInputs{};
  // Allocated per root real output on first STORE_AT / parentSliceOutput so caller's `outputs` remain untouched.
  std::vector<EnvelopeValue*> storeTargets{};
  CompositeEnvelopePolicy* parent = nullptr;
  bool hasRoundOrdinal = false;
  LongType roundOrdinalValue = 0;

  NDArray* rawInput(int index) const {
    if (!envelopeInputs.empty()) {
      if (index < 0 || static_cast<size_t>(index) >= envelopeInputs.size() ||
          envelopeInputs[static_cast<size_t>(index)] == nullptr)
        return nullptr;
      return envelopeInputs[static_cast<size_t>(index)]->value;
    }
    if (index < 0 || static_cast<size_t>(index) >= inputs.size()) return nullptr;
    return inputs[static_cast<size_t>(index)];
  }

  bool input(int index, bool /*liftRank*/, Value& out, std::string& why) {
    if (!envelopeInputs.empty()) {
      if (index < 0 || static_cast<size_t>(index) >= envelopeInputs.size() ||
          envelopeInputs[static_cast<size_t>(index)] == nullptr) {
        why = "an operand has no value yet";
        return false;
      }
      out = envelopeInputs[static_cast<size_t>(index)];
      return true;
    }
    if (index < 0 || static_cast<size_t>(index) >= inputs.size() || inputs[static_cast<size_t>(index)] == nullptr) {
      why = "an operand has no value yet";
      return false;
    }
    values.push_back(EnvelopeValue{inputs[static_cast<size_t>(index)], {}});
    out = &values.back();
    return true;
  }
  bool scalarInput(int index, LongType& value, std::string& why) {
    NDArray* input = rawInput(index);
    if (input == nullptr) {
      why = "names a real input the call does not hold";
      return false;
    }
    if (input->dataType() != DataType::INT64) {
      why = "names an input scalar of a dtype other than INT64 (the graph's extent rule must require it)";
      return false;
    }
    if (input->lengthOf() < 1) {
      why = "names an empty input as its scalar trip count";
      return false;
    }
    value = input->e<LongType>(0);
    return true;
  }
  bool tArgInput(int index, double& value, std::string& why) {
    if (!envelopeInputs.empty()) {
      std::vector<NDArray*> raw(envelopeInputs.size(), nullptr);
      for (size_t i = 0; i < envelopeInputs.size(); ++i)
        raw[i] = envelopeInputs[i] != nullptr ? envelopeInputs[i]->value : nullptr;
      return readTArgInputScalar(raw, index, value, why);
    }
    return readTArgInputScalar(inputs, index, value, why);
  }
  bool shapeOf(const Value& value, std::vector<LongType>& shape, std::string& why) {
    if (value == nullptr || value->value == nullptr) {
      why = "no value";
      return false;
    }
    shape = envelopeExtents(value->value);
    return true;
  }
  bool outputShape(int output, std::vector<LongType>& shape, std::string& why) {
    if (output < 0 || static_cast<size_t>(output) >= outputs.size() ||
        outputs[static_cast<size_t>(output)] == nullptr) {
      why = "names a real output the call does not hold";
      return false;
    }
    shape = envelopeExtents(outputs[static_cast<size_t>(output)]);
    return true;
  }
  // On descriptor artifacts (Vulkan, TPU) with no CPU native kernels, runRowNatively executes on the device GPU/TPU
  // while KernelSpecLaneRowParityTest's oracle(reference) runs RefStreamedLane in CPU IEEE-754. Walking each node on
  // RefStreamedLane here keeps the composite envelope's centre bit-identical to oracle(reference).
  std::vector<NDArray*> runRowForEnvelopeResults(const std::string& rowName, const std::vector<NDArray*>& operands,
                                                 const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                                 const std::vector<bool>& bArgs, size_t count, std::string& why) {
#if (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)
    SlotDescriptor call;
    std::string slotErr;
    if (rowCallSlot(rowName, iArgs, tArgs, bArgs, call, slotErr)) {
      const bool legacyCall = call.legacyFamily != graph::LEGACY_NOT_SET && call.legacyOpNum >= 0;
      ops::DeclarableOp* legacyWrapper =
          legacyCall ? graph::newLegacySlotOp(call.legacyFamily, call.legacyOpNum) : nullptr;
      ops::DeclarableOp* op =
          legacyCall ? legacyWrapper
                     : (call.opHash != 0 ? ops::OpRegistrator::getInstance().getOperation(call.opHash) : nullptr);
      if (op != nullptr) {
        try {
          Context ctx(1);
          ShapeList shapes;
          const int n = static_cast<int>(operands.size());
          for (int i = 0; i < n; ++i) {
            ctx.setInputArray(i, operands[static_cast<size_t>(i)]);
            shapes.push_back(const_cast<LongType*>(operands[static_cast<size_t>(i)]->shapeInfo()));
          }
          if (ctx.fastpath_in().size() < static_cast<size_t>(n)) ctx.fastpath_in().resize(static_cast<size_t>(n), nullptr);
          bindSlotArguments(ctx, call);
          ctx.setShapeFunctionOverride(false);
          ctx.allowHelpers(false);
          ShapeList* inferred = op->calculateOutputShape(&shapes, ctx);
          const int produced = inferred == nullptr ? 0 : inferred->size();
          if (produced == static_cast<int>(count)) {
            std::vector<NDArray*> results;
            results.reserve(static_cast<size_t>(produced));
            for (int k = 0; k < produced; ++k) {
              const LongType* resultInfo = inferred->at(k);
              const DataType type = ArrayOptions::dataType(resultInfo);
              const int rank = shape::rank(resultInfo);
              std::vector<LongType> extents(shape::shapeOf(resultInfo), shape::shapeOf(resultInfo) + rank);
              LongType* info = rank == 0 ? ShapeBuilders::createScalarShapeInfo(type)
                                         : ShapeBuilders::createShapeInfo(type, 'c', extents);
              store.shapeInfos.push_back(info);
              NDArray* result = new NDArray(info, type, false, LaunchContext::defaultContext(), true);
              store.arrays.push_back(result);
              results.push_back(result);
            }
            delete inferred;
            const EagerIdentity identity = legacyCall ? eagerLegacyIdentity(call.legacyFamily, call.legacyOpNum)
                                                      : eagerOpIdentity(op, call.opHash);
            EagerInvocation eager(identity, ctx, results, graph::SOURCE_CONSTANT, nullptr);
            const DeviceProfile refDev = referenceLaneDevice();
            const AdmissionDeviceScope scope(refDev);
            const RowDispatch dispatch = dispatchEager(refDev, eager);
            if (dispatch.kind != RowProgramKind::NATIVE) {
              const std::string refVerdict =
                  evaluateOnSingleReferenceLane(dispatch, eager.inputs, results, referenceGenerator());
              if (refVerdict.empty()) {
                delete legacyWrapper;
                return results;
              }
              DSP_DIAG(BACKEND, "runRowForEnvelope fallback row=%s kind=%d verdict=%s", rowName.c_str(),
                       static_cast<int>(dispatch.kind), refVerdict.c_str());
            } else {
              DSP_DIAG(BACKEND, "runRowForEnvelope fallback row=%s kind=NATIVE reason=%s", rowName.c_str(),
                       nativeDispatchVerdict(dispatch).c_str());
            }
          } else {
            delete inferred;
          }
        } catch (...) {
        }
      }
      delete legacyWrapper;
    }
#endif
    return runRowNativelyResults(rowName, operands, iArgs, tArgs, bArgs, count, store, why);
  }

  NDArray* runRowForEnvelope(const std::string& rowName, const std::vector<NDArray*>& operands,
                             const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                             const std::vector<bool>& bArgs, std::string& why) {
    const std::vector<NDArray*> results = runRowForEnvelopeResults(rowName, operands, iArgs, tArgs, bArgs, 1, why);
    return results.empty() ? nullptr : results.front();
  }

  bool call(size_t /*node*/, const RowGraphNode& n, const std::vector<Value>& operands, const RowGraphNodeArgs& args,
            int /*realOutput*/, Value& result, std::string& why) {
    std::vector<NDArray*> natives;
    natives.reserve(operands.size());
    for (const Value operand : operands) natives.push_back(operand->value);
    NDArray* z = runRowForEnvelope(n.rowName, natives, args.iArgs, args.tArgs, args.bArgs, why);
    if (z == nullptr) return false;
    values.push_back(EnvelopeValue{z, {}, {}});
    EnvelopeValue& node = values.back();
    node.producerSpec = KernelSpecRegistry::getInstance().find(n.rowName);
    node.producerOperands.assign(operands.begin(), operands.end());
    node.producerIArgs = args.iArgs;
    node.producerTArgs = args.tArgs;
    node.producerBArgs = args.bArgs;
    if (!nodeRadius(n.rowName, operands, args, z, node.radius, node.caseThree, why)) return false;
    if (!admitRadius(node, z, "", why)) return false;
    result = &node;
    return true;
  }

  // Fail closed on every non-finite radius but a case-(3) element's, which reads +inf there (a rule's 0 * inf at such
  // an element bounds nothing either). A non-finite value with a finite radius above 0 stays admitted as before: no
  // rule takes it as fixed (envelopePerturbedNonFinite), so whatever reads it rounds it into a radius that is not
  // finite and fails closed there.
  static bool admitRadius(EnvelopeValue& value, NDArray* z, const std::string& prefix, std::string& why) {
    if (!value.caseThree.empty() && value.caseThree.size() != value.radius.size()) {
      why = prefix + "a case-(3) mark without a radius of the same length";
      return false;
    }
    for (size_t e = 0; e < value.radius.size(); ++e) {
      if (envelopeCaseThreeAt(value, e)) {
        if (!std::isfinite(value.radius[e])) value.radius[e] = std::numeric_limits<double>::infinity();
        continue;
      }
      if (!std::isfinite(value.radius[e])) {
        why = prefix + "the radius is not finite at element " + std::to_string(e) + " (native value " +
              envelopeNumber(z->e<double>(static_cast<LongType>(e))) + ")";
        return false;
      }
    }
    return true;
  }

  // A same-shape elementwise node's non-finite elements (swish_mul_bp): a case-(3) mark on any operand's element marks
  // every result's there; an element every operand reads exactly at which an operand or a result is non-finite is
  // IEEE's on every lane, radius 0.
  static void elementwiseNonFinite(const std::vector<Value>& operands, const std::vector<NDArray*>& produced,
                                   std::vector<std::vector<double>>& radii, std::vector<std::vector<uint8_t>>& marks) {
    const size_t n = static_cast<size_t>(produced.front()->lengthOf());
    for (size_t i = 0; i < n; ++i) {
      bool marked = false;
      bool exact = true;
      bool nonFinite = false;
      for (const Value operand : operands) {
        marked = marked || envelopeCaseThreeAt(*operand, i);
        exact = exact && envelopeExactAt(*operand, i);
        nonFinite = nonFinite || !std::isfinite(operand->value->e<double>(static_cast<LongType>(i)));
      }
      for (NDArray* result : produced)
        nonFinite = nonFinite || !std::isfinite(result->e<double>(static_cast<LongType>(i)));
      for (size_t k = 0; k < produced.size(); ++k) {
        if (marked)
          envelopeMarkCaseThreeAt(marks[k], n, i);
        else if (exact && nonFinite)
          radii[k][i] = 0.0;
      }
    }
  }

  // ADR-0184 D2, the multi-result node: ONE native call of the row (runRowNativelyResults, NativeReplayPolicy's own),
  // every result it writes, each with its own radius.
  bool callResults(size_t /*node*/, const RowGraphNode& n, const std::vector<Value>& operands,
                   const RowGraphNodeArgs& args, const std::vector<int>& realOutputs, std::vector<Value>& results,
                   std::string& why) {
    const KernelSpec* spec = KernelSpecRegistry::getInstance().find(n.rowName);
    const bool isTopK =
        spec != nullptr && spec->category == KernelCategory::ORDER && spec->orderArgs.kind == OrderKind::TOP_K;
    const bool isSwishMulBp = spec != nullptr && isSwishMulBpSpec(*spec);
    if (!isTopK && !isSwishMulBp) {
      why = "the composite envelope has no rule for multi-result row " + n.rowName;
      return false;
    }
    std::vector<NDArray*> natives;
    natives.reserve(operands.size());
    for (const Value operand : operands) natives.push_back(operand->value);
    const std::vector<NDArray*> produced =
        runRowForEnvelopeResults(n.rowName, natives, args.iArgs, args.tArgs, args.bArgs, realOutputs.size(), why);
    if (produced.empty()) return false;
    std::vector<std::vector<double>> radii(produced.size());
    std::vector<std::vector<uint8_t>> marks(produced.size());
    if (isTopK) {
      if (!topKRadius(operands, args, produced, radii, why)) return false;
    } else {
      if (!swishMulBpRadius(operands, produced, radii, why)) return false;
      elementwiseNonFinite(operands, produced, radii, marks);
    }
    results.clear();
    for (size_t k = 0; k < produced.size(); ++k) {
      values.push_back(EnvelopeValue{produced[k], std::move(radii[k]), std::move(marks[k])});
      EnvelopeValue& value = values.back();
      if (!admitRadius(value, produced[k], "result " + std::to_string(k) + ": ", why)) return false;
      results.push_back(&value);
    }
    return true;
  }

  // top_k(x, k, needSort) -> (values, indices): indices are exact whenever every selected element strictly dominates
  // every unselected element (and consecutive selected elements when sorted with k > 1) under worst-case envelope
  // perturbations; selected values inherit their source element radii. Fails closed on ties/overlap or non-finite input.
  static bool topKRadius(const std::vector<Value>& operands, const RowGraphNodeArgs& args,
                         const std::vector<NDArray*>& produced, std::vector<std::vector<double>>& radii,
                         std::string& why) {
    if (operands.size() != 1 || produced.size() != 2) {
      why = "top_k expects 1 operand and 2 results";
      return false;
    }
    NDArray* x = operands[0]->value;
    NDArray* indices = produced[1];
    if (x == nullptr || indices == nullptr || x->rankOf() < 1) {
      why = "top_k input must have rank >= 1";
      return false;
    }
    const LongType inner = x->sizeAt(-1);
    const LongType k = args.iArgs.empty() ? 1 : args.iArgs[0];
    const bool needSort = args.bArgs.empty() ? true : args.bArgs[0];
    if (inner <= 0 || k <= 0 || k > inner) {
      why = "top_k invalid k or inner extent";
      return false;
    }
    if (!needSort && k > 1) {
      why = "unsorted multi-element top_k order is not invariant across lanes";
      return false;
    }
    const LongType total = x->lengthOf();
    const LongType rows = total / inner;
    if (rows * inner != total || produced[0]->lengthOf() != rows * k || indices->lengthOf() != rows * k) {
      why = "top_k result length mismatch";
      return false;
    }
    if (!operands[0]->caseThree.empty()) {
      for (uint8_t m : operands[0]->caseThree) {
        if (m != 0) {
          why = "case-(3) overflow reaches top_k";
          return false;
        }
      }
    }
    const std::vector<double> xv = envelopeElements(x);
    const std::vector<double>& rx = operands[0]->radius;
    radii.assign(2, {});
    radii[0].assign(static_cast<size_t>(rows * k), 0.0);
    std::vector<uint8_t> isSelected(static_cast<size_t>(inner), 0);
    std::vector<LongType> selected(static_cast<size_t>(k), 0);
    for (LongType r = 0; r < rows; ++r) {
      const size_t inBase = static_cast<size_t>(r * inner);
      const size_t outBase = static_cast<size_t>(r * k);
      for (LongType c = 0; c < inner; ++c) {
        if (!std::isfinite(xv[inBase + static_cast<size_t>(c)])) {
          why = "non-finite input reaches top_k";
          return false;
        }
      }
      std::fill(isSelected.begin(), isSelected.end(), 0);
      for (LongType m = 0; m < k; ++m) {
        const LongType sel = indices->e<LongType>(static_cast<LongType>(outBase) + m);
        if (sel < 0 || sel >= inner || isSelected[static_cast<size_t>(sel)] != 0) {
          why = "top_k produced invalid or duplicate index";
          return false;
        }
        isSelected[static_cast<size_t>(sel)] = 1;
        selected[static_cast<size_t>(m)] = sel;
        radii[0][outBase + static_cast<size_t>(m)] = rx.empty() ? 0.0 : rx[inBase + static_cast<size_t>(sel)];
      }
      for (LongType m = 0; m < k; ++m) {
        const size_t sIdx = inBase + static_cast<size_t>(selected[static_cast<size_t>(m)]);
        const double vSel = xv[sIdx];
        const double rSel = rx.empty() ? 0.0 : rx[sIdx];
        for (LongType u = 0; u < inner; ++u) {
          if (isSelected[static_cast<size_t>(u)] != 0) continue;
          const size_t uIdx = inBase + static_cast<size_t>(u);
          const double vU = xv[uIdx];
          const double rU = rx.empty() ? 0.0 : rx[uIdx];
          if (!(vSel - rSel > vU + rU)) {
            why = "top_k partition can flip within the input error envelope";
            return false;
          }
        }
      }
      for (LongType m = 0; m + 1 < k; ++m) {
        const size_t cIdx = inBase + static_cast<size_t>(selected[static_cast<size_t>(m)]);
        const size_t nIdx = inBase + static_cast<size_t>(selected[static_cast<size_t>(m + 1)]);
        const double rCur = rx.empty() ? 0.0 : rx[cIdx];
        const double rNext = rx.empty() ? 0.0 : rx[nIdx];
        if (!(xv[cIdx] - rCur > xv[nIdx] + rNext)) {
          why = "top_k sorted order can flip within the input error envelope";
          return false;
        }
      }
    }
    return true;
  }

  // swish_mul_bp(x, y, g) -> (dL/dx = g y s (1 + x (1 - s)), dL/dy = g x s), s = sigmoid(x), every operand of x's
  // shape (siluAndMulBackwardElement, activation_mul.h; the fused graphs never broadcast y). Native evaluates in
  // AggregateType (FLOAT32 below DOUBLE) and rounds once at each store.
  // Propagation, with silu = x s, silu' = s (1 + x (1 - s)) and the analytic maxima |silu'| <= 1.1 (its supremum
  // is 1.09984, at x ~ 2.40) and |silu''| <= 1/2 (at x = 0):
  //   dL/dy: (|g| + rg)(|x s| + 1.1 rx) - |g| |x s|
  //   dL/dx: (|g| + rg)(|y| + ry)(|silu'| + rx / 2) - |g| |y| |silu'|
  // Composed rounding, on each side, at the compute roundoff uc through native's own evaluation order: s = 1 / (1 +
  // exp(-x)) with exp within wExp ULP, then (g x) s, (g y) s, 1 - s, x (1 - s), 1 + that, and the last product. It
  // is evaluated at the operands' magnitudes plus their radii, so it bounds the lane's evaluation at its perturbed
  // point as well as native's. Native's exp is within kTranscendentalUlpWide ULP, and the lane's within that plus its
  // declared vendor share; a narrow output's share is declared in the output's own ULP and joins at the store.
  bool swishMulBpRadius(const std::vector<Value>& operands, const std::vector<NDArray*>& produced,
                        std::vector<std::vector<double>>& radii, std::string& why) {
    if (operands.size() != 3 || produced.size() != 2) {
      why = "swish_mul_bp takes (x, y, dL/dout) and returns (dL/dx, dL/dy)";
      return false;
    }
    const LongType n = operands[0]->value->lengthOf();
    for (const Value operand : operands)
      if (operand->value->lengthOf() != n) {
        why = "swish_mul_bp with a broadcast operand: the envelope bounds the same-shape call";
        return false;
      }
    for (NDArray* result : produced)
      if (result->lengthOf() != n || !DataTypeUtils::isR(result->dataType())) {
        why = "swish_mul_bp's results are not floating arrays of x's shape";
        return false;
      }
    const DataType type = produced[0]->dataType();
    const double u = contractionUlpUnit(type) / 2.0;
    if (!(u > 0.0)) {
      why = "no unit roundoff is declared for " + DataTypeUtils::asString(type);
      return false;
    }
    const double eta = envelopeSubnormal(type);
    const DataType computeType = type == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
    const double uc = contractionUlpUnit(computeType) / 2.0;
    const double etaC = envelopeSubnormal(computeType);
    const bool narrow = elementTypeInfo(type).isNarrowFloat();
    const double w = kTranscendentalUlpWide;
    const TranscendentalUlpBound vendor = declaredTranscendentalUlp(evaluator, ExprOp::EXP, type);
    const double gamma2 = 2.0 * uc / (1.0 - 2.0 * uc);
    // One side's composed error at magnitudes (ax, ay, ag), s <= sHi, 1 - s <= tHi, exp within wExp ULP.
    const auto composed = [&](double wExp, double ax, double ay, double ag, double sHi, double tHi, double& errUp,
                              double& errGate) {
      const double errS = sHi * 2.0 * uc * (wExp + 1.0) * (1.0 + 4.0 * uc) + etaC;
      errUp = ag * ax * (errS + gamma2 * (sHi + errS)) + 2.0 * etaC;
      const double errP = ag * ay * (errS + gamma2 * (sHi + errS)) + 2.0 * etaC;
      const double productHi = ag * ay * (sHi + errS) * (1.0 + gamma2);
      const double errT = errS + uc * (tHi + errS);
      const double errXT = ax * errT + uc * ax * (tHi + errT) + etaC;
      const double qHi = 1.0 + ax * tHi;
      const double errQ = errXT + uc * (qHi + errXT);
      errGate = errP * (qHi + errQ) + ag * ay * sHi * errQ + uc * productHi * (qHi + errQ) + etaC;
    };
    const std::vector<double> xv = envelopeElements(operands[0]->value);
    const std::vector<double> yv = envelopeElements(operands[1]->value);
    const std::vector<double> gv = envelopeElements(operands[2]->value);
    const std::vector<double> zGate = envelopeElements(produced[0]);
    const std::vector<double> zUp = envelopeElements(produced[1]);
    const std::vector<double>& rx = operands[0]->radius;
    const std::vector<double>& ry = operands[1]->radius;
    const std::vector<double>& rg = operands[2]->radius;
    radii.assign(2, std::vector<double>(static_cast<size_t>(n), 0.0));
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
      const double x = xv[i];
      const double ex = rx.empty() ? 0.0 : rx[i];
      const double ey = ry.empty() ? 0.0 : ry[i];
      const double eg = rg.empty() ? 0.0 : rg[i];
      const double s = x >= 0.0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x));
      const double silu = std::fabs(x * s);
      const double siluPrime = std::fabs(s * (1.0 + x * (1.0 - s)));
      const double ag = std::fabs(gv[i]) + eg;
      const double ay = std::fabs(yv[i]) + ey;
      const double ax = std::fabs(x) + ex;
      const double deltaUp = ag * (silu + 1.1 * ex) - std::fabs(gv[i]) * silu;
      const double deltaGate = ag * ay * (siluPrime + 0.5 * ex) - std::fabs(gv[i]) * std::fabs(yv[i]) * siluPrime;
      const double sHi = std::min(1.0, s + ex / 4.0);
      const double tHi = std::min(1.0, (1.0 - s) + ex / 4.0);
      const double share = vendor.ulp + vendor.ulpPerAbsInput * ax;
      double nativeUp = 0.0;
      double nativeGate = 0.0;
      double laneUp = 0.0;
      double laneGate = 0.0;
      composed(w, ax, ay, ag, sHi, tHi, nativeUp, nativeGate);
      composed(narrow ? w : w + share, ax, ay, ag, sHi, tHi, laneUp, laneGate);
      const double gateDistance = deltaGate + nativeGate + laneGate;
      const double upDistance = deltaUp + nativeUp + laneUp;
      const double storeShareGate = narrow ? share * (2.0 * u * (std::fabs(zGate[i]) + gateDistance) + eta) : 0.0;
      const double storeShareUp = narrow ? share * (2.0 * u * (std::fabs(zUp[i]) + upDistance) + eta) : 0.0;
      radii[0][i] = envelopeRoundedOnce(gateDistance, zGate[i], u, eta) + storeShareGate;
      radii[1][i] = envelopeRoundedOnce(upDistance, zUp[i], u, eta) + storeShareUp;
    }
    return true;
  }

  // `rowName` run natively over the node's operands, operand k replaced by `substitutes[k]` when that is non-empty (a
  // DOUBLE array of operand k's own shape holding those elements) and passed as native holds it otherwise (an index,
  // a mask, a shape). The result's elements in C order.
  bool runSubstituted(const std::string& rowName, const std::vector<Value>& operands, const RowGraphNodeArgs& args,
                      const std::vector<std::vector<double>>& substitutes, std::vector<double>& result,
                      std::string& why) {
    std::vector<NDArray*> natives;
    natives.reserve(operands.size());
    for (size_t k = 0; k < operands.size(); ++k) {
      NDArray* value = operands[k]->value;
      if (k >= substitutes.size() || substitutes[k].empty()) {
        natives.push_back(value);
        continue;
      }
      const std::vector<LongType> shape = envelopeExtents(value);
      LongType* info = shape.empty() ? ShapeBuilders::createScalarShapeInfo(DataType::DOUBLE)
                                     : ShapeBuilders::createShapeInfo(DataType::DOUBLE, 'c', shape);
      store.shapeInfos.push_back(info);
      NDArray* substitute = new NDArray(info, DataType::DOUBLE, false, LaunchContext::defaultContext(), true);
      store.arrays.push_back(substitute);
      const std::vector<double>& elements = substitutes[k];
      for (size_t e = 0; e < elements.size(); ++e) substitute->p(static_cast<LongType>(e), elements[e]);
      natives.push_back(substitute);
    }
    NDArray* out = runRowForEnvelope(rowName, natives, args.iArgs, args.tArgs, args.bArgs, why);
    if (out == nullptr) return false;
    result = envelopeElements(out);
    return true;
  }

  bool nodeRadius(const std::string& rowName, const std::vector<Value>& operands, const RowGraphNodeArgs& args,
                  NDArray* z, std::vector<double>& radius, std::vector<uint8_t>& caseThree, std::string& why) {
    bool perturbed = false;
    for (const Value operand : operands) perturbed = perturbed || !operand->radius.empty();
    const KernelSpec* spec = KernelSpecRegistry::getInstance().find(rowName);
    EnvelopeRule rule{};
    const bool hasRule = spec != nullptr && classifyEnvelopeRule(*spec, rule);
    // A value of its operand's shape alone is the same on every lane, whatever its operand's radius.
    if (hasRule && rule == EnvelopeRule::GENERATE) return true;
    const DataType type = z->dataType();
    if (!DataTypeUtils::isR(type)) {
      if (!perturbed) return true;
      ExprOp cmpOp{};
      bool scalarComparison = false;
      if (type == DataType::BOOL && spec != nullptr && classifyComparisonSpec(*spec, cmpOp, scalarComparison)) {
        if (!scalarComparison &&
            (cmpOp == ExprOp::CMP_GT || cmpOp == ExprOp::CMP_GE || cmpOp == ExprOp::CMP_LT ||
             cmpOp == ExprOp::CMP_LE) &&
            operands.size() == 2 && DataTypeUtils::isR(operands[0]->value->dataType()) &&
            DataTypeUtils::isR(operands[1]->value->dataType())) {
          const std::vector<double> av = envelopeElements(operands[0]->value);
          const std::vector<double> bv = envelopeElements(operands[1]->value);
          const std::vector<double> zv = envelopeElements(z);
          const std::vector<double>& ra = operands[0]->radius;
          const std::vector<double>& rb = operands[1]->radius;
          if (av.size() == zv.size() && bv.size() == zv.size() && (ra.empty() || ra.size() == zv.size()) &&
              (rb.empty() || rb.size() == zv.size())) {
            auto cmp = [&](double x, double y) {
              if (cmpOp == ExprOp::CMP_GT) return x > y;
              if (cmpOp == ExprOp::CMP_GE) return x >= y;
              if (cmpOp == ExprOp::CMP_LT) return x < y;
              return x <= y;
            };
            for (size_t i = 0; i < zv.size(); ++i) {
              if (envelopeCaseThreeAt(*operands[0], i) || envelopeCaseThreeAt(*operands[1], i)) {
                why = "a perturbed value reaches an undetermined comparison";
                return false;
              }
              const double ea = ra.empty() ? 0.0 : ra[i];
              const double eb = rb.empty() ? 0.0 : rb[i];
              const double aLo = av[i] - ea;
              const double aHi = av[i] + ea;
              const double bLo = bv[i] - eb;
              const double bHi = bv[i] + eb;
              const bool out = zv[i] != 0.0;
              if (std::isnan(av[i]) || std::isnan(bv[i]) || std::isnan(aLo) || std::isnan(aHi) || std::isnan(bLo) ||
                  std::isnan(bHi) || cmp(aLo, bHi) != out || cmp(aHi, bLo) != out) {
                why = "a perturbed value reaches an undetermined comparison";
                return false;
              }
            }
            return true;
          }
        }
        if (scalarComparison && cmpOp == ExprOp::CMP_EQ && operands.size() == 1 &&
            DataTypeUtils::isR(operands[0]->value->dataType()) && !args.tArgs.empty()) {
          const std::vector<double> av = envelopeElements(operands[0]->value);
          const std::vector<double> zv = envelopeElements(z);
          const std::vector<double>& ra = operands[0]->radius;
          if (av.size() == zv.size() && (ra.empty() || ra.size() == zv.size())) {
            const double target = args.tArgs[0];
            for (size_t i = 0; i < zv.size(); ++i) {
              if (envelopeCaseThreeAt(*operands[0], i)) {
                why = "a perturbed value reaches an undetermined equality test";
                return false;
              }
              const double ea = ra.empty() ? 0.0 : ra[i];
              const double aLo = av[i] - ea;
              const double aHi = av[i] + ea;
              const bool out = zv[i] != 0.0;
              if (std::isnan(av[i]) || std::isnan(aLo) || std::isnan(aHi) || std::isnan(target) ||
                  (!out && !(aHi < target || aLo > target)) ||
                  (out && !(aLo == target && aHi == target))) {
                why = "a perturbed value reaches an undetermined equality test";
                return false;
              }
            }
            return true;
          }
        }
      }
      why = "a perturbed value reaches a " + DataTypeUtils::asString(type) +
            " result: a decision or an index, which no radius bounds";
      return false;
    }
    if (!hasRule) {
      why = "the composite envelope has no rule for row " + rowName;
      return false;
    }
    if (envelopeRuleIsExact(rule) && !perturbed) return true;
    const double u = contractionUlpUnit(type) / 2.0;
    if (!(u > 0.0)) {
      why = "no unit roundoff is declared for " + DataTypeUtils::asString(type);
      return false;
    }
    const double eta = envelopeSubnormal(type);
    const std::vector<double> zv = envelopeElements(z);
    switch (rule) {
      case EnvelopeRule::MOVE:
      case EnvelopeRule::MOVE_SELECTED:
        return moveRadius(rowName, rule, operands, args, zv.size(), radius, caseThree, why);
      case EnvelopeRule::ADD:
      case EnvelopeRule::MULTIPLY:
      case EnvelopeRule::EXTREMUM:
        return binaryRadius(rule, operands, envelopeExtents(z), type, zv, u, eta, radius, caseThree, why);
      case EnvelopeRule::DIVIDE: {
        const EnvelopeValue* smScores = nullptr;
        const EnvelopeValue* smMask = nullptr;
        LongType smAxis = -1;
        double smEps = 0.0;
        if (matchExpandedSoftmax(operands, type, smScores, smAxis, smMask, smEps)) {
          return softmaxRadius(smScores, smAxis, smMask, smEps, /*promotedCompute=*/false, type, zv, u, eta, radius,
                               caseThree, why);
        }
        return binaryRadius(rule, operands, envelopeExtents(z), type, zv, u, eta, radius, caseThree, why);
      }
      case EnvelopeRule::SHIFT:
      case EnvelopeRule::SCALE:
      case EnvelopeRule::INV_SCALE:
      case EnvelopeRule::RECIP_SCALE:
      case EnvelopeRule::CLAMP:
      case EnvelopeRule::NEGATE:
        return unaryRadius(rule, operands, args, type, zv, u, eta, radius, caseThree, why);
      case EnvelopeRule::EXP:
      case EnvelopeRule::LOG:
      case EnvelopeRule::SQRT:
      case EnvelopeRule::TANH:
      case EnvelopeRule::SIGMOID:
        return transcendentalRadius(rule, operands, type, zv, u, eta, radius, caseThree, why);
      case EnvelopeRule::SOFTMAX: {
        if (operands.size() != 1) {
          why = "a softmax node with " + std::to_string(operands.size()) + " operands";
          return false;
        }
        const LongType axis = args.iArgs.empty() ? static_cast<LongType>(-1) : args.iArgs[0];
        return softmaxRadius(operands[0], axis, /*mask=*/nullptr, /*eps=*/0.0, /*promotedCompute=*/true, type, zv, u,
                             eta, radius, caseThree, why);
      }
      case EnvelopeRule::CAST:
        return castRadius(operands, type, zv, u, eta, radius, caseThree, why);
      case EnvelopeRule::REDUCE_SUM:
      case EnvelopeRule::REDUCE_MEAN:
      case EnvelopeRule::REDUCE_EXTREMUM:
        return reduceRadius(rowName, rule, operands, args, type, zv, u, eta, radius, caseThree, why);
      case EnvelopeRule::CONTRACT:
        return contractRadius(rowName, operands, args, type, zv, u, eta, radius, caseThree, why);
      case EnvelopeRule::SCATTER_SUM:
        return scatterRadius(rowName, operands, args, zv, u, eta, radius, why);
      case EnvelopeRule::AVG_POOL:
        return avgPoolRadius(rowName, operands, args, z, type, zv, u, eta, radius, caseThree, why);
      case EnvelopeRule::ONE_HOT:
        why = "a perturbed index reaches onehot";
        return false;
      case EnvelopeRule::GENERATE:
        return true;
      case EnvelopeRule::BODY:
        return bodyRadius(rowName, operands, args, z, type, zv, radius, caseThree, why);
    }
    why = "the composite envelope has no rule for row " + rowName;
    return false;
  }

  // A row bounded by its own body: the precision walk of the node's call (precisionEnvelopeOfNodeBody) with every
  // operand read within its radius. The walk's centre is the body's exact value at native's operands and its bound
  // holds native's value and every lane's, so a lane sits within that bound plus native's own distance from the
  // centre. A native value outside the bound is not the body's: the node is rejected, never widened to fit.
  bool bodyRadius(const std::string& rowName, const std::vector<Value>& operands, const RowGraphNodeArgs& args,
                  NDArray* z, DataType type, const std::vector<double>& zv, std::vector<double>& radius,
                  std::vector<uint8_t>& caseThree, std::string& why) {
    std::vector<NDArray*> natives;
    std::vector<PrecisionOperandReach> reach;
    natives.reserve(operands.size());
    reach.reserve(operands.size());
    for (const Value operand : operands) {
      natives.push_back(operand->value);
      reach.push_back(PrecisionOperandReach{operand->radius.empty() ? nullptr : &operand->radius,
                                            operand->caseThree.empty() ? nullptr : &operand->caseThree});
    }
    std::vector<double> centre;
    std::vector<double> walked;
    const std::string declined =
        precisionEnvelopeOfNodeBody(rowName, natives, reach, args.iArgs, args.tArgs, args.bArgs, z, evaluator, centre,
                                    walked);
    if (!declined.empty()) {
      why = "row " + rowName + "'s body walk: " + declined;
      return false;
    }
    if (centre.size() != zv.size() || walked.size() != zv.size()) {
      why = "row " + rowName + "'s body walk holds " + std::to_string(centre.size()) + " elements, the node's value " +
            std::to_string(zv.size());
      return false;
    }
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i) {
      const double bound = std::fabs(walked[i]);
      const bool finite = std::isfinite(zv[i]) && std::isfinite(centre[i]);
      if (envelopeIsCaseThree(walked[i])) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        radius[i] = finite ? bound + std::fabs(zv[i] - centre[i]) : std::numeric_limits<double>::infinity();
        continue;
      }
      if (!finite) {
        // A value class the body gives every exact reading: native's, on every lane.
        if ((std::isnan(zv[i]) && std::isnan(centre[i])) || zv[i] == centre[i]) continue;
        why = "row " + rowName + " element " + std::to_string(i) + ": native holds " + envelopeNumber(zv[i]) +
              " where its body gives " + envelopeNumber(centre[i]);
        return false;
      }
      const double off = std::fabs(zv[i] - centre[i]);
      if (!(off <= bound)) {
        why = "row " + rowName + " element " + std::to_string(i) + ": native's " + envelopeNumber(zv[i]) + " is " +
              envelopeNumber(off) + " from its body's " + envelopeNumber(centre[i]) + ", outside the walk's bound " +
              envelopeNumber(bound);
        return false;
      }
      radius[i] = bound + off;
      envelopeMarkIfStorageOverflows(zv[i], radius[i], type, caseThree, zv.size(), i);
    }
    return true;
  }

  // An element mover: its own row run over the operands' radii (an exact zero where it writes one), the deciding or
  // indexing operands as native holds them. A perturbed decision or index has no radius to move.
  bool moveRadius(const std::string& rowName, EnvelopeRule rule, const std::vector<Value>& operands,
                  const RowGraphNodeArgs& args, size_t length, std::vector<double>& radius,
                  std::vector<uint8_t>& caseThree, std::string& why) {
    std::vector<std::vector<double>> substitutes(operands.size());
    // The case-(3) marks move with the elements: the same row run over them as 0/1 values.
    std::vector<std::vector<double>> markSubstitutes(operands.size());
    bool marked = false;
    for (size_t k = 0; k < operands.size(); ++k) {
      const bool decides = rule == EnvelopeRule::MOVE_SELECTED && k == 0;
      if (decides || !DataTypeUtils::isR(operands[k]->value->dataType())) {
        if (!operands[k]->radius.empty()) {
          why = decides ? "a perturbed value decides which operand the select moves"
                        : "a perturbed value is an index of an element mover";
          return false;
        }
        continue;
      }
      substitutes[k] = envelopeRadiusOrZeros(*operands[k]);
      markSubstitutes[k] = envelopeMarksAsValues(*operands[k], substitutes[k].size());
      marked = marked || !operands[k]->caseThree.empty();
    }
    if (!runSubstituted(rowName, operands, args, substitutes, radius, why)) return false;
    if (radius.size() != length) {
      why = "the moved radius holds " + std::to_string(radius.size()) + " elements, the node's value " +
            std::to_string(length);
      return false;
    }
    if (!marked) return true;
    std::vector<double> moved;
    if (!runSubstituted(rowName, operands, args, markSubstitutes, moved, why)) return false;
    if (moved.size() != length) {
      why = "the moved case-(3) marks hold " + std::to_string(moved.size()) + " elements, the node's value " +
            std::to_string(length);
      return false;
    }
    for (size_t i = 0; i < length; ++i)
      if (moved[i] != 0.0) envelopeMarkCaseThreeAt(caseThree, length, i);
    return true;
  }

  static void envelopeMarkIfStorageOverflows(double v, double r, DataType type, std::vector<uint8_t>& caseThree,
                                             size_t len, size_t i) {
    if (std::isfinite(v) && !(std::fabs(v) + r < precisionOverflowThreshold(type)))
      envelopeMarkCaseThreeAt(caseThree, len, i);
  }

  bool binaryRadius(EnvelopeRule rule, const std::vector<Value>& operands, const std::vector<LongType>& shape,
                    DataType type, const std::vector<double>& zv, double u, double eta, std::vector<double>& radius,
                    std::vector<uint8_t>& caseThree, std::string& why) {
    if (operands.size() != 2) {
      why = "a binary node with " + std::to_string(operands.size()) + " operands";
      return false;
    }
    std::vector<LongType> sourceA;
    std::vector<LongType> sourceB;
    if (!envelopeBroadcastSource(envelopeExtents(operands[0]->value), shape, sourceA) ||
        !envelopeBroadcastSource(envelopeExtents(operands[1]->value), shape, sourceB) ||
        sourceA.size() != zv.size()) {
      why = "the operands do not broadcast to the node's shape";
      return false;
    }
    const std::vector<double> av = envelopeElements(operands[0]->value);
    const std::vector<double> bv = envelopeElements(operands[1]->value);
    const std::vector<double>& ra = operands[0]->radius;
    const std::vector<double>& rb = operands[1]->radius;
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i) {
      const size_t ia = static_cast<size_t>(sourceA[i]);
      const size_t ib = static_cast<size_t>(sourceB[i]);
      const double a = av[ia];
      const double b = bv[ib];
      const double ea = ra.empty() ? 0.0 : ra[ia];
      const double eb = rb.empty() ? 0.0 : rb[ib];
      const bool aInf = ea == 0.0 && std::isinf(a);
      const bool bInf = eb == 0.0 && std::isinf(b);
      if (envelopeCaseThreeAt(*operands[0], ia) || envelopeCaseThreeAt(*operands[1], ib)) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        // A marked divisor may read zero: nothing bounds the quotient's finite reading.
        if (rule == EnvelopeRule::DIVIDE && !(std::fabs(b) > eb)) {
          radius[i] = std::numeric_limits<double>::infinity();
          continue;
        }
      } else if (std::isfinite(a) && std::isfinite(b) && !(rule == EnvelopeRule::DIVIDE && b == 0.0) &&
                 !std::isfinite(zv[i])) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        radius[i] = std::numeric_limits<double>::infinity();
        continue;
      } else if (rule == EnvelopeRule::MULTIPLY &&
                 ((aInf && std::isfinite(b) && std::isfinite(eb) && eb > 0.0 && std::fabs(b) <= eb) ||
                  (bInf && std::isfinite(a) && std::isfinite(ea) && ea > 0.0 && std::fabs(a) <= ea))) {
        // Exact +-inf multiplied by a perturbed finite operand whose rounding interval [v - e, v + e] contains 0:
        // one faithful lane may read 0 (-> NaN) while another reads a non-zero value (-> +-inf). Every lane's
        // reading is non-finite, never determined to one single non-finite class: ADR-0141 case (3).
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        radius[i] = std::numeric_limits<double>::infinity();
        continue;
      } else if (binaryReadsDetermined(rule, a, ea, operands[0]->value->dataType(), b, eb,
                                       operands[1]->value->dataType(), zv[i])) {
        continue;
      }
      switch (rule) {
        case EnvelopeRule::ADD:
          radius[i] = envelopeRoundedOnce(ea + eb, zv[i], u, eta);
          break;
        case EnvelopeRule::MULTIPLY:
          radius[i] = envelopeRoundedOnce(std::fabs(a) * eb + ea * std::fabs(b) + ea * eb, zv[i], u, eta);
          break;
        case EnvelopeRule::DIVIDE:
          if (!(std::fabs(b) > eb)) {
            why = "divide: |b| <= e_b at element " + std::to_string(i) + " (b=" + envelopeNumber(b) +
                  ", e_b=" + envelopeNumber(eb) + ")";
            return false;
          }
          radius[i] = envelopeRoundedOnce((ea + std::fabs(zv[i]) / (1.0 - u) * eb) / (std::fabs(b) - eb), zv[i], u, eta);
          break;
        default:  // EXTREMUM: the larger operand distance, no rounding
          radius[i] = std::max(ea, eb);
          break;
      }
      envelopeMarkIfStorageOverflows(zv[i], radius[i], type, caseThree, zv.size(), i);
      if (!std::isfinite(radius[i]) && (caseThree.empty() || caseThree[i] == 0)) {
        why = "the radius is not finite at element " + std::to_string(i) + " (native value " + envelopeNumber(zv[i]) +
              ", a=" + envelopeNumber(a) + " ea=" + envelopeNumber(ea) +
              " aC3=" + std::to_string(envelopeCaseThreeAt(*operands[0], ia) ? 1 : 0) +
              ", b=" + envelopeNumber(b) + " eb=" + envelopeNumber(eb) +
              " bC3=" + std::to_string(envelopeCaseThreeAt(*operands[1], ib) ? 1 : 0) + ")";
        return false;
      }
    }
    return true;
  }

  bool unaryRadius(EnvelopeRule rule, const std::vector<Value>& operands, const RowGraphNodeArgs& args, DataType type,
                   const std::vector<double>& zv, double u, double eta, std::vector<double>& radius,
                   std::vector<uint8_t>& caseThree, std::string& why) {
    if (operands.size() != 1) {
      why = "a scalar or unary node with " + std::to_string(operands.size()) + " operands";
      return false;
    }
    const std::vector<double> av = envelopeElements(operands[0]->value);
    const std::vector<double>& ra = operands[0]->radius;
    if (av.size() != zv.size() || (!ra.empty() && ra.size() != zv.size())) {
      why = "the operand's radius and the node's value differ in length";
      return false;
    }
    double scale = 1.0;
    double invDivisor = 1.0;
    double recipNum = 1.0;
    if (rule == EnvelopeRule::SCALE) {
      if (args.tArgs.empty()) {
        why = "a mul_scalar node carries no scalar tArg";
        return false;
      }
      scale = std::fabs(args.tArgs[0]);
    } else if (rule == EnvelopeRule::INV_SCALE) {
      if (args.tArgs.empty() || args.tArgs[0] == 0.0 || !std::isfinite(args.tArgs[0])) {
        why = "a div_scalar node carries an invalid scalar divisor";
        return false;
      }
      invDivisor = std::fabs(args.tArgs[0]);
    } else if (rule == EnvelopeRule::RECIP_SCALE) {
      if (args.tArgs.empty() || !std::isfinite(args.tArgs[0])) {
        why = "an rdiv_scalar node carries an invalid scalar numerator";
        return false;
      }
      recipNum = args.tArgs[0];
    }
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i) {
      const double e = ra.empty() ? 0.0 : ra[i];
      if (rule == EnvelopeRule::RECIP_SCALE) {
        const double a = av[i];
        if (envelopeCaseThreeAt(*operands[0], i)) {
          envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
          if (!(std::fabs(a) > e) || !std::isfinite(zv[i])) {
            radius[i] = std::numeric_limits<double>::infinity();
            continue;
          }
        } else if (std::isfinite(a) && a != 0.0 && !std::isfinite(zv[i])) {
          envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
          radius[i] = std::numeric_limits<double>::infinity();
          continue;
        } else if (e == 0.0 && (!std::isfinite(a) || a == 0.0 || !std::isfinite(zv[i]))) {
          continue;  // IEEE's value of an exact operand: radius 0
        }
        if (!(std::fabs(a) > e)) {
          why = "rdiv_scalar: |a| <= e at element " + std::to_string(i) + " (a=" + envelopeNumber(a) +
                ", e=" + envelopeNumber(e) + ")";
          return false;
        }
        if (recipNum == 0.0) {
          radius[i] = 0.0;
          continue;
        }
        const double quotMag = std::max(std::fabs(zv[i]) / (1.0 - u), std::fabs(recipNum / a));
        const double propagated = (quotMag * e) / (std::fabs(a) - e);
        radius[i] = envelopeRoundedOnce(propagated, zv[i], u, eta);
        envelopeMarkIfStorageOverflows(zv[i], radius[i], type, caseThree, zv.size(), i);
        continue;
      }
      if (envelopeCaseThreeAt(*operands[0], i)) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        if (!std::isfinite(zv[i])) {
          radius[i] = std::numeric_limits<double>::infinity();
          continue;
        }
      } else if (std::isfinite(av[i]) && !std::isfinite(zv[i])) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        radius[i] = std::numeric_limits<double>::infinity();
        continue;
      } else if (e == 0.0 && !std::isfinite(zv[i])) {
        continue;  // IEEE's value of an operand every lane reads exactly: radius 0
      } else if (rule == EnvelopeRule::SHIFT && e == 0.0 && av[i] == 0.0 && !args.tArgs.empty() &&
                 std::isfinite(args.tArgs[0]) && std::fabs(zv[i]) == std::fabs(args.tArgs[0])) {
        // Exact 0 +/- an exactly-representable scalar (e.g. add_scalar(zeros_as(x), 1.0)) produces that constant
        // bit-for-bit in every floating precision; no rounding or FMA contraction can perturb it.
        radius[i] = 0.0;
        continue;
      }
      const double propagated = rule == EnvelopeRule::INV_SCALE ? (e / invDivisor) : (scale * e);
      radius[i] = (rule == EnvelopeRule::NEGATE || rule == EnvelopeRule::CLAMP)
                      ? e
                      : envelopeRoundedOnce(propagated, zv[i], u, eta);
      envelopeMarkIfStorageOverflows(zv[i], radius[i], type, caseThree, zv.size(), i);
    }
    return true;
  }

  static bool normalizeEnvelopeAxis(const EnvelopeValue* v, const std::vector<LongType>& iArgs, LongType& axisOut) {
    if (v == nullptr || v->value == nullptr || iArgs.size() != 1) return false;
    const LongType rank = v->value->rankOf();
    if (rank <= 0) return false;
    const LongType axis = iArgs[0] < 0 ? rank + iArgs[0] : iArgs[0];
    if (axis < 0 || axis >= rank) return false;
    axisOut = axis;
    return true;
  }

  static bool producerHasRule(const EnvelopeValue* v, EnvelopeRule expected) {
    if (v == nullptr || v->producerSpec == nullptr) return false;
    EnvelopeRule r{};
    return classifyEnvelopeRule(*v->producerSpec, r) && r == expected;
  }

  static bool producerIsSubtract(const EnvelopeValue* v) {
    if (!producerHasRule(v, EnvelopeRule::ADD) || !v->producerSpec->hasBody) return false;
    ExprOp op{};
    bool rev = false;
    return exprIsBinaryOfInputs(v->producerSpec->body, v->producerSpec->body.rootIndex(), op, rev) &&
           op == ExprOp::SUB && !rev;
  }

  static bool producerIsAddScalar(const EnvelopeValue* v) {
    if (!producerHasRule(v, EnvelopeRule::SHIFT) || !v->producerSpec->hasBody) return false;
    ExprOp op{};
    bool rev = false;
    return exprIsBinaryOfInputs(v->producerSpec->body, v->producerSpec->body.rootIndex(), op, rev) &&
           op == ExprOp::ADD;
  }

  static bool producerIsMaximum(const EnvelopeValue* v) {
    if (!producerHasRule(v, EnvelopeRule::EXTREMUM) || !v->producerSpec->hasBody) return false;
    bool isMax = false;
    return exprIsPairExtremum(v->producerSpec->body, v->producerSpec->body.rootIndex(), isMax) && isMax;
  }

  static bool isKeepDimsReduceSum(const EnvelopeValue* v) {
    return producerHasRule(v, EnvelopeRule::REDUCE_SUM) && v->producerOperands.size() == 1 &&
           !v->producerBArgs.empty() && v->producerBArgs[0];
  }

  static bool isKeepDimsReduceMax(const EnvelopeValue* v) {
    if (!producerHasRule(v, EnvelopeRule::REDUCE_EXTREMUM) || v->producerOperands.size() != 1 ||
        v->producerBArgs.empty() || !v->producerBArgs[0] || !v->producerSpec->reduction.present)
      return false;
    bool isMax = false;
    return exprIsPairExtremum(v->producerSpec->reduction.combine, v->producerSpec->reduction.combine.rootIndex(),
                              isMax) &&
           isMax;
  }

  static bool isZeroGeneratedValue(const EnvelopeValue* v) {
    if (v == nullptr || v->producerSpec == nullptr) return false;
    const KernelSpec& spec = *v->producerSpec;
    if (spec.category != KernelCategory::CONSTANT_GENERATION ||
        spec.constantGenExpansion != ConstantGenExpansion::FILL)
      return false;
    if (spec.hasBody) {
      double c = 1.0;
      return exprIsConst(spec.body, spec.body.rootIndex(), c) && c == 0.0;
    }
    return !v->producerTArgs.empty() && v->producerTArgs[0] == 0.0;
  }

  // True when `operand` is algebraically x - reduce_max(x, axis, keepDims=true) (or masked-to-zero select around it),
  // which is <= 0 on every lane for finite x so exp(operand) is always in (0, 1].
  static bool isNonPositiveShiftedSoftmaxArg(const EnvelopeValue* operand) {
    if (operand == nullptr) return false;
    const EnvelopeValue* sub = operand;
    const EnvelopeValue* mask = nullptr;
    if (producerHasRule(sub, EnvelopeRule::MOVE_SELECTED) && sub->producerOperands.size() == 3 &&
        isZeroGeneratedValue(sub->producerOperands[2])) {
      mask = sub->producerOperands[0];
      sub = sub->producerOperands[1];
    }
    if (sub == nullptr || !producerIsSubtract(sub) || sub->producerOperands.size() != 2) return false;
    const EnvelopeValue* scores = sub->producerOperands[0];
    const EnvelopeValue* maxNode = sub->producerOperands[1];
    if (mask == nullptr && maxNode != nullptr && producerIsMaximum(maxNode) && maxNode->producerOperands.size() == 2 &&
        (maxNode->producerOperands[0] == scores || maxNode->producerOperands[1] == scores))
      return true;
    if (!isKeepDimsReduceMax(maxNode)) return false;
    LongType axis = -1;
    if (!normalizeEnvelopeAxis(scores, maxNode->producerIArgs, axis)) return false;
    const EnvelopeValue* maxIn = maxNode->producerOperands[0];
    if (mask == nullptr) return maxIn == scores;
    return maxIn != nullptr && producerHasRule(maxIn, EnvelopeRule::MOVE_SELECTED) &&
           maxIn->producerOperands.size() == 3 && maxIn->producerOperands[0] == mask &&
           maxIn->producerOperands[1] == scores;
  }

  // Match the expanded softmax subgraph (unmasked or paged_attention's masked + eps form) so the composite envelope
  // bounds it with the exact coupled softmax interval instead of uncoupled divide(exp(x - max), sum(exp)).
  static bool matchExpandedSoftmax(const std::vector<Value>& operands, DataType outType,
                                   const EnvelopeValue*& scoresOut, LongType& axisOut, const EnvelopeValue*& maskOut,
                                   double& epsOut) {
    if (operands.size() != 2 || operands[0] == nullptr || operands[1] == nullptr) return false;
    const EnvelopeValue* num = operands[0];
    const EnvelopeValue* den = operands[1];
    if (num->value == nullptr || den->value == nullptr || num->value->dataType() != outType ||
        den->value->dataType() != outType)
      return false;

    double eps = 0.0;
    const EnvelopeValue* sumNode = den;
    if (producerIsAddScalar(sumNode) && sumNode->producerOperands.size() == 1 && !sumNode->producerTArgs.empty() &&
        std::isfinite(sumNode->producerTArgs[0]) && sumNode->producerTArgs[0] >= 0.0) {
      eps = sumNode->producerTArgs[0];
      sumNode = sumNode->producerOperands[0];
    }
    if (!isKeepDimsReduceSum(sumNode) || sumNode->producerOperands[0] != num) return false;
    LongType sumAxis = -1;
    if (!normalizeEnvelopeAxis(num, sumNode->producerIArgs, sumAxis)) return false;

    const EnvelopeValue* mask = nullptr;
    const EnvelopeValue* expNode = num;
    if (producerHasRule(expNode, EnvelopeRule::MOVE_SELECTED) && expNode->producerOperands.size() == 3 &&
        isZeroGeneratedValue(expNode->producerOperands[2])) {
      mask = expNode->producerOperands[0];
      expNode = expNode->producerOperands[1];
    }
    if (expNode == nullptr || !producerHasRule(expNode, EnvelopeRule::EXP) || expNode->producerOperands.size() != 1)
      return false;
    const EnvelopeValue* shifted = expNode->producerOperands[0];
    if (mask != nullptr) {
      if (shifted == nullptr || !producerHasRule(shifted, EnvelopeRule::MOVE_SELECTED) ||
          shifted->producerOperands.size() != 3 || shifted->producerOperands[0] != mask ||
          !isZeroGeneratedValue(shifted->producerOperands[2]))
        return false;
      shifted = shifted->producerOperands[1];
    }
    if (shifted == nullptr || !producerIsSubtract(shifted) || shifted->producerOperands.size() != 2) return false;
    const EnvelopeValue* scores = shifted->producerOperands[0];
    const EnvelopeValue* maxNode = shifted->producerOperands[1];
    if (scores == nullptr || scores->value == nullptr || scores->value->dataType() != outType) return false;
    if (!isKeepDimsReduceMax(maxNode)) return false;
    LongType maxAxis = -1;
    if (!normalizeEnvelopeAxis(scores, maxNode->producerIArgs, maxAxis) || maxAxis != sumAxis) return false;
    const EnvelopeValue* maxIn = maxNode->producerOperands[0];
    if (mask == nullptr) {
      if (maxIn != scores) return false;
    } else {
      if (maxIn == nullptr || !producerHasRule(maxIn, EnvelopeRule::MOVE_SELECTED) ||
          maxIn->producerOperands.size() != 3 || maxIn->producerOperands[0] != mask ||
          maxIn->producerOperands[1] != scores)
        return false;
      if (mask->value == nullptr || envelopeExtents(mask->value) != envelopeExtents(scores->value)) return false;
    }
    if (envelopeExtents(scores->value) != envelopeExtents(num->value)) return false;
    scoresOut = scores;
    axisOut = sumAxis;
    maskOut = mask;
    epsOut = eps;
    return true;
  }

  // Exact coupled softmax envelope over `scores` along `rawAxis` (with optional exact BOOL `mask` and additive
  // denominator `eps >= 0`). Because shifted = x - max(x) <= 0 and sum(exp(shifted)) >= 1 on every lane, the exact
  // box-propagated range [pMin, pMax] is always inside [0, 1] and never explodes or divides by zero even when upstream
  // matmul error radii are large.
  bool softmaxRadius(const EnvelopeValue* scores, LongType rawAxis, const EnvelopeValue* mask, double eps,
                     bool promotedCompute, DataType type, const std::vector<double>& zv, double u, double eta,
                     std::vector<double>& radius, std::vector<uint8_t>& caseThree, std::string& why) {
    if (scores == nullptr || scores->value == nullptr) {
      why = "softmax: missing score operand";
      return false;
    }
    const std::vector<LongType> shape = envelopeExtents(scores->value);
    const LongType rank = static_cast<LongType>(shape.size());
    if (rank <= 0) {
      why = "softmax: score operand must have rank >= 1";
      return false;
    }
    const LongType axis = rawAxis < 0 ? rank + rawAxis : rawAxis;
    if (axis < 0 || axis >= rank) {
      why = "softmax: axis " + std::to_string(rawAxis) + " out of range for rank " + std::to_string(rank);
      return false;
    }
    const std::vector<double> xv = envelopeElements(scores->value);
    if (xv.size() != zv.size()) {
      why = "softmax: score and output lengths differ";
      return false;
    }
    const std::vector<double>& rx = scores->radius;
    if (!rx.empty() && rx.size() != xv.size()) {
      why = "softmax: score radius length differs from value length";
      return false;
    }
    std::vector<double> mv;
    if (mask != nullptr) {
      if (!mask->radius.empty() || !mask->caseThree.empty()) {
        why = "softmax: perturbed mask reaches masked softmax";
        return false;
      }
      mv = envelopeElements(mask->value);
      if (mv.size() != xv.size()) {
        why = "softmax: mask length differs from score length";
        return false;
      }
    }
    const LongType inner = shape[static_cast<size_t>(axis)];
    LongType outer = 1;
    for (LongType d = 0; d < axis; ++d) outer *= shape[static_cast<size_t>(d)];
    LongType trailing = 1;
    for (LongType d = axis + 1; d < rank; ++d) trailing *= shape[static_cast<size_t>(d)];

    const bool narrow = promotedCompute && elementTypeInfo(type).isNarrowFloat();
    const DataType computeType =
        promotedCompute ? (type == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32) : type;
    const double uc = contractionUlpUnit(computeType) / 2.0;
    const double etaC = envelopeSubnormal(computeType);
    const double w = (!promotedCompute && elementTypeInfo(type).isNarrowFloat())
                         ? kTranscendentalUlpNarrow
                         : kTranscendentalUlpWide;
    const TranscendentalUlpBound vendor = declaredTranscendentalUlp(evaluator, ExprOp::EXP, type);
    const double invE = 1.0 / 2.71828182845904523536;

    radius.assign(zv.size(), 0.0);
    std::vector<size_t> sliceIdx(static_cast<size_t>(inner));
    std::vector<uint8_t> valid(static_cast<size_t>(inner));
    std::vector<double> pExact(static_cast<size_t>(inner));

    for (LongType o = 0; o < outer; ++o) {
      for (LongType t = 0; t < trailing; ++t) {
        bool anyMarked = false;
        bool anyExactNanOrPosInf = false;
        LongType validCount = 0;
        LongType finiteCount = 0;
        double maxFinite = -std::numeric_limits<double>::infinity();
        for (LongType k = 0; k < inner; ++k) {
          const size_t idx = static_cast<size_t>((o * inner + k) * trailing + t);
          sliceIdx[static_cast<size_t>(k)] = idx;
          const bool isValid = mask == nullptr || mv[idx] != 0.0;
          valid[static_cast<size_t>(k)] = isValid ? 1 : 0;
          if (!isValid) continue;
          ++validCount;
          const double x = xv[idx];
          const double e = rx.empty() ? 0.0 : rx[idx];
          if (envelopeCaseThreeAt(*scores, idx)) {
            anyMarked = true;
            continue;
          }
          if (!std::isfinite(x)) {
            if (e > 0.0) {
              why = "softmax: perturbed non-finite score at element " + std::to_string(idx);
              return false;
            }
            if (std::isnan(x) || x > 0.0) anyExactNanOrPosInf = true;
          } else {
            ++finiteCount;
            if (x > maxFinite) maxFinite = x;
          }
        }
        if (validCount == 0) continue;
        if (anyMarked) {
          for (LongType k = 0; k < inner; ++k) {
            if (!valid[static_cast<size_t>(k)]) continue;
            const size_t idx = sliceIdx[static_cast<size_t>(k)];
            envelopeMarkCaseThreeAt(caseThree, zv.size(), idx);
            radius[idx] = std::isfinite(zv[idx])
                              ? (std::max(std::fabs(zv[idx]), std::fabs(1.0 - zv[idx])) + 2.0 * u + eta)
                              : std::numeric_limits<double>::infinity();
          }
          continue;
        }
        if (anyExactNanOrPosInf || finiteCount == 0) {
          // Exact NaN / +inf / all -inf across valid positions: IEEE NaN on every lane (radius 0).
          continue;
        }

        double gamma = 0.0;
        if (!envelopeGamma(static_cast<double>(validCount), uc, gamma)) {
          why = "softmax: slice of " + std::to_string(validCount) + " terms has no rounding bound at u=" +
                envelopeNumber(uc);
          return false;
        }
        const double epsTerm = eps > 0.0 ? uc : 0.0;
        const double rExpNative = 2.0 * uc * w;
        const double rExpLane = 2.0 * uc * (narrow ? w : (w + vendor.ulp));
        const double absExpNative = uc * invE + (2.0 * w + 2.0) * etaC;
        const double absExpLane = (uc + (narrow ? 0.0 : 2.0 * uc * vendor.ulpPerAbsInput)) * invE +
                                  (2.0 * (narrow ? w : (w + vendor.ulp)) + 2.0) * etaC;
        const double relNative = rExpNative + gamma + rExpNative * gamma + epsTerm;
        const double relLane = rExpLane + gamma + rExpLane * gamma + epsTerm;
        const double absSumNative = static_cast<double>(validCount) * (absExpNative * (1.0 + gamma) + etaC);
        const double absSumLane = static_cast<double>(validCount) * (absExpLane * (1.0 + gamma) + etaC);
        if (relNative + absSumNative >= 0.5 || relLane + absSumLane >= 0.5) {
          why = "softmax: slice rounding bound exceeds denominator floor (n=" + std::to_string(validCount) + ")";
          return false;
        }

        double sumExact = eps;
        for (LongType k = 0; k < inner; ++k) {
          if (!valid[static_cast<size_t>(k)]) {
            pExact[static_cast<size_t>(k)] = 0.0;
            continue;
          }
          const double x = xv[sliceIdx[static_cast<size_t>(k)]];
          const double wVal = std::isfinite(x) ? std::exp(x - maxFinite) : 0.0;
          pExact[static_cast<size_t>(k)] = wVal;
          sumExact += wVal;
        }
        for (LongType k = 0; k < inner; ++k) pExact[static_cast<size_t>(k)] /= sumExact;

        for (LongType k = 0; k < inner; ++k) {
          if (!valid[static_cast<size_t>(k)]) continue;
          const size_t idx = sliceIdx[static_cast<size_t>(k)];
          const double xk = xv[idx];
          if (!std::isfinite(xk)) continue;  // exact -inf beside a finite score: exact 0 on every lane
          const double ek = rx.empty() ? 0.0 : rx[idx];
          double sumOtherMin = 0.0;
          double sumOtherMax = 0.0;
          for (LongType j = 0; j < inner; ++j) {
            if (j == k || !valid[static_cast<size_t>(j)]) continue;
            const size_t jdx = sliceIdx[static_cast<size_t>(j)];
            const double xj = xv[jdx];
            if (!std::isfinite(xj)) continue;  // exact -inf contributes 0
            const double ej = rx.empty() ? 0.0 : rx[jdx];
            const double diffMin = (xj - ej) - (xk + ek);
            if (!std::isinf(sumOtherMin)) {
              if (diffMin > 709.78)
                sumOtherMin = std::numeric_limits<double>::infinity();
              else
                sumOtherMin += std::exp(diffMin);
            }
            const double diffMax = (xj + ej) - (xk - ek);
            if (!std::isinf(sumOtherMax)) {
              if (diffMax > 709.78)
                sumOtherMax = std::numeric_limits<double>::infinity();
              else
                sumOtherMax += std::exp(diffMax);
            }
          }
          const double pMax = std::isinf(sumOtherMin) ? 0.0 : (1.0 / (1.0 + sumOtherMin));
          const double pMinBase = std::isinf(sumOtherMax) ? 0.0 : (1.0 / (1.0 + sumOtherMax));
          const double pMin = eps > 0.0 ? (pMinBase / (1.0 + eps)) : pMinBase;
          const double pk = pExact[static_cast<size_t>(k)];
          const double delta = std::max(std::max(0.0, pMax - pk), std::max(0.0, pk - pMin));
          const double errNative =
              ((pk * (rExpNative + relNative) + absExpNative + pk * absSumNative) / (1.0 - relNative - absSumNative)) *
                  (1.0 + uc) +
              uc * pk / (1.0 - uc) + etaC;
          const double errLane =
              ((pMax * (rExpLane + relLane) + absExpLane + pMax * absSumLane) / (1.0 - relLane - absSumLane)) *
                  (1.0 + uc) +
              uc * pMax / (1.0 - uc) + etaC;
          const double total = delta + errNative + errLane;
          if (narrow) {
            const double storeShare = vendor.ulp * (2.0 * u * (std::fabs(zv[idx]) + total) + eta);
            radius[idx] = envelopeRoundedOnce(total, zv[idx], u, eta) + storeShare;
          } else {
            radius[idx] = total;
          }
        }
      }
    }
    return true;
  }

  bool transcendentalRadius(EnvelopeRule rule, const std::vector<Value>& operands, DataType type,
                            const std::vector<double>& zv, double u, double eta, std::vector<double>& radius,
                            std::vector<uint8_t>& caseThree, std::string& why) {
    if (operands.size() != 1) {
      why = "a transcendental node with " + std::to_string(operands.size()) + " operands";
      return false;
    }
    const std::vector<double> av = envelopeElements(operands[0]->value);
    const std::vector<double>& ra = operands[0]->radius;
    if (av.size() != zv.size() || (!ra.empty() && ra.size() != zv.size())) {
      why = "the operand and the node's value differ in length";
      return false;
    }
    const bool narrow = elementTypeInfo(type).isNarrowFloat();
    const double w = narrow ? kTranscendentalUlpNarrow : kTranscendentalUlpWide;
    const bool shiftedNonPositiveExp =
        rule == EnvelopeRule::EXP && isNonPositiveShiftedSoftmaxArg(operands[0]);
    ExprOp leaf = ExprOp::EXP;
    if (rule == EnvelopeRule::LOG) leaf = ExprOp::LOG;
    if (rule == EnvelopeRule::SQRT) leaf = ExprOp::SQRT;
    if (rule == EnvelopeRule::TANH) leaf = ExprOp::TANH;
    const TranscendentalUlpBound vendor = declaredTranscendentalUlp(evaluator, leaf, type);
    const auto ulpAt = [u, eta](double magnitude) { return 2.0 * u * magnitude + eta; };
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i) {
      const double x = av[i];
      const double e = ra.empty() ? 0.0 : ra[i];
      if (envelopeCaseThreeAt(*operands[0], i)) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        // A marked operand may read anything: a sigmoid's or a tanh's range bounds its finite reading (plus one
        // rounding at the range's end), and nothing bounds an exp's, a log's or a sqrt's.
        if (rule == EnvelopeRule::SIGMOID && std::isfinite(zv[i]))
          radius[i] = std::max(std::fabs(zv[i]), std::fabs(1.0 - zv[i])) + 2.0 * u + eta;
        else if (rule == EnvelopeRule::TANH && std::isfinite(zv[i]))
          radius[i] = 1.0 + std::fabs(zv[i]) + 2.0 * u + eta;
        else
          radius[i] = std::numeric_limits<double>::infinity();
        continue;
      }
      // IEEE's value of a non-finite operand every lane reads exactly, or of an exact operand whose value is not
      // finite: radius 0, native's value class on every lane.
      if (std::isfinite(x) && !std::isfinite(zv[i])) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        radius[i] = std::numeric_limits<double>::infinity();
        continue;
      }
      if (e == 0.0 && (!std::isfinite(x) || !std::isfinite(zv[i]))) continue;
      // Deep asymptotic saturation: tanh and sigmoid are strictly monotone and collapse to exact +/-1 (or 1) on every
      // IEEE-754 evaluator once the entire [x - e, x + e] interval lies past the saturation threshold (exp(-40) ~=
      // 4.2e-18 << u_f32/2, exp(-80) ~= 1.8e-35 << u_f64/2). Leaving a non-zero rounding radius on a saturated gate
      // (e.g. sru_bp on LONG->FLOAT32 inputs with |wi| ~ 1e31) amplifies to > FLOAT32_MAX when multiplied by 1e47
      // downstream products, spuriously marking every output element ADR-0141 case-(3).
      const double satThreshold = (type == DataType::DOUBLE) ? 80.0 : 40.0;
      if (rule == EnvelopeRule::SIGMOID && (x - e) >= satThreshold && zv[i] == 1.0) {
        radius[i] = 0.0;
        continue;
      }
      if (rule == EnvelopeRule::TANH && (std::fabs(x) - e) >= satThreshold &&
          zv[i] == std::copysign(1.0, x)) {
        radius[i] = 0.0;
        continue;
      }
      const auto evalSigmoidDouble = [](double t) {
        if (t >= 0.0) {
          const double em = std::exp(-t);
          return 1.0 / (1.0 + em);
        }
        const double ep = std::exp(t);
        return ep / (1.0 + ep);
      };
      // |f(x)| at most: native's value plus native's own error.
      const double bound = std::fabs(zv[i]) + w * ulpAt(std::fabs(zv[i]));
      double delta = 0.0;
      if (e > 0.0) {
        switch (rule) {
          case EnvelopeRule::EXP:
            if (shiftedNonPositiveExp) {
              // x - reduce_max(x) <= 0 on every lane, so exact exp(x') is always in (0, 1].
              const double hi = std::exp(std::min(0.0, x + e));
              const double lo = (x - e < -745.0) ? 0.0 : std::exp(x - e);
              const double refExp = std::exp(std::min(0.0, x));
              delta = std::max(std::max(0.0, hi - refExp), std::max(0.0, refExp - lo));
            } else {
              delta = bound * std::expm1(e);
            }
            break;
          case EnvelopeRule::LOG:
            if (!(x - e > 0.0)) {
              why = "log: x <= e at element " + std::to_string(i) + " (x=" + envelopeNumber(x) + ", e=" +
                    envelopeNumber(e) + ")";
              return false;
            }
            delta = std::log1p(e / (x - e));
            break;
          case EnvelopeRule::SQRT:
            if (!(x - e > 0.0)) {
              why = "sqrt: x <= e at element " + std::to_string(i) + " (x=" + envelopeNumber(x) + ", e=" +
                    envelopeNumber(e) + ")";
              return false;
            }
            delta = e / (std::sqrt(x) + std::sqrt(x - e));
            break;
          case EnvelopeRule::TANH: {
            // Strictly monotone increasing on [-inf, +inf]: exact interval spread over [x - e, x + e].
            const double hi = std::tanh(x + e);
            const double lo = std::tanh(x - e);
            const double ref = std::tanh(x);
            delta = std::max(std::max(0.0, hi - ref), std::max(0.0, ref - lo));
            break;
          }
          default: {  // SIGMOID: strictly monotone increasing on [-inf, +inf]
            const double hi = evalSigmoidDouble(x + e);
            const double lo = evalSigmoidDouble(x - e);
            const double ref = evalSigmoidDouble(x);
            delta = std::max(std::max(0.0, hi - ref), std::max(0.0, ref - lo));
            // Native sd_sigmoid clamps sd_exp(-x) at 88 (giving ~6.05e-39 at x <= -88), while an unclamped
            // evaluator gives 0.0; include |zv - ref| so saturated negative inputs cover both without blowing up.
            if (std::isfinite(zv[i]) && std::isfinite(ref)) {
              delta = std::max(delta, std::fabs(zv[i] - ref));
            }
            break;
          }
        }
      }
      const double share = vendor.ulp + vendor.ulpPerAbsInput * (std::fabs(x) + e);
      radius[i] = delta + w * ulpAt(bound) + (w + share) * ulpAt(bound + delta);
      envelopeMarkIfStorageOverflows(zv[i], radius[i], type, caseThree, zv.size(), i);
    }
    return true;
  }

  bool castRadius(const std::vector<Value>& operands, DataType type, const std::vector<double>& zv, double u, double eta,
                  std::vector<double>& radius, std::vector<uint8_t>& caseThree, std::string& why) {
    if (operands.size() != 1) {
      why = "a cast with " + std::to_string(operands.size()) + " operands";
      return false;
    }
    const DataType from = operands[0]->value->dataType();
    const std::vector<double> av = envelopeElements(operands[0]->value);
    const std::vector<double>& ra = operands[0]->radius;
    if (av.size() != zv.size() || ra.size() != zv.size()) {
      why = "the cast's operand radius and value differ in length";
      return false;
    }
    const double fromRoundoff = contractionUlpUnit(from) / 2.0;
    // A cast to a dtype at least as wide is exact; a narrowing one rounds once on each side.
    const bool narrows = !(fromRoundoff > 0.0) || u > fromRoundoff;
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i) {
      if (envelopeCaseThreeAt(*operands[0], i)) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        if (!std::isfinite(zv[i])) {
          radius[i] = std::numeric_limits<double>::infinity();
          continue;
        }
      } else if (!std::isfinite(zv[i])) {
        if (ra[i] == 0.0) continue;  // IEEE conversion of an exact operand (an overflow to +-inf too): radius 0
        if (std::isfinite(av[i])) {
          envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
          radius[i] = std::numeric_limits<double>::infinity();
          continue;
        }
      }
      radius[i] = narrows ? envelopeRoundedOnce(ra[i], zv[i], u, eta) : ra[i];
      envelopeMarkIfStorageOverflows(zv[i], radius[i], type, caseThree, zv.size(), i);
    }
    return true;
  }

  bool reduceRadius(const std::string& rowName, EnvelopeRule rule, const std::vector<Value>& operands,
                    const RowGraphNodeArgs& args, DataType type, const std::vector<double>& zv, double u, double eta,
                    std::vector<double>& radius, std::vector<uint8_t>& caseThree, std::string& why) {
    if (operands.empty()) {
      why = "a reduction with no operand";
      return false;
    }
    for (size_t k = 1; k < operands.size(); ++k)
      if (!operands[k]->radius.empty()) {
        why = "a perturbed value is a reduction's axis operand";
        return false;
      }
    if (zv.empty()) return true;
    const LongType terms = operands[0]->value->lengthOf();
    if (terms % static_cast<LongType>(zv.size()) != 0) {
      why = "the reduction's " + std::to_string(terms) + " terms do not divide into " + std::to_string(zv.size()) +
            " results";
      return false;
    }
    const double n = static_cast<double>(terms / static_cast<LongType>(zv.size()));
    std::vector<std::vector<double>> substitutes(operands.size());
    std::vector<double> delta(zv.size(), 0.0);
    if (!operands[0]->radius.empty()) {
      substitutes[0] = operands[0]->radius;
      // A radius is non-negative, so the extremum of the radii is reduce_max whichever extremum the node takes.
      const std::string over = rule == EnvelopeRule::REDUCE_EXTREMUM ? std::string("reduce_max") : rowName;
      if (!runSubstituted(over, operands, args, substitutes, delta, why)) return false;
      if (delta.size() != zv.size()) {
        why = "the reduced radius and the node's value differ in length";
        return false;
      }
    }
    // Per result: whether a marked term reaches it, and whether a non-finite term does (a row run over 0/1 values;
    // the extremum of them is reduce_max whichever extremum the node takes, as for the radii).
    const std::string anyOf = rule == EnvelopeRule::REDUCE_EXTREMUM ? std::string("reduce_max") : rowName;
    const auto reaches = [&](const std::vector<double>& indicator, std::vector<double>& reached) -> bool {
      std::vector<std::vector<double>> indicators(operands.size());
      indicators[0] = indicator;
      if (!runSubstituted(anyOf, operands, args, indicators, reached, why)) return false;
      if (reached.size() != zv.size()) {
        why = "the reduced indicator and the node's value differ in length";
        return false;
      }
      return true;
    };
    std::vector<double> termMarks;
    if (!operands[0]->caseThree.empty() &&
        !reaches(envelopeMarksAsValues(*operands[0], static_cast<size_t>(terms)), termMarks))
      return false;
    bool anyNonFinite = false;
    const std::vector<double> nonFiniteTerms = envelopeNonFinite(operands[0]->value, anyNonFinite);
    std::vector<double> nonFinite;
    if (anyNonFinite && !reaches(nonFiniteTerms, nonFinite)) return false;
    // A non-finite term some lane may read otherwise fixes nothing.
    bool anyPerturbedNonFinite = false;
    const std::vector<double> perturbedTerms = envelopePerturbedNonFinite(*operands[0], anyPerturbedNonFinite);
    std::vector<double> perturbedNonFinite;
    if (anyPerturbedNonFinite && !reaches(perturbedTerms, perturbedNonFinite)) return false;
    const auto fixedByNonFinite = [&](size_t i) {
      return !nonFinite.empty() && nonFinite[i] != 0.0 && (perturbedNonFinite.empty() || perturbedNonFinite[i] == 0.0);
    };
    if (rule == EnvelopeRule::REDUCE_EXTREMUM) {
      radius = delta;
      for (size_t i = 0; i < zv.size(); ++i) {
        if (!termMarks.empty() && termMarks[i] != 0.0)
          envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        else if (!std::isfinite(zv[i]) && fixedByNonFinite(i))
          radius[i] = 0.0;  // it moves a non-finite term every lane reads exactly
      }
      return true;
    }
    double gamma = 0.0;
    if (!envelopeGamma(n, u, gamma)) {
      why = "a sum of " + envelopeNumber(n) + " terms has no rounding bound at u=" + envelopeNumber(u);
      return false;
    }
    substitutes[0] = envelopeMagnitudes(operands[0]->value);
    std::vector<double> magnitude;
    if (!runSubstituted(rowName, operands, args, substitutes, magnitude, why)) return false;
    if (magnitude.size() != zv.size()) {
      why = "the reduced magnitude and the node's value differ in length";
      return false;
    }
    // The magnitude the finite terms alone reach, each at its reading's largest (envelopeFiniteReach).
    substitutes[0] = envelopeFiniteReach(operands[0]->value, operands[0]->radius);
    std::vector<double> finiteMagnitude;
    if (!runSubstituted(rowName, operands, args, substitutes, finiteMagnitude, why)) return false;
    if (finiteMagnitude.size() != zv.size()) {
      why = "the reduced finite magnitude and the node's value differ in length";
      return false;
    }
    const bool mean = rule == EnvelopeRule::REDUCE_MEAN;
    // The mean's radius and magnitude are already divided by n: so is the floor.
    const double floor = 2.0 * (mean ? 1.0 : n) * eta;
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i) {
      const double sum = delta[i] * (1.0 + gamma) + 2.0 * gamma * magnitude[i] + floor;
      const double bound = mean ? envelopeRoundedOnce(sum, zv[i], u, eta) : sum;
      const bool termMarked = !termMarks.empty() && termMarks[i] != 0.0;
      const bool fixed = fixedByNonFinite(i);
      // The partial sums overflow before a mean divides them: its finite magnitude is compared undivided, or the stored
      // result itself overflows `type` (e.g. HALF max 65504 < FLT_MAX).
      const bool overflows =
          envelopeFiniteTermsOverflow(std::fabs(finiteMagnitude[i]) * (mean ? n : 1.0), u) ||
          (!fixed && !std::isfinite(zv[i])) ||
          (std::isfinite(zv[i]) && !(std::fabs(zv[i]) + bound < precisionOverflowThreshold(type)));
      if (termMarked || overflows) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        // Case (3) here with a non-finite term every lane reads exactly: no lane reads a finite value.
        radius[i] = !termMarked && fixed ? 0.0 : bound;
        continue;
      }
      // Non-finite terms every lane reads exactly, and finite terms that cannot overflow: IEEE's value on every lane.
      radius[i] = fixed ? 0.0 : bound;
    }
    return true;
  }

  // A two-operand contraction (matmul, tensormmul) with its own iArgs and tArgs: the propagation is the row run over
  // |A| rB, rA |B| and rA rB, the rounding 2 g_K over the row run over |A| |B| (|alpha| through the absolute value).
  // K is bounded by sqrt(|A| |B| / |Z|): exact for one product, and over-counted by a batch's own factor.
  bool contractRadius(const std::string& rowName, const std::vector<Value>& operands, const RowGraphNodeArgs& args,
                      DataType type, const std::vector<double>& zv, double u, double eta, std::vector<double>& radius,
                      std::vector<uint8_t>& caseThree, std::string& why) {
    if (operands.size() != 2) {
      why = rowName + " with " + std::to_string(operands.size()) +
            " operands: the envelope bounds a two-operand contraction (no bias, no prior output)";
      return false;
    }
    const KernelSpec* spec = KernelSpecRegistry::getInstance().find(rowName);
    const bool gemmStandardAbi = spec != nullptr && !spec->matmulArgs.axesFromIArgs && !spec->matmulArgs.fixedGemm;
    if (gemmStandardAbi && args.tArgs.size() > 1 && args.tArgs[1] != 0.0) {
      why = rowName + " with beta=" + envelopeNumber(args.tArgs[1]) +
            " reads a prior output the envelope does not hold";
      return false;
    }
    if (zv.empty()) return true;
    const bool serialFma = gemmStandardAbi && args.iArgs.size() > 3 && args.iArgs[3] != 0;
    if (serialFma && operands[0]->radius.empty() && operands[1]->radius.empty()) return true;
    const double lengthA = static_cast<double>(operands[0]->value->lengthOf());
    const double lengthB = static_cast<double>(operands[1]->value->lengthOf());
    const double k = std::ceil(std::sqrt(lengthA * lengthB / static_cast<double>(zv.size())));
    double gamma = 0.0;
    if (!envelopeGamma(k, u, gamma)) {
      why = "a contraction over K <= " + envelopeNumber(k) + " has no rounding bound at u=" + envelopeNumber(u);
      return false;
    }
    const std::vector<double> absA = envelopeMagnitudes(operands[0]->value);
    const std::vector<double> absB = envelopeMagnitudes(operands[1]->value);
    std::vector<double> magnitude;
    if (!runSubstituted(rowName, operands, args, {absA, absB}, magnitude, why)) return false;
    if (magnitude.size() != zv.size()) {
      why = "the contraction's magnitude and the node's value differ in length";
      return false;
    }
    std::vector<double> delta(zv.size(), 0.0);
    const auto addTerm = [&](const std::vector<double>& left, const std::vector<double>& right) -> bool {
      std::vector<double> term;
      if (!runSubstituted(rowName, operands, args, {left, right}, term, why)) return false;
      if (term.size() != zv.size()) {
        why = "a propagated contraction term and the node's value differ in length";
        return false;
      }
      for (size_t i = 0; i < term.size(); ++i) delta[i] += std::fabs(term[i]);
      return true;
    };
    const std::vector<double>& ra = operands[0]->radius;
    const std::vector<double>& rb = operands[1]->radius;
    if (!ra.empty() && !addTerm(ra, absB)) return false;
    if (!rb.empty() && !addTerm(absA, rb)) return false;
    if (!ra.empty() && !rb.empty() && !addTerm(ra, rb)) return false;
    // MatmulContractionBound.Tolerance's three cases, per result element, from the row run over 0/1 indicators and
    // over the finite terms' reach.
    const auto runAbs = [&](const std::vector<double>& left, const std::vector<double>& right,
                            std::vector<double>& out) -> bool {
      if (!runSubstituted(rowName, operands, args, {left, right}, out, why)) return false;
      if (out.size() != zv.size()) {
        why = "a contraction indicator and the node's value differ in length";
        return false;
      }
      for (double& v : out) v = std::fabs(v);
      return true;
    };
    std::vector<double> finiteMagnitude;
    if (!runAbs(envelopeFiniteReach(operands[0]->value, ra), envelopeFiniteReach(operands[1]->value, rb),
                finiteMagnitude))
      return false;
    const std::vector<double> onesA(absA.size(), 1.0);
    const std::vector<double> onesB(absB.size(), 1.0);
    bool nonFiniteInA = false;
    bool nonFiniteInB = false;
    const std::vector<double> nonFiniteA = envelopeNonFinite(operands[0]->value, nonFiniteInA);
    const std::vector<double> nonFiniteB = envelopeNonFinite(operands[1]->value, nonFiniteInB);
    std::vector<double> nonFiniteTerms(zv.size(), 0.0);
    std::vector<double> undetermined(zv.size(), 0.0);
    if (nonFiniteInA || nonFiniteInB) {
      std::vector<double> left;
      std::vector<double> right;
      if (!runAbs(nonFiniteA, onesB, left) || !runAbs(onesA, nonFiniteB, right)) return false;
      for (size_t i = 0; i < zv.size(); ++i) nonFiniteTerms[i] = left[i] + right[i];
      if (!ra.empty() || !rb.empty()) {
        // A non-finite factor times a perturbed factor whose reading may be zero (inf or NaN by the lane's reading),
        // and a non-finite factor some lane may read otherwise (envelopePerturbedNonFinite): no radius decides either.
        const auto mayReadZero = [](const std::vector<double>& magnitudes, const std::vector<double>& radii) {
          std::vector<double> indicator(magnitudes.size(), 0.0);
          for (size_t e = 0; e < magnitudes.size() && e < radii.size(); ++e)
            indicator[e] = std::isfinite(magnitudes[e]) && radii[e] > 0.0 && magnitudes[e] <= radii[e] ? 1.0 : 0.0;
          return indicator;
        };
        if (!runAbs(nonFiniteA, mayReadZero(absB, rb), left) || !runAbs(mayReadZero(absA, ra), nonFiniteB, right))
          return false;
        for (size_t i = 0; i < zv.size(); ++i) undetermined[i] = left[i] + right[i];
        bool perturbedInA = false;
        bool perturbedInB = false;
        const std::vector<double> perturbedA = envelopePerturbedNonFinite(*operands[0], perturbedInA);
        const std::vector<double> perturbedB = envelopePerturbedNonFinite(*operands[1], perturbedInB);
        if (perturbedInA || perturbedInB) {
          if (!runAbs(perturbedA, onesB, left) || !runAbs(onesA, perturbedB, right)) return false;
          for (size_t i = 0; i < zv.size(); ++i) undetermined[i] += left[i] + right[i];
        }
      }
    }
    std::vector<double> termMarks;
    if (!operands[0]->caseThree.empty() || !operands[1]->caseThree.empty()) {
      std::vector<double> left;
      std::vector<double> right;
      if (!runAbs(envelopeMarksAsValues(*operands[0], absA.size()), onesB, left) ||
          !runAbs(onesA, envelopeMarksAsValues(*operands[1], absB.size()), right))
        return false;
      termMarks.assign(zv.size(), 0.0);
      for (size_t i = 0; i < zv.size(); ++i) termMarks[i] = left[i] + right[i];
    }
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i) {
      const double bound = delta[i] * (1.0 + gamma) + 2.0 * gamma * std::fabs(magnitude[i]) + 2.0 * k * eta;
      const bool termMarked = !termMarks.empty() && termMarks[i] != 0.0;
      const bool nonFiniteTerm = nonFiniteTerms[i] != 0.0;
      const bool fixedNonFinite = nonFiniteTerm && undetermined[i] == 0.0;
      const bool resultOverflows =
          (!fixedNonFinite && !std::isfinite(zv[i])) ||
          (std::isfinite(zv[i]) && !(std::fabs(zv[i]) + bound < precisionOverflowThreshold(type)));
      if (termMarked || envelopeFiniteTermsOverflow(finiteMagnitude[i], u) || resultOverflows) {
        envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
        // Case (3) here with a non-finite term every lane reads exactly: no lane reads a finite value.
        radius[i] = !termMarked && fixedNonFinite ? 0.0 : bound;
        continue;
      }
      // Cases (1)-(2): a NaN term, or +-inf terms whose finite terms cannot overflow, fix the value on every lane.
      // An undetermined term keeps the bound, which is not finite there: the walk fails closed.
      radius[i] = fixedNonFinite ? 0.0 : bound;
    }
    return true;
  }

  // scatter_add(ref, indices, updates): a sum of the hits each slot takes, at most every index plus the seed.
  bool scatterRadius(const std::string& rowName, const std::vector<Value>& operands, const RowGraphNodeArgs& args,
                     const std::vector<double>& zv, double u, double eta, std::vector<double>& radius,
                     std::string& why) {
    std::vector<std::vector<double>> radii(operands.size());
    std::vector<std::vector<double>> magnitudes(operands.size());
    bool perturbed = false;
    double hits = 1.0;
    for (size_t k = 0; k < operands.size(); ++k) {
      if (!DataTypeUtils::isR(operands[k]->value->dataType())) {
        if (!operands[k]->radius.empty()) {
          why = "a perturbed value is a scatter's index";
          return false;
        }
        hits += static_cast<double>(operands[k]->value->lengthOf());
        continue;
      }
      perturbed = perturbed || !operands[k]->radius.empty();
      radii[k] = envelopeRadiusOrZeros(*operands[k]);
      magnitudes[k] = envelopeMagnitudes(operands[k]->value);
    }
    double gamma = 0.0;
    if (!envelopeGamma(hits, u, gamma)) {
      why = "a scatter of " + envelopeNumber(hits) + " hits has no rounding bound at u=" + envelopeNumber(u);
      return false;
    }
    std::vector<double> magnitude;
    if (!runSubstituted(rowName, operands, args, magnitudes, magnitude, why)) return false;
    std::vector<double> delta(zv.size(), 0.0);
    if (perturbed && !runSubstituted(rowName, operands, args, radii, delta, why)) return false;
    if (magnitude.size() != zv.size() || delta.size() != zv.size()) {
      why = "the scattered radius and the node's value differ in length";
      return false;
    }
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i)
      radius[i] = delta[i] * (1.0 + gamma) + 2.0 * gamma * magnitude[i] + 2.0 * hits * eta;
    return true;
  }

  // avgpool2d / avgpool2d_bp / avgpool3dnew: window sum of at most k terms divided by window tap count k (same fold
  // bound as FoldFamily::AVG_POOL, propagated over operands[0] forward or operands[1] gradOut backward).
  bool avgPoolRadius(const std::string& rowName, const std::vector<Value>& operands, const RowGraphNodeArgs& args,
                     NDArray* z, DataType type, const std::vector<double>& zv, double u, double eta,
                     std::vector<double>& radius, std::vector<uint8_t>& caseThree, std::string& why) {
    if (operands.empty() || zv.empty()) return true;
    const KernelSpec* poolRow = KernelSpecRegistry::getInstance().find(rowName);
    if (poolRow == nullptr) {
      why = "the composite envelope finds no row " + rowName;
      return false;
    }
    const ConvolutionContract window =
        describeConvolutionContract(poolRow, args.iArgs.data(), static_cast<int>(args.iArgs.size()),
                                    envelopeExtents(operands[0]->value), envelopeExtents(z), nullptr,
                                    operands[0]->value->dataType(), DataType::UNKNOWN, type, false);
    if (!window.supported()) {
      why = rowName + ": no pooling window (" + window.reason + ")";
      return false;
    }
    double n = 1.0;
    for (int d = 0; d < static_cast<int>(window.rank); ++d) n *= static_cast<double>(window.kernel[d]);
    const size_t valIdx = operands.size() >= 2 ? 1 : 0;
    double gamma = 0.0;
    if (!envelopeGamma(n, u, gamma)) {
      why = "a pool window of " + envelopeNumber(n) + " terms has no rounding bound at u=" + envelopeNumber(u);
      return false;
    }
    auto makeSubs = [&](const std::vector<double>& vals) {
      std::vector<std::vector<double>> subs(operands.size());
      if (valIdx == 1) subs[0].assign(static_cast<size_t>(operands[0]->value->lengthOf()), 0.0);
      subs[valIdx] = vals;
      return subs;
    };
    std::vector<double> delta(zv.size(), 0.0);
    if (!operands[valIdx]->radius.empty()) {
      if (!runSubstituted(rowName, operands, args, makeSubs(operands[valIdx]->radius), delta, why)) return false;
      if (delta.size() != zv.size()) {
        why = "the pooled radius and the node's value differ in length";
        return false;
      }
    }
    std::vector<double> magnitude;
    if (!runSubstituted(rowName, operands, args, makeSubs(envelopeMagnitudes(operands[valIdx]->value)), magnitude, why))
      return false;
    std::vector<double> finiteMagnitude;
    if (!runSubstituted(rowName, operands, args,
                        makeSubs(envelopeFiniteReach(operands[valIdx]->value, operands[valIdx]->radius)),
                        finiteMagnitude, why))
      return false;
    if (magnitude.size() != zv.size() || finiteMagnitude.size() != zv.size()) {
      why = "the pooled magnitude and the node's value differ in length";
      return false;
    }
    std::vector<double> termMarks;
    if (!operands[valIdx]->caseThree.empty() &&
        !runSubstituted(rowName, operands, args,
                        makeSubs(envelopeMarksAsValues(*operands[valIdx],
                                                       static_cast<size_t>(operands[valIdx]->value->lengthOf()))),
                        termMarks, why))
      return false;
    const double floor = 2.0 * eta;
    radius.assign(zv.size(), 0.0);
    for (size_t i = 0; i < zv.size(); ++i) {
      const double sum = delta[i] * (1.0 + gamma) + 2.0 * gamma * magnitude[i] + floor;
      const double bound = envelopeRoundedOnce(sum, zv[i], u, eta);
      const bool termMarked = !termMarks.empty() && termMarks[i] != 0.0;
      const bool overflows =
          envelopeFiniteTermsOverflow(std::fabs(finiteMagnitude[i]) * n, u) || !std::isfinite(zv[i]) ||
          (std::isfinite(zv[i]) && !(std::fabs(zv[i]) + bound < precisionOverflowThreshold(type)));
      if (termMarked || overflows) envelopeMarkCaseThreeAt(caseThree, zv.size(), i);
      radius[i] = bound;
    }
    return true;
  }

  CompositeEnvelopePolicy* rootPolicy() {
    CompositeEnvelopePolicy* cur = this;
    while (cur->parent != nullptr) cur = cur->parent;
    return cur;
  }

  bool roundOrdinal(LongType& value, std::string& why) const {
    if (!hasRoundOrdinal) {
      why = "ROUND_ORDINAL evaluated outside a LOOP body with an ordinal input";
      return false;
    }
    value = roundOrdinalValue;
    return true;
  }

  bool ensureStoreTarget(int realOutput, Value& target, std::string& why) {
    if (realOutput < 0 || static_cast<size_t>(realOutput) >= outputs.size() ||
        outputs[static_cast<size_t>(realOutput)] == nullptr) {
      why = "names a real output the instance does not hold";
      return false;
    }
    if (storeTargets.size() < outputs.size()) storeTargets.resize(outputs.size(), nullptr);
    EnvelopeValue*& held = storeTargets[static_cast<size_t>(realOutput)];
    if (held == nullptr) {
      NDArray* proto = outputs[static_cast<size_t>(realOutput)];
      const std::vector<LongType> shape = envelopeExtents(proto);
      const DataType dtype = proto->dataType();
      LongType* info = shape.empty() ? ShapeBuilders::createScalarShapeInfo(dtype)
                                     : ShapeBuilders::createShapeInfo(dtype, 'c', shape);
      store.shapeInfos.push_back(info);
      NDArray* backing = new NDArray(info, dtype, false, LaunchContext::defaultContext(), true);
      backing->nullify();
      store.arrays.push_back(backing);
      values.push_back(EnvelopeValue{
          backing, std::vector<double>(static_cast<size_t>(backing->lengthOf()), 0.0), {}});
      held = &values.back();
    }
    target = held;
    return true;
  }

  bool parentSliceOutput(int realOutput, Value& out, std::string& why) {
    return rootPolicy()->ensureStoreTarget(realOutput, out, why);
  }

  bool loop(size_t /*node*/, const RowGraphNode& /*n*/, const RowGraph& body, const SlotDescriptor& call,
            const std::vector<Value>& operands, int carriedInputs, int carriedOutputs, int ordinalInput,
            LongType trips, LongType /*maxTrips*/, Value& result, std::string& why) {
    if (static_cast<size_t>(carriedInputs) > operands.size()) {
      why = "a LOOP node names more carried inputs than it has operands";
      return false;
    }
    std::vector<Value> carried(operands.begin(), operands.begin() + carriedInputs);
    std::vector<Value> passed(operands.begin() + carriedInputs, operands.end());
    for (LongType round = 0; round < trips; ++round) {
      std::vector<Value> bodyInputs = carried;
      bodyInputs.insert(bodyInputs.end(), passed.begin(), passed.end());
      if (ordinalInput >= 0) {
        LongType* info = ShapeBuilders::createShapeInfo(DataType::INT64, 'c', {1});
        store.shapeInfos.push_back(info);
        NDArray* ordinal = new NDArray(info, DataType::INT64, false, LaunchContext::defaultContext(), true);
        store.arrays.push_back(ordinal);
        ordinal->p(0, round);
        values.push_back(EnvelopeValue{ordinal, {}, {}});
        if (static_cast<size_t>(ordinalInput) >= bodyInputs.size())
          bodyInputs.resize(static_cast<size_t>(ordinalInput) + 1, nullptr);
        bodyInputs[static_cast<size_t>(ordinalInput)] = &values.back();
      }
      const size_t declared = static_cast<size_t>(body.realInputs);
      if (bodyInputs.size() < declared) bodyInputs.resize(declared, nullptr);
      std::vector<NDArray*> emptyOutputs;
      CompositeEnvelopePolicy child{emptyOutputs, emptyOutputs, evaluator, store, values};
      child.envelopeInputs = std::move(bodyInputs);
      child.parent = this;
      child.hasRoundOrdinal = ordinalInput >= 0;
      child.roundOrdinalValue = round;
      std::vector<Value> bodyOutputs;
      const RowGraphWalkResult walk = walkRowGraph(body, call, child, bodyOutputs);
      if (!walk.ok()) {
        why = "a LOOP body round failed: " + walk.reason;
        return false;
      }
      if (static_cast<size_t>(carriedOutputs) > bodyOutputs.size()) {
        why = "a LOOP body declares fewer outputs than its node carries";
        return false;
      }
      carried.assign(bodyOutputs.begin(), bodyOutputs.begin() + carriedOutputs);
    }
    if (carriedOutputs < 1 || carried.empty()) {
      why = "a LOOP node carries no value out of its body";
      return false;
    }
    result = carried.front();
    return true;
  }

  bool storeAt(size_t /*node*/, const RowGraphNode& n, const Value& value, const std::vector<LongType>& coords,
               int realOutput, Value& written, std::string& why) {
    if (value == nullptr || value->value == nullptr) {
      why = "no value";
      return false;
    }
    const int sliceAxis = storeSliceAxis(n);
    CompositeEnvelopePolicy* owner = sliceAxis >= 0 ? rootPolicy() : this;
    Value target = nullptr;
    if (!owner->ensureStoreTarget(realOutput, target, why)) return false;
    written = target;
    std::vector<LongType> dstOffsets;
    if (!resolveStoreOffsets(value->value, target->value, coords, sliceAxis, dstOffsets, why)) return false;
    const DataType dstType = target->value->dataType();
    const DataType srcType = value->value->dataType();
    const size_t targetLen = static_cast<size_t>(target->value->lengthOf());
    if (target->radius.size() != targetLen) target->radius.assign(targetLen, 0.0);
    if (!DataTypeUtils::isR(dstType)) {
      for (size_t e = 0; e < dstOffsets.size(); ++e) {
        if ((!value->radius.empty() && value->radius[e] != 0.0) || envelopeCaseThreeAt(*value, e)) {
          why = "a perturbed value reaches a " + DataTypeUtils::asString(dstType) +
                " STORE_AT result: a decision or an index, which no radius bounds";
          return false;
        }
      }
      const RefValue decoded = refValueFromArray(value->value);
      for (size_t e = 0; e < dstOffsets.size(); ++e) writeStoreElement(target->value, dstOffsets[e], decoded, e);
      return true;
    }
    const double toU = contractionUlpUnit(dstType) / 2.0;
    if (!(toU > 0.0)) {
      why = "no unit roundoff is declared for " + DataTypeUtils::asString(dstType);
      return false;
    }
    const double fromU = contractionUlpUnit(srcType) / 2.0;
    const double toEta = envelopeSubnormal(dstType);
    const bool narrows = !(fromU > 0.0) || toU > fromU;
    const RefValue decoded = refValueFromArray(value->value);
    for (size_t e = 0; e < dstOffsets.size(); ++e) {
      const LongType dstOffset = dstOffsets[e];
      const size_t dstIdx = static_cast<size_t>(dstOffset);
      writeStoreElement(target->value, dstOffset, decoded, e);
      const double vDst = target->value->e<double>(dstOffset);
      const double rSrc = value->radius.empty() ? 0.0 : value->radius[e];
      const double rDst = narrows ? envelopeRoundedOnce(rSrc, vDst, toU, toEta) : rSrc;
      target->radius[dstIdx] = rDst;
      if (envelopeCaseThreeAt(*value, e))
        envelopeMarkCaseThreeAt(target->caseThree, targetLen, dstIdx);
      else
        envelopeMarkIfStorageOverflows(vDst, rDst, dstType, target->caseThree, targetLen, dstIdx);
    }
    return admitRadius(*target, target->value, "", why);
  }
};

// Single-entry thread-local cache for compositeEnvelopeOfCall so multi-output rows (e.g. sru_bp with 4 outputs)
// walked back-to-back on the exact same call and inputs reuse all walked outputs instead of re-walking the RowGraph
// once per output.
struct CompositeEnvelopeWalkCacheKey {
  std::string rowName;
  int evaluator = 0;
  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<uint8_t> bArgs;
  std::vector<DataType> inputTypes;
  std::vector<std::vector<LongType>> inputShapes;
  std::vector<std::vector<double>> inputValues;
  std::vector<DataType> outputTypes;
  std::vector<std::vector<LongType>> outputShapes;

  bool operator==(const CompositeEnvelopeWalkCacheKey& other) const {
    if (rowName != other.rowName || evaluator != other.evaluator || iArgs != other.iArgs ||
        bArgs != other.bArgs || inputTypes != other.inputTypes || inputShapes != other.inputShapes ||
        outputTypes != other.outputTypes || outputShapes != other.outputShapes ||
        tArgs.size() != other.tArgs.size() || inputValues.size() != other.inputValues.size()) {
      return false;
    }
    for (size_t i = 0; i < tArgs.size(); ++i) {
      if (std::memcmp(&tArgs[i], &other.tArgs[i], sizeof(double)) != 0) return false;
    }
    for (size_t k = 0; k < inputValues.size(); ++k) {
      const auto& a = inputValues[k];
      const auto& b = other.inputValues[k];
      if (a.size() != b.size()) return false;
      if (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) != 0) return false;
    }
    return true;
  }
};

struct CompositeEnvelopeWalkCacheEntry {
  bool valid = false;
  CompositeEnvelopeWalkCacheKey key;
  std::vector<std::vector<double>> centres;
  std::vector<std::vector<double>> radii;
};

// The composite error envelope of output `outputIndex` of one call of `row`: `centre` is native's walk of the call's
// graph at that output, `radius` the bound around it, both one per element in C order. `outputs` gives the real
// outputs' shapes and types only; nothing is written to them. "" on success, else the named rejection.
std::string compositeEnvelopeOfCall(const KernelSpec& row, const SlotDescriptor& call, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs, TranscendentalEvaluator evaluator,
                                    int outputIndex, std::vector<double>& centre, std::vector<double>& radius) {
  centre.clear();
  radius.clear();
  if (outputIndex < 0 || static_cast<size_t>(outputIndex) >= outputs.size() ||
      outputs[static_cast<size_t>(outputIndex)] == nullptr)
    return compositeEnvelopeRejects(row.name + ": the call has no output " + std::to_string(outputIndex));

  static thread_local CompositeEnvelopeWalkCacheEntry walkCache;
  CompositeEnvelopeWalkCacheKey cacheKey;
  bool cacheable = outputs.size() > 1;
  if (cacheable) {
    cacheKey.rowName = row.name;
    cacheKey.evaluator = static_cast<int>(evaluator);
    cacheKey.iArgs = call.iArgs;
    cacheKey.tArgs = call.tArgs;
    cacheKey.bArgs = call.bArgs;
    cacheKey.inputTypes.reserve(inputs.size());
    cacheKey.inputShapes.reserve(inputs.size());
    cacheKey.inputValues.reserve(inputs.size());
    for (NDArray* input : inputs) {
      if (input == nullptr || input->lengthOf() > 4096) {
        cacheable = false;
        break;
      }
      cacheKey.inputTypes.push_back(input->dataType());
      cacheKey.inputShapes.push_back(envelopeExtents(input));
      cacheKey.inputValues.push_back(envelopeElements(input));
    }
    if (cacheable) {
      cacheKey.outputTypes.reserve(outputs.size());
      cacheKey.outputShapes.reserve(outputs.size());
      for (NDArray* output : outputs) {
        cacheKey.outputTypes.push_back(output != nullptr ? output->dataType() : DataType::UNKNOWN);
        cacheKey.outputShapes.push_back(output != nullptr ? envelopeExtents(output) : std::vector<LongType>{});
      }
      if (walkCache.valid && walkCache.key == cacheKey &&
          static_cast<size_t>(outputIndex) < walkCache.centres.size() &&
          static_cast<size_t>(outputIndex) < walkCache.radii.size()) {
        centre = walkCache.centres[static_cast<size_t>(outputIndex)];
        radius = walkCache.radii[static_cast<size_t>(outputIndex)];
        return "";
      }
    }
  }

  const RowGraph* declared = selectedRowGraphFor(row, call);
  if (declared == nullptr) return compositeEnvelopeRejects(row.name + ": no RowGraph of the row takes the call");
  // The graph THIS call runs, exactly as the faithful-graph replay casts it (instanceRowGraph, runRowGraphNatively).
  std::vector<DataType> inputTypes;
  inputTypes.reserve(inputs.size());
  for (NDArray* input : inputs) inputTypes.push_back(input != nullptr ? input->dataType() : DataType::UNKNOWN);
  const DataType outputType = outputs.front() != nullptr ? outputs.front()->dataType() : DataType::UNKNOWN;
  const RowGraph graph = rowGraphForCall(*declared, call, inputTypes, outputType);
  GraphReplayStore store;
  std::deque<EnvelopeValue> values;
  CompositeEnvelopePolicy policy{inputs, outputs, evaluator, store, values};
  std::vector<EnvelopeValue*> walked;
  const RowGraphWalkResult walk = walkRowGraph(graph, call, policy, walked);
  if (!walk.ok()) return compositeEnvelopeRejects(row.name + ": " + walk.reason);
  const EnvelopeValue* result =
      static_cast<size_t>(outputIndex) < walked.size() ? walked[static_cast<size_t>(outputIndex)] : nullptr;
  if (result == nullptr || result->value == nullptr)
    return compositeEnvelopeRejects(row.name + ": no node writes output " + std::to_string(outputIndex));
  const LongType length = outputs[static_cast<size_t>(outputIndex)]->lengthOf();
  if (result->value->lengthOf() != length)
    return compositeEnvelopeRejects(row.name + ": the walk's output " + std::to_string(outputIndex) + " holds " +
                                    std::to_string(result->value->lengthOf()) + " elements, the call's " +
                                    std::to_string(length));
  if (cacheable) {
    bool allValid = walked.size() == outputs.size();
    std::vector<std::vector<double>> allCentres(outputs.size());
    std::vector<std::vector<double>> allRadii(outputs.size());
    for (size_t k = 0; allValid && k < outputs.size(); ++k) {
      const EnvelopeValue* outVal = walked[k];
      if (outVal == nullptr || outVal->value == nullptr || outputs[k] == nullptr ||
          outVal->value->lengthOf() != outputs[k]->lengthOf()) {
        allValid = false;
        break;
      }
      const LongType outLen = outputs[k]->lengthOf();
      allCentres[k] = envelopeElements(outVal->value);
      allRadii[k] = outVal->radius.empty() ? std::vector<double>(static_cast<size_t>(outLen), 0.0) : outVal->radius;
      for (size_t i = 0; i < allRadii[k].size(); ++i)
        if (envelopeCaseThreeAt(*outVal, i)) allRadii[k][i] = envelopeMarkCaseThree(allRadii[k][i]);
    }
    if (allValid) {
      walkCache.valid = true;
      walkCache.key = std::move(cacheKey);
      walkCache.centres = std::move(allCentres);
      walkCache.radii = std::move(allRadii);
      centre = walkCache.centres[static_cast<size_t>(outputIndex)];
      radius = walkCache.radii[static_cast<size_t>(outputIndex)];
      return "";
    }
  }
  centre = envelopeElements(result->value);
  radius = result->radius.empty() ? std::vector<double>(static_cast<size_t>(length), 0.0) : result->radius;
  // A case-(3) element is marked on its radius's sign bit (envelopeMarkCaseThree), which both verdicts read.
  for (size_t i = 0; i < radius.size(); ++i)
    if (envelopeCaseThreeAt(*result, i)) radius[i] = envelopeMarkCaseThree(radius[i]);
  return "";
}

}  // namespace

// Declared in ReferenceLaneHarness.h: the lane verdict's entry (LeafEnvelope.cpp dispatches a compositeEnvelope row
// here from evaluateOpLeafEnvelopeOnReferenceLane).
std::string compositeEnvelopeOfEagerCall(const EagerInvocation& call, const KernelSpec& row, const char* laneEngine,
                                         int outputIndex, double* envelope, int64_t length) {
  if (envelope == nullptr) return compositeEnvelopeRejects(row.name + ": no envelope buffer was supplied");
  TranscendentalEvaluator evaluator = TranscendentalEvaluator::EXACT;
  if (laneEngine != nullptr) {
    RegisteredLaneTables tables;
    if (!findLaneTables(laneEngine, tables))
      return compositeEnvelopeRejects(std::string("lane ") + laneEngine + " registers no KernelLane tables");
    evaluator = laneTranscendentalEvaluator(tables);
  }
  const SlotDescriptor descriptor = describeEager(referenceLaneDevice(), call);
  std::vector<double> centre;
  std::vector<double> radius;
  const std::string rejected =
      compositeEnvelopeOfCall(row, descriptor, call.inputs, call.outputs, evaluator, outputIndex, centre, radius);
  if (!rejected.empty()) return rejected;
  if (static_cast<int64_t>(radius.size()) != length || centre.size() != radius.size())
    return compositeEnvelopeRejects(row.name + ": the envelope buffer holds " + std::to_string(length) +
                                    " element(s), the output " + std::to_string(radius.size()));
  // The caller's output holds native's walk, as the leaf envelope leaves its undisplaced result there.
  NDArray* output = call.outputs[static_cast<size_t>(outputIndex)];
  for (size_t i = 0; i < centre.size(); ++i) output->p(static_cast<LongType>(i), centre[i]);
  std::copy(radius.begin(), radius.end(), envelope);
  return "";
}

// ---------------------------------------------------------------------------
// The ladder precision envelope (ADR-0203 section 9, rulings b6cd3ee7, af3fc72d and 9a13c901): for one output of one
// call, per element in C order, a centre and a radius such that the exact real value of the row's program over the
// call's operands, and native's own reading of it in the call's types, both lie within the radius of the centre. The
// ladder reads it on the narrow call and on the wide one; the exact value lies in both envelopes, so native's narrow
// run may sit from the wide run rounded down by both envelopes' radii plus the round-down's half ULP, and no further.
//   - A row with a RowGraph that takes the call: compositeEnvelopeOfCall with the EXACT evaluator. Its centre is
//     native's walk (centreIsNativeWalk), and its radius rounds once on each side of every node, so it holds every
//     faithful evaluation's distance from the walk, the exact one included.
//   - A row whose program is a MAP over its expression body: the body walked once per element in DOUBLE (the centre,
//     the program's real value), each node carrying a radius. Every rule bounds the distance between ANY TWO readings
//     of its node -- the exact value, native's and the centre -- given its operands' radii bound theirs (a product's
//     cross term is 2 e_a e_b, a quotient's and a square root's take the operand interval's nearest-to-zero end, a
//     power its interval's span), so the radius bounds |native - exact| directly, with no centre distance added. An exact node (neg, abs, min, max, select, a determined
//     comparison or integral step) moves its operands' radius; a correctly rounded node (add, subtract, multiply,
//     divide, fma) rounds once into the MAP's compute type; a transcendental is within kTranscendentalUlpWide ULP of
//     the compute type (TranscendentalUlpBounds.h, the numerics policy's native figure) around its propagation;
//     STORAGE_ROUND and a narrowing CONVERT round once into their type; the store rounds once into the output's
//     storage. An operand native converts (an input via the output storage or into the compute type, a constant the
//     compute type does not hold) carries the exact distance of that conversion; a scalar rounded into a narrow
//     storage carries that rounding's bound. An element whose reach meets an overflow threshold (a store's storage
//     overflow, the compute type's overflow, or an integral CONVERT's target range) is an ADR-0141 case-(3) element
//     (envelopeMarkCaseThree): either reading may overflow there, and any non-branch/non-decision node consuming a
//     marked operand propagates the mark while preserving its real centre (SELECT propagates only if the chosen arm
//     is marked).
//   - Every other call declines by name: no program, a node with no rule, a perturbed or marked value reaching an
//     undetermined decision, comparison, integral step/conversion, domain boundary (divisor/log/sqrt/pow), or a
//     non-finite value. A decline loosens nothing: the ladder keeps its own comparison for the call.
namespace {

const char* const kPrecisionEnvelopeDeclines = "PRECISION_ENVELOPE_DECLINES:";

std::string precisionEnvelopeDeclines(const KernelSpec* row, int outputIndex, const std::string& reason) {
  DSP_DIAG(VERIFY, "PRECISION_ENVELOPE declines: row=%s output=%d reason=%s",
           row != nullptr ? row->name.c_str() : "<none>", outputIndex, reason.c_str());
  return std::string(kPrecisionEnvelopeDeclines) + reason;
}

// One node's value on the body walk: the centre (the program's real value, in DOUBLE), the radius around it that
// holds both the exact value and native's, and whether a comparison of it decides as the exact value does (an operand
// native holds exactly, or an exactCompare scalar, ScalarParamSpec::exactCompare).
struct PrecisionValue {
  double value = 0.0;
  double radius = 0.0;
  bool comparesExactly = false;
};

// The unit roundoff of a floating type: FP8 formats use E4M3FN / E5M2 mantissa units, every other type half its
// contractionUlpUnit (0 for a type that carries no declaration).
double precisionUnit(DataType type) {
  switch (type) {
    case DataType::FLOAT8:
      return std::ldexp(1.0, -4);
    case DataType::FLOAT8_E5M2:
      return std::ldexp(1.0, -3);
    default:
      return contractionUlpUnit(type) / 2.0;
  }
}

// Whether a store from `wide` into `narrow` rounds.
bool precisionNarrower(DataType narrow, DataType wide) { return precisionUnit(narrow) > precisionUnit(wide); }

// The radius of one correctly rounded operation into `type` whose operands sit `delta` from their centres, around the
// centre `z` (envelopeRoundedOnce: native's rounding and the centre's own). With exact operands and a centre `type`
// holds, native's IEEE result is the centre itself and the exact value is within DOUBLE's own rounding of it.
double precisionRounded(double delta, double z, DataType type) {
  if (delta == 0.0 && roundToStorage(z, type) == z)
    return 2.0 * precisionUnit(DataType::DOUBLE) * std::fabs(z) + 2.0 * envelopeSubnormal(DataType::DOUBLE);
  return envelopeRoundedOnce(delta, z, precisionUnit(type), envelopeSubnormal(type));
}

// The radius of a store into `type` of a value whose radius is `delta`: none for an exact value `type` holds.
double precisionStored(double delta, double z, DataType type) {
  if (delta == 0.0 && roundToStorage(z, type) == z) return 0.0;
  return envelopeRoundedOnce(delta, z, precisionUnit(type), envelopeSubnormal(type));
}

// A transcendental within kTranscendentalUlpWide ULP of `type` on native's side and on the centre's, around its
// propagation `delta` (the composite envelope's transcendentalRadius with no vendor share).
double precisionTranscendental(double delta, double z, DataType type) {
  const double u = precisionUnit(type);
  const double eta = envelopeSubnormal(type);
  const auto ulpAt = [u, eta](double magnitude) { return 2.0 * u * magnitude + eta; };
  const double w = kTranscendentalUlpWide;
  const double bound = std::fabs(z) + w * ulpAt(std::fabs(z));
  return delta + w * ulpAt(bound) + w * ulpAt(bound + delta);
}

// The magnitude where a store into `type` may round to an infinity: its largest finite value plus half its ULP there.
double precisionOverflowThreshold(DataType type) {
  const double largest = DataTypeUtils::max(type);
  return largest + std::ldexp(precisionUnit(type), std::ilogb(largest));
}

// A scalar or a bound tArg input held in `storage`: the value native binds, and how far the exact argument can lie
// from it -- none in DOUBLE (a tArg is a double), one rounding into a narrower storage, one directed step for an
// exactCompare scalar (rounded onto its compared operand's storage so the comparison decides as the exact one does).
bool precisionArgument(double value, DataType storage, bool exactCompare, PrecisionValue& out) {
  if (!DataTypeUtils::isR(storage) || storage == DataType::DOUBLE || !std::isfinite(value)) {
    out = PrecisionValue{value, 0.0, true};
    return true;
  }
  const double u = precisionUnit(storage);
  if (!(u > 0.0)) return false;
  out = PrecisionValue{value, (exactCompare ? 2.0 : 1.0) * u * std::fabs(value) / (1.0 - u) +
                                  envelopeSubnormal(storage), exactCompare};
  return true;
}

// The truth every reading within the radii gives a comparison, or false when the radii straddle it.
bool precisionDecides(ExprOp op, const PrecisionValue& a, const PrecisionValue& b, bool& truth) {
  const auto holds = [op](double x, double y) {
    switch (op) {
      case ExprOp::CMP_LT: return x < y;
      case ExprOp::CMP_LE: return x <= y;
      case ExprOp::CMP_GT: return x > y;
      case ExprOp::CMP_GE: return x >= y;
      case ExprOp::CMP_EQ: return x == y;
      default: return x != y;
    }
  };
  const bool aExactNan = !std::signbit(a.radius) && a.radius == 0.0 && std::isnan(a.value);
  const bool bExactNan = !std::signbit(b.radius) && b.radius == 0.0 && std::isnan(b.value);
  if (aExactNan || bExactNan) {
    truth = op == ExprOp::CMP_NE;
    return true;
  }
  if ((a.radius == 0.0 || a.comparesExactly) && (b.radius == 0.0 || b.comparesExactly)) {
    truth = holds(a.value, b.value);
    return true;
  }
  const auto operandInterval = [](const PrecisionValue& v, double& lo, double& hi) -> bool {
    if (!std::signbit(v.radius) && v.radius == 0.0 && std::isinf(v.value)) {
      lo = v.value;
      hi = v.value;
      return true;
    }
    if (!std::isfinite(v.value) || !std::isfinite(v.radius)) return false;
    if (std::signbit(v.radius)) {
      // A finite Case-3 value whose interval stays strictly away from zero keeps one definite sign on every reading,
      // even if an overflowing precision produces copysign(Inf, v.value).
      const double mag = std::fabs(v.radius);
      if (!(std::fabs(v.value) > mag)) return false;
      if (v.value < 0.0) {
        lo = -std::numeric_limits<double>::infinity();
        hi = v.value + mag;
      } else {
        lo = v.value - mag;
        hi = std::numeric_limits<double>::infinity();
      }
      return true;
    }
    lo = v.value - v.radius;
    hi = v.value + v.radius;
    return true;
  };
  double aLo = 0.0, aHi = 0.0, bLo = 0.0, bHi = 0.0;
  if (!operandInterval(a, aLo, aHi) || !operandInterval(b, bLo, bHi)) return false;
  if (op == ExprOp::CMP_EQ || op == ExprOp::CMP_NE) {
    // Decided only when the two intervals are disjoint.
    if (!(aHi < bLo || bHi < aLo)) return false;
    truth = op == ExprOp::CMP_NE;
    return true;
  }
  // An ordering is monotone in a - b: it decides alike at both extremes of a - b, or not at all.
  const bool atLeast = holds(aLo, bHi);
  const bool atMost = holds(aHi, bLo);
  if (atLeast != atMost) return false;
  truth = atLeast;
  return true;
}

// The position input `position` reads at C-order index `index` of the index space (kernelExprPosition's terms).
LongType precisionPosition(const KernelExprPosition& position, LongType index) {
  if (position.atIndex) return index;
  LongType at = 0;
  for (const KernelExprPositionTerm& term : position.terms)
    at += ((index / term.divisor) % term.extent) * term.scale;
  return at;
}

// The C-order element index of the element at `position` of an array of shape `own` taken in `order`.
LongType precisionElementIndex(LongType position, char order, const std::vector<LongType>& own) {
  if (order != 'f') return position;
  std::vector<LongType> coord(own.size(), 0);
  LongType rest = position;
  for (size_t axis = 0; axis < own.size(); ++axis) {
    const LongType extent = std::max<LongType>(own[axis], 1);
    coord[axis] = rest % extent;
    rest /= extent;
  }
  LongType index = 0;
  for (size_t axis = 0; axis < own.size(); ++axis) index = index * std::max<LongType>(own[axis], 1) + coord[axis];
  return index;
}

struct PrecisionWalkContext {
  struct GatheredInput {
    NDArray* array = nullptr;
    std::vector<LongType> shape;
    bool viaOutput = false;
    bool rawTruthiness = false;
  };
  std::vector<LongType> space;
  std::vector<LongType> coords;
  std::vector<GatheredInput> gatheredInputs;
  std::vector<LongType> integralScalars;
  DataType invocationStorage = DataType::UNKNOWN;
  // The evaluator whose declared share (TranscendentalUlpBounds.h) every transcendental leaf's bound also holds:
  // EXACT, which declares none, on the precision envelope's own walk; the lane's on a composite node's (bodyRadius).
  TranscendentalEvaluator laneEvaluator = TranscendentalEvaluator::EXACT;
};

// An input the lanes read within `reach` of native's element `at`: its radius grows by that much, and a case-(3)
// mark there marks the value.
void precisionApplyReach(const PrecisionOperandReach& reach, size_t at, PrecisionValue& value) {
  const double e = reach.radius != nullptr && at < reach.radius->size() ? (*reach.radius)[at] : 0.0;
  const bool marked = reach.caseThree != nullptr && at < reach.caseThree->size() && (*reach.caseThree)[at] != 0;
  if (!marked && e == 0.0) return;
  const double widened = value.radius + e;
  value.radius = marked ? envelopeMarkCaseThree(widened) : widened;
  value.comparesExactly = false;
}

std::string precisionInputValue(double x, DataType rawType, DataType bodyType, bool viaOutput, bool rawTruthiness,
                                DataType invocationStorage, DataType compute, const std::string& label,
                                PrecisionValue& out) {
  double held = x;
  if (!rawTruthiness) {
    if (viaOutput) held = roundToStorage(held, invocationStorage);
    if (bodyType != DataType::UNKNOWN && bodyType != rawType && DataTypeUtils::isR(bodyType))
      held = roundToStorage(held, bodyType);
    if (compute != DataType::UNKNOWN && compute != bodyType) held = roundToStorage(held, compute);
  }
  if (std::isfinite(x) && !std::isfinite(held)) return label + " overflows the type native converts it into";
  const double gap = std::isfinite(x) ? std::fabs(x - held) : 0.0;
  out = PrecisionValue{x, gap, gap == 0.0};
  return "";
}

// One element of the body walk: every node `reads` marks, in index order (an operand's index is below its node's),
// into `at`; `result` is node `root`'s. "" on success, else the node and why it has no bound.
std::string precisionWalk(const ExprGraph& graph, const std::vector<uint8_t>& reads, int32_t root,
                          const std::vector<PrecisionValue>& inputs, const std::vector<PrecisionValue>& scalars,
                          DataType compute, DataType storage, std::vector<PrecisionValue>& at, PrecisionValue& result,
                          const PrecisionWalkContext* context = nullptr) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  const double computeOverflow = precisionOverflowThreshold(compute);
  const auto scaled = [](double magnitude, double radius) { return radius == 0.0 ? 0.0 : std::fabs(magnitude) * radius; };
  // The lane evaluator's declared share of a transcendental leaf `op` of centre `z` whose argument sits `delta`-far in
  // value and `absArgument` at most in magnitude: the composite envelope's own term (transcendentalRadius).
  const auto vendorShare = [&](ExprOp op, double z, double delta, double absArgument) {
    if (context == nullptr) return 0.0;
    const TranscendentalUlpBound vendor = declaredTranscendentalUlp(context->laneEvaluator, op, compute);
    const double share = vendor.ulp + vendor.ulpPerAbsInput * absArgument;
    if (!(share > 0.0)) return 0.0;
    const double u = precisionUnit(compute);
    const double eta = envelopeSubnormal(compute);
    const double bound = std::fabs(z) + kTranscendentalUlpWide * (2.0 * u * std::fabs(z) + eta);
    return share * (2.0 * u * (bound + delta) + eta);
  };
  std::vector<uint8_t> undecidedBool(nodes.size(), 0);
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!reads[i]) continue;
    const ExprNode& node = nodes[i];
    const PrecisionValue a = node.a >= 0 ? at[static_cast<size_t>(node.a)] : PrecisionValue{};
    const PrecisionValue b = node.b >= 0 ? at[static_cast<size_t>(node.b)] : PrecisionValue{};
    const PrecisionValue c = node.c >= 0 ? at[static_cast<size_t>(node.c)] : PrecisionValue{};
    const std::string where = "node " + std::to_string(i) + " (" + exprOpName(node.op) + ")";
    PrecisionValue& r = at[i];
    const auto isMarked = [](const PrecisionValue& v) { return std::signbit(v.radius); };
    const bool aMarked = node.a >= 0 && isMarked(a);
    const bool bMarked = node.b >= 0 && isMarked(b);
    const bool cMarked = node.c >= 0 && isMarked(c);
    const uint8_t aUndecided = node.a >= 0 ? undecidedBool[static_cast<size_t>(node.a)] : 0;
    const uint8_t bUndecided = node.b >= 0 ? undecidedBool[static_cast<size_t>(node.b)] : 0;
    const uint8_t cUndecided = node.c >= 0 ? undecidedBool[static_cast<size_t>(node.c)] : 0;
    const bool operandMarked = node.op == ExprOp::SELECT ? aMarked : (aMarked || bMarked || cMarked);
    bool overflow = false;
    // A correctly rounded node of centre `z` whose operands sit `delta` from theirs.
    const auto rounded = [&](double z, double delta, bool exactOperands, bool nonFiniteOperand,
                             bool determinedNonFinite = false) -> std::string {
      if (operandMarked) {
        r = PrecisionValue{z, 0.0, false};
        overflow = true;
        return "";
      }
      if (nonFiniteOperand || !std::isfinite(z)) {
        if (!exactOperands && !determinedNonFinite) return where + ": a perturbed value meets a non-finite one";
        r = PrecisionValue{z, 0.0, true};
        return "";
      }
      r = PrecisionValue{z, precisionRounded(delta, z, compute), false};
      if (!(std::fabs(z) + r.radius < computeOverflow)) overflow = true;
      return "";
    };
    // A store of operand `a` into `type` (STORAGE_ROUND, a floating CONVERT).
    const auto storeInto = [&](DataType type) -> std::string {
      if (!precisionNarrower(type, compute)) {
        r = a;
        return "";
      }
      if (!(precisionUnit(type) > 0.0))
        return where + ": " + DataTypeUtils::asString(type) + " has no unit roundoff";
      if (aMarked) {
        r = PrecisionValue{a.value, 0.0, false};
        overflow = true;
        return "";
      }
      if (!std::isfinite(a.value)) {
        if (a.radius != 0.0) return where + ": a perturbed non-finite value";
        r = a;
        return "";
      }
      r = PrecisionValue{a.value, precisionStored(a.radius, a.value, type), a.comparesExactly && a.radius == 0.0};
      if (r.radius != 0.0) r.comparesExactly = false;
      if (!(std::fabs(a.value) + r.radius < precisionOverflowThreshold(type))) overflow = true;
      return "";
    };
    if (aUndecided && node.op != ExprOp::AND && node.op != ExprOp::OR && node.op != ExprOp::NOT &&
        node.op != ExprOp::SELECT)
      return where + ": a perturbed value reaches an undetermined decision";
    if (bUndecided && node.op != ExprOp::AND && node.op != ExprOp::OR)
      return where + ": a perturbed value reaches an undetermined decision";
    if (cUndecided) return where + ": a perturbed value reaches an undetermined decision";
    std::string why;
    switch (node.op) {
      case ExprOp::INPUT:
        if (node.index < 0 || static_cast<size_t>(node.index) >= inputs.size())
          return where + " reads input " + std::to_string(node.index) + ", which the MAP does not bind";
        r = inputs[static_cast<size_t>(node.index)];
        break;
      case ExprOp::OUTPUT_COORD: {
        if (context == nullptr) return where + " reads OUTPUT_COORD without an output position";
        const int32_t axis = exprOutputCoordAxis(node.index, context->coords.size());
        if (axis < 0) return where + " reads out-of-range output axis " + std::to_string(node.index);
        r = PrecisionValue{static_cast<double>(context->coords[static_cast<size_t>(axis)]), 0.0, true};
        break;
      }
      case ExprOp::OUTPUT_EXTENT: {
        if (context == nullptr) return where + " reads OUTPUT_EXTENT without an output shape";
        const int32_t axis = exprOutputCoordAxis(node.index, context->space.size());
        if (axis < 0) return where + " reads out-of-range output extent axis " + std::to_string(node.index);
        r = PrecisionValue{static_cast<double>(context->space[static_cast<size_t>(axis)]), 0.0, true};
        break;
      }
      case ExprOp::INPUT_GATHER: {
        if (context == nullptr) return where + " reads INPUT_GATHER without a walk context";
        const ExprGather& gather = graph.gatherInfo(static_cast<int32_t>(i));
        if (gather.inputOrdinal < 0 ||
            static_cast<size_t>(gather.inputOrdinal) >= context->gatheredInputs.size() ||
            context->gatheredInputs[static_cast<size_t>(gather.inputOrdinal)].array == nullptr)
          return where + " gathers unbound input " + std::to_string(gather.inputOrdinal);
        const PrecisionWalkContext::GatheredInput& in =
            context->gatheredInputs[static_cast<size_t>(gather.inputOrdinal)];
        if (gather.axisValues.size() != in.shape.size())
          return where + " gathers input " + std::to_string(gather.inputOrdinal) + " with " +
                 std::to_string(gather.axisValues.size()) + " coordinates for rank " + std::to_string(in.shape.size());
        LongType offset = 0;
        for (size_t axis = 0; axis < gather.axisValues.size(); ++axis) {
          const int32_t coordNode = gather.axisValues[axis];
          if (coordNode < 0 || static_cast<size_t>(coordNode) >= i || !reads[static_cast<size_t>(coordNode)])
            return where + " reads an unevaluated gather coordinate";
          const PrecisionValue& cv = at[static_cast<size_t>(coordNode)];
          if (isMarked(cv) || cv.radius != 0.0 || !std::isfinite(cv.value))
            return where + ": a perturbed or non-finite coordinate reaches INPUT_GATHER";
          const LongType idx = static_cast<LongType>(cv.value);
          if (static_cast<double>(idx) != cv.value)
            return where + ": a non-integral coordinate reaches INPUT_GATHER";
          const LongType extent = in.shape[axis];
          if (idx < 0 || idx >= extent)
            return where + ": gather coordinate " + std::to_string(idx) + " out of bounds [0, " +
                   std::to_string(extent) + ")";
          offset = offset * extent + idx;
        }
        const double x = in.array->e<double>(offset);
        why = precisionInputValue(x, in.array->dataType(), in.array->dataType(), in.viaOutput, in.rawTruthiness,
                                  context->invocationStorage, compute,
                                  where + " gather input " + std::to_string(gather.inputOrdinal), r);
        break;
      }
      case ExprOp::SCALAR_PARAM:
        if (node.index < 0 || static_cast<size_t>(node.index) >= scalars.size())
          return where + " reads scalar " + std::to_string(node.index) + ", which the MAP does not bind";
        r = scalars[static_cast<size_t>(node.index)];
        break;
      case ExprOp::SCALAR_INTEGRAL: {
        if (context == nullptr) return where + " reads SCALAR_INTEGRAL without a walk context";
        if (node.index < 0 || static_cast<size_t>(node.index) >= context->integralScalars.size())
          return where + " reads integral scalar " + std::to_string(node.index) + ", which the MAP does not bind";
        const double val = static_cast<double>(context->integralScalars[static_cast<size_t>(node.index)]);
        const double held = roundToStorage(val, compute);
        if (std::isfinite(val) && !std::isfinite(held))
          return where + ": the integral scalar overflows the compute type";
        const double gap = std::isfinite(val) ? std::fabs(val - held) : 0.0;
        r = PrecisionValue{val, gap, gap == 0.0};
        break;
      }
      case ExprOp::CONST_F: {
        const double held = roundToStorage(node.f, compute);
        if (std::isfinite(node.f) && !std::isfinite(held)) return where + ": the constant overflows the compute type";
        const double gap = std::isfinite(node.f) ? std::fabs(node.f - held) : 0.0;
        r = PrecisionValue{node.f, gap, gap == 0.0};
        break;
      }
      case ExprOp::NEG:
        r = PrecisionValue{-a.value, a.radius, a.comparesExactly};
        break;
      case ExprOp::ABS:
        r = PrecisionValue{std::fabs(a.value), a.radius, a.comparesExactly};
        break;
      case ExprOp::ADD:
      case ExprOp::SUB: {
        const double rhs = node.op == ExprOp::ADD ? b.value : -b.value;
        const double z = a.value + rhs;
        if (!operandMarked && a.radius == 0.0 && b.radius == 0.0 && std::isfinite(a.value) &&
            std::isfinite(b.value) && std::isfinite(z)) {
          const double v = z - a.value;
          const bool exact = (a.value - (z - v)) + (rhs - v) == 0.0 && roundToStorage(z, compute) == z;
          if (z == 0.0 || exact) {
            r = PrecisionValue{z, 0.0, true};
            break;
          }
        }
        const bool determined =
            binaryReadsDetermined(EnvelopeRule::ADD, a.value, a.radius, compute, rhs, b.radius, compute, z);
        why = rounded(z, a.radius + b.radius, a.radius == 0.0 && b.radius == 0.0,
                      !std::isfinite(a.value) || !std::isfinite(b.value), determined);
        break;
      }
      case ExprOp::MUL: {
        // Any two readings: |xa xb - ya yb| <= |xa| |xb - yb| + |yb| |xa - ya| <= |a| e_b + |b| e_a + 2 e_a e_b.
        // When an exact +-inf factor multiplies a finite perturbed factor whose interval straddles zero, one precision
        // can flush the factor to 0 (yielding NaN) while another keeps its tiny sign (yielding +-inf) -- ADR-0141 (3).
        if (!operandMarked &&
            ((std::isinf(a.value) && a.radius == 0.0 && std::isfinite(b.value) && !(std::fabs(b.value) > b.radius)) ||
             (std::isinf(b.value) && b.radius == 0.0 && std::isfinite(a.value) && !(std::fabs(a.value) > a.radius)))) {
          r = PrecisionValue{a.value * b.value, 0.0, false};
          overflow = true;
          break;
        }
        const double z = a.value * b.value;
        const bool determined =
            binaryReadsDetermined(EnvelopeRule::MULTIPLY, a.value, a.radius, compute, b.value, b.radius, compute, z);
        why = rounded(
            z, operandMarked ? 0.0 : scaled(a.value, b.radius) + scaled(b.value, a.radius) + 2.0 * a.radius * b.radius,
            a.radius == 0.0 && b.radius == 0.0, !std::isfinite(a.value) || !std::isfinite(b.value), determined);
        break;
      }
      case ExprOp::DIV: {
        const double divisor = std::fabs(b.value);
        const bool bAwayFromZero = std::isfinite(b.value) && std::isfinite(b.radius) && divisor > std::fabs(b.radius);
        if ((bMarked && !bAwayFromZero) || (!bMarked && b.radius != 0.0 && !(divisor > b.radius)) ||
            (!operandMarked && b.radius == 0.0 && std::isinf(b.value) && std::isfinite(a.value) &&
             !(std::fabs(a.value) > a.radius))) {
          r = PrecisionValue{a.value / b.value, 0.0, false};
          overflow = true;
          break;
        }
        // Any two readings: |xa/xb - ya/yb| <= |xa - ya| / |xb| + |ya| |xb - yb| / (|xb| |yb|), every reading of b at
        // least |b| - e_b from zero and every reading of a at most |a| + e_a.
        const double least = divisor - b.radius;
        const double spread =
            operandMarked ? 0.0
                          : (a.radius == 0.0 ? 0.0 : a.radius / least) +
                                (b.radius == 0.0 ? 0.0 : (std::fabs(a.value) + a.radius) * b.radius / (least * least));
        const double z = a.value / b.value;
        const bool determined =
            binaryReadsDetermined(EnvelopeRule::DIVIDE, a.value, a.radius, compute, b.value, b.radius, compute, z);
        why = rounded(z, spread, a.radius == 0.0 && b.radius == 0.0,
                      !std::isfinite(a.value) || !std::isfinite(b.value), determined);
        break;
      }
      case ExprOp::FMA: {
        // Native may round the product on its own before the add: one more rounding of it.
        if (!operandMarked && !std::isnan(c.value) &&
            ((std::isinf(a.value) && a.radius == 0.0 && std::isfinite(b.value) && !(std::fabs(b.value) > b.radius)) ||
             (std::isinf(b.value) && b.radius == 0.0 && std::isfinite(a.value) && !(std::fabs(a.value) > a.radius)))) {
          r = PrecisionValue{std::fma(a.value, b.value, c.value), 0.0, false};
          overflow = true;
          break;
        }
        const double product = a.value * b.value;
        const double productRounding =
            !operandMarked && std::isfinite(product) ? precisionRounded(0.0, product, compute) : 0.0;
        why = rounded(std::fma(a.value, b.value, c.value),
                      operandMarked ? 0.0
                                    : scaled(a.value, b.radius) + scaled(b.value, a.radius) + 2.0 * a.radius * b.radius +
                                          c.radius + productRounding,
                      a.radius == 0.0 && b.radius == 0.0 && c.radius == 0.0,
                      !std::isfinite(a.value) || !std::isfinite(b.value) || !std::isfinite(c.value));
        break;
      }
      case ExprOp::MIN:
      case ExprOp::MAX: {
        // composeMinTernary / composeMaxTernary (sd_min / sd_max): `a < b ? a : b` / `a > b ? a : b`, so an exact NaN
        // in either operand evaluates the comparison to false and returns `b`. Only a perturbed or marked NaN rejects.
        if ((std::isnan(a.value) && (a.radius != 0.0 || aMarked)) ||
            (std::isnan(b.value) && (b.radius != 0.0 || bMarked)))
          return where + ": a NaN operand";
        if (std::isnan(a.value) || std::isnan(b.value)) {
          if (bMarked) {
            r = PrecisionValue{b.value, 0.0, false};
            overflow = true;
          } else if (!std::isnan(b.value) && !std::isfinite(b.value) && b.radius != 0.0) {
            return where + ": a NaN operand";
          } else {
            r = b;
          }
          break;
        }
        const double z = node.op == ExprOp::MIN ? (a.value < b.value ? a.value : b.value)
                                                : (a.value > b.value ? a.value : b.value);
        if (aMarked || bMarked) {
          r = PrecisionValue{z, 0.0, false};
          overflow = true;
          break;
        }
        const double rad = (!std::isfinite(z) &&
                            binaryReadsDetermined(EnvelopeRule::EXTREMUM, a.value, a.radius, compute, b.value, b.radius,
                                                  compute, z))
                               ? 0.0
                               : std::max(a.radius, b.radius);
        r = PrecisionValue{z, rad, a.comparesExactly && b.comparesExactly};
        break;
      }
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE: {
        bool truth = false;
        if (!precisionDecides(node.op, a, b, truth)) {
          if (aMarked || bMarked) {
            undecidedBool[i] = 2;
            r = PrecisionValue{0.0, 0.0, false};
            break;
          }
          if (std::isnan(a.value) || std::isnan(b.value) ||
              !std::isfinite(a.value) || !std::isfinite(a.radius) || !std::isfinite(b.value) ||
              !std::isfinite(b.radius))
            return where + ": a perturbed value reaches an undetermined decision";
          undecidedBool[i] = 1;
          r = PrecisionValue{0.0, 0.0, false};
          break;
        }
        r = PrecisionValue{truth ? 1.0 : 0.0, 0.0, true};
        break;
      }
      case ExprOp::AND:
      case ExprOp::OR:
        if (aMarked || bMarked || (!aUndecided && a.radius != 0.0) || (!bUndecided && b.radius != 0.0))
          return where + ": a perturbed value reaches a decision";
        if (node.op == ExprOp::AND && ((!aUndecided && a.value == 0.0) || (!bUndecided && b.value == 0.0))) {
          r = PrecisionValue{0.0, 0.0, true};
          break;
        }
        if (node.op == ExprOp::OR && ((!aUndecided && a.value != 0.0) || (!bUndecided && b.value != 0.0))) {
          r = PrecisionValue{1.0, 0.0, true};
          break;
        }
        if (aUndecided || bUndecided) {
          undecidedBool[i] = (aUndecided == 2 || bUndecided == 2) ? 2 : 1;
          r = PrecisionValue{0.0, 0.0, false};
          break;
        }
        r = PrecisionValue{(node.op == ExprOp::AND ? (a.value != 0.0 && b.value != 0.0) : (a.value != 0.0 || b.value != 0.0))
                               ? 1.0
                               : 0.0,
                           0.0, true};
        break;
      case ExprOp::NOT:
        if (aMarked || (!aUndecided && a.radius != 0.0)) return where + ": a perturbed value reaches a decision";
        if (aUndecided) {
          undecidedBool[i] = aUndecided;
          r = PrecisionValue{0.0, 0.0, false};
          break;
        }
        r = PrecisionValue{a.value == 0.0 ? 1.0 : 0.0, 0.0, true};
        break;
      case ExprOp::TRUTH:
        if (aMarked || (a.radius != 0.0 && !(std::fabs(a.value) > a.radius)))
          return where + ": a perturbed value reaches an undetermined truthiness test";
        r = PrecisionValue{a.value != 0.0 ? 1.0 : 0.0, 0.0, true};
        break;
      case ExprOp::SELECT:
        if (aMarked) return where + ": a perturbed value reaches a decision";
        if (aUndecided == 2) {
          r = PrecisionValue{b.value, 0.0, false};
          overflow = true;
          break;
        }
        if (aUndecided) {
          if (bMarked || cMarked || !std::isfinite(b.value) || !std::isfinite(b.radius) ||
              !std::isfinite(c.value) || !std::isfinite(c.radius))
            return where + ": a perturbed value reaches a decision";
          const double lo = std::min(b.value - b.radius, c.value - c.radius);
          const double hi = std::max(b.value + b.radius, c.value + c.radius);
          double mid = 0.5 * lo + 0.5 * hi;
          if (!std::isfinite(mid)) mid = b.value;
          double rad = std::max(std::fabs(mid - lo), std::fabs(hi - mid));
          if (!std::isfinite(rad)) return where + ": a perturbed value reaches a decision";
          rad += 2.0 * precisionUnit(DataType::DOUBLE) * std::max(std::fabs(mid), rad);
          if (!(std::fabs(mid) + rad < computeOverflow)) {
            r = PrecisionValue{mid, 0.0, false};
            overflow = true;
          } else {
            r = PrecisionValue{mid, rad, false};
          }
          break;
        }
        if (a.radius != 0.0) return where + ": a perturbed value reaches a decision";
        r = a.value != 0.0 ? b : c;
        break;
      case ExprOp::STORAGE_ROUND:
        why = storeInto(storage);
        break;
      case ExprOp::CONVERT: {
        const DataType target = exprConvertTarget(node);
        if (DataTypeUtils::isR(target)) {
          why = storeInto(target);
        } else if (target == DataType::BOOL) {
          if (aMarked || (a.radius != 0.0 && !(std::fabs(a.value) > a.radius)))
            return where + ": a perturbed value reaches an undetermined conversion to BOOL";
          r = PrecisionValue{a.value != 0.0 ? 1.0 : 0.0, 0.0, true};
        } else {
          if (aMarked) return where + ": a perturbed value reaches an undetermined integral conversion";
          if (!std::isfinite(a.value))
            return where + ": the value can leave " + DataTypeUtils::asString(target) + "'s range";
          // Truncation toward zero is monotone: it decides alike at both ends of the interval, or not at all.
          const double z = std::trunc(a.value);
          if (!(std::fabs(a.value) + a.radius < DataTypeUtils::max(target))) {
            r = PrecisionValue{z, 0.0, false};
            overflow = true;
            break;
          }
          if (a.radius != 0.0 && !(std::trunc(a.value - a.radius) == z && std::trunc(a.value + a.radius) == z))
            return where + ": a perturbed value reaches an undetermined integral conversion";
          r = PrecisionValue{z, 0.0, true};
        }
        break;
      }
      case ExprOp::FLOOR:
      case ExprOp::CEIL:
      case ExprOp::ROUND:
      case ExprOp::RINT:
      case ExprOp::TRUNC: {
        const ExprOp op = node.op;
        const auto step = [op](double v) {
          switch (op) {
            case ExprOp::FLOOR: return std::floor(v);
            case ExprOp::CEIL: return std::ceil(v);
            case ExprOp::ROUND: return std::round(v);
            case ExprOp::RINT: return std::nearbyint(v);
            default: return std::trunc(v);
          }
        };
        const double z = step(a.value);
        if (aMarked ||
            (a.radius != 0.0 &&
             !(std::isfinite(a.value) && step(a.value - a.radius) == z && step(a.value + a.radius) == z)))
          return where + ": a perturbed value reaches an undetermined integral step";
        r = PrecisionValue{z, 0.0, true};
        break;
      }
      case ExprOp::EXP:
      case ExprOp::EXPM1:
      case ExprOp::LOG:
      case ExprOp::LOG1P:
      case ExprOp::SQRT:
      case ExprOp::TANH:
      case ExprOp::SIN:
      case ExprOp::COS:
      case ExprOp::ERF:
      case ExprOp::ATAN: {
        const double x = a.value;
        const double e = a.radius;
        const double pi = std::acos(-1.0);
        double z = 0.0;
        double delta = 0.0;
        bool strictlyNegativeDomain = false;
        bool straddleCaseThree = false;
        switch (node.op) {
          case ExprOp::EXP:
            z = std::exp(x);
            if (!aMarked && e > 0.0) delta = std::fabs(z) * std::expm1(e);
            break;
          case ExprOp::EXPM1:
            z = std::expm1(x);
            if (!aMarked && e > 0.0) delta = (z + 1.0) * std::expm1(e);
            break;
          case ExprOp::LOG:
            if (aMarked) {
              z = std::log(x);
              break;
            }
            strictlyNegativeDomain = std::isfinite(x) && std::isfinite(e) && x + e < 0.0;
            if (!strictlyNegativeDomain && e > 0.0 && !(x - e > 0.0)) return where + ": x <= e";
            z = std::log(x);
            if (!strictlyNegativeDomain && e > 0.0) delta = std::log1p(e / (x - e));
            break;
          case ExprOp::LOG1P:
            if (aMarked) {
              z = std::log1p(x);
              break;
            }
            strictlyNegativeDomain = std::isfinite(x) && std::isfinite(e) && 1.0 + x + e < 0.0;
            if (!strictlyNegativeDomain && e > 0.0 && !(1.0 + x - e > 0.0)) return where + ": 1 + x <= e";
            z = std::log1p(x);
            if (!strictlyNegativeDomain && e > 0.0) delta = std::log1p(e / (1.0 + x - e));
            break;
          case ExprOp::SQRT:
            z = std::sqrt(x);
            if (aMarked) break;
            strictlyNegativeDomain = std::isfinite(x) && std::isfinite(e) && x + e < 0.0;
            if (!strictlyNegativeDomain && e > 0.0 && !(x - e > 0.0)) {
              if (std::isfinite(x) && std::isfinite(e) && x - e == 0.0) {
                delta = std::max(z, std::sqrt(x + e) - z);
                break;
              }
              straddleCaseThree = true;
              break;
            }
            // Any two readings at least x - e: |sqrt(p) - sqrt(q)| = |p - q| / (sqrt(p) + sqrt(q)).
            if (!strictlyNegativeDomain && e > 0.0) delta = e / (2.0 * std::sqrt(x - e));
            break;
          case ExprOp::TANH:  // Lipschitz 1, range 2
            z = std::tanh(x);
            if (!aMarked) delta = std::min(e, 2.0);
            break;
          case ExprOp::SIN:  // Lipschitz 1, range 2
            z = std::sin(x);
            if (!aMarked) delta = std::min(e, 2.0);
            break;
          case ExprOp::COS:
            z = std::cos(x);
            if (!aMarked) delta = std::min(e, 2.0);
            break;
          case ExprOp::ERF:  // Lipschitz 2 / sqrt(pi), range 2
            z = std::erf(x);
            if (!aMarked) delta = std::min(e * 2.0 / std::sqrt(pi), 2.0);
            break;
          default:  // ATAN: Lipschitz 1, range pi
            z = std::atan(x);
            if (!aMarked) delta = std::min(e, pi);
            break;
        }
        if (aMarked || straddleCaseThree) {
          r = PrecisionValue{z, 0.0, false};
          overflow = true;
          break;
        }
        if (strictlyNegativeDomain) {
          r = PrecisionValue{z, 0.0, true};
          break;
        }
        if (!std::isfinite(x) || !std::isfinite(z)) {
          if (e != 0.0) return where + ": a perturbed non-finite value";
          r = PrecisionValue{z, 0.0, true};
          break;
        }
        r = PrecisionValue{
            z, precisionTranscendental(delta, z, compute) + vendorShare(node.op, z, delta, std::fabs(x) + e), false};
        if (!(std::fabs(z) + r.radius < computeOverflow)) overflow = true;
        break;
      }
      case ExprOp::POW: {
        const double z = std::pow(a.value, b.value);
        if (!std::isfinite(a.value) || !std::isfinite(b.value) || !std::isfinite(z)) {
          if (a.radius != 0.0 || b.radius != 0.0) {
            if (!aMarked && !bMarked && std::isnan(a.value) && a.radius == 0.0 &&
                std::isfinite(b.value) && std::fabs(b.value) > b.radius) {
              r = PrecisionValue{z, 0.0, true};
              break;
            }
            r = PrecisionValue{z, 0.0, false};
            overflow = true;
            break;
          }
          r = PrecisionValue{z, 0.0, true};
          break;
        }
        if (bMarked || aMarked) {
          r = PrecisionValue{z, 0.0, false};
          overflow = true;
          break;
        }
        double delta = 0.0;
        if (a.radius != 0.0 || b.radius != 0.0) {
          // For x > 0, x^y is monotone in x for fixed y and monotone in y for fixed x, so the
          // extrema over [a - a.radius, a + a.radius] x [b - b.radius, b + b.radius] lie on the
          // four corners of the box.
          if (!(a.value - a.radius > 0.0)) {
            if (b.radius != 0.0) {
              r = PrecisionValue{z, 0.0, false};
              overflow = true;
              break;
            }
            return where + ": a perturbed base that reaches zero";
          }
          const double aLo = a.value - a.radius;
          const double aHi = a.value + a.radius;
          const double bLo = b.value - b.radius;
          const double bHi = b.value + b.radius;
          const double corners[4] = {std::pow(aLo, bLo), std::pow(aLo, bHi), std::pow(aHi, bLo), std::pow(aHi, bHi)};
          double minCorner = corners[0];
          double maxCorner = corners[0];
          bool cornerOverflow = false;
          for (double c : corners) {
            if (!std::isfinite(c)) {
              cornerOverflow = true;
              break;
            }
            if (c < minCorner) minCorner = c;
            if (c > maxCorner) maxCorner = c;
          }
          if (cornerOverflow) {
            r = PrecisionValue{z, 0.0, false};
            overflow = true;
            break;
          }
          delta = maxCorner - minCorner;
        }
        r = PrecisionValue{
            z,
            precisionTranscendental(delta, z, compute) +
                vendorShare(ExprOp::POW, z, delta, std::fabs(a.value) + std::fabs(a.radius)),
            false};
        if (!(std::fabs(z) + r.radius < computeOverflow)) overflow = true;
        break;
      }
      default:
        return where + " has no precision rule";
    }
    if (!why.empty()) return why;
    const bool comparisonNode =
        node.op == ExprOp::CMP_LT || node.op == ExprOp::CMP_LE || node.op == ExprOp::CMP_GT ||
        node.op == ExprOp::CMP_GE || node.op == ExprOp::CMP_EQ || node.op == ExprOp::CMP_NE;
    if (overflow ||
        (!comparisonNode && node.op != ExprOp::SELECT && node.op != ExprOp::NEG && (aMarked || bMarked || cMarked)) ||
        (node.op == ExprOp::SELECT && isMarked(r))) {
      const bool keepFiniteOverflow =
          overflow && !operandMarked && std::isfinite(r.value) && std::isfinite(r.radius);
      r = PrecisionValue{
          r.value, envelopeMarkCaseThree(keepFiniteOverflow ? r.radius : std::numeric_limits<double>::infinity()),
          false};
    }
  }
  if (root >= 0 && static_cast<size_t>(root) < undecidedBool.size() && undecidedBool[static_cast<size_t>(root)] != 0)
    return "node " + std::to_string(root) + ": a perturbed value reaches an undetermined decision";
  result = at[static_cast<size_t>(root)];
  return "";
}

std::vector<uint8_t> lossGraphReads(const ExprGraph& graph, int32_t root) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  std::vector<uint8_t> walked(nodes.size(), 0);
  if (root < 0 || static_cast<size_t>(root) >= nodes.size()) return walked;
  walked[static_cast<size_t>(root)] = 1;
  for (size_t i = nodes.size(); i-- > 0;) {
    if (!walked[i]) continue;
    for (const int32_t child : {nodes[i].a, nodes[i].b, nodes[i].c})
      if (child >= 0 && static_cast<size_t>(child) < nodes.size()) walked[static_cast<size_t>(child)] = 1;
    if (nodes[i].op == ExprOp::INPUT_GATHER) {
      const ExprGather& gather = graph.gatherInfo(static_cast<int32_t>(i));
      for (const int32_t coordNode : gather.axisValues)
        if (coordNode >= 0 && static_cast<size_t>(coordNode) < nodes.size())
          walked[static_cast<size_t>(coordNode)] = 1;
    }
  }
  return walked;
}

std::string precisionFinalizeStore(const PrecisionValue& val, DataType compute, DataType outStorage,
                                   const std::string& where, double& outC, double& outR) {
  double reach = val.radius;
  if (std::signbit(reach)) {
    reach = envelopeMarkCaseThree(std::numeric_limits<double>::infinity());
  } else {
    if (precisionNarrower(outStorage, compute)) {
      if (!std::isfinite(val.value)) {
        if (reach != 0.0) return where + ": the store of a perturbed non-finite value";
      } else {
        reach = precisionStored(reach, val.value, outStorage);
      }
    }
    if (std::isfinite(val.value) && !(std::fabs(val.value) + reach < precisionOverflowThreshold(outStorage)))
      reach = envelopeMarkCaseThree(reach);
  }
  outC = val.value;
  outR = reach;
  return "";
}

// The body walk of a MAP dispatch (`d`) of `call`, output `outputIndex`. "" with `centre` and `radius` one per
// element, else why the walk declines. `reach`, when given, is how the lanes read each call input (one entry per
// input, PrecisionOperandReach) and `laneEvaluator` the evaluator whose declared share each transcendental leaf holds:
// a composite node's walk (precisionEnvelopeOfNodeBody). Without them every input is native's own value.
std::string precisionEnvelopeOfMap(const RowDispatch& d, const EagerInvocation& call, int outputIndex,
                                   std::vector<double>& centre, std::vector<double>& radius,
                                   const std::vector<PrecisionOperandReach>* reach = nullptr,
                                   TranscendentalEvaluator laneEvaluator = TranscendentalEvaluator::EXACT) {
  if (d.kind != RowProgramKind::MAP)
    return std::string("the call's program is ") + rowProgramKindName(d.kind) + ", not a MAP over the row's body" +
           (d.nativeReason.empty() ? std::string() : " (" + d.nativeReason + ")");
  const KernelExprMapPlan& plan = d.map;
  if (!plan.admitted())
    return "the MAP plan is not admitted: " + (plan.rejection.empty() ? plan.invocation.rejection : plan.rejection);
  if (plan.indexRead.present) return "the MAP is an index read: it has no body to propagate";
  if (!d.shiftedReads.empty()) return "the MAP reads neighbouring elements (INPUT_SHIFTED)";
  if (!d.runtimeState.empty()) return "the MAP reads run-time state";
  const KernelSpec* spec = plan.invocation.spec;
  if (spec == nullptr || !spec->hasBody) return "the MAP's row has no expression body";
  const DataType compute = plan.invocation.compute;
  if (!DataTypeUtils::isR(compute) || !(precisionUnit(compute) > 0.0))
    return "the MAP computes in " + DataTypeUtils::asString(compute) + ", which has no unit roundoff";
  if (static_cast<size_t>(outputIndex) >= plan.outputs.size()) return "the MAP has no output " + std::to_string(outputIndex);
  const KernelExprMapOutput& out = plan.outputs[static_cast<size_t>(outputIndex)];
  if (out.summed) return "the output sums over the axes an input broadcasts along";
  if (out.boolean || !DataTypeUtils::isR(out.storage) || !(precisionUnit(out.storage) > 0.0))
    return "the output storage " + DataTypeUtils::asString(out.storage) + " has no unit roundoff";
  if (static_cast<size_t>(outputIndex) < spec->outputs.size() &&
      !spec->outputs[static_cast<size_t>(outputIndex)].epilogue.empty())
    return "the output applies an epilogue after the map";
  const ExprGraph& graph = spec->body;
  if (outputIndex >= graph.outputCount()) return "the body has no output " + std::to_string(outputIndex);
  const int32_t root = graph.outputIndex(outputIndex);
  const std::vector<ExprNode>& nodes = graph.nodes();
  if (root < 0 || static_cast<size_t>(root) >= nodes.size()) return "the body's output node is unset";
  LongType count = 1;
  for (const LongType extent : plan.space) count *= extent;
  NDArray* output = call.outputs[static_cast<size_t>(outputIndex)];
  if (output->lengthOf() != count)
    return "the output holds " + std::to_string(output->lengthOf()) + " element(s), the MAP's index space " +
           std::to_string(count);

  // Every tensor input's read over the index space; every bound input's and scalar's value.
  struct TensorRead {
    NDArray* array = nullptr;
    KernelExprPosition position;
    std::vector<LongType> own;
    char order = 'c';
  };
  std::vector<TensorRead> reads(plan.inputs.size());
  std::vector<PrecisionValue> inputs(plan.inputs.size());
  PrecisionWalkContext walkContext;
  walkContext.space = plan.space;
  walkContext.coords.assign(plan.space.size(), 0);
  walkContext.gatheredInputs.resize(plan.inputs.size());
  walkContext.integralScalars = plan.invocation.integralScalars;
  walkContext.invocationStorage = plan.invocation.storage;
  walkContext.laneEvaluator = laneEvaluator;
  const auto reachOf = [&](int stream) -> const PrecisionOperandReach* {
    if (reach == nullptr || stream < 0 || static_cast<size_t>(stream) >= reach->size()) return nullptr;
    const PrecisionOperandReach& lanes = (*reach)[static_cast<size_t>(stream)];
    return lanes.radius == nullptr && lanes.caseThree == nullptr ? nullptr : &lanes;
  };
  for (size_t k = 0; k < plan.inputs.size(); ++k) {
    const KernelExprMapInput& in = plan.inputs[k];
    if (in.bound) {
      if (!precisionArgument(in.constant, in.storage, false, inputs[k]))
        return "input " + std::to_string(k) + " is bound in " + DataTypeUtils::asString(in.storage) +
               ", which has no unit roundoff";
      continue;
    }
    if (in.stream < 0 || static_cast<size_t>(in.stream) >= call.inputs.size() ||
        call.inputs[static_cast<size_t>(in.stream)] == nullptr)
      return "input " + std::to_string(k) + " reads stream " + std::to_string(in.stream) +
             ", which the call does not bind";
    NDArray* array = call.inputs[static_cast<size_t>(in.stream)];
    if (in.gathered) {
      if (reachOf(in.stream) != nullptr)
        return "input " + std::to_string(k) + " is gathered where the lanes read it within a radius";
      PrecisionWalkContext::GatheredInput& gathered = walkContext.gatheredInputs[k];
      gathered.array = array;
      gathered.shape = in.shapeKnown ? in.shape : (array->rankOf() == 0 ? std::vector<LongType>{} : envelopeExtents(array));
      gathered.viaOutput = in.viaOutput;
      gathered.rawTruthiness = in.rawTruthiness;
      continue;
    }
    TensorRead& read = reads[k];
    read.array = array;
    read.position = kernelExprPosition(plan.space, in.read.scales);
    read.own = envelopeExtents(read.array);
    read.order = in.read.order;
  }
  std::vector<PrecisionValue> scalars(d.scalars.size());
  for (size_t k = 0; k < d.scalars.size(); ++k) {
    const bool exactCompare = k < spec->scalars.size() && spec->scalars[k].exactCompare;
    const DataType scalarStorage =
        plan.invocation.valueStorage != DataType::UNKNOWN ? plan.invocation.valueStorage : plan.invocation.storage;
    if (!precisionArgument(d.scalars[k], scalarStorage, exactCompare, scalars[k]))
      return "scalar " + std::to_string(k) + " is held in " + DataTypeUtils::asString(scalarStorage) +
             ", which has no unit roundoff";
  }
  const std::vector<uint8_t> walked = lossGraphReads(graph, root);

  std::vector<PrecisionValue> at(nodes.size());
  centre.assign(static_cast<size_t>(count), 0.0);
  radius.assign(static_cast<size_t>(count), 0.0);
  for (LongType element = 0; element < count; ++element) {
    LongType rest = element;
    for (size_t axis = plan.space.size(); axis-- > 0;) {
      const LongType extent = std::max<LongType>(plan.space[axis], 1);
      walkContext.coords[axis] = rest % extent;
      rest /= extent;
    }
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
      const KernelExprMapInput& in = plan.inputs[k];
      if (in.bound || in.gathered) continue;
      const TensorRead& read = reads[k];
      const LongType at = precisionElementIndex(precisionPosition(read.position, element), read.order, read.own);
      const double x = read.array->e<double>(at);
      const std::string err =
          precisionInputValue(x, read.array->dataType(), read.array->dataType(), in.viaOutput, in.rawTruthiness,
                              plan.invocation.storage, compute,
                              "element " + std::to_string(element) + ": input " + std::to_string(k), inputs[k]);
      if (!err.empty()) return err;
      if (const PrecisionOperandReach* lanes = reachOf(in.stream))
        precisionApplyReach(*lanes, static_cast<size_t>(at), inputs[k]);
    }
    PrecisionValue result;
    const std::string why =
        precisionWalk(graph, walked, root, inputs, scalars, compute, plan.invocation.storage, at, result, &walkContext);
    if (!why.empty()) return "element " + std::to_string(element) + ": " + why;
    const std::string storeErr =
        precisionFinalizeStore(result, compute, out.storage, "element " + std::to_string(element),
                               centre[static_cast<size_t>(element)], radius[static_cast<size_t>(element)]);
    if (!storeErr.empty()) return storeErr;
  }
  return "";
}

// Declared beside PrecisionOperandReach. The node's call is described as the central dispatcher describes any eager
// call of the row (rowCallSlot, the reference device), so the walk reads the row's own MAP plan: its compute type, its
// bound scalars and how each input is read.
std::string precisionEnvelopeOfNodeBody(const std::string& rowName, const std::vector<NDArray*>& operands,
                                        const std::vector<PrecisionOperandReach>& reach,
                                        const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                        const std::vector<bool>& bArgs, NDArray* z,
                                        TranscendentalEvaluator laneEvaluator, std::vector<double>& centre,
                                        std::vector<double>& radius) {
  SlotDescriptor call;
  std::string error;
  if (!rowCallSlot(rowName, iArgs, tArgs, bArgs, call, error)) return error;
  const bool legacyCall = call.legacyFamily != graph::LEGACY_NOT_SET && call.legacyOpNum >= 0;
  ops::DeclarableOp* legacyWrapper = legacyCall ? graph::newLegacySlotOp(call.legacyFamily, call.legacyOpNum) : nullptr;
  ops::DeclarableOp* op =
      legacyCall ? legacyWrapper
                 : (call.opHash != 0 ? ops::OpRegistrator::getInstance().getOperation(call.opHash) : nullptr);
  if (op == nullptr) return rowName + " has neither a declarable op nor a legacy wrapper";
  std::string declined;
  try {
    Context ctx(1);
    const int n = static_cast<int>(operands.size());
    for (int i = 0; i < n; ++i) ctx.setInputArray(i, operands[static_cast<size_t>(i)]);
    if (ctx.fastpath_in().size() < static_cast<size_t>(n)) ctx.fastpath_in().resize(static_cast<size_t>(n), nullptr);
    bindSlotArguments(ctx, call);
    const EagerIdentity identity =
        legacyCall ? eagerLegacyIdentity(call.legacyFamily, call.legacyOpNum) : eagerOpIdentity(op, call.opHash);
    const std::vector<NDArray*> results{z};
    EagerInvocation eager(identity, ctx, results, graph::SOURCE_CONSTANT, nullptr);
    const DeviceProfile device = referenceLaneDevice();
    const AdmissionDeviceScope scope(device);
    declined = precisionEnvelopeOfMap(dispatchEager(device, eager), eager, 0, centre, radius, &reach, laneEvaluator);
  } catch (const std::exception& e) {
    declined = std::string("its node call could not be described: ") + e.what();
  }
  delete legacyWrapper;
  return declined;
}

std::string lossWeightsIndexMap(const LossReductionContract& contract, LongType weightsLen,
                                std::vector<LongType>& index) {
  const LongType count = std::max<LongType>(contract.count, 0);
  if (weightsLen <= 0) return "the weights operand holds no element";
  if (contract.weightsKind == LossWeightsShape::SCALAR || weightsLen == 1) {
    index.assign(static_cast<size_t>(count), 0);
    return "";
  }
  const std::vector<LongType>& data = contract.dataShape;
  const std::vector<LongType>& weights = contract.weightsShape;
  if (weights.size() > data.size())
    return "weights rank " + std::to_string(weights.size()) + " exceeds data rank " + std::to_string(data.size());
  LongType expectedLen = 1;
  for (const LongType d : weights) expectedLen *= d;
  if (expectedLen != weightsLen)
    return "weights holds " + std::to_string(weightsLen) + " element(s), contract expects " + std::to_string(expectedLen);
  std::vector<LongType> strides(weights.size(), 1);
  for (size_t d = weights.size(); d-- > 1;) strides[d - 1] = strides[d] * std::max<LongType>(weights[d], 1);
  const size_t lead = data.size() - weights.size();
  for (size_t w = 0; w < weights.size(); ++w) {
    if (weights[w] != 1 && weights[w] != data[lead + w])
      return "weights axis " + std::to_string(w) + " is not broadcastable to data shape";
  }
  index.assign(static_cast<size_t>(count), 0);
  for (LongType i = 0; i < count; ++i) {
    LongType rest = i;
    LongType flat = 0;
    for (size_t d = data.size(); d-- > 0;) {
      const LongType ext = std::max<LongType>(data[d], 1);
      const LongType coord = rest % ext;
      rest /= ext;
      if (d >= lead && weights[d - lead] != 1) flat += coord * strides[d - lead];
    }
    index[static_cast<size_t>(i)] = flat;
  }
  return "";
}

std::string lossReduceSumPrecision(double start, const std::vector<PrecisionValue>& terms, DataType sumStorage,
                                   const std::string& label, PrecisionValue& out) {
  if (terms.empty()) {
    out = PrecisionValue{start, 0.0, true};
    return "";
  }
  const double u = precisionUnit(sumStorage);
  const double eta = envelopeSubnormal(sumStorage);
  double gamma = 0.0;
  if (!envelopeGamma(static_cast<double>(terms.size()), u, gamma))
    return label + " of " + std::to_string(terms.size()) + " terms has no rounding bound";
  double sumValue = start;
  double sumDelta = 0.0;
  double sumMagnitude = 0.0;
  double finiteReachSum = 0.0;
  bool anyMarked = false;
  bool anyNonFinite = false;
  bool anyUndeterminedNonFinite = false;
  for (const PrecisionValue& t : terms) {
    if (std::signbit(t.radius)) anyMarked = true;
    sumValue += t.value;
    if (!std::isfinite(t.value)) {
      anyNonFinite = true;
      if (t.radius != 0.0 || std::signbit(t.radius)) anyUndeterminedNonFinite = true;
    } else {
      sumDelta += t.radius;
      sumMagnitude += std::fabs(t.value);
      finiteReachSum += std::fabs(t.value) + t.radius;
    }
  }
  const double k = static_cast<double>(terms.size());
  const double bound = sumDelta * (1.0 + gamma) + 2.0 * gamma * sumMagnitude + 2.0 * k * eta;
  if (anyMarked || envelopeFiniteTermsOverflow(finiteReachSum, u)) {
    const double r = (!anyMarked && anyNonFinite && !anyUndeterminedNonFinite)
                         ? 0.0
                         : envelopeMarkCaseThree(std::numeric_limits<double>::infinity());
    out = PrecisionValue{sumValue, r, r == 0.0 && k <= 1.0 && !anyMarked};
    return "";
  }
  if (anyNonFinite) {
    if (anyUndeterminedNonFinite) return label + ": a perturbed non-finite value enters the sum";
    out = PrecisionValue{sumValue, 0.0, true};
    return "";
  }
  if (!std::isfinite(bound)) return label + ": the sum bound is not finite";
  out = PrecisionValue{sumValue, bound, bound == 0.0 && k <= 1.0};
  return "";
}

std::string precisionEnvelopeOfLossReduction(const SlotDescriptor& slot, const EagerInvocation& call, int outputIndex,
                                             std::vector<double>& centre, std::vector<double>& radius) {
  const LossReductionContract contract = describeLossReductionContract(slot);
  if (!contract.supported()) return contract.reason;
  const LossReductionProgram program = lossReductionProgramOf(contract);
  if (!program.ok()) return program.error;
  const DataType lossStorage = contract.outputType;
  if (!DataTypeUtils::isR(lossStorage) || !(precisionUnit(lossStorage) > 0.0))
    return "loss computation type " + DataTypeUtils::asString(lossStorage) + " has no unit roundoff";
  if (outputIndex < 0 || static_cast<size_t>(outputIndex) >= program.outputs.size())
    return "the loss program has no output " + std::to_string(outputIndex);
  const LossReductionOutput& outSpec = program.outputs[static_cast<size_t>(outputIndex)];
  NDArray* output = call.outputs[static_cast<size_t>(outputIndex)];
  const DataType outStorage = output->dataType();
  if (!DataTypeUtils::isR(outStorage) || !(precisionUnit(outStorage) > 0.0))
    return "output storage " + DataTypeUtils::asString(outStorage) + " has no unit roundoff";
  for (const int src : {contract.predictionsSrc, contract.labelsSrc, contract.weightsSrc}) {
    if (src < 0 || static_cast<size_t>(src) >= call.inputs.size() || call.inputs[static_cast<size_t>(src)] == nullptr)
      return "the loss contract names an unbound input " + std::to_string(src);
  }
  NDArray* predictions = call.inputs[static_cast<size_t>(contract.predictionsSrc)];
  NDArray* labels = call.inputs[static_cast<size_t>(contract.labelsSrc)];
  NDArray* weights = call.inputs[static_cast<size_t>(contract.weightsSrc)];
  if (predictions->lengthOf() != contract.count || labels->lengthOf() != contract.count)
    return "predictions/labels length differs from loss data count";
  std::vector<LongType> weightsIdx;
  const std::string idxErr = lossWeightsIndexMap(contract, weights->lengthOf(), weightsIdx);
  if (!idxErr.empty()) return idxErr;

  const auto readInput = [&](NDArray* arr, int src, std::vector<PrecisionValue>& out) -> std::string {
    const DataType rawType = arr->dataType();
    const DataType bodyType = contract.bodyInputType(src, rawType);
    const LongType n = arr->lengthOf();
    out.resize(static_cast<size_t>(n));
    for (LongType i = 0; i < n; ++i) {
      const double x = arr->e<double>(i);
      double held = x;
      if (bodyType != rawType && DataTypeUtils::isR(bodyType)) held = roundToStorage(held, bodyType);
      if (lossStorage != bodyType) held = roundToStorage(held, lossStorage);
      if (std::isfinite(x) && !std::isfinite(held))
        return "input " + std::to_string(src) + " overflows " + DataTypeUtils::asString(lossStorage);
      const double gap = std::isfinite(x) ? std::fabs(x - held) : 0.0;
      out[static_cast<size_t>(i)] = PrecisionValue{x, gap, gap == 0.0};
    }
    return "";
  };
  std::vector<PrecisionValue> predVals, labelVals, weightVals;
  std::string err = readInput(predictions, contract.predictionsSrc, predVals);
  if (err.empty()) err = readInput(labels, contract.labelsSrc, labelVals);
  if (err.empty()) err = readInput(weights, contract.weightsSrc, weightVals);
  if (!err.empty()) return err;

  std::vector<PrecisionValue> scalars;
  scalars.reserve(contract.scalars.size());
  for (const double s : contract.scalars) {
    if (!std::isfinite(s)) {
      scalars.push_back(PrecisionValue{s, 0.0, true});
      continue;
    }
    const double held = roundToStorage(s, lossStorage);
    if (!std::isfinite(held)) return "scalar overflows " + DataTypeUtils::asString(lossStorage);
    const double gap = std::fabs(s - held);
    scalars.push_back(PrecisionValue{s, gap, gap == 0.0});
  }

  std::vector<PrecisionValue> passValues;
  if (!program.passes.empty()) {
    if (program.prologue.outputCount() < 1 || program.prologue.outputIndex(0) < 0)
      return "the loss prologue has no output";
    const int32_t proRoot = program.prologue.outputIndex(0);
    const std::vector<uint8_t> proReads = lossGraphReads(program.prologue, proRoot);
    std::vector<PrecisionValue> proAt(program.prologue.nodes().size());
    std::vector<PrecisionValue> terms(static_cast<size_t>(contract.count));
    for (LongType i = 0; i < contract.count; ++i) {
      const size_t idx = static_cast<size_t>(i);
      const std::string why = precisionWalk(program.prologue, proReads, proRoot, {predVals[idx], labelVals[idx]},
                                            scalars, lossStorage, lossStorage, proAt, terms[idx]);
      if (!why.empty()) return "element " + std::to_string(i) + " prologue: " + why;
    }
    for (size_t p = 0; p < program.passes.size(); ++p) {
      const ReducePass& pass = program.passes[p];
      if (pass.monoid != ReduceMonoid::SUM || !pass.extras.empty() || pass.needsReducePosition)
        return "loss pass " + std::to_string(p) + " uses an unsupported reduction kind";
      if (pass.map.outputCount() < 1 || pass.map.outputIndex(0) < 0)
        return "loss pass " + std::to_string(p) + " has no map output";
      const int32_t mapRoot = pass.map.outputIndex(0);
      const std::vector<uint8_t> mapReads = lossGraphReads(pass.map, mapRoot);
      std::vector<PrecisionValue> mapAt(pass.map.nodes().size());
      std::vector<PrecisionValue> passTerms(static_cast<size_t>(contract.count));
      std::vector<PrecisionValue> mapIn(2 + passValues.size());
      for (size_t q = 0; q < passValues.size(); ++q) mapIn[2 + q] = passValues[q];
      for (LongType i = 0; i < contract.count; ++i) {
        const size_t idx = static_cast<size_t>(i);
        mapIn[0] = terms[idx];
        mapIn[1] = weightVals[static_cast<size_t>(weightsIdx[idx])];
        const std::string why =
            precisionWalk(pass.map, mapReads, mapRoot, mapIn, scalars, lossStorage, lossStorage, mapAt, passTerms[idx]);
        if (!why.empty()) return "element " + std::to_string(i) + " pass " + std::to_string(p) + ": " + why;
      }
      PrecisionValue folded;
      const std::string foldErr =
          lossReduceSumPrecision(pass.start, passTerms, lossStorage, "pass " + std::to_string(p), folded);
      if (!foldErr.empty()) return foldErr;
      if (pass.finalize.outputCount() > 0 && pass.finalize.outputIndex(0) >= 0) {
        const int32_t finRoot = pass.finalize.outputIndex(0);
        const std::vector<uint8_t> finReads = lossGraphReads(pass.finalize, finRoot);
        std::vector<PrecisionValue> finAt(pass.finalize.nodes().size());
        PrecisionValue finalized;
        const std::string finErr = precisionWalk(pass.finalize, finReads, finRoot, {folded}, scalars, lossStorage,
                                                 lossStorage, finAt, finalized);
        if (!finErr.empty()) return "pass " + std::to_string(p) + " finalize: " + finErr;
        folded = finalized;
      }
      passValues.push_back(folded);
    }
  }

  const auto finalizeStore = [&](const PrecisionValue& val, const std::string& where, double& outC,
                                 double& outR) -> std::string {
    return precisionFinalizeStore(val, lossStorage, outStorage, where, outC, outR);
  };

  if (outSpec.epilogue.outputCount() < 1 || outSpec.epilogue.outputIndex(0) < 0)
    return "the loss epilogue has no output";
  const int32_t epiRoot = outSpec.epilogue.outputIndex(0);
  const std::vector<uint8_t> epiReads = lossGraphReads(outSpec.epilogue, epiRoot);
  std::vector<PrecisionValue> epiAt(outSpec.epilogue.nodes().size());
  std::vector<PrecisionValue> epiIn(2 + passValues.size());
  for (size_t q = 0; q < passValues.size(); ++q) epiIn[1 + q] = passValues[q];

  if (lossOutputIsWholeTensorOnly(contract, outSpec)) {
    if (output->lengthOf() != 1)
      return "the loss scalar output holds " + std::to_string(output->lengthOf()) + " elements";
    epiIn[0] = PrecisionValue{0.0, 0.0, true};
    epiIn[1 + passValues.size()] =
        contract.weightsKind == LossWeightsShape::SCALAR ? weightVals[0] : PrecisionValue{0.0, 0.0, true};
    PrecisionValue res;
    const std::string why =
        precisionWalk(outSpec.epilogue, epiReads, epiRoot, epiIn, scalars, lossStorage, lossStorage, epiAt, res);
    if (!why.empty()) return "epilogue: " + why;
    centre.resize(1);
    radius.resize(1);
    return finalizeStore(res, "output", centre[0], radius[0]);
  }

  const LossElementProgram element = contract.row->lossReductionAuthored.build();
  if (!element.ok()) return element.error;
  const ExprGraph elemGraph = lossElementGraphFor(element, outSpec.elementKind, contract.isGrad);
  if (elemGraph.outputCount() < 1 || elemGraph.outputIndex(0) < 0) return "the loss element graph has no output";
  const int32_t elemRoot = elemGraph.outputIndex(0);
  const std::vector<uint8_t> elemReads = lossGraphReads(elemGraph, elemRoot);
  std::vector<PrecisionValue> elemAt(elemGraph.nodes().size());
  std::vector<PrecisionValue> epiVals(static_cast<size_t>(contract.count));
  for (LongType i = 0; i < contract.count; ++i) {
    const size_t idx = static_cast<size_t>(i);
    PrecisionValue elemVal;
    std::string why = precisionWalk(elemGraph, elemReads, elemRoot, {predVals[idx], labelVals[idx]}, scalars,
                                    lossStorage, lossStorage, elemAt, elemVal);
    if (!why.empty()) return "element " + std::to_string(i) + ": " + why;
    epiIn[0] = elemVal;
    epiIn[1 + passValues.size()] = weightVals[static_cast<size_t>(weightsIdx[idx])];
    why = precisionWalk(outSpec.epilogue, epiReads, epiRoot, epiIn, scalars, lossStorage, lossStorage, epiAt,
                        epiVals[idx]);
    if (!why.empty()) return "element " + std::to_string(i) + " epilogue: " + why;
  }
  if (!outSpec.sumsToWeightsShape) {
    if (output->lengthOf() != contract.count)
      return "output holds " + std::to_string(output->lengthOf()) + " elements, loss count " +
             std::to_string(contract.count);
    centre.resize(static_cast<size_t>(contract.count));
    radius.resize(static_cast<size_t>(contract.count));
    for (LongType i = 0; i < contract.count; ++i) {
      const std::string why = finalizeStore(epiVals[static_cast<size_t>(i)], "element " + std::to_string(i),
                                            centre[static_cast<size_t>(i)], radius[static_cast<size_t>(i)]);
      if (!why.empty()) return why;
    }
    return "";
  }
  const LongType weightsLen = weights->lengthOf();
  if (output->lengthOf() != weightsLen)
    return "dLdw output holds " + std::to_string(output->lengthOf()) + " elements, weights " + std::to_string(weightsLen);
  std::vector<std::vector<PrecisionValue>> buckets(static_cast<size_t>(weightsLen));
  for (LongType i = 0; i < contract.count; ++i)
    buckets[static_cast<size_t>(weightsIdx[static_cast<size_t>(i)])].push_back(epiVals[static_cast<size_t>(i)]);
  centre.resize(static_cast<size_t>(weightsLen));
  radius.resize(static_cast<size_t>(weightsLen));
  for (LongType w = 0; w < weightsLen; ++w) {
    PrecisionValue summed;
    std::string why = lossReduceSumPrecision(0.0, buckets[static_cast<size_t>(w)], lossStorage,
                                             "weights segment " + std::to_string(w), summed);
    if (!why.empty()) return why;
    why = finalizeStore(summed, "weights segment " + std::to_string(w), centre[static_cast<size_t>(w)],
                        radius[static_cast<size_t>(w)]);
    if (!why.empty()) return why;
  }
  return "";
}

std::string precisionEnvelopeOfNorm(const SlotDescriptor& slot, const EagerInvocation& call, int outputIndex,
                                    std::vector<double>& centre, std::vector<double>& radius) {
  const NormContract contract = describeNormContract(slot);
  if (!contract.supported()) return contract.reason;
  if (contract.row == nullptr) return "the norm contract names no KernelSpec row";
  const NormProgram program = normProgramOf(*contract.row, static_cast<int>(contract.params.size()));
  if (!program.ok()) return program.error;
  if (program.windowed || program.hasRowFolds() || program.hasGather() || program.positionInput)
    return "the norm program uses windowing, row folds, gather or position inputs, which this walk does not address";
  const DataType compute = contract.accumulatorType;
  const DataType outStorage = contract.outputType;
  if (!DataTypeUtils::isR(compute) || !(precisionUnit(compute) > 0.0))
    return "norm compute type " + DataTypeUtils::asString(compute) + " has no unit roundoff";
  if (!DataTypeUtils::isR(outStorage) || !(precisionUnit(outStorage) > 0.0))
    return "norm output storage " + DataTypeUtils::asString(outStorage) + " has no unit roundoff";
  if (contract.dataSrc < 0 || static_cast<size_t>(contract.dataSrc) >= call.inputs.size() ||
      call.inputs[static_cast<size_t>(contract.dataSrc)] == nullptr)
    return "the norm contract names an unbound data input";
  NDArray* dataArr = call.inputs[static_cast<size_t>(contract.dataSrc)];
  NDArray* output = call.outputs[static_cast<size_t>(outputIndex)];
  LongType total = 1;
  for (const LongType d : contract.inputShape) total *= std::max<LongType>(d, 0);
  if (dataArr->lengthOf() != total)
    return "data operand holds " + std::to_string(dataArr->lengthOf()) + " elements, contract expects " +
           std::to_string(total);
  if (contract.count <= 0 && total > 0) return "the norm contract slice count is non-positive";

  const size_t numParams = contract.params.size();
  std::vector<std::vector<PrecisionValue>> paramVals(numParams);
  std::vector<std::vector<LongType>> paramIdx(numParams);
  const size_t rank = contract.inputShape.size();
  for (size_t k = 0; k < numParams; ++k) {
    const NormParam& p = contract.params[k];
    if (p.src < 0 || static_cast<size_t>(p.src) >= call.inputs.size() || call.inputs[static_cast<size_t>(p.src)] == nullptr)
      return "the norm contract names an unbound parameter " + std::to_string(k);
    NDArray* pArr = call.inputs[static_cast<size_t>(p.src)];
    const std::vector<LongType> aligned = normParamAligned(contract, static_cast<int>(k));
    if (aligned.size() != rank) return "parameter " + std::to_string(k) + " alignment rank differs from input";
    LongType alignedLen = 1;
    for (const LongType d : aligned) alignedLen *= std::max<LongType>(d, 0);
    if (pArr->lengthOf() != alignedLen)
      return "parameter " + std::to_string(k) + " holds " + std::to_string(pArr->lengthOf()) +
             " elements, alignment expects " + std::to_string(alignedLen);
    paramVals[k].resize(static_cast<size_t>(alignedLen));
    const DataType bodyType = contract.paramType(k);
    for (LongType j = 0; j < alignedLen; ++j) {
      const std::string err = precisionInputValue(
          pArr->e<double>(j), pArr->dataType(), bodyType, false, false, DataType::UNKNOWN, compute,
          "param " + std::to_string(k), paramVals[k][static_cast<size_t>(j)]);
      if (!err.empty()) return err;
    }
    paramIdx[k].assign(static_cast<size_t>(total), 0);
  }

  std::vector<uint8_t> isNormAxis(rank, 0);
  for (const int axis : contract.axes) {
    if (axis < 0 || static_cast<size_t>(axis) >= rank) return "norm axis out of bounds";
    isNormAxis[static_cast<size_t>(axis)] = 1;
  }
  const LongType numSlices = total == 0 ? 0 : total / contract.count;
  if (numSlices * contract.count != total) return "norm slice count does not divide total element count";
  std::vector<LongType> sliceOfElem(static_cast<size_t>(total), 0);
  std::vector<std::vector<LongType>> sliceElements(static_cast<size_t>(numSlices));
  for (LongType slice = 0; slice < numSlices; ++slice)
    sliceElements[static_cast<size_t>(slice)].reserve(static_cast<size_t>(contract.count));
  std::vector<std::vector<LongType>> alignedParams(numParams);
  for (size_t k = 0; k < numParams; ++k) alignedParams[k] = normParamAligned(contract, static_cast<int>(k));
  std::vector<LongType> coord(rank, 0);
  for (LongType idx = 0; idx < total; ++idx) {
    LongType rest = idx;
    for (size_t a = rank; a-- > 0;) {
      const LongType ext = std::max<LongType>(contract.inputShape[a], 1);
      coord[a] = rest % ext;
      rest /= ext;
    }
    LongType slice = 0;
    for (size_t a = 0; a < rank; ++a) {
      if (!isNormAxis[a]) slice = slice * std::max<LongType>(contract.inputShape[a], 1) + coord[a];
    }
    sliceOfElem[static_cast<size_t>(idx)] = slice;
    sliceElements[static_cast<size_t>(slice)].push_back(idx);
    for (size_t k = 0; k < numParams; ++k) {
      LongType offset = 0;
      for (size_t a = 0; a < rank; ++a) {
        const LongType dim = alignedParams[k][a];
        offset = offset * std::max<LongType>(dim, 1) + (dim <= 1 ? 0 : coord[a]);
      }
      paramIdx[k][static_cast<size_t>(idx)] = offset;
    }
  }

  std::vector<PrecisionValue> dataVals(static_cast<size_t>(total));
  const DataType dataBodyType = contract.dataType();
  for (LongType i = 0; i < total; ++i) {
    const std::string err =
        precisionInputValue(dataArr->e<double>(i), dataArr->dataType(), dataBodyType, false, false,
                            DataType::UNKNOWN, compute, "data input", dataVals[static_cast<size_t>(i)]);
    if (!err.empty()) return err;
  }

  const DataType scalarStorage = precisionNarrower(outStorage, compute) ? outStorage : compute;
  std::vector<PrecisionValue> scalars;
  scalars.reserve(contract.scalars.size());
  for (const double s : contract.scalars) {
    PrecisionValue sv;
    if (!precisionArgument(s, scalarStorage, false, sv))
      return "norm scalar is held in " + DataTypeUtils::asString(scalarStorage) + ", which has no unit roundoff";
    scalars.push_back(sv);
  }
  PrecisionValue countVal;
  if (!precisionArgument(static_cast<double>(contract.count), compute, false, countVal))
    return "norm count overflows compute type";

  std::vector<PrecisionValue> elements;
  if (program.hasPrologue()) {
    if (program.prologue.outputCount() < 1 || program.prologue.outputIndex(0) < 0)
      return "the norm prologue has no output";
    const int32_t proRoot = program.prologue.outputIndex(0);
    const std::vector<uint8_t> proReads = lossGraphReads(program.prologue, proRoot);
    std::vector<PrecisionValue> proAt(program.prologue.nodes().size());
    std::vector<PrecisionValue> proIn(1 + numParams);
    elements.resize(static_cast<size_t>(total));
    for (LongType i = 0; i < total; ++i) {
      const size_t idx = static_cast<size_t>(i);
      proIn[0] = dataVals[idx];
      for (size_t k = 0; k < numParams; ++k) proIn[1 + k] = paramVals[k][static_cast<size_t>(paramIdx[k][idx])];
      const std::string why =
          precisionWalk(program.prologue, proReads, proRoot, proIn, scalars, compute, outStorage, proAt, elements[idx]);
      if (!why.empty()) return "element " + std::to_string(i) + " prologue: " + why;
    }
  } else {
    elements = std::move(dataVals);
  }

  if (program.streams < 1 || static_cast<size_t>(program.streams - 1) > numParams)
    return "norm pass stream count exceeds bound parameters";
  const size_t P = program.passes.size();
  std::vector<std::vector<PrecisionValue>> passValues(P, std::vector<PrecisionValue>(static_cast<size_t>(numSlices)));
  for (size_t p = 0; p < P; ++p) {
    const ReducePass& pass = program.passes[p];
    if (pass.monoid != ReduceMonoid::SUM || !pass.extras.empty() || pass.needsReducePosition)
      return "norm pass " + std::to_string(p) + " uses an unsupported reduction kind";
    if (pass.map.outputCount() < 1 || pass.map.outputIndex(0) < 0)
      return "norm pass " + std::to_string(p) + " has no map output";
    const int32_t mapRoot = pass.map.outputIndex(0);
    const std::vector<uint8_t> mapReads = lossGraphReads(pass.map, mapRoot);
    std::vector<PrecisionValue> mapAt(pass.map.nodes().size());
    std::vector<PrecisionValue> mapIn(static_cast<size_t>(program.streams) + p);
    std::vector<PrecisionValue> mapped(static_cast<size_t>(total));
    for (LongType i = 0; i < total; ++i) {
      const size_t idx = static_cast<size_t>(i);
      const size_t slice = static_cast<size_t>(sliceOfElem[idx]);
      mapIn[0] = elements[idx];
      for (int s = 1; s < program.streams; ++s) {
        const size_t k = static_cast<size_t>(s - 1);
        mapIn[static_cast<size_t>(s)] = paramVals[k][static_cast<size_t>(paramIdx[k][idx])];
      }
      for (size_t q = 0; q < p; ++q) mapIn[static_cast<size_t>(program.streams) + q] = passValues[q][slice];
      const std::string why =
          precisionWalk(pass.map, mapReads, mapRoot, mapIn, scalars, compute, outStorage, mapAt, mapped[idx]);
      if (!why.empty()) return "element " + std::to_string(i) + " pass " + std::to_string(p) + ": " + why;
    }
    const bool hasFinalize = !pass.finalize.empty() && pass.finalize.outputCount() > 0 && pass.finalize.outputIndex(0) >= 0;
    const int32_t finRoot = hasFinalize ? pass.finalize.outputIndex(0) : -1;
    const std::vector<uint8_t> finReads = hasFinalize ? lossGraphReads(pass.finalize, finRoot) : std::vector<uint8_t>{};
    std::vector<PrecisionValue> finAt(hasFinalize ? pass.finalize.nodes().size() : 0);
    std::vector<PrecisionValue> finIn(2 + p);
    std::vector<PrecisionValue> sliceTerms(static_cast<size_t>(contract.count));
    for (LongType slice = 0; slice < numSlices; ++slice) {
      const std::vector<LongType>& elems = sliceElements[static_cast<size_t>(slice)];
      for (size_t t = 0; t < elems.size(); ++t) sliceTerms[t] = mapped[static_cast<size_t>(elems[t])];
      PrecisionValue folded;
      const std::string foldErr = lossReduceSumPrecision(pass.start, sliceTerms, compute,
                                                         "norm slice " + std::to_string(slice), folded);
      if (!foldErr.empty()) return foldErr;
      if (hasFinalize) {
        finIn[0] = folded;
        finIn[1] = countVal;
        for (size_t q = 0; q < p; ++q) finIn[2 + q] = passValues[q][static_cast<size_t>(slice)];
        PrecisionValue finalized;
        const std::string finErr =
            precisionWalk(pass.finalize, finReads, finRoot, finIn, scalars, compute, outStorage, finAt, finalized);
        if (!finErr.empty()) return "norm slice " + std::to_string(slice) + " finalize: " + finErr;
        folded = finalized;
      }
      passValues[p][static_cast<size_t>(slice)] = folded;
    }
  }

  std::vector<PrecisionValue> epiIn(1 + P + numParams);
  if (outputIndex == 0) {
    if (!contract.outputShape.empty()) return "the norm output has a non-input shape";
    if (output->lengthOf() != total)
      return "output holds " + std::to_string(output->lengthOf()) + " elements, norm expects " + std::to_string(total);
    if (program.epilogue.outputCount() < 1 || program.epilogue.outputIndex(0) < 0)
      return "the norm epilogue has no output";
    const int32_t epiRoot = program.epilogue.outputIndex(0);
    const std::vector<uint8_t> epiReads = lossGraphReads(program.epilogue, epiRoot);
    std::vector<PrecisionValue> epiAt(program.epilogue.nodes().size());
    centre.resize(static_cast<size_t>(total));
    radius.resize(static_cast<size_t>(total));
    for (LongType i = 0; i < total; ++i) {
      const size_t idx = static_cast<size_t>(i);
      const size_t slice = static_cast<size_t>(sliceOfElem[idx]);
      epiIn[0] = elements[idx];
      for (size_t q = 0; q < P; ++q) epiIn[1 + q] = passValues[q][slice];
      for (size_t k = 0; k < numParams; ++k) epiIn[1 + P + k] = paramVals[k][static_cast<size_t>(paramIdx[k][idx])];
      PrecisionValue res;
      const std::string why =
          precisionWalk(program.epilogue, epiReads, epiRoot, epiIn, scalars, compute, outStorage, epiAt, res);
      if (!why.empty()) return "element " + std::to_string(i) + " epilogue: " + why;
      const std::string storeErr =
          precisionFinalizeStore(res, compute, outStorage, "element " + std::to_string(i), centre[idx], radius[idx]);
      if (!storeErr.empty()) return storeErr;
    }
    return "";
  }

  if (contract.hiddenSlot >= 0) return "the norm hidden output has no precision walk";
  const size_t pOutIdx = static_cast<size_t>(outputIndex - 1);
  if (pOutIdx >= program.paramOutputs.size() || pOutIdx >= contract.paramOutputTypes.size())
    return "norm parameter output " + std::to_string(outputIndex) + " is absent";
  const NormParamOutput& pOut = program.paramOutputs[pOutIdx];
  if (pOut.like < 0 || static_cast<size_t>(pOut.like) >= numParams)
    return "norm parameter output references an invalid parameter";
  const DataType pOutStorage = contract.paramOutputTypes[pOutIdx];
  if (!DataTypeUtils::isR(pOutStorage) || !(precisionUnit(pOutStorage) > 0.0))
    return "norm parameter output storage " + DataTypeUtils::asString(pOutStorage) + " has no unit roundoff";
  if (pOut.term.outputCount() < 1 || pOut.term.outputIndex(0) < 0)
    return "norm parameter output has no term expression";
  const LongType pLen = static_cast<LongType>(paramVals[static_cast<size_t>(pOut.like)].size());
  if (output->lengthOf() != pLen)
    return "param output holds " + std::to_string(output->lengthOf()) + " elements, expected " + std::to_string(pLen);

  const int32_t termRoot = pOut.term.outputIndex(0);
  const std::vector<uint8_t> termReads = lossGraphReads(pOut.term, termRoot);
  std::vector<PrecisionValue> termAt(pOut.term.nodes().size());
  centre.resize(static_cast<size_t>(pLen));
  radius.resize(static_cast<size_t>(pLen));
  const auto evalTerm = [&](LongType i, PrecisionValue& termVal) -> std::string {
    const size_t idx = static_cast<size_t>(i);
    const size_t slice = static_cast<size_t>(sliceOfElem[idx]);
    epiIn[0] = elements[idx];
    for (size_t q = 0; q < P; ++q) epiIn[1 + q] = passValues[q][slice];
    for (size_t k = 0; k < numParams; ++k) epiIn[1 + P + k] = paramVals[k][static_cast<size_t>(paramIdx[k][idx])];
    return precisionWalk(pOut.term, termReads, termRoot, epiIn, scalars, compute, outStorage, termAt, termVal);
  };

  if (pOut.perSlice) {
    std::vector<uint8_t> seen(static_cast<size_t>(pLen), 0);
    for (LongType i = 0; i < total; ++i) {
      const size_t j = static_cast<size_t>(paramIdx[static_cast<size_t>(pOut.like)][static_cast<size_t>(i)]);
      if (seen[j]) continue;
      seen[j] = 1;
      PrecisionValue termVal;
      const std::string why = evalTerm(i, termVal);
      if (!why.empty()) return "param element " + std::to_string(j) + ": " + why;
      const std::string storeErr =
          precisionFinalizeStore(termVal, compute, pOutStorage, "param element " + std::to_string(j),
                                 centre[j], radius[j]);
      if (!storeErr.empty()) return storeErr;
    }
    return "";
  }

  std::vector<std::vector<PrecisionValue>> buckets(static_cast<size_t>(pLen));
  for (LongType i = 0; i < total; ++i) {
    PrecisionValue termVal;
    const std::string why = evalTerm(i, termVal);
    if (!why.empty()) return "element " + std::to_string(i) + " param term: " + why;
    buckets[static_cast<size_t>(paramIdx[static_cast<size_t>(pOut.like)][static_cast<size_t>(i)])].push_back(termVal);
  }
  for (LongType j = 0; j < pLen; ++j) {
    const size_t ju = static_cast<size_t>(j);
    PrecisionValue summed;
    if (pOut.direct) {
      if (buckets[ju].size() != 1) return "direct param output element expects 1 term";
      summed = buckets[ju][0];
    } else {
      const std::string sumErr =
          lossReduceSumPrecision(0.0, buckets[ju], compute, "param segment " + std::to_string(j), summed);
      if (!sumErr.empty()) return sumErr;
    }
    const std::string storeErr =
        precisionFinalizeStore(summed, compute, pOutStorage, "param element " + std::to_string(j),
                               centre[ju], radius[ju]);
    if (!storeErr.empty()) return storeErr;
  }
  return "";
}

// Precision envelope of an optimizer updater row (OptimizerUpdaterTemplates.h).
std::string precisionEnvelopeOfOptimizerUpdater(const KernelSpec& row, const SlotDescriptor& descriptor,
                                                const EagerInvocation& call, int outputIndex,
                                                std::vector<double>& centre, std::vector<double>& radius) {
  const OptimizerUpdaterContract contract = describeOptimizerUpdater(row.updaterKind);
  if (!contract.ok()) return "the row states no optimizer updater contract";
  if (outputIndex < 0 || outputIndex >= contract.operands ||
      static_cast<size_t>(outputIndex) >= call.outputs.size() || call.outputs[static_cast<size_t>(outputIndex)] == nullptr)
    return "the optimizer updater has no output " + std::to_string(outputIndex);
  if (static_cast<int>(call.inputs.size()) < contract.operands)
    return "the optimizer updater received fewer role inputs than declared";
  NDArray* output = call.outputs[static_cast<size_t>(outputIndex)];
  const DataType storage = output->dataType();
  if (!optimizerUpdaterStorageType(storage) || !(precisionUnit(storage) > 0.0))
    return "the optimizer updater storage " + DataTypeUtils::asString(storage) + " has no precision envelope";
  const DataType compute = optimizerUpdaterComputeType(storage);
  const bool tensorHypers = static_cast<int>(call.inputs.size()) >= contract.operands + contract.tArgs;
  std::vector<DataType> hyperTypes;
  if (tensorHypers) {
    hyperTypes.reserve(static_cast<size_t>(contract.tArgs));
    for (int k = 0; k < contract.tArgs; ++k) {
      NDArray* h = call.inputs[static_cast<size_t>(contract.operands + k)];
      if (h == nullptr || h->lengthOf() < 1) return "optimizer updater tensor hyperparameter is null or empty";
      hyperTypes.push_back(h->dataType());
    }
  } else if (static_cast<int>(descriptor.tArgs.size()) < contract.tArgs) {
    return "optimizer updater missing tArgs hyperparameters";
  }
  const int iteration = descriptor.iArgs.empty() ? 0 : static_cast<int>(descriptor.iArgs[0]);
  const OptimizerUpdaterGraph program =
      optimizerUpdaterGraphOf(row.updaterKind, storage, hyperTypes, iteration);
  if (!program.ok()) return program.error;
  if (outputIndex >= program.graph.outputCount())
    return "optimizer updater graph has no output " + std::to_string(outputIndex);
  const int32_t root = program.graph.outputIndex(outputIndex);
  const std::vector<ExprNode>& nodes = program.graph.nodes();
  if (root < 0 || static_cast<size_t>(root) >= nodes.size()) return "optimizer updater output node is unset";

  std::vector<PrecisionValue> scalars;
  if (!tensorHypers) {
    OptimizerUpdaterCoefficients storedCoeffs, exactCoeffs;
    if (!computeOptimizerUpdaterCoefficients(row.updaterKind, storage, descriptor.tArgs.data(), iteration,
                                             storedCoeffs) ||
        !computeOptimizerUpdaterCoefficients(row.updaterKind, DataType::DOUBLE, descriptor.tArgs.data(),
                                             iteration, exactCoeffs) ||
        storedCoeffs.count != exactCoeffs.count)
      return "failed to compute optimizer updater coefficients";
    scalars.resize(static_cast<size_t>(storedCoeffs.count));
    for (int k = 0; k < storedCoeffs.count; ++k) {
      const double exactVal = exactCoeffs.values[k];
      const double storedVal = storedCoeffs.values[k];
      if (!std::isfinite(exactVal) || !std::isfinite(storedVal)) {
        scalars[static_cast<size_t>(k)] = PrecisionValue{exactVal, 0.0, exactVal == storedVal};
      } else {
        const double gap = std::fabs(exactVal - storedVal);
        const double extra = storage == DataType::DOUBLE
                                 ? 0.0
                                 : (2.0 * precisionUnit(storage) * std::fabs(exactVal) + envelopeSubnormal(storage));
        scalars[static_cast<size_t>(k)] = PrecisionValue{exactVal, gap + extra, gap == 0.0 && extra == 0.0};
      }
    }
  }

  const LongType count = output->lengthOf();
  for (int r = 0; r < contract.operands; ++r) {
    if (call.inputs[static_cast<size_t>(r)] == nullptr || call.inputs[static_cast<size_t>(r)]->lengthOf() != count)
      return "optimizer updater role input " + std::to_string(r) + " does not match output length";
  }
  const std::vector<uint8_t> walked = lossGraphReads(program.graph, root);
  std::vector<PrecisionValue> inputs(static_cast<size_t>(program.inputs));
  if (tensorHypers) {
    for (int k = 0; k < contract.tArgs; ++k) {
      NDArray* h = call.inputs[static_cast<size_t>(contract.operands + k)];
      const std::string err = precisionInputValue(
          h->e<double>(0), h->dataType(), h->dataType(), false, false, storage, compute,
          "hyperparameter " + std::to_string(k), inputs[static_cast<size_t>(contract.operands + k)]);
      if (!err.empty()) return err;
    }
  }
  std::vector<PrecisionValue> at(nodes.size());
  centre.assign(static_cast<size_t>(count), 0.0);
  radius.assign(static_cast<size_t>(count), 0.0);
  for (LongType element = 0; element < count; ++element) {
    for (int r = 0; r < contract.operands; ++r) {
      NDArray* in = call.inputs[static_cast<size_t>(r)];
      const std::string err = precisionInputValue(
          in->e<double>(element), in->dataType(), in->dataType(), false, false, storage, compute,
          "element " + std::to_string(element) + ": role " + std::to_string(r), inputs[static_cast<size_t>(r)]);
      if (!err.empty()) return err;
    }
    PrecisionValue result;
    const std::string why =
        precisionWalk(program.graph, walked, root, inputs, scalars, compute, storage, at, result, nullptr);
    if (!why.empty()) return "element " + std::to_string(element) + ": " + why;
    const std::string storeErr =
        precisionFinalizeStore(result, compute, storage, "element " + std::to_string(element),
                               centre[static_cast<size_t>(element)], radius[static_cast<size_t>(element)]);
    if (!storeErr.empty()) return storeErr;
  }
  return "";
}

}  // namespace

// Declared in ReferenceLaneHarness.h: the ladder's entry (NativeOpsDsp.h's evaluateOpPrecisionEnvelopeOnReferenceLane).
std::string precisionEnvelopeOfEagerCall(const EagerInvocation& call, int outputIndex, double* centre, double* radius,
                                         int* centreIsNativeWalk, int64_t length) {
  if (centre == nullptr || radius == nullptr || centreIsNativeWalk == nullptr)
    THROW_EXCEPTION("precisionEnvelopeOfEagerCall: no centre, radius or centre-kind buffer was supplied");
  if (outputIndex < 0 || static_cast<size_t>(outputIndex) >= call.outputs.size() ||
      call.outputs[static_cast<size_t>(outputIndex)] == nullptr)
    THROW_EXCEPTION("precisionEnvelopeOfEagerCall: outputIndex names no output of the call");
  NDArray* output = call.outputs[static_cast<size_t>(outputIndex)];
  if (length != output->lengthOf())
    THROW_EXCEPTION((std::string("precisionEnvelopeOfEagerCall: the buffers hold ") + std::to_string(length) +
                     " element(s), the output holds " + std::to_string(output->lengthOf()))
                        .c_str());
  const KernelSpec* row = eagerRow(call);
  if (row == nullptr) return precisionEnvelopeDeclines(row, outputIndex, "the call resolves to no registered KernelSpec row");
  if (!DataTypeUtils::isR(output->dataType()))
    return precisionEnvelopeDeclines(row, outputIndex, "the output is not floating point");
  const SlotDescriptor descriptor = describeEager(referenceLaneDevice(), call);
  std::vector<double> centres;
  std::vector<double> radii;
  const char* path = "body";
  bool nativeWalk = false;
  if (selectedRowGraphFor(*row, descriptor) != nullptr) {
    path = "rowgraph";
    nativeWalk = true;
    const std::string rejected = compositeEnvelopeOfCall(*row, descriptor, call.inputs, call.outputs,
                                                         TranscendentalEvaluator::EXACT, outputIndex, centres, radii);
    if (!rejected.empty()) return precisionEnvelopeDeclines(row, outputIndex, "the RowGraph walk: " + rejected);
  } else if (row->hasBody || row->colorSpaceExpansion != ColorSpaceExpansion::NONE) {
    const std::string declined = precisionEnvelopeOfMap(dispatchSlot(descriptor), call, outputIndex, centres, radii);
    if (!declined.empty()) return precisionEnvelopeDeclines(row, outputIndex, declined);
  } else if (row->lossReductionAuthored.present()) {
    path = "loss";
    const std::string declined =
        precisionEnvelopeOfLossReduction(descriptor, call, outputIndex, centres, radii);
    if (!declined.empty()) return precisionEnvelopeDeclines(row, outputIndex, declined);
  } else if (row->normExpansion != NormExpansion::NONE || row->normAuthored.present()) {
    path = "norm";
    const std::string declined = precisionEnvelopeOfNorm(descriptor, call, outputIndex, centres, radii);
    if (!declined.empty()) return precisionEnvelopeDeclines(row, outputIndex, declined);
  } else if (row->updaterKind != OptimizerUpdaterKind::NONE) {
    path = "optimizer_updater";
    const std::string declined =
        precisionEnvelopeOfOptimizerUpdater(*row, descriptor, call, outputIndex, centres, radii);
    if (!declined.empty()) return precisionEnvelopeDeclines(row, outputIndex, declined);
  } else {
    // Ruling af3fc72d (iii): a bodyless row stays on the ladder's own comparison, named here.
    return precisionEnvelopeDeclines(row, outputIndex,
                                     "the row has no expression body and no RowGraph: no program to propagate");
  }
  if (static_cast<int64_t>(centres.size()) != length || radii.size() != centres.size())
    return "CONTRACT_VIOLATION:the precision envelope holds " + std::to_string(centres.size()) +
           " element(s), the output " + std::to_string(length);
  double widest = 0.0;
  for (const double r : radii) widest = std::max(widest, std::fabs(r));
  DSP_DIAG(VERIFY, "PRECISION_ENVELOPE evaluates: row=%s output=%d path=%s elements=%lld maxRadius=%.9g",
           row->name.c_str(), outputIndex, path, static_cast<long long>(length), widest);
  std::copy(centres.begin(), centres.end(), centre);
  std::copy(radii.begin(), radii.end(), radius);
  *centreIsNativeWalk = nativeWalk ? 1 : 0;
  return "";
}

namespace {

// A row whose body reaches a leaf of the one declared transcendental class (the delegate reading of
// declaredApproximateLeaves): the only other work whose vendor evaluation may sit a declared bound from native.
bool rowReachesDeclaredLeaf(const KernelSpec& row) {
  return row.hasBody && !declaredApproximateLeaves(row.body, nullptr).empty();
}

struct SweepVerdict {
  std::string verdict;
  std::string detail;
  // What the helper's admission resolved in the run with its engine enabled (derived-delegation
  // helpers only; a hand-written PLATFORM_CHECK resolves nothing).
  DelegationResolution resolution;
};

// The first element at which two same-shaped values differ (or differ in value class), printed
// with both sides.
std::string firstDifference(size_t output, const RefValue& native, const RefValue& vendor, bool classOnly) {
  for (size_t i = 0; i < native.bits.size(); ++i) {
    if (elementsEqual(native.type, native.bits[i], vendor.bits[i])) continue;
    if (classOnly) {
      const double x = refDecodeFloat(native.bits[i], native.type);
      const double y = refDecodeFloat(vendor.bits[i], vendor.type);
      if (std::isfinite(x) && std::isfinite(y) && x != 0.0 && y != 0.0) continue;
    }
    return "output " + std::to_string(output) + " element " + std::to_string(i) + ": native " +
           refElementText(native, i) + ", helper " + refElementText(vendor, i);
  }
  return "";
}

// The same call evaluated by native with every floating operand and result widened to DOUBLE:
// `wideOutputs` receives one array per output, owned by `store`. False, with `why`, when no such
// evaluation exists: an output is DOUBLE already, or native does not run the widened call.
bool evaluateInDouble(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                      const std::vector<NDArray*>& nativeOutputs, GraphReplayStore& store,
                      std::vector<NDArray*>& wideOutputs, std::string& why) {
  std::vector<NDArray*> wideInputs;
  for (NDArray* input : inputs) {
    if (input == nullptr || !DataTypeUtils::isR(input->dataType()) || input->dataType() == DataType::DOUBLE) {
      wideInputs.push_back(input);
      continue;
    }
    NDArray* widened = input->cast(DataType::DOUBLE);
    store.arrays.push_back(widened);
    wideInputs.push_back(widened);
  }
  wideOutputs.clear();
  for (NDArray* output : nativeOutputs) {
    const DataType type = output->dataType();
    if (type == DataType::DOUBLE) {
      why = "an output is DOUBLE";
      return false;
    }
    wideOutputs.push_back(allocateLike(output, DataTypeUtils::isR(type) ? DataType::DOUBLE : type, store));
  }
  std::string error;
  if (!runSampleWith(instance, wideInputs, wideOutputs, /*helpersAllowed=*/false, nullptr, error)) {
    why = "native does not run the call in DOUBLE: " + oneLine(error);
    return false;
  }
  return true;
}

// The number of terms a fold in this call can sum into one output element, never fewer: the element count of its
// largest numeric operand. The terms one output element sums are products of distinct elements of each operand, so
// there are at most as many as the largest operand has. The worst-case envelope grows with the term count, so a
// count that is too large only makes the ceiling a declared figure is clamped to more generous, never unsound.
LongType contractionTermBound(const std::vector<NDArray*>& inputs) {
  LongType terms = 1;
  for (NDArray* input : inputs) {
    if (input == nullptr || DataTypeUtils::isS(input->dataType()) || DataTypeUtils::isB(input->dataType())) continue;
    terms = std::max(terms, input->lengthOf());
  }
  return terms;
}

// The magnitude M of ContractionUlpBounds.h at every output element of the call: the sum of the absolute values of
// the products it folds and of every addend it rounds separately. It is the call itself, run by native in DOUBLE over
// the absolute value of each operand, so it carries the call's own shapes, strides, padding, grouping and epilogue
// and never a second description of them. A floating operand is widened to DOUBLE; so is an integer operand that
// holds a negative element (the magnitude of a signed type's minimum is not a value of that type). Every other
// operand is passed as it is: an integer operand with no negative element is its own magnitude, and the literal
// extents of a row's own structural operand (KernelSpec::literalIntInputs) and a selector (rowSelectorInputs: an
// index that chooses which elements take part, whose absolute value would choose others and whose DOUBLE form is no
// index) are terms of no product.
// `magnitudes` receives one array per output, DOUBLE for a floating output, owned by `store`; a negative alpha flips
// the sign of a magnitude and not its size, so a reader takes absolute values. False, with `why`, when native does not
// run the call over the widened operands.
bool evaluateContractionMagnitude(const KernelSpec& row, const RowSampleInstance& instance,
                                  const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& nativeOutputs,
                                  GraphReplayStore& store, std::vector<NDArray*>& magnitudes, std::string& why) {
  std::vector<NDArray*> absolute;
  const std::vector<int> selectors = rowSelectorInputs(row);
  try {
    for (size_t i = 0; i < inputs.size(); ++i) {
      NDArray* input = inputs[i];
      bool structural = std::find(selectors.begin(), selectors.end(), static_cast<int>(i)) != selectors.end();
      for (const LiteralIntInputSpec& literal : row.literalIntInputs)
        structural = structural || static_cast<size_t>(literal.operandIndex) == i;
      const bool floating = input != nullptr && DataTypeUtils::isR(input->dataType());
      const bool integer = input != nullptr && elementTypeInfo(input->dataType()).isInteger();
      if (structural || (!floating && !integer)) {
        absolute.push_back(input);
        continue;
      }
      bool widen = floating;
      for (LongType at = 0; !widen && at < input->lengthOf(); ++at) widen = input->e<double>(at) < 0.0;
      if (!widen) {
        absolute.push_back(input);
        continue;
      }
      NDArray* widened = input->cast(DataType::DOUBLE);
      store.arrays.push_back(widened);
      for (LongType at = 0; at < widened->lengthOf(); ++at) {
        const double value = widened->e<double>(at);
        if (value < 0.0) writeDoubleElement(widened, at, -value);
      }
      absolute.push_back(widened);
    }
  } catch (const std::exception& error) {
    why = "an operand has no DOUBLE magnitude: " + oneLine(error.what());
    return false;
  }
  magnitudes.clear();
  for (NDArray* output : nativeOutputs)
    magnitudes.push_back(
        allocateLike(output, DataTypeUtils::isR(output->dataType()) ? DataType::DOUBLE : output->dataType(), store));
  std::string error;
  if (!runSampleWith(instance, absolute, magnitudes, /*helpersAllowed=*/false, nullptr, error)) {
    why = "native does not run the call over the absolute values of its operands in DOUBLE: " + oneLine(error);
    return false;
  }
  return true;
}

// The verdict of a vendor-ordered contraction whose helper wrote values native did not, in floating outputs whose
// differing elements are finite and nonzero on both sides (every other difference is decided by the caller).
//
// ADR-0184, decision 5: an eager helper is a vendor primitive (ContractionUlpBounds.h ContractionOrder::VENDOR), so it
// and native never both fold in the framework's order and neither owes the other its bits. Every differing element is
// held to the residual the helper's registrant declares, capped by the worst-case envelope contractionCeilingUlp(dtype,
// K) of a fold of contractionTermBound() terms (ContractionUlpBounds.h contractionHelperBoundUlp; the envelope alone
// where the registrant is UNMEASURED on this artifact), in units of the output dtype's unit in the last place times
// the call's magnitude M (evaluateContractionMagnitude).
SweepVerdict contractionVerdict(const KernelSpec& row, const std::string& engineName, const RowSampleInstance& instance,
                                const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& nativeOutputs,
                                const std::vector<RefValue>& native, const std::vector<RefValue>& vendor,
                                const std::string& apartText) {
  GraphReplayStore store;
  std::vector<NDArray*> magnitudes;
  std::string why;
  if (!evaluateContractionMagnitude(row, instance, inputs, nativeOutputs, store, magnitudes, why))
    return {"MISMATCH", "no magnitude of the call to hold the contraction envelope to (" + why + "); " + apartText};
  const LongType terms = contractionTermBound(inputs);
  // The declared bound of every floating output dtype the comparison below reaches, resolved before any element is
  // read: a helper engine with no declared residual is a registration defect, reported as such.
  std::vector<double> bounds(native.size(), 0.0);
  std::vector<double> units(native.size(), 0.0);
  for (size_t k = 0; k < native.size(); ++k) {
    if (refIsIntegralType(native[k].type) || bitsEqual(native[k], vendor[k])) continue;
    const DataType type = native[k].type;
    if (type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2) {
      const double unit = std::ldexp(1.0, -elementTypeInfo(type).mantissaBits);
      const double u = unit / 2.0;
      const double acc = std::ldexp(1.0, -24);
      const double kd = static_cast<double>(terms);
      units[k] = unit;
      bounds[k] = kd * acc >= 1.0 ? std::numeric_limits<double>::infinity()
                                  : (2.0 * (kd * acc / (1.0 - kd * acc)) + 4.0 * u) / unit;
      continue;
    }
    units[k] = contractionUlpUnit(type);
    try {
      bounds[k] = contractionHelperBoundUlp(engineName, type, static_cast<double>(terms));
    } catch (const std::exception& e) {
      return {"MISMATCH", "no declared contraction bound for engine '" + engineName + "': " + oneLine(e.what()) +
                              "; " + apartText};
    }
  }
  double observed = 0.0;
  bool violated = false;
  double worstViolation = 0.0;
  std::string violation;
  for (size_t k = 0; k < native.size(); ++k) {
    if (refIsIntegralType(native[k].type) || bitsEqual(native[k], vendor[k])) continue;
    const DataType type = native[k].type;
    const double unit = units[k];
    const double envelope = bounds[k];
    for (size_t i = 0; i < native[k].bits.size(); ++i) {
      if (elementsEqual(type, native[k].bits[i], vendor[k].bits[i])) continue;
      const double magnitude = std::fabs(magnitudes[k]->e<double>(static_cast<LongType>(i)));
      const double distance = std::fabs(refDecodeFloat(native[k].bits[i], type) - refDecodeFloat(vendor[k].bits[i], type));
      // Infinite where the call's magnitude is zero or not a finite number: no envelope bounds a distance from a
      // magnitude that states no scale.
      const double ulps =
          std::isfinite(magnitude) ? distance / (unit * magnitude) : std::numeric_limits<double>::infinity();
      observed = std::max(observed, ulps);
      // Beyond, or not comparable at all (NaN is never within): the worst element is the one reported.
      // For a narrow float stored from a FLOAT32 contraction (HALF/BFLOAT16) on a non-zero-residual
      // vendor engine, two FLOAT32 sums within the FLOAT32 bound that straddle a storage midpoint
      // differ by 1 storage LSB regardless of how small M is relative to the measurement corpus.
      const int width = static_cast<int>(DataTypeUtils::sizeOf(type)) * 8;
      const bool narrowStorageTie =
          elementTypeInfo(type).isNarrowFloat() && envelope > 0.0 &&
          std::isfinite(refDecodeFloat(native[k].bits[i], type)) &&
          std::isfinite(refDecodeFloat(vendor[k].bits[i], type)) &&
          ulpDistance(native[k].bits[i], vendor[k].bits[i], width) <= 1 &&
          ulps <= contractionCeilingUlp(type, static_cast<double>(terms));
      if (ulps <= envelope || narrowStorageTie || (violated && !(ulps > worstViolation))) continue;
      violated = true;
      worstViolation = ulps;
      std::ostringstream text;
      text << "output " << k << " element " << i << ": native " << refElementText(native[k], i) << ", helper "
           << refElementText(vendor[k], i) << " differ by " << ulps << " ULP of the call's magnitude " << magnitude
           << " at " << DataTypeUtils::asString(type) << ", beyond the declared bound " << envelope
           << " (min(declared residual, envelope of a fold of up to " << terms << " terms); engine '" << engineName
           << "', a vendor-ordered contraction)";
      violation = text.str();
    }
  }
  if (violated) return {"MISMATCH", apartText + "; " + violation};
  std::ostringstream within;
  within << apartText << "; at most " << observed
         << " ULP of the call's magnitude from native, within the declared bound (min(declared residual, envelope of a "
            "fold of up to "
         << terms << " terms); engine '" << engineName << "')";
  return {"ROUNDING", within.str()};
}

// A row whose eager vendor helper folds in the library's own order: every row of a declared fold family (the one
// structural mapping, FoldFamilyOfRow.h, which KernelSpecConsistency.cpp's FOLD_ROW lines print). FoldUlpBounds.h /
// ADR-0184 decision 5: an eager helper's fold order is VENDOR, so it and native never owe each other their bits and
// the result is held to foldCeilingUlp(family, dtype, n, aux) x M at the call's own fold length.
bool rowVendorFold(const KernelSpec& row) { return foldFamilyOfRow(row, nullptr); }

// The axis a normalization row folds: its first integer argument when it has one (negative counts from the end),
// else the last axis -- softmax, log_softmax and softmax_bp alike.
int normFoldAxis(const SlotArgs& args, int rank) {
  int axis = args.numIArgs > 0 ? static_cast<int>(args.iArgs[0]) : rank - 1;
  if (axis < 0) axis += rank;
  return axis;
}

// The fold length n (and aux, FoldCeilingPoint) of one call of a `family` row, and the per-element magnitude M
// FoldMagnitude.java defines for the family, one DOUBLE value per element of each native output. False, with `why`,
// when the call states neither.
bool foldCallMagnitude(FoldFamily family, const KernelSpec& row, const RowSampleInstance& instance,
                       const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& nativeOutputs,
                       const std::vector<RefValue>& native, double& n, double& aux,
                       std::vector<std::vector<double>>& magnitudes, std::string& why) {
  const SlotArgs& args = instance.slot.args;
  if (inputs.empty() || inputs[0] == nullptr || nativeOutputs.empty() || nativeOutputs[0] == nullptr) {
    why = "the call has no operand or output to fold";
    return false;
  }
  aux = 0.0;
  magnitudes.assign(native.size(), {});
  // M taken from the call itself run by native in DOUBLE over the absolute value of each operand.
  const auto absoluteCall = [&]() {
    GraphReplayStore store;
    std::vector<NDArray*> evaluated;
    if (!evaluateContractionMagnitude(row, instance, inputs, nativeOutputs, store, evaluated, why)) return false;
    for (size_t k = 0; k < native.size(); ++k)
      for (size_t i = 0; i < native[k].bits.size(); ++i)
        magnitudes[k].push_back(std::fabs(evaluated[k]->e<double>(static_cast<LongType>(i))));
    return true;
  };
  // M taken from native's own result: |result|, plus `offset`.
  const auto ofResult = [&](double offset) {
    for (size_t k = 0; k < native.size(); ++k)
      for (size_t i = 0; i < native[k].bits.size(); ++i)
        magnitudes[k].push_back(offset + std::fabs(refDecodeFloat(native[k].bits[i], native[k].type)));
    return true;
  };
  const LongType reduced = std::max<LongType>(1, nativeOutputs[0]->lengthOf());
  switch (family) {
    case FoldFamily::SUM:
    case FoldFamily::MEAN:
    case FoldFamily::PROD:
    case FoldFamily::NORM1:
    case FoldFamily::NORM2:
    case FoldFamily::SUM_SQUARES:
    case FoldFamily::MEAN_SQUARES:
      // A reduction folds the input's elements per output element: sum |x|, mean |x|, |prod x|, sqrt(sum x^2),
      // sum x^2 and sum x^2 / n are each the call over |x|.
      n = static_cast<double>(inputs[0]->lengthOf() / reduced);
      return absoluteCall();
    case FoldFamily::L2_NORMALIZE:
      // x / sqrt(sum x^2 + eps) along the last axis (llm_norm_moe_ops.cpp): M is the result's own magnitude.
      n = static_cast<double>(inputs[0]->sizeAt(inputs[0]->rankOf() - 1));
      return ofResult(0.0);
    case FoldFamily::LOGSUMEXP:
      n = static_cast<double>(inputs[0]->lengthOf() / reduced);
      return ofResult(1.0);
    case FoldFamily::AVG_POOL: {
      // The window's tap count: a forward output folds that many elements and a gradient element at most that many
      // windows, so a smaller true count only makes the ceiling more generous, never unsound.
      const ConvolutionContract window =
          describeConvolutionContract(&row, args.iArgs, args.numIArgs,
                                      std::vector<LongType>(inputs[0]->shapeOf(),
                                                            inputs[0]->shapeOf() + inputs[0]->rankOf()),
                                      std::vector<LongType>(nativeOutputs[0]->shapeOf(),
                                                            nativeOutputs[0]->shapeOf() + nativeOutputs[0]->rankOf()),
                                      nullptr, inputs[0]->dataType(),
                                      DataType::UNKNOWN, nativeOutputs[0]->dataType(), /*hasBiasOperand=*/false);
      if (!window.supported()) {
        why = "no window (" + window.reason + ")";
        return false;
      }
      n = 1.0;
      for (int d = 0; d < static_cast<int>(window.rank); ++d) n *= static_cast<double>(window.kernel[d]);
      return absoluteCall();
    }
    case FoldFamily::SOFTMAX:
    case FoldFamily::LOG_SOFTMAX: {
      const int axis = normFoldAxis(args, inputs[0]->rankOf());
      if (axis < 0 || axis >= inputs[0]->rankOf()) {
        why = "the fold axis is outside the operand";
        return false;
      }
      n = static_cast<double>(inputs[0]->sizeAt(axis));
      return ofResult(family == FoldFamily::LOG_SOFTMAX ? 1.0 : 0.0);
    }
    case FoldFamily::LRN: {
      // lrn.cpp: iArg 0 the window before the centre, iArg 1 (default iArg 0) after it; tArg 2 beta.
      if (args.numIArgs < 1 || args.numTArgs < 3) {
        why = "the call states no LRN window or beta";
        return false;
      }
      const LongType before = args.iArgs[0];
      const LongType after = args.numIArgs > 1 ? args.iArgs[1] : before;
      n = static_cast<double>(before + after + 1);
      aux = std::fabs(args.tArgs[2]);
      return ofResult(0.0);
    }
    case FoldFamily::SOFTMAX_BP: {
      // softmax.cpp: (input, gradO, softmaxed output); M_i = |s_i| (|g_i| + sum_j |g_j s_j|) along the fold axis.
      if (inputs.size() < 3 || inputs[1] == nullptr || inputs[2] == nullptr ||
          inputs[1]->lengthOf() != inputs[2]->lengthOf() || native.size() != 1 ||
          static_cast<LongType>(native[0].bits.size()) != inputs[2]->lengthOf()) {
        why = "the call has no gradient and softmax output shaped like its result";
        return false;
      }
      NDArray* s = inputs[2];
      NDArray* g = inputs[1];
      const int rank = s->rankOf();
      const int axis = normFoldAxis(args, rank);
      if (axis < 0 || axis >= rank) {
        why = "the fold axis is outside the operand";
        return false;
      }
      n = static_cast<double>(s->sizeAt(axis));
      // C-order stride of the fold axis: an element's row is its flat index with that axis' coordinate zeroed.
      LongType axisStride = 1;
      for (int d = rank - 1; d > axis; --d) axisStride *= s->sizeAt(d);
      const LongType extent = s->sizeAt(axis);
      const auto rowOf = [&](LongType at) { return at - ((at / axisStride) % extent) * axisStride; };
      std::map<LongType, double> terms;
      for (LongType at = 0; at < s->lengthOf(); ++at)
        terms[rowOf(at)] += std::fabs(g->e<double>(at) * s->e<double>(at));
      for (LongType at = 0; at < s->lengthOf(); ++at)
        magnitudes[0].push_back(std::fabs(s->e<double>(at)) * (std::fabs(g->e<double>(at)) + terms[rowOf(at)]));
      return true;
    }
    case FoldFamily::LAYER_NORM:
    case FoldFamily::GROUP_NORM:
    case FoldFamily::RMS_NORM:
    case FoldFamily::BATCH_NORM:
    case FoldFamily::RECURRENCE:
    case FoldFamily::LAYER_NORM_BP:
    case FoldFamily::LAYER_NORM_BP_STORED:
      break;
  }
  why = std::string("the native sweep states no magnitude for the ") + foldFamilyName(family) + " family";
  return false;
}

// The verdict of a vendor fold (rowVendorFold) whose helper wrote values native did not, in floating outputs whose
// differing elements are finite on both sides (every other difference is decided by the caller). Every differing
// element is held to foldCeilingUlp(family, dtype, n, aux) in units of the output dtype's unit in the last place times
// the fold's magnitude M (foldCallMagnitude).
SweepVerdict foldVerdict(const KernelSpec& row, const std::string& engineName, const RowSampleInstance& instance,
                         const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& nativeOutputs,
                         const std::vector<RefValue>& native, const std::vector<RefValue>& vendor,
                         const std::string& apartText) {
  FoldFamily family = FoldFamily::SUM;
  if (!foldFamilyOfRow(row, &family)) return {"MISMATCH", "the row folds in no declared family; " + apartText};
  const char* familyName = foldFamilyName(family);
  double n = 0.0;
  double aux = 0.0;
  std::vector<std::vector<double>> magnitudes;
  std::string why;
  if (!foldCallMagnitude(family, row, instance, inputs, nativeOutputs, native, n, aux, magnitudes, why))
    return {"MISMATCH", std::string("no ") + familyName + " fold length or magnitude of the call to hold the fold "
                        "envelope to (" + why + "); " + apartText};
  double observed = 0.0;
  bool violated = false;
  double worstViolation = 0.0;
  std::string violation;
  for (size_t k = 0; k < native.size(); ++k) {
    if (refIsIntegralType(native[k].type) || bitsEqual(native[k], vendor[k])) continue;
    const DataType type = native[k].type;
    const double unit = contractionUlpUnit(type);
    const double envelope = foldCeilingUlp(family, type, n, aux);
    for (size_t i = 0; i < native[k].bits.size(); ++i) {
      if (elementsEqual(type, native[k].bits[i], vendor[k].bits[i])) continue;
      const double magnitude = i < magnitudes[k].size() ? magnitudes[k][i] : std::numeric_limits<double>::quiet_NaN();
      const double distance = std::fabs(refDecodeFloat(native[k].bits[i], type) - refDecodeFloat(vendor[k].bits[i], type));
      // Infinite where the magnitude is zero or not a finite number: no envelope bounds a distance from a magnitude
      // that states no scale.
      const double ulps =
          std::isfinite(magnitude) && unit > 0.0 ? distance / (unit * magnitude) : std::numeric_limits<double>::infinity();
      observed = std::max(observed, ulps);
      if (ulps <= envelope || (violated && !(ulps > worstViolation))) continue;
      violated = true;
      worstViolation = ulps;
      std::ostringstream text;
      text << "output " << k << " element " << i << ": native " << refElementText(native[k], i) << ", helper "
           << refElementText(vendor[k], i) << " differ by " << ulps << " ULP of the fold's magnitude " << magnitude
           << " at " << DataTypeUtils::asString(type) << ", beyond the " << familyName << " fold envelope " << envelope
           << " at n=" << n << " (engine '" << engineName << "', a vendor-ordered fold)";
      violation = text.str();
    }
  }
  if (violated) return {"MISMATCH", apartText + "; " + violation};
  std::ostringstream within;
  within << apartText << "; at most " << observed << " ULP of the fold's magnitude from native, within the "
         << familyName << " fold envelope at n=" << n << " (engine '" << engineName << "')";
  return {"ROUNDING", within.str()};
}

// Whether every element at which the two results differ in value class is an intermediate
// overflow of a sum: the DOUBLE evaluation of that element is finite, at least one side is not, and
// a side that is finite agrees with the DOUBLE evaluation on being zero or not. A sum whose terms
// reach the ends of the storage type overflows under one order of addition and not under another
// (FLT_MAX + FLT_MAX - FLT_MAX is inf one way and FLT_MAX the other), so neither result is the
// other's error. `detail` receives the first such element with all three values, or, when the
// answer is no, the element that is not one or why there is no DOUBLE evaluation.
bool classDifferencesAreIntermediateOverflow(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                                             const std::vector<NDArray*>& nativeOutputs,
                                             const std::vector<RefValue>& native, const std::vector<RefValue>& vendor,
                                             std::string& detail) {
  GraphReplayStore store;
  std::vector<NDArray*> wideOutputs;
  std::string why;
  if (!evaluateInDouble(instance, inputs, nativeOutputs, store, wideOutputs, why)) {
    detail = "no DOUBLE evaluation to judge an overflow by (" + why + ")";
    return false;
  }
  size_t elements = 0;
  std::string first;
  for (size_t k = 0; k < native.size(); ++k) {
    const DataType type = native[k].type;
    if (refIsIntegralType(type)) continue;
    for (size_t i = 0; i < native[k].bits.size(); ++i) {
      if (elementsEqual(type, native[k].bits[i], vendor[k].bits[i])) continue;
      const double x = refDecodeFloat(native[k].bits[i], type);
      const double y = refDecodeFloat(vendor[k].bits[i], type);
      if (std::isfinite(x) && std::isfinite(y) && x != 0.0 && y != 0.0) continue;
      const double truth = wideOutputs[k]->e<double>(static_cast<LongType>(i));
      std::ostringstream at;
      at << "output " << k << " element " << i << ": native " << refElementText(native[k], i) << ", helper "
         << refElementText(vendor[k], i) << ", DOUBLE evaluation " << std::setprecision(17) << truth;
      const bool truthIsZero = refDecodeFloat(refEncodeFloat(truth, type), type) == 0.0;
      const bool overflowOfASum = std::isfinite(truth) && (!std::isfinite(x) || !std::isfinite(y)) &&
                                  (!std::isfinite(x) || (x == 0.0) == truthIsZero) &&
                                  (!std::isfinite(y) || (y == 0.0) == truthIsZero);
      if (!overflowOfASum) {
        detail = "not an intermediate overflow: " + at.str();
        return false;
      }
      if (elements++ == 0) first = at.str();
    }
  }
  detail = std::to_string(elements) + " element(s); " + first;
  return elements > 0;
}

// Whether, at every element where the two results differ in value class, the helper holds the
// DOUBLE evaluation of the same call rounded to the output's storage and native does not: native's
// own evaluation in the storage type rounds across a class boundary its DOUBLE evaluation does not
// cross (a sum that rounds to zero where the DOUBLE value rounds to the smallest subnormal). The
// DOUBLE evaluation is native's own op, so it carries native's numerics policy (sd_exp's clamp,
// the softmax bounded shift) and a helper that only follows a different policy does not match it.
// `detail` receives the first such element, or the first element that is not one.
bool classDifferencesFollowDouble(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                                  const std::vector<NDArray*>& nativeOutputs, const std::vector<RefValue>& native,
                                  const std::vector<RefValue>& vendor, std::string& detail) {
  GraphReplayStore store;
  std::vector<NDArray*> wideOutputs;
  std::string why;
  if (!evaluateInDouble(instance, inputs, nativeOutputs, store, wideOutputs, why)) {
    detail = "no DOUBLE evaluation (" + why + ")";
    return false;
  }
  size_t elements = 0;
  std::string first;
  for (size_t k = 0; k < native.size(); ++k) {
    const DataType type = native[k].type;
    if (refIsIntegralType(type)) continue;
    for (size_t i = 0; i < native[k].bits.size(); ++i) {
      if (elementsEqual(type, native[k].bits[i], vendor[k].bits[i])) continue;
      const double x = refDecodeFloat(native[k].bits[i], type);
      const double y = refDecodeFloat(vendor[k].bits[i], type);
      if (std::isfinite(x) && std::isfinite(y) && x != 0.0 && y != 0.0) continue;
      const uint64_t truthBits = refEncodeFloat(wideOutputs[k]->e<double>(static_cast<LongType>(i)), type);
      std::ostringstream at;
      at << "output " << k << " element " << i << ": native " << refElementText(native[k], i) << ", helper "
         << refElementText(vendor[k], i) << ", DOUBLE evaluation " << std::setprecision(17)
         << refDecodeFloat(truthBits, type);
      if (!elementsEqual(type, vendor[k].bits[i], truthBits) || elementsEqual(type, native[k].bits[i], truthBits)) {
        detail = at.str();
        return false;
      }
      if (elements++ == 0) first = at.str();
    }
  }
  detail = std::to_string(elements) + " element(s) where the helper holds the DOUBLE evaluation and native does not; " +
           first;
  return elements > 0;
}

// The composite error envelope's vendor verdict (compositeEnvelopeOfCall, the radius the lane verdict reads too):
// every element of every floating output that differs from native lies within the radius around native's own
// value, and native's walk of the graph IS native's value there. The evaluator is EXACT: a mapping that declares
// the vendor's transcendental accuracy has already returned APPROXIMATE before this is reached.
SweepVerdict compositeEnvelopeVerdict(const KernelSpec& row, const std::string& engineName,
                                      const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                                      const std::vector<NDArray*>& nativeOutputs, const std::vector<RefValue>& native,
                                      const std::vector<RefValue>& vendor, const std::string& apartText) {
  double worst = 0.0;
  double worstDistance = 0.0;
  double worstRadius = 0.0;
  size_t caseThreeElements = 0;
  for (size_t k = 0; k < native.size(); ++k) {
    if (refIsIntegralType(native[k].type) || bitsEqual(native[k], vendor[k])) continue;
    std::vector<double> centre;
    std::vector<double> radius;
    const std::string rejected = compositeEnvelopeOfCall(row, instance.descriptor, inputs, nativeOutputs,
                                                         TranscendentalEvaluator::EXACT, static_cast<int>(k), centre,
                                                         radius);
    if (!rejected.empty()) return {"MISMATCH", apartText + "; " + rejected};
    if (centre.size() != native[k].bits.size() || radius.size() != centre.size())
      return {"MISMATCH", apartText + "; output " + std::to_string(k) + ": the composite envelope holds " +
                              std::to_string(radius.size()) + " elements, native " +
                              std::to_string(native[k].bits.size())};
    size_t marked = 0;
    for (size_t i = 0; i < centre.size(); ++i) {
      const double expected = refElementAsDouble(native[k], i);
      if (!(centre[i] == expected) && !(std::isnan(centre[i]) && std::isnan(expected))) {
        std::ostringstream at;
        at << apartText << "; output " << k << " element " << i << ": the composite graph's native walk gives "
           << std::setprecision(17) << centre[i] << ", native holds " << expected
           << " (the graph is not native's program)";
        return {"MISMATCH", at.str()};
      }
      const bool caseThree = envelopeIsCaseThree(radius[i]);
      const double bound = std::fabs(radius[i]);
      if (caseThree) ++marked;
      if (elementsEqual(native[k].type, native[k].bits[i], vendor[k].bits[i])) continue;
      const double helper = refElementAsDouble(vendor[k], i);
      // ADR-0141 case (3): a non-finite reading on either side is legitimate; a finite one is held to the bound.
      if (caseThree && (!std::isfinite(expected) || !std::isfinite(helper))) continue;
      const double distance = std::fabs(helper - expected);
      if (!(distance <= bound)) {
        std::ostringstream at;
        at << apartText << "; output " << k << " element " << i << ": native " << std::setprecision(17) << expected
           << ", helper " << helper << ", |d|=" << distance << " beyond the composite error envelope radius "
           << bound << (caseThree ? " (a case-(3) element)" : "") << " (engine '" << engineName << "')";
        return {"MISMATCH", at.str()};
      }
      if (bound > 0.0 && distance / bound > worst) {
        worst = distance / bound;
        worstDistance = distance;
        worstRadius = bound;
      }
    }
    // An output whose every element is a case-(3) element bounds no reading: it carries no evidence.
    if (!centre.empty() && marked == centre.size())
      return {"MISMATCH", apartText + "; output " + std::to_string(k) + ": every one of its " +
                              std::to_string(centre.size()) +
                              " elements is an ADR-0141 case-(3) element, which bounds no reading: no evidence"};
    caseThreeElements += marked;
  }
  std::ostringstream within;
  within << apartText << "; within the composite error envelope (at most " << std::setprecision(6) << worst
         << " of the radius: |d|=" << std::setprecision(17) << worstDistance << " radius=" << worstRadius
         << ", case-(3) elements " << caseThreeElements << ", engine '" << engineName << "')";
  return {"ROUNDING", within.str()};
}

// For each C-order element of `output`, the C-order element of `operand` it reads under right-aligned broadcasting (a
// unit extent repeats): a declared vendor edge's INPUT1 operand (acceptDeclaredVendorEdges below). Empty when
// `operand` has a higher rank or an extent that is neither 1 nor the output's.
std::vector<LongType> vendorEdgeBroadcastIndices(NDArray* output, NDArray* operand) {
  std::vector<LongType> indices;
  const int outRank = output->rankOf();
  const int operandRank = operand->rankOf();
  if (operandRank > outRank) return indices;
  std::vector<LongType> extent(static_cast<size_t>(outRank), 1);
  for (int axis = 0; axis < operandRank; ++axis)
    extent[static_cast<size_t>(outRank - operandRank + axis)] = operand->sizeAt(axis);
  for (int axis = 0; axis < outRank; ++axis)
    if (extent[static_cast<size_t>(axis)] != 1 && extent[static_cast<size_t>(axis)] != output->sizeAt(axis))
      return indices;
  const LongType n = output->lengthOf();
  indices.resize(static_cast<size_t>(n));
  for (LongType i = 0; i < n; ++i) {
    LongType rest = i;
    LongType index = 0;
    LongType stride = 1;
    for (int axis = outRank - 1; axis >= 0; --axis) {
      const LongType outExtent = output->sizeAt(axis);
      const LongType coordinate = outExtent > 0 ? rest % outExtent : 0;
      rest = outExtent > 0 ? rest / outExtent : 0;
      const LongType operandExtent = extent[static_cast<size_t>(axis)];
      if (operandExtent != 1) index += coordinate * stride;
      stride *= operandExtent;
    }
    indices[static_cast<size_t>(i)] = index;
  }
  return indices;
}

// The declared vendor edges of the call the helper resolved (VendorEdgeFacts.h; the vendor-op ruling of 2026-11-28):
// every element of `vendor` one of them accepts takes native's bits, so the comparison that follows measures only what
// no fact declares. Each fact reads the value its operand names (VendorEdgeFacts.h's VendorEdgeOperand):
//   - INPUT0: the leading operand (input 0) and, for a gradient fact, the incoming gradient (input 1), at the output
//     element's own logical index. An input whose length is not the output's gives no operand, and that output's
//     elements take no INPUT0 fact.
//   - NATIVE_OUTPUT: native's own result for the element, which every output has.
//   - ROW_MAX: the vendor's maximum over the element's reduction line. The sweep folds no line, so it applies no such
//     fact; the comparator that folds the line does.
//   - INPUT1: input 1 at the element's index under right-aligned broadcasting to the native output's shape
//     (vendorEdgeBroadcastIndices). An input 1 that does not broadcast to it gives no operand.
//   - PRE_ACTIVATION: the value an unfused vendor activation read (a matmul region's own result). The sweep holds
//     native's result past the activation only, so it applies no such fact; a comparator that holds the value does.
// The facts arrive resolved at the call's own parameters (DerivedDelegationHelper.cpp's recordDelegationResolution).
// Returns how many elements a fact accepted; `text` names them per kind.
size_t acceptDeclaredVendorEdges(const std::vector<VendorEdgeFact>& facts, const std::vector<NDArray*>& inputs,
                                 const std::vector<NDArray*>& nativeOutputs, const std::vector<RefValue>& native,
                                 std::vector<RefValue>& vendor, std::string& text) {
  size_t accepted = 0;
  if (facts.empty()) return accepted;
  std::map<std::string, size_t> perKind;
  NDArray* leading = !inputs.empty() && readable(inputs[0]) ? inputs[0] : nullptr;
  NDArray* second = inputs.size() > 1 && readable(inputs[1]) ? inputs[1] : nullptr;
  for (size_t k = 0; k < native.size() && k < vendor.size(); ++k) {
    const DataType type = native[k].type;
    if (refIsIntegralType(type) || vendor[k].type != type || vendor[k].bits.size() != native[k].bits.size()) continue;
    const LongType n = static_cast<LongType>(native[k].bits.size());
    NDArray* operand = leading != nullptr && leading->lengthOf() == n ? leading : nullptr;
    NDArray* gradient = operand != nullptr && second != nullptr && second->lengthOf() == n ? second : nullptr;
    std::vector<LongType> secondIndex;
    if (second != nullptr && k < nativeOutputs.size() && nativeOutputs[k] != nullptr &&
        nativeOutputs[k]->lengthOf() == n)
      secondIndex = vendorEdgeBroadcastIndices(nativeOutputs[k], second);
    for (LongType i = 0; i < n; ++i) {
      const size_t at = static_cast<size_t>(i);
      if (elementsEqual(type, native[k].bits[at], vendor[k].bits[at])) continue;
      const double input0 = operand != nullptr ? operand->e<double>(i) : std::numeric_limits<double>::quiet_NaN();
      const double g = gradient != nullptr ? gradient->e<double>(i) : std::numeric_limits<double>::quiet_NaN();
      const double expected = refDecodeFloat(native[k].bits[at], type);
      const double actual = refDecodeFloat(vendor[k].bits[at], type);
      for (const VendorEdgeFact& fact : facts) {
        double x = 0.0;
        if (fact.operand == VendorEdgeOperand::NATIVE_OUTPUT) {
          x = expected;
        } else if (fact.operand == VendorEdgeOperand::INPUT0 && operand != nullptr) {
          x = input0;
        } else if (fact.operand == VendorEdgeOperand::INPUT1 && !secondIndex.empty()) {
          x = second->e<double>(secondIndex[at]);
        } else {
          continue;
        }
        if (fact.gradient && gradient == nullptr) continue;
        if (!vendorEdgeAccepts(fact, type, x, g, expected, actual)) continue;
        vendor[k].bits[at] = native[k].bits[at];
        ++accepted;
        ++perKind[vendorEdgeKindName(fact.kind)];
        break;
      }
    }
  }
  if (accepted > 0) {
    std::ostringstream named;
    named << "declared vendor edges accepted " << accepted << " element(s):";
    for (const auto& kind : perKind) named << " " << kind.first << "=" << kind.second;
    text = named.str();
  }
  return accepted;
}

SweepVerdict compareHelperToNativeMeasured(const KernelSpec& row, const std::string& engineName,
                                           const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                                           const std::vector<NDArray*>& nativeOutputs,
                                           const std::vector<RefValue>& native, std::vector<RefValue> vendor,
                                           bool vendorAccuracy);

// The verdict of one cell the helper ran: `vendorOutputs` against `native`, native's own result of
// the same call. `engineName`: the helper engine the cell ran on (its canonical samediff::Engine name), named in the
// verdict's text.
// `vendorAccuracy`: the mapping the helper resolved declares the vendor's transcendental accuracy
// (ResolvedProgramCall::approximateTranscendental), which permits a distance from native's libm in
// units in the last place and nothing else: a different value class stays a MISMATCH.
// `vendorEdges`: the resolved call's declared vendor edges (null when the call resolved none). The elements they
// accept are set aside first (acceptDeclaredVendorEdges). A cell whose every difference is declared reads
// DECLARED_EDGE; any other verdict names the edges it set aside.
SweepVerdict compareHelperToNative(const KernelSpec& row, const std::string& engineName,
                                   const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                                   const std::vector<NDArray*>& nativeOutputs, const std::vector<RefValue>& native,
                                   const std::vector<NDArray*>& vendorOutputs, bool vendorAccuracy,
                                   const std::vector<VendorEdgeFact>* vendorEdges) {
  std::vector<RefValue> vendor;
  for (NDArray* output : vendorOutputs) vendor.push_back(refValueFromArray(output));
  std::string edgeText;
  const size_t edgeElements =
      vendorEdges == nullptr ? 0
                             : acceptDeclaredVendorEdges(*vendorEdges, inputs, nativeOutputs, native, vendor, edgeText);
  SweepVerdict verdict =
      compareHelperToNativeMeasured(row, engineName, instance, inputs, nativeOutputs, native, vendor, vendorAccuracy);
  if (edgeElements == 0) return verdict;
  if (verdict.verdict == "EXACT") return {"DECLARED_EDGE", edgeText};
  verdict.detail = verdict.detail.empty() ? edgeText : verdict.detail + "; " + edgeText;
  return verdict;
}

// compareHelperToNative's measure, over a `vendor` whose declared-edge elements already hold native's bits.
SweepVerdict compareHelperToNativeMeasured(const KernelSpec& row, const std::string& engineName,
                                           const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                                           const std::vector<NDArray*>& nativeOutputs,
                                           const std::vector<RefValue>& native, std::vector<RefValue> vendor,
                                           bool vendorAccuracy) {
  bool exact = true;
  for (size_t k = 0; k < native.size(); ++k) {
    if (native[k].type != vendor[k].type || native[k].bits.size() != vendor[k].bits.size())
      return {"MISMATCH", "output " + std::to_string(k) + " differs in type or size"};
    if (bitsEqual(native[k], vendor[k])) continue;
    exact = false;
    if (refIsIntegralType(native[k].type)) return {"MISMATCH", firstDifference(k, native[k], vendor[k], false)};
    if (!sameValueClasses(native[k], vendor[k])) {
      const std::string where = "value class: " + firstDifference(k, native[k], vendor[k], true);
      // Only a reassociated sum (a vendor GEMM's K order, inside a composite too, a vendor's fold) may overflow in one
      // order and not in another; every other row owes native its value classes.
      if (!rowIsVendorOrderedContraction(row) && !rowVendorFold(row) && !rowUsesCompositeEnvelope(row))
        return {"MISMATCH", where};
      std::string overflow;
      if (classDifferencesAreIntermediateOverflow(instance, inputs, nativeOutputs, native, vendor, overflow))
        return {"OVERFLOW_ORDER", overflow};
      std::string followsDouble;
      if (classDifferencesFollowDouble(instance, inputs, nativeOutputs, native, vendor, followsDouble))
        return {"ROUNDING", followsDouble};
      // Both classifiers' reasons: the first element each one rejected is the evidence a
      // genuine MISMATCH is diagnosed by. For a vendor-ordered contraction where every differing
      // element is still finite on both sides (catastrophic cancellation to 0.0 under a different
      // K-tiling order, e.g. +FLT_MAX + (-FLT_MAX)), fall through to contractionVerdict so the
      // backward-error envelope |native - helper| <= bound * unit * M decides it rigorously.
      if (rowIsVendorOrderedContraction(row)) {
        bool allFinite = true;
        const DataType type = native[k].type;
        for (size_t i = 0; i < native[k].bits.size(); ++i) {
          if (elementsEqual(type, native[k].bits[i], vendor[k].bits[i])) continue;
          if (!std::isfinite(refDecodeFloat(native[k].bits[i], type)) ||
              !std::isfinite(refDecodeFloat(vendor[k].bits[i], type))) {
            allFinite = false;
            break;
          }
        }
        if (allFinite) continue;
      }
      return {"MISMATCH", where + "; " + overflow + "; not DOUBLE-following: " + followsDouble};
    }
  }
  if (exact) return {"EXACT", ""};

  // Floating outputs of one value class throughout: how far apart.
  uint64_t apart = 0;
  bool withinBound = true;
  size_t worstOutput = 0;
  for (size_t k = 0; k < native.size(); ++k) {
    const DataType type = native[k].type;
    if (refIsIntegralType(type)) continue;
    const int width = static_cast<int>(DataTypeUtils::sizeOf(type)) * 8;
    const bool narrow = elementTypeInfo(type).isNarrowFloat();
    uint64_t outputApart = 0;
    for (size_t i = 0; i < native[k].bits.size(); ++i) {
      if (elementsEqual(type, native[k].bits[i], vendor[k].bits[i])) continue;
      outputApart = std::max(outputApart, ulpDistance(native[k].bits[i], vendor[k].bits[i], width));
    }
    if (!ulpDeviationNotSignificant(static_cast<double>(outputApart), narrow)) withinBound = false;
    if (outputApart > apart) {
      apart = outputApart;
      worstOutput = k;
    }
  }
  const std::string apartText = "ulp=" + std::to_string(apart);
  const std::string where = firstDifference(worstOutput, native[worstOutput], vendor[worstOutput], false);
  // The resolved mapping declares the vendor's transcendental accuracy: within one value class its distance from
  // native's libm is that declared accuracy, whatever the row's own declarations (the composition leaves below count
  // only ops a lane composes approximately, never a vendor's libm).
  if (vendorAccuracy) return {"APPROXIMATE", apartText + "; " + where};
  // Outside the four declared cases (a vendor GEMM's K order, a nonlinear composite that contracts, a vendor's fold
  // order, a leaf of the declared transcendental class) the helper owes native's own bits: a distance of any size is a
  // mismatch, never a tolerance class.
  const bool contraction = rowIsVendorOrderedContraction(row);
  const bool envelope = rowUsesCompositeEnvelope(row);
  const bool fold = rowVendorFold(row);
  if (!contraction && !envelope && !fold && !rowReachesDeclaredLeaf(row))
    return {"MISMATCH", apartText + " on a row that declares no allowance; " + where};
  // A vendor-ordered contraction is held to the worst-case envelope of its own K fold (contractionVerdict) and to
  // nothing else: two units in the result's own last place are no bound, and neither is half of DOUBLE's mantissa.
  if (contraction) return contractionVerdict(row, engineName, instance, inputs, nativeOutputs, native, vendor, apartText);
  // A composite that contracts through nodes that are not linear is held to the radius its own graph propagates.
  if (envelope)
    return compositeEnvelopeVerdict(row, engineName, instance, inputs, nativeOutputs, native, vendor, apartText);
  // A vendor's fold is held to its family's envelope at the call's own fold length (foldVerdict), likewise.
  if (fold) return foldVerdict(row, engineName, instance, inputs, nativeOutputs, native, vendor, apartText);
  if (withinBound) return {"BOUNDED", apartText};
  return {"MISMATCH", apartText + " beyond the declared bound of a transcendental leaf; " + where};
}

// Whether `helper` takes the sample call, asked the way dispatch asks it. `declined` receives the
// helper's own reason when it does not (empty when it states none: a hand-written check).
bool helperTakesSample(ops::platforms::PlatformHelper* helper, const RowSampleInstance& instance,
                       const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
                       std::string& declined, std::string& error) {
  try {
    Context ctx(1);
    for (size_t i = 0; i < inputs.size(); ++i) ctx.setInputArray(static_cast<int>(i), inputs[i]);
    for (size_t k = 0; k < outputs.size(); ++k) ctx.setOutputArray(static_cast<int>(k), outputs[k]);
    graph::setSlotArguments(ctx, instance.slot.args, instance.slot.legacy.legacyOpType);
    DelegationDeclineCapture capture(declined);
    return helper->isUsableWithVersionCheck(ctx);
  } catch (const std::exception& e) {
    error = e.what();
    return false;
  }
}

// The legacy helper registered on `engine` for a LEGACY-identity row's (family, opNum), or null.
ops::platforms::PlatformHelperLegacy* legacyHelperOf(const KernelSpec& row, samediff::Engine engine) {
  if (row.identity != KernelIdentityKind::LEGACY || row.legacyFamily == graph::LEGACY_NOT_SET) return nullptr;
  size_t count = 0;
  const ops::platforms::HookedLegacyFamily* hooked = ops::platforms::hookedLegacyFamilies(count);
  for (size_t i = 0; i < count; ++i) {
    if (hooked[i].code != row.legacyFamily) continue;
    return ops::OpRegistrator::getInstance().getPlatformHelperLegacy(hooked[i].family, row.legacyOpNum, engine);
  }
  return nullptr;
}

// The call a cell made, enough to rebuild it by hand: every input and output as dtype[shape], and
// the op's integer, floating and boolean arguments.
std::string sweepCallText(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                          const std::vector<NDArray*>& outputs) {
  std::ostringstream text;
  const auto arrays = [&text](const char* label, const std::vector<NDArray*>& arrays) {
    text << label;
    for (NDArray* array : arrays) {
      if (array == nullptr) {
        text << " null";
        continue;
      }
      text << " " << DataTypeUtils::asString(array->dataType()) << "[";
      for (int d = 0; d < array->rankOf(); ++d) text << (d == 0 ? "" : ",") << array->sizeAt(d);
      text << "]";
    }
  };
  const SlotArgs& args = instance.slot.args;
  arrays("call: in", inputs);
  arrays("; out", outputs);
  text << "; iArgs=[";
  for (int i = 0; i < args.numIArgs; ++i) text << (i == 0 ? "" : ",") << args.iArgs[i];
  text << "] tArgs=[" << std::setprecision(9);
  for (int i = 0; i < args.numTArgs; ++i) text << (i == 0 ? "" : ",") << args.tArgs[i];
  text << "] bArgs=[";
  for (int i = 0; i < args.numBArgs; ++i) text << (i == 0 ? "" : ",") << (args.bArgs[i] ? 1 : 0);
  text << "]";
  return text.str();
}

// Whether a verdict is one a reader must rebuild the call to act on.
bool verdictIsDefect(const std::string& verdict) {
  return verdict == "MISMATCH" || verdict == "HELPER_THREW" || verdict == "INPUT_MODIFIED" ||
         verdict == "ADMITTED_NOT_RUN";
}

// One operand of a sweep cell at a type other than the sample's. An input is retyped through the
// sample builder, which asks native's shape function and the op descriptor whether native accepts
// the call. An output is allocated at `operand.type` in place of the type the shape function
// gives it, and native's own run decides whether it accepts writing that type: a quantized
// product stored as FLOAT32, a comparison stored in another integer width.
struct SweepRetype {
  bool output = false;
  OperandTypeOverride operand;
};

// One (helper, dtype, shape variant, value class, bias, retyped operand) cell. An empty verdict is
// not a cell: the value class or the bias variant changes nothing for this row, or native does not
// accept the call with that operand retyped.
//
// `helper` is null for a LEGACY-identity row. Its helper answers isUsable on the Context the
// executioner's hook builds from the raw call (OpRegistrator::tryInvokeHelperLegacy), which only
// that hook builds, so the cell asks nothing beforehand: it runs the legacy call with the engine
// enabled, and a run no helper took is the helper declining the call.
//
// `omitScalars`: the call carries none of the row's tArgs, so every declared scalar takes its
// default -- the call a caller makes that passes no scalar, and for a legacy row the only one the
// executioner's hook hands a helper (a legacy call's tArgs arrive as extra parameters, which it
// declines). Not a cell when the sample binds no tArg or native rejects the call without them.
//
// `engineName` is `engine`'s canonical name, named in the verdict's text for a vendor-ordered contraction.
SweepVerdict sweepCell(const KernelSpec& row, DataType dtype, const ProbeExtents& extents,
                       DelegationValueClass valueClass, bool withBias, const SweepRetype* retyped,
                       const DeviceProfile& device, samediff::Engine engine, const std::string& engineName,
                       ops::platforms::PlatformHelper* helper, HelperEngineSelection& selection,
                       bool omitScalars) {
  RowSampleInstance instance;
  const bool retypesOutput = retyped != nullptr && retyped->output;
  // The value class's data is written before native's shape function sizes the outputs, so a
  // shape that reads input values matches the data the cell runs on.
  const OperandTypeOverride* operandType = retyped == nullptr || retypesOutput ? nullptr : &retyped->operand;
  bool classChanged = false;
  try {
    const bool nativeAccepts = buildReferenceSampleInstanceForValueClass(row, dtype, device, extents, operandType,
                                                                         valueClass, classChanged, instance);
    if (operandType != nullptr && !nativeAccepts) return {"", ""};
  } catch (const std::exception& e) {
    if (retyped != nullptr) return {"", ""};
    return {"SAMPLE_INVALID", oneLine(e.what())};
  }
  if (!instance.rejection.empty())
    return retyped != nullptr ? SweepVerdict{"", ""} : SweepVerdict{"SAMPLE_INVALID", oneLine(instance.rejection)};
  if (omitScalars) {
    if (instance.slot.args.numTArgs == 0) return {"", ""};
    instance.slot.args.numTArgs = 0;
  }
  if (!classChanged) return {"", ""};

  GraphReplayStore store;
  std::vector<NDArray*> inputs = instance.inputs;
  std::vector<NDArray*> nativeOutputs = instance.outputs;
  if (withBias) {
    std::vector<NDArray*> owned;
    const bool bound = delegationSampleBiasVariant(row, instance.slot, inputs, nativeOutputs, owned);
    store.arrays.insert(store.arrays.end(), owned.begin(), owned.end());
    if (!bound) return {"", ""};
    // The bias is the operand the variant added; it holds data like every other operand.
    uint64_t seed = 0;
    for (NDArray* array : owned)
      if (std::find(inputs.begin(), inputs.end(), array) != inputs.end())
        fillRowGraphProbeInputDeterministic(row.name + "/bias", array->dataType(), array, seed);
  }
  if (retypesOutput) {
    const size_t k = static_cast<size_t>(retyped->operand.operand);
    if (k >= nativeOutputs.size() || nativeOutputs[k] == nullptr ||
        nativeOutputs[k]->dataType() == retyped->operand.type)
      return {"", ""};
    nativeOutputs[k] = allocateLike(nativeOutputs[k], retyped->operand.type, store);
  }

  std::string error;
  std::string declined;
  selection.enableOnly(samediff::ENGINE_ANY);
  if (helper != nullptr && !helperTakesSample(helper, instance, inputs, nativeOutputs, declined, error))
    return error.empty() ? SweepVerdict{"DECLINED", oneLine(declined)}
                         : SweepVerdict{"HELPER_THREW", "answering whether it takes the call: " + oneLine(error)};

  if (!runSampleWith(instance, inputs, nativeOutputs, /*helpersAllowed=*/false, nullptr, error))
    return retypesOutput || omitScalars ? SweepVerdict{"", ""} : SweepVerdict{"NATIVE_REJECTS", oneLine(error)};
  std::vector<RefValue> native;
  for (NDArray* output : nativeOutputs) {
    if (!readable(output)) return {"SAMPLE_INVALID", "an output is not numeric"};
    native.push_back(refValueFromArray(output));
  }
  std::vector<RefValue> inputsBefore;
  for (NDArray* input : inputs) inputsBefore.push_back(readable(input) ? refValueFromArray(input) : RefValue());

  std::vector<NDArray*> vendorOutputs;
  for (NDArray* output : nativeOutputs) {
    NDArray* twin = allocateLike(output, output->dataType(), store);
    markUnwritten(twin);
    vendorOutputs.push_back(twin);
  }
  bool helperRan = false;
  bool ok = false;
  declined.clear();
  DelegationResolution resolution;
  selection.enableOnly(engine);
  {
    // The call's own admission, asked again inside DeclarableOp::execute (and, for a legacy
    // identity, asked only there): its decline is this cell's reason, its resolution the call
    // the helper ran.
    DelegationDeclineCapture capture(declined);
    DelegationResolutionCapture resolved(resolution);
    ok = runSampleWith(instance, inputs, vendorOutputs, /*helpersAllowed=*/true, &helperRan, error);
  }
  selection.enableOnly(samediff::ENGINE_ANY);
  if (!ok) return {"HELPER_THREW", oneLine(error) + " | " + sweepCallText(instance, inputs, nativeOutputs)};
  if (!helperRan)
    return helper != nullptr
               ? SweepVerdict{"ADMITTED_NOT_RUN",
                              oneLine(declined) + " | " + sweepCallText(instance, inputs, nativeOutputs)}
               : SweepVerdict{"DECLINED", oneLine(declined)};
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!readable(inputs[i])) continue;
    if (!bitsEqual(inputsBefore[i], refValueFromArray(inputs[i])))
      return {"INPUT_MODIFIED", "input " + std::to_string(i) + " | " + sweepCallText(instance, inputs, nativeOutputs)};
  }
  SweepVerdict verdict = compareHelperToNative(row, engineName, instance, inputs, nativeOutputs, native, vendorOutputs,
                                               resolution.captured && resolution.approximateTranscendental,
                                               resolution.captured ? &resolution.vendorEdges : nullptr);
  if (verdictIsDefect(verdict.verdict)) verdict.detail += " | " + sweepCallText(instance, inputs, nativeOutputs);
  verdict.resolution = std::move(resolution);
  return verdict;
}

bool verdictRanHelper(const std::string& verdict) {
  return verdict == "EXACT" || verdict == "BOUNDED" || verdict == "ROUNDING" || verdict == "OVERFLOW_ORDER" ||
         verdict == "APPROXIMATE" || verdict == "DECLARED_EDGE" || verdict == "MISMATCH" ||
         verdict == "INPUT_MODIFIED";
}

// A verdict with its own DELEGATION_VALUE line: every cell that is neither agreement nor a call
// the helper or native does not take. DECLARED_EDGE is reported: the reader sees every cell a
// declared vendor edge, and nothing else, set apart from native.
bool verdictIsReported(const std::string& verdict) {
  return verdict == "ROUNDING" || verdict == "OVERFLOW_ORDER" || verdict == "APPROXIMATE" ||
         verdict == "DECLARED_EDGE" || verdict == "MISMATCH" || verdict == "HELPER_THREW" ||
         verdict == "INPUT_MODIFIED" || verdict == "ADMITTED_NOT_RUN";
}

}  // namespace

std::string formatDelegationValueSweepReport(const std::set<std::string>& rows) {
  std::ostringstream out;
  registerBuiltinKernelSpecs();
  ops::runDeferredHelperProviders();
  if (!rows.empty()) {
    std::set<std::string> unknown = rows;
    for (const KernelSpec* row : KernelSpecRegistry::getInstance().all())
      if (row != nullptr) unknown.erase(row->name);
    if (!unknown.empty())
      THROW_EXCEPTION(("formatDelegationValueSweepReport: '" + *unknown.begin() + "' is not a registered row").c_str());
  }
  // The sample device every reference harness in this file builds at.
  DeviceProfile device = referenceLaneDevice();

  const auto started = std::chrono::steady_clock::now();
  HelperEngineSelection selection;
  ops::OpRegistrator& registrator = ops::OpRegistrator::getInstance();
  int helpers = 0, cells = 0, ran = 0, retypedCells = 0, approximateCells = 0;
  for (const auto& engine : selection.engines()) {
    // A lane-backed helper engine (EagerLaneHelperEngines.h; ENGINE_MLIR compiles the row on the
    // CPU-MLIR lane) is a compiled lane, held to native by the lane parity suite, not a vendor primitive.
    if (!eagerLaneOfHelperEngine(engine.second).empty()) continue;
    std::map<std::string, int> totals;
    // Why this engine's helpers decline: reason -> (cells, rows).
    std::map<std::string, std::pair<int, std::set<std::string>>> declines;
    for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
      if (row == nullptr) continue;
      if (!rows.empty() && rows.count(row->name) == 0) continue;
      // A canonical row's helper is registered by the op's descriptor hash, a legacy identity's
      // by (family, opNum); the legacy one is run through the legacy call only (sweepCell).
      ops::platforms::PlatformHelper* helper = nullptr;
      ops::DeclarableOp* op = nullptr;
      if (row->identity == KernelIdentityKind::CANONICAL && row->descriptorHash != 0) {
        helper = registrator.findPlatformHelper(row->descriptorHash, engine.second);
        if (helper == nullptr) continue;
        op = registrator.getOperation(row->descriptorHash);
      } else if (legacyHelperOf(*row, engine.second) == nullptr) {
        continue;
      }
      ++helpers;
      std::map<std::string, int> rowTotals;
      // This row's declines: reason -> (cells, dtypes).
      std::map<std::string, std::pair<int, std::set<std::string>>> rowDeclines;
      int rowCells = 0, rowRan = 0, rowApproximate = 0;
      // One cell: counted, and printed when its verdict is one a reader acts on.
      const auto record = [&](const SweepVerdict& cell, const std::string& dtypeName, const std::string& variant,
                              DelegationValueClass valueClass) {
        if (cell.verdict.empty()) return false;
        ++rowCells;
        if (verdictRanHelper(cell.verdict)) ++rowRan;
        if (cell.verdict == "APPROXIMATE") ++rowApproximate;
        ++rowTotals[cell.verdict];
        ++totals[cell.verdict];
        if (cell.verdict == "DECLINED") {
          auto& decline = rowDeclines[cell.detail.empty() ? "(the helper states no reason)" : cell.detail];
          ++decline.first;
          decline.second.insert(dtypeName);
        }
        if (verdictIsReported(cell.verdict))
          out << "DELEGATION_VALUE " << engine.first << " " << row->name << " " << dtypeName << " " << variant
              << " " << delegationValueClassName(valueClass) << " " << cell.verdict << " " << cell.detail << "\n";
        // Every resolved cell, whatever its verdict: the cells of one (engine, row, dtype,
        // variant) differ only in data, so their fingerprints and value reads are compared.
        if (cell.resolution.captured)
          out << "DELEGATION_RESOLUTION " << engine.first << " " << row->name << " " << dtypeName << " " << variant
              << " " << delegationValueClassName(valueClass) << " fingerprint=" << std::hex
              << std::hash<std::string>{}(cell.resolution.fingerprint) << std::dec
              << " describedValues=" << cell.resolution.describedValues
              << " declaredControls=" << cell.resolution.declaredControls
              << " valueBaked=" << (cell.resolution.valueBaked ? 1 : 0) << "\n";
        return verdictRanHelper(cell.verdict);
      };
      const auto run = [&](DataType dtype, const ProbeExtents& extents, DelegationValueClass valueClass,
                           bool withBias, const SweepRetype* retyped, bool omitScalars) {
        try {
          return sweepCell(*row, dtype, extents, valueClass, withBias, retyped, device, engine.second, engine.first,
                           helper, selection, omitScalars);
        } catch (const std::exception& e) {
          return SweepVerdict{"HELPER_THREW", "the cell threw: " + oneLine(e.what())};
        }
      };
      // One cell; true when the helper ran.
      const auto cell = [&](DataType dtype, const std::string& dtypeName, const ProbeExtents& extents,
                            DelegationValueClass valueClass, bool withBias, const SweepRetype* retyped,
                            const std::string& variant, bool omitScalars = false) {
        const SweepVerdict verdict = run(dtype, extents, valueClass, withBias, retyped, omitScalars);
        const int before = rowCells;
        const bool helperRan = record(verdict, dtypeName, variant, valueClass);
        if (retyped != nullptr) retypedCells += rowCells - before;
        return helperRan;
      };
      const uint32_t admitted = effectiveKernelSpecDtypes(row);
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((admitted & bit.first) == 0) continue;
        const DataType dtype = kernelDTypeBitToDataType(bit.first);
        if (dtype == DataType::UNKNOWN) continue;
        bool ranAtDtype = false;
        for (const auto& variant : referenceSampleVariants(*row)) {
          for (const DelegationValueClass valueClass : {DelegationValueClass::VALUES, DelegationValueClass::RANGE,
                                                        DelegationValueClass::NONFINITE, DelegationValueClass::EDGES}) {
            for (const bool withBias : {false, true}) {
              if (cell(dtype, bit.second, variant.second, valueClass, withBias, nullptr,
                       variant.first + (withBias ? "+bias" : "")))
                ranAtDtype = true;
            }
          }
        }
        // The calls that pass no scalar, when every scalar the row declares has a default.
        if (!row->scalars.empty() &&
            std::none_of(row->scalars.begin(), row->scalars.end(),
                         [](const ScalarParamSpec& scalar) { return scalar.required; })) {
          const ProbeExtents probe = referenceProbeExtents();
          for (const DelegationValueClass valueClass : {DelegationValueClass::VALUES, DelegationValueClass::RANGE,
                                                        DelegationValueClass::NONFINITE, DelegationValueClass::EDGES}) {
            if (cell(dtype, bit.second, probe, valueClass, false, nullptr, std::string(probe.name) + "/defaults",
                     /*omitScalars=*/true))
              ranAtDtype = true;
          }
        }
        // One input at a time at another type, under each dtype the helper took a call at: the
        // calls whose operands are not all one type.
        if (!ranAtDtype || op == nullptr || op->getOpDescriptor() == nullptr) continue;
        const ProbeExtents probe = referenceProbeExtents();
        std::vector<DataType> swept;
        std::vector<DataType> sweptOutputs;
        try {
          RowSampleInstance uniform;
          buildRowSampleInstance(*row, dtype, device, probe, uniform);
          for (NDArray* input : uniform.inputs) swept.push_back(input->dataType());
          for (NDArray* output : uniform.outputs)
            sweptOutputs.push_back(output != nullptr ? output->dataType() : DataType::UNKNOWN);
        } catch (const std::exception&) {
          continue;
        }
        for (size_t i = 0; i < swept.size(); ++i) {
          for (const auto& other : kernelDTypeBitNames()) {
            const DataType type = kernelDTypeBitToDataType(other.first);
            if (type == DataType::UNKNOWN || type == swept[i]) continue;
            if (!op->getOpDescriptor()->checkInputMatch(static_cast<int>(i), type)) continue;
            const SweepRetype retyped{false, OperandTypeOverride{static_cast<int>(i), type}};
            for (const DelegationValueClass valueClass :
                 {DelegationValueClass::VALUES, DelegationValueClass::RANGE}) {
              cell(dtype, bit.second, probe, valueClass, false, &retyped,
                   std::string(probe.name) + "/input" + std::to_string(i) + "=" + other.second);
            }
          }
        }
        // One output at a time at another type the descriptor admits there; native's run decides
        // whether it writes that type.
        for (size_t k = 0; k < sweptOutputs.size(); ++k) {
          if (sweptOutputs[k] == DataType::UNKNOWN) continue;
          for (const auto& other : kernelDTypeBitNames()) {
            const DataType type = kernelDTypeBitToDataType(other.first);
            if (type == DataType::UNKNOWN || type == sweptOutputs[k]) continue;
            if (!op->getOpDescriptor()->checkOutputMatch(static_cast<int>(k), type)) continue;
            const SweepRetype retyped{true, OperandTypeOverride{static_cast<int>(k), type}};
            for (const DelegationValueClass valueClass :
                 {DelegationValueClass::VALUES, DelegationValueClass::RANGE}) {
              cell(dtype, bit.second, probe, valueClass, false, &retyped,
                   std::string(probe.name) + "/output" + std::to_string(k) + "=" + other.second);
            }
          }
        }
      }
      cells += rowCells;
      ran += rowRan;
      approximateCells += rowApproximate;
      if (rowRan == 0) ++totals["UNREACHED"];
      out << "DELEGATION_VALUE_ROW " << engine.first << " " << row->name << " cells=" << rowCells
          << " ran=" << rowRan << " approximate=" << rowApproximate;
      for (const auto& total : rowTotals) out << " " << total.first << "=" << total.second;
      if (rowRan == 0) out << " UNREACHED";
      out << "\n";
      for (const auto& decline : rowDeclines) {
        auto& total = declines[decline.first];
        total.first += decline.second.first;
        total.second.insert(row->name);
        // A row no sample reaches says why, per reason: the sample classes do not hold a call its
        // helper takes, or the helper takes none.
        if (rowRan != 0) continue;
        out << "DELEGATION_VALUE_UNREACHED " << engine.first << " " << row->name << " cells="
            << decline.second.first << " dtypes=";
        const char* separator = "";
        for (const std::string& dtypeName : decline.second.second) {
          out << separator << dtypeName;
          separator = ",";
        }
        out << " " << decline.first << "\n";
      }
    }
    for (const auto& decline : declines)
      out << "DELEGATION_VALUE_DECLINES " << engine.first << " cells=" << decline.second.first
          << " rows=" << decline.second.second.size() << " " << decline.first << "\n";
    for (const auto& total : totals)
      out << "DELEGATION_VALUE_TOTALS " << engine.first << " " << total.first << " " << total.second << "\n";
  }
  const auto millis =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count();
  out << "DELEGATION_VALUE_SWEEP helpers=" << helpers << " cells=" << cells << " ran=" << ran
      << " retyped=" << retypedCells << " approximate=" << approximateCells << " millis=" << millis << "\n";
  return out.str();
}

namespace {

// The edge grid formatDelegationEpilogueProbeReport's x holds: both zeros, the ordinary band, the swish-gradient
// cancellation band, the tanh identity band and saturation, the exp clamp tails around +-86/87/88, the subnormal
// and normal minimum, the largest finite values, both infinities and NaN. Each value is stored to the probe's
// dtype (the 16-bit types overflow the largest to an infinity), the same stored value on both sides.
std::vector<double> epilogueProbeGrid() {
  const double inf = std::numeric_limits<double>::infinity();
  const double flt_max = static_cast<double>(std::numeric_limits<float>::max());
  const double flt_min = static_cast<double>(std::numeric_limits<float>::min());
  const double flt_true_min = static_cast<double>(std::numeric_limits<float>::denorm_min());
  return {0.0,    -0.0,    1.0,      -1.0,      0.5,    -0.5,     2.0,     -2.0,          -0.75,        -2.5,
          4e-4,   -4e-4,   9.5,      -9.5,      10.0,   -10.0,    42.0,    -42.0,         86.0,         -86.0,
          87.0,   -87.0,   88.0,     -88.0,     1000.0, -1000.0,  flt_min, -flt_min,      flt_true_min, -flt_true_min,
          flt_max, -flt_max, 3e38,   -3e38,     inf,    -inf,     std::numeric_limits<double>::quiet_NaN()};
}

// xw_plus_b's region with `activation`'s own elementwise body over its stored result (the probe's transient row):
// `base` with matmulEpilogue = activation(storageRound(storageRound(acc) + bias)). The body is copied node for node
// (copyExprNode, the fused-member inlining's structural copy), its INPUT(0) the stored biased product and each
// SCALAR_PARAM the value `activationSlot` (the activation row's own sample call) binds for it. "" and `out` filled,
// or why the body is no one-input elementwise activation.
std::string buildEpilogueProbeRow(const KernelSpec& base, const KernelSpec& activation,
                                  const graph::NativeSlot& activationSlot, KernelSpec& out) {
  const ExprGraph& body = activation.body;
  if (body.empty() || body.rootIndex() < 0) return activation.name + " has no elementwise body";
  if (body.outputCount() != 1) return activation.name + "'s body has " + std::to_string(body.outputCount()) + " outputs";
  ExprGraph epilogue;
  const Expr stored = storageRound(storageRound(epilogue.input(0)) + epilogue.input(1));
  std::vector<Expr> nodes;
  nodes.reserve(body.nodes().size());
  for (size_t i = 0; i < body.nodes().size(); ++i) {
    const ExprNode& node = body.nodes()[i];
    const size_t firstNode = epilogue.nodes().size();
    Expr value;
    if (node.op == ExprOp::INPUT) {
      if (node.index != 0) return activation.name + "'s body reads input " + std::to_string(node.index);
      value = stored;
    } else if (node.op == ExprOp::SCALAR_PARAM) {
      if (node.index < 0 || static_cast<size_t>(node.index) >= activation.scalars.size())
        return activation.name + "'s body reads undeclared scalar " + std::to_string(node.index);
      const ScalarParamSpec& spec = activation.scalars[static_cast<size_t>(node.index)];
      if (spec.tArgIndex < 0) return activation.name + "'s scalar " + spec.name + " is bound by no tArg";
      const auto& args = activationSlot.args;
      const double bound = spec.tArgIndex < args.numTArgs && args.tArgs != nullptr
                               ? args.tArgs[spec.tArgIndex]
                               : spec.defaultValue;
      value = epilogue.c(bound);
    } else if (node.op == ExprOp::INPUT_SHIFTED || node.op == ExprOp::INPUT_GATHER ||
               node.op == ExprOp::INPUT_LAST_AXIS_AT) {
      return activation.name + "'s body reads a positioned operand, which no epilogue binds";
    } else if (node.op == ExprOp::BOUNDED_LOOP &&
               exprGraphReadsOperands(body.loopBody(static_cast<int32_t>(i)).body)) {
      return activation.name + "'s loop body reads an operand the inlined epilogue has no binding for";
    } else {
      value = copyExprNode(epilogue, body, static_cast<int32_t>(i),
                           [&nodes](int32_t k) { return nodes.at(static_cast<size_t>(k)); }, copyLoopBodyVerbatim);
    }
    for (size_t n = firstNode; n < epilogue.nodes().size(); ++n)
      epilogue.setNodePolicy(Expr(&epilogue, static_cast<int32_t>(n)), node.computeType, node.noContraction);
    nodes.push_back(value);
  }
  epilogue.setRoot(nodes.at(static_cast<size_t>(body.rootIndex())));
  const std::string invalid = epilogue.validate();
  if (!invalid.empty()) return "the inlined epilogue is invalid: " + invalid;
  out = base;
  out.matmulEpilogue = std::move(epilogue);
  return "";
}

// The identity of one probe row: everything its region depends on -- the activation row, the storage type and
// the bit pattern of every tArg the activation's sample call binds (buildEpilogueProbeRow's scalar values). It is
// the transient row's name and its key in internEpilogueProbeRow's table.
std::string epilogueProbeRowKey(const KernelSpec& base, const KernelSpec& activation, DataType dtype,
                                const graph::NativeSlot& activationSlot) {
  std::ostringstream key;
  key << base.name << "#epilogue:" << activation.name << "@" << DataTypeUtils::asString(dtype) << "[";
  const auto& args = activationSlot.args;
  for (int i = 0; args.tArgs != nullptr && i < args.numTArgs; ++i) {
    uint64_t bits = 0;
    std::memcpy(&bits, &args.tArgs[i], sizeof(bits));
    key << (i == 0 ? "" : ",") << std::hex << std::setw(16) << std::setfill('0') << bits << std::dec;
  }
  key << "]";
  return key.str();
}

// The probe's transient rows, keyed by epilogueProbeRowKey and built only on a miss, so repeated probes in one
// process reuse one row per (activation row, dtype, bound tArgs) and the table stays bounded by those
// combinations. Kept for the process lifetime: the dispatch caches key on a row's address (RowDispatch.h's
// internProgramSpec), exactly as TransientElementwiseRow.h's own cache keeps its rows. nullptr, with `why`, when
// the activation's body is no epilogue.
const KernelSpec* internEpilogueProbeRow(const KernelSpec& base, const KernelSpec& activation, DataType dtype,
                                         const graph::NativeSlot& activationSlot, std::string& why) {
  static std::mutex mutex;
  static std::map<std::string, KernelSpec> rows;
  const std::string key = epilogueProbeRowKey(base, activation, dtype, activationSlot);
  std::lock_guard<std::mutex> lock(mutex);
  const auto found = rows.find(key);
  if (found != rows.end()) return &found->second;
  KernelSpec row;
  why = buildEpilogueProbeRow(base, activation, activationSlot, row);
  if (!why.empty()) return nullptr;
  row.name = key;
  const auto inserted = rows.emplace(key, std::move(row)).first;
  // ADR-0194 section 6d (R-1): named by its probe key for every intern key and artifact identity.
  try {
    registerProgramIdentity(&inserted->second, "epilogueProbe|" + key);
  } catch (...) {
    rows.erase(inserted);
    throw;
  }
  return &inserted->second;
}

// Whether `device` computes a CONTRACT_EPILOGUE/1 call at `dtype` on this host: either directly where
// oneDnnIsaComputesAt(dtype, DATA_TYPE, effective ISA) holds (onednnOps.cpp matmulEpilogueRows), or via ADR-0159
// §3w exact widening (RowDispatch.cpp splitStorageEpilogue) where a 16-bit float (HALF/BFLOAT16) widens its
// contraction into FLOAT32 MatMul and commits the bias + activation epilogue at storage precision. "1" / "0", or
// "unknown" for a device this file knows no predicate of.
std::string epilogueProbeExpected(const std::string& device, DataType dtype) {
#if HAVE_ONEDNN
  if (device == "oneDNN") {
    const auto isa = oneDnnEffectiveCpuIsa();
    if (oneDnnIsaComputesAt(dtype, OneDnnTypeCheck::DATA_TYPE, isa)) return "1";
    if ((dtype == DataType::HALF || dtype == DataType::BFLOAT16) &&
        oneDnnIsaComputesAt(DataType::FLOAT32, OneDnnTypeCheck::DATA_TYPE, isa))
      return "1";
    return "0";
  }
#endif
  return "unknown";
}

std::string float32Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  std::ostringstream text;
  text << std::hex << std::setw(8) << std::setfill('0') << bits;
  return text.str();
}

}  // namespace

std::string formatDelegationEpilogueProbeReport(const std::string& device, const std::string& activationRow,
                                                DataType dtype) {
  const auto error = [](const char* stage, const std::string& what) {
    return std::string("EPILOGUE_PROBE_ERROR ") + stage + " " + oneLine(what) + "\n";
  };
  registerBuiltinKernelSpecs();
  ops::runDeferredHelperProviders();
  const KernelSpec* base = nullptr;
  const KernelSpec* activation = nullptr;
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr) continue;
    if (row->name == "xw_plus_b") base = row;
    if (row->name == activationRow) activation = row;
  }
  if (base == nullptr) return error("rows", "xw_plus_b is not a registered row");
  if (activation == nullptr) return error("rows", "'" + activationRow + "' is not a registered row");
  const std::vector<double> grid = epilogueProbeGrid();
  const LongType n = static_cast<LongType>(grid.size());
  const DeviceProfile sampleDevice = referenceLaneDevice();

  // xw_plus_b over x = the grid as an [n, 1] column, w = [[1]], b = [-0]: acc = x exactly, and x + (-0) = x for
  // every x, -0 included, so the grid's -0 reaches the activation (a +0 bias would turn it into +0 on both sides
  // under round-to-nearest-even, and the -0 edge would go unexercised).
  ProbeExtents matmulExtents;
  matmulExtents.matmulM = n;
  matmulExtents.matmulK = 1;
  matmulExtents.matmulN = 1;
  matmulExtents.name = "epilogue-probe";
  std::string fillError;
  const SampleInputFill fill = [&](const std::vector<NDArray*>& inputs) {
    if (inputs.size() != 3 || inputs[0] == nullptr || inputs[1] == nullptr || inputs[2] == nullptr ||
        inputs[0]->lengthOf() != n || inputs[1]->lengthOf() != 1 || inputs[2]->lengthOf() != 1) {
      fillError = "xw_plus_b's sample is not x[" + std::to_string(n) + ", 1], w[1, 1], b[1]";
      return;
    }
    for (LongType i = 0; i < n; ++i) writeDoubleElement(inputs[0], i, grid[static_cast<size_t>(i)]);
    writeDoubleElement(inputs[1], 0, 1.0);
    writeDoubleElement(inputs[2], 0, -0.0);
  };
  RowSampleInstance matmul;
  const bool matmulAccepted =
      buildFilledRowSampleInstance(*base, dtype, sampleDevice, matmulExtents, nullptr, fill, matmul);
  if (!fillError.empty()) return error("sample", fillError);
  if (!matmulAccepted || !matmul.rejection.empty() || !matmul.descriptor.rejection.empty() ||
      matmul.outputs.size() != 1 || matmul.outputs[0] == nullptr)
    return error("sample", "xw_plus_b at " + DataTypeUtils::asString(dtype) + ": " +
                               (matmul.rejection.empty() ? matmul.descriptor.rejection : matmul.rejection));

  // The activation's own sample over an [n, 1] operand: its op and the scalar values its call binds.
  ProbeExtents activationExtents;
  activationExtents.uniformRows = n;
  activationExtents.uniformCols = 1;
  activationExtents.name = "epilogue-probe";
  RowSampleInstance act;
  buildRowSampleInstance(*activation, dtype, sampleDevice, activationExtents, act);
  if (!act.rejection.empty() || !act.descriptor.rejection.empty() || act.inputs.size() != 1 ||
      act.outputs.size() != 1 || act.inputs[0] == nullptr || act.outputs[0] == nullptr ||
      act.inputs[0]->lengthOf() != n || act.outputs[0]->lengthOf() != n)
    return error("sample", activationRow + " at " + DataTypeUtils::asString(dtype) + " is no [" + std::to_string(n) +
                               ", 1] unary call: " + (act.rejection.empty() ? act.descriptor.rejection : act.rejection));

  std::string unbuilt;
  const KernelSpec* row = internEpilogueProbeRow(*base, *activation, dtype, act.slot, unbuilt);
  if (row == nullptr) return error("row", unbuilt);

  // Native: xw_plus_b, then the activation's own op over its stored result.
  std::string nativeError;
  if (!runReferenceSample(matmul, matmul.inputs, matmul.outputs, /*helpersAllowed=*/false, nullptr, nativeError))
    return error("native", "xw_plus_b: " + nativeError);
  act.inputs[0]->assign(matmul.outputs[0]);
  if (!runReferenceSample(act, act.inputs, act.outputs, /*helpersAllowed=*/false, nullptr, nativeError))
    return error("native", activationRow + ": " + nativeError);

  // The vendor: the transient region through the derived xw_plus_b delegation, into a fresh output.
  std::vector<LongType>* zShape = matmul.outputs[0]->getShapeAsVector();
  NDArray vendorOut('c', *zShape, matmul.outputs[0]->dataType(), matmul.outputs[0]->getContext());
  delete zShape;
  const TransientDelegationRun run =
      runDerivedDelegationOnRow(device, base->name, *row, matmul.slot, matmul.inputs, {&vendorOut});
  const std::string dtypeName = DataTypeUtils::asString(dtype);
  const std::string expected = epilogueProbeExpected(device, dtype);
  if (run.notComputed)
    return "EPILOGUE_PROBE_NOT_COMPUTED " + device + " " + activationRow + " " + dtypeName + " expected=" +
           expected + " " + oneLine(run.failure) + "\n";
  if (!run.failure.empty())
    return error("vendor", run.failure + (run.api.empty() ? "" : " api=" + run.api + "/" + run.entry) +
                               (run.epilogue.empty() ? "" : " epilogue=" + run.epilogue));

  std::ostringstream out;
  out << "EPILOGUE_PROBE_RUN " << device << " " << activationRow << " " << dtypeName << " expected=" << expected
      << " api=" << run.api << "/" << run.entry << " epilogue=" << oneLine(run.epilogue) << "\n";
  for (LongType i = 0; i < n; ++i)
    out << "EPILOGUE_PROBE_VALUE " << i << " " << float32Bits(matmul.inputs[0]->e<float>(i)) << " "
        << float32Bits(act.outputs[0]->e<float>(i)) << " " << float32Bits(vendorOut.e<float>(i)) << "\n";
  return out.str();
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
