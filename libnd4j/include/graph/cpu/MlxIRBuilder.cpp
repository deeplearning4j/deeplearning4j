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
#if HAVE_MLX
#include <graph/cpu/MlxIRBuilder.h>
#include <graph/cpu/MlxKernelExprLane.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphAnalysisUtils.h>
#include <graph/NativeRegionStaging.h>
#include <graph/NativeSlotRegion.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/kernelspec/MlxElements.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/shape.h>
#include <mlx/mlx.h>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <limits>
#include <optional>

namespace mx = mlx::core;
namespace sd {
namespace graph {
namespace {
using namespace kernelspec;
using Array = std::shared_ptr<void>;
Array wrap(mx::array a) { return std::make_shared<mx::array>(std::move(a)); }
const mx::array& unwrap(const Array& a) {
  if (!a) THROW_EXCEPTION("MLX contract has an unbound data operand");
  return *static_cast<const mx::array*>(a.get());
}
// Whether a slot's placement is the stream's device, resolved through the
// registered profiles exactly as central admission resolves it: an auto-placed
// slot (targetDeviceId -1) is the current device, never a mismatch.
bool placedOnStream(const NativeSlot& slot, const mx::Stream& stream) {
  DeviceProfile placed;
  return findDeviceProfile(kEngineMlx, slot.targetDeviceId, placed).empty() && placed.ordinal == stream.device.index;
}
// The supplied primitive when central admission admits the slot as a native
// region of this lane (admitMemberOnRegisteredLane), else empty. Admission and
// both build paths read this one decision, never a second private one.
std::string mlxNativeRegionOf(const RowDispatch& dispatch) {
  bool region = false;
  if (!admitMemberOnRegisteredLane(kEngineMlx, dispatch, &region).empty() || !region) return "";
  return admitOnRegisteredLane(kEngineMlx, dispatch).text();
}
mx::Shape dims(const std::vector<LongType>& shape) {
  mx::Shape result;
  for (LongType d : shape) result.push_back(static_cast<mx::ShapeElem>(d));
  return result;
}
// The one vendor-wide ElementKind -> mx::Dtype table (ADR-0154;
// kernelspec::mlxStorageElements(), kernelspec/MlxElements.h) -- shared with
// MlxKernelExprLane.cpp's storageOf / resultDtype / integerDtype, so this
// builder no longer carries its own copy of the thirteen-entry
// correspondence.
mx::Dtype dtype(DataType t) {
  mx::Dtype out = mx::float32;
  if (kernelspec::mlxStorageElements().find(t, out)) return out;
  // An FP8 value has no MLX dtype (the table above maps none): its array holds the UINT8 code, which the lane widens
  // to FLOAT32 and narrows back through the central FP8 compositions (TypeLegalization::FP8_WIDEN_NARROW, ADR-0184).
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(t);
  if (info.isFloat() && info.storageBits == 8) return mx::uint8;
  THROW_EXCEPTION("MLX has no exact storage type for this dtype");
  return mx::float32;
}
// The stream an array of `type` is made and read back on. A 64-bit float lives on MLX's CPU stream: Metal has no f64,
// so a DOUBLE crosses the framework boundary there, and the lane views it as its uint64 binary64 bit pattern at the
// region boundary -- and back as float64 -- where the soft binary64 computes it (MlxKernelExprLane.cpp's
// emitMlxKernelExprSlot, TypeLegalization::FP64_SOFT_EXACT, ADR-0184); no value changes and none is narrowed.
// Every other type uses the segment's own stream.
mx::Stream boundaryStream(mx::Dtype type, const mx::Stream& stream) {
  return type == mx::float64 ? mx::default_stream(mx::Device(mx::Device::cpu)) : stream;
}
struct Surface {
  NativeSlot* slots;
  int totalSlots;
  NDArray** outputs;
  int numOutputs;
  NDArray** external;
  int numExternal;
  NDArray* array(int source) const {
    if (source < 0) {
      const int i = -(source + 1);
      return external && i < numExternal ? external[i] : nullptr;
    }
    return outputs && source < numOutputs ? outputs[source] : nullptr;
  }
};
// Whether a generated dispatch binds a GENERATOR runtime-state operand.
bool drawsGeneratorState(const RowDispatch& dispatch) {
  return kernelspec::runtimeStateMemberNeedsGenerator(dispatch);
}
// Whether a native-supplied slot draws from its plan generator.
bool suppliedDraw(const NativeSlot& slot) { return slot.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL); }
// This build's staged copy of `generator`: the live state on first use, the
// segment's running state after (MlxGraph::staging, kernelspec::RuntimeStateStaging).
RandomGenerator* stagedGenerator(MlxIRBuilder::MlxGraph& graph, RandomGenerator* generator) {
  return graph.staging.stagedGeneratorFor(generator);
}
// One RUNTIME_STATE operand from its central runtimeStateBytes: little-endian
// words, assembled explicitly so the host byte order never enters, then held
// through the equal-width carrier + bit view ndArrayToMlxArray uses.
Array runtimeStateArray(const std::vector<uint8_t>& bytes, const SlotOperand& operand, const mx::Stream& stream) {
  const size_t width = DataTypeUtils::sizeOfElement(operand.type);
  if (bytes.size() != static_cast<size_t>(operand.elements()) * width)
    THROW_EXCEPTION("MLX runtime-state bytes differ from their typed operand");
  const auto word = [&](size_t e) {
    uint64_t value = 0;
    for (size_t b = 0; b < width; ++b) value |= static_cast<uint64_t>(bytes[e * width + b]) << (8 * b);
    return value;
  };
  const size_t count = width == 0 ? 0 : bytes.size() / width;
  if (width == 1) {
    std::vector<uint8_t> words(count);
    for (size_t e = 0; e < count; ++e) words[e] = static_cast<uint8_t>(word(e));
    return wrap(mx::view(mx::array(words.data(), dims(operand.shape), mx::uint8), dtype(operand.type), stream));
  }
  if (width == 2) {
    std::vector<uint16_t> words(count);
    for (size_t e = 0; e < count; ++e) words[e] = static_cast<uint16_t>(word(e));
    return wrap(mx::view(mx::array(words.data(), dims(operand.shape), mx::uint16), dtype(operand.type), stream));
  }
  if (width == 4) {
    std::vector<uint32_t> words(count);
    for (size_t e = 0; e < count; ++e) words[e] = static_cast<uint32_t>(word(e));
    return wrap(mx::view(mx::array(words.data(), dims(operand.shape), mx::uint32), dtype(operand.type), stream));
  }
  if (width == 8) {
    std::vector<uint64_t> words(count);
    for (size_t e = 0; e < count; ++e) words[e] = word(e);
    return wrap(mx::view(mx::array(words.data(), dims(operand.shape), mx::uint64), dtype(operand.type), stream));
  }
  THROW_EXCEPTION("MLX holds runtime state only in 8-, 16-, 32-, or 64-bit words");
  return nullptr;
}
}  // namespace

// Admission is the one ExprOp/TensorOp coverage question (ADR-0141): the
// row's KernelSpec body resolves for the slot and this lane's table has a
// statement for every node that reaches an output. No row->category switch
// runs here; a row whose program needs a primitive this lane's table does
// not translate simply does not lower, and the segment declines.
SegmentAnalysis MlxIRBuilder::analyzeSegment(NativeSlot* slots,int start,int end,int total,NDArray** ext,int ne,NDArray** outputs,int no,
                                             const mx::Stream& stream, const DeviceProfile& device) {
  SegmentAnalysis a;
  a.canCompile = end >= start;
  if (!a.canCompile) { a.failureReason = "empty MLX segment"; return a; }
  // A native-supplied draw advances the segment's staged generator only when
  // MLX evaluates it, so no generated draw after it can bind its state at
  // build time (buildGraph's stagedGenerators order).
  bool suppliedDrawBefore = false;
  for (int i=start;i<=end;++i) {
    if (!placedOnStream(slots[i], stream)) {
      a.canCompile=false; a.failureReason="MLX segment spans different target devices"; return a;
    }
    // A slot central admission admits as a native region runs as one (same
    // decision buildGraph realizes); every other slot is the table's.
    const RowDispatch dispatch = dispatchSlot(device, slots, i, total, outputs, no, ext, ne);
    // true: must agree with emitMlxNativeSupplier's own admission
    // (MlxKernelExprLane.cpp), which now binds a stateful slot's live
    // generator at its own deferred dispatch point instead of declining it --
    // disagreeing here would admit at buildGraph time what this analysis
    // already declined, or vice versa.
    const bool supplied = !mlxNativeRegionOf(dispatch).empty();
    std::string why = !supplied
                          ? mlxDispatchRejection(dispatch)
                          : nativeSlotRegionRejection(slots[i], /*callerBindsRandomGenerator=*/true);
    if (why.empty() && !supplied && suppliedDrawBefore && drawsGeneratorState(dispatch))
      why = "its generated draw follows a native-supplied draw whose generator state exists only at evaluation";
    if (supplied && suppliedDraw(slots[i])) suppliedDrawBefore = true;
    const bool admitted = why.empty();
    if (!admitted) {
      a.canCompile=false; a.failureReason="slot "+std::to_string(i)+": "+why; return a;
    }
  }
  return a;
}
// Delegates to the central GraphAnalysisUtils helper (also used by
// CpuIRBuilder via cpuKernelExternallyVisibleOutputs). This lane's former
// private walk scanned every slot outside [start,end] on both sides, but
// NativeDynamicShapePlan.h's wiring contract ("Index conventions for
// inputSourceIndices: >= 0: index into the flat outputSlots array (from a
// prior op's output)") guarantees a non-negative source index is always
// strictly less than its consumer's own slot index. A slot before `start`
// can therefore never consume an output produced within [start,end], so
// scanning only i > endSlot (as GraphAnalysisUtils does) is equivalent for
// every valid plan.
std::unordered_set<int> MlxIRBuilder::computeExternallyVisibleOutputs(NativeSlot* slots,int start,int end,int total,
                                                                      NDArray** ext,int ne,NDArray** outputs,int no) {
  return GraphAnalysisUtils::computeExternallyVisibleOutputs(slots, start, end, total, ext, ne, outputs, no);
}
std::shared_ptr<void> MlxIRBuilder::ndArrayToMlxArray(NDArray* input, const mx::Stream& stream) {
  if(!input || !mlxHasStorageType(input->dataType())) return nullptr;
  // This is the framework/SDK storage boundary, not an op-local transfer.
  NDArray::preparePrimaryUse({}, {input});
  mx::Shape shape(input->shapeOf(),input->shapeOf()+input->rankOf());
  const auto type=dtype(input->dataType());
  const mx::Stream arrayStream=boundaryStream(type,stream);
  if(input->isEmpty()) return wrap(mx::zeros(shape,type,arrayStream));
  NDArray* contiguous=input;
  // graph::isDenseCOrderOperand (graph/NativeRegionStaging.h): the one
  // shared dense-C-order predicate every graph-partition backend's
  // contiguity check reads; ignores size-1 axes, unlike
  // shape::strideDescendingCAscendingF directly.
  const bool copied=!isDenseCOrderOperand(input);
  if(copied) contiguous=input->dup('c');
  // Equal-width integer construction + bit-view retains BF16/NaN payloads
  // without any conversion, and does not flatten byte counts into a 32-bit
  // shape dimension. MLX owns the copy before the framework temporary dies.
  try {
    std::optional<mx::array> bits;
    // The width fact comes from the one ElementTypeTable (ADR-0154), the
    // same storageBits switch MlxKernelExprLane.cpp's bitcast path already
    // reads, not a locally re-derived byte count.
    switch (kernelspec::elementTypeInfo(input->dataType()).storageBits) {
      case 8: bits.emplace(static_cast<const uint8_t*>(contiguous->buffer()),shape,mx::uint8); break;
      case 16: bits.emplace(static_cast<const uint16_t*>(contiguous->buffer()),shape,mx::uint16); break;
      case 32: bits.emplace(static_cast<const uint32_t*>(contiguous->buffer()),shape,mx::uint32); break;
      case 64: bits.emplace(static_cast<const uint64_t*>(contiguous->buffer()),shape,mx::uint64); break;
      default: THROW_EXCEPTION("MLX bridge has no storage carrier of this width");
    }
    auto value=wrap(mx::view(*bits,type,arrayStream));
    if(copied) delete contiguous;
    NDArray::registerPrimaryUse({}, {input});
    return value;
  } catch (...) {
    if(copied) delete contiguous;
    throw;
  }
}
bool MlxIRBuilder::matchesOutputContract(const Array& value,NDArray* output,std::string* reason) {
  std::string why;
  if(!value || !output) why="MLX result or framework output is absent";
  else if(!mlxHasStorageType(output->dataType())) why="output dtype has no MLX storage type";
  else if(unwrap(value).dtype()!=dtype(output->dataType())) why="MLX result dtype differs from output";
  else if(unwrap(value).shape()!=mx::Shape(output->shapeOf(),output->shapeOf()+output->rankOf())) why="MLX result shape differs from output";
  if(reason) *reason=why;
  return why.empty();
}
void MlxIRBuilder::mlxArrayToNDArray(const Array& value,NDArray* output, const mx::Stream& stream) {
  std::string why;
  if(!matchesOutputContract(value,output,&why)) THROW_EXCEPTION(why.c_str());
  auto a=mx::contiguous(unwrap(value),false,boundaryStream(unwrap(value).dtype(),stream)); mx::eval(a);
  if(a.size()==0) return;
  // A view may share bytes outside its logical extent. Preserve those bytes
  // before publishing the host write to the framework's buffer lifecycle.
  NDArray::preparePrimaryUse({output}, {}, true);
  if(isDenseCOrderOperand(output)) {
    std::memcpy(output->buffer(),a.data<void>(),a.nbytes());
    NDArray::registerPrimaryUse({output});
    return;
  }
  auto* bytes=static_cast<const uint8_t*>(a.data<void>());
  const LongType width=DataTypeUtils::sizeOf(output->dataType());
  auto* dest=static_cast<uint8_t*>(output->buffer());
  for(LongType j=0;j<output->lengthOf();++j) {
    LongType coord[SD_MAX_RANK]={}; INDEX2COORDS(j,output->rankOf(),output->shapeOf(),coord);
    LongType offset=0; COORDS2INDEX(output->rankOf(),output->stridesOf(),coord,offset);
    std::memcpy(dest+offset*width,bytes+j*width,width);
  }
  NDArray::registerPrimaryUse({output});
}
std::unordered_set<int> MlxIRBuilder::immutableExternalSources(NativeSlot* slots,int start,int end) {
  std::unordered_set<int> constant;
  std::unordered_set<int> mutableRead;
  for(int i=start;i<=end;++i) {
    const auto& wiring=slots[i].wiring;
    for(int k=0;k<wiring.numInputs;++k) {
      const int source=wiring.inputSourceIndices[k];
      if(source>=0) continue;
      if(wiring.inputSourceTypes!=nullptr && wiring.inputSourceTypes[k]==SOURCE_CONSTANT) constant.insert(source);
      else mutableRead.insert(source);
    }
  }
  for(int source : mutableRead) constant.erase(source);
  return constant;
}
namespace {
// The bridge array of an immutable plan source: the retained one while the
// source is still the array, buffer, shape and content it was copied from,
// otherwise a fresh copy that replaces it.
Array retainedInput(MlxIRBuilder::RetainedInputs& retained,int source,NDArray* input,const mx::Stream& stream) {
  if(!input) return nullptr;
  auto& entry=retained.entries[source];
  const DataBuffer* storage=input->dataBuffer();
  const uint64_t generation=storage!=nullptr ? storage->contentGeneration() : 0;
  const LongType writeTick=storage!=nullptr ? storage->lastWriteTick() : 0;
  if(entry.value && entry.array==input && entry.hostBuffer==input->buffer() && entry.shapeInfo==input->shapeInfo() &&
     entry.contentGeneration==generation && entry.lastWriteTick==writeTick) {
    return entry.value;
  }
  entry=MlxIRBuilder::RetainedInputs::Entry();
  Array value=MlxIRBuilder::ndArrayToMlxArray(input,stream);
  if(!value) return nullptr;
  // Recorded after the copy: the bridge brings the host side current first,
  // and that is the storage the MLX array was copied from.
  storage=input->dataBuffer();
  entry.value=value;
  entry.array=input;
  entry.hostBuffer=input->buffer();
  entry.shapeInfo=input->shapeInfo();
  entry.contentGeneration=storage!=nullptr ? storage->contentGeneration() : 0;
  entry.lastWriteTick=storage!=nullptr ? storage->lastWriteTick() : 0;
  DSP_DIAG(EXECUTE, "MlxIRBuilder: retained bridge array for immutable source %d (%lld elements)",
           source, static_cast<long long>(input->lengthOf()));
  return value;
}
// ADR-0141 storage-view operand: a kernel operand may read or write an array
// as the same-width signed integer of its storage (type = INTn, liveType = the
// array's dtype). The bridge arrays and the framework outputs stay at the
// ARRAY's dtype (ndArrayToMlxArray, matchesOutputContract, mlxArrayToNDArray
// are keyed by it); this re-types a value across that boundary as bits, an
// exact mx::view between equal-width dtypes, never a conversion.
Array asStorageType(const Array& value, mx::Dtype target, const mx::Stream& stream) {
  if (!value) return value;
  const mx::array& held = unwrap(value);
  if (held.dtype() == target) return value;
  if (held.dtype().size() != target.size())
    THROW_EXCEPTION("MLX storage view needs equal-width element types");
  return wrap(mx::view(held, target, held.dtype() == mx::float64 ? boundaryStream(held.dtype(), stream)
                                                                  : boundaryStream(target, stream)));
}
}  // namespace
MlxIRBuilder::MlxGraph MlxIRBuilder::buildGraph(NativeSlot* slots,int start,int end,int total,NDArray** ext,int ne,NDArray** outputs,int no,
                                               const mx::Stream& stream, const DeviceProfile& device, RetainedInputs* retained,
                                               std::vector<RowDispatch>* generatedDispatches) {
  MlxGraph graph;
  Surface s{slots,total,outputs,no,ext,ne};
  std::unordered_set<int> producers;
  std::unordered_map<int,Array> bindings;
  // Range-level admission on exactly the live range this call is about to
  // bind and emit (ADR-0141 §7.3's working-set check, admitDispatchRange's
  // dispatchWorkingSetRejection for a DELEGATION lane). The per-slot loop
  // below only re-derives mlxNativeRegionOf's per-member decision; it never
  // asked whether the whole range's combined output working set admits, and
  // this eager caller has no plan-time shape cache to run the full planner
  // laneSegmentAdmission against.
  if (end >= start) {
    std::vector<RowDispatch> rangeMembers;
    rangeMembers.reserve(static_cast<size_t>(end - start + 1));
    for (int i = start; i <= end; ++i)
      rangeMembers.push_back(dispatchSlot(device, slots, i, total, outputs, no, ext, ne));
    const std::unordered_set<int> visible = computeExternallyVisibleOutputs(slots, start, end, total, ext, ne, outputs, no);
    const std::vector<LongType> published(visible.begin(), visible.end());
    const std::string rangeRejection = admitRangeOnRegisteredLane(kEngineMlx, rangeMembers, published).text();
    if (!rangeRejection.empty())
      THROW_EXCEPTION(("MLX range admission: " + rangeRejection).c_str());
  }
  for(int i=start;i<=end;++i) for(int o=0;o<slots[i].wiring.numOutputs;++o) producers.insert(slots[i].wiring.outputSlotIndices[o]);
  auto resolve=[&](int source)->Array {
    auto it=graph.outputArrays.find(source);
    if(it!=graph.outputArrays.end()) return it->second;
    // An internal edge must use the lazy SSA value, never a stale framework
    // output left from a preceding invocation.
    if(producers.count(source)) THROW_EXCEPTION("MLX plan is not in dependency order");
    auto bound=bindings.find(source);
    if(bound!=bindings.end()) return bound->second;
    // A plan constant keeps its bridge copy across executions (RetainedInputs);
    // every other external source is copied from this call's contents.
    auto a=retained!=nullptr && retained->immutableSources.count(source)
               ? retainedInput(*retained,source,s.array(source),stream)
               : ndArrayToMlxArray(s.array(source),stream);
    if(!a) { const std::string why="MLX unbound external plan source "+std::to_string(source); THROW_EXCEPTION(why.c_str()); }
    bindings.emplace(source,a);
    return a;
  };
  // Native supply remains explicit and separately audited. Every generated
  // program consumes a centrally bound RowDispatch through the same typed
  // admission/emission/lifecycle path; no family is reconstructed here.
  for(int i=start;i<=end;++i) {
    auto& slot=slots[i];
    if(!placedOnStream(slot,stream)) THROW_EXCEPTION("MLX segment target differs from its stream");
    const std::string prefix="MLX slot "+std::to_string(i)+": ";
    try {
      std::vector<Array> in(slot.wiring.numInputs);
      const auto dispatch=dispatchSlot(device,slots,i,total,outputs,no,ext,ne);
      const std::string supplier=mlxNativeRegionOf(dispatch);
      // A native-supplied slot runs the native op over its operands at the
      // arrays' own dtypes; a storage-view operand has no such reading.
      if(!supplier.empty()) {
        for(const auto* operands : {&dispatch.slot.inputs,&dispatch.slot.outputs})
          for(const auto& operand : *operands)
            if(operand.liveType!=DataType::UNKNOWN)
              THROW_EXCEPTION("a native-supplied slot cannot read or write a storage-view operand");
      }
      // Bind data, not descriptor-declared shape controls. Source IDs retain
      // the plan's negative external-input convention; no arg-list renumbering.
      for(int k=0;k<slot.wiring.numInputs;++k) {
        in[k]=resolve(slot.wiring.inputSourceIndices[k]);
        // A storage-view operand reads the array's bytes as its view type.
        if(k<static_cast<int>(dispatch.slot.inputs.size()) && dispatch.slot.inputs[k].liveType!=DataType::UNKNOWN) {
          const auto& operand=dispatch.slot.inputs[k];
          NDArray* live=s.array(slot.wiring.inputSourceIndices[k]);
          if(live!=nullptr && !kernelspec::operandBindsLive(operand,live->dataType()))
            THROW_EXCEPTION("a storage-view operand does not bind the array it reads");
          in[k]=asStorageType(in[k],dtype(operand.type),stream);
        }
      }
      std::vector<MlxKernelExprOutput> out;
      for(int o=0;o<slot.wiring.numOutputs;++o) {
        auto* a=s.array(slot.wiring.outputSlotIndices[o]);
        if(!a) THROW_EXCEPTION("MLX output shape/dtype is not bound");
        // The program writes a storage-view output as its view type; the
        // framework array keeps its own dtype (re-typed back below).
        const bool viewOutput=o<static_cast<int>(dispatch.slot.outputs.size()) &&
                              dispatch.slot.outputs[o].liveType!=DataType::UNKNOWN;
        if(viewOutput && !kernelspec::operandBindsLive(dispatch.slot.outputs[o],a->dataType()))
          THROW_EXCEPTION("a storage-view output operand does not bind the array it writes");
        out.push_back({viewOutput ? dispatch.slot.outputs[o].type : a->dataType(),
                       std::vector<LongType>(a->shapeOf(),a->shapeOf()+a->rankOf())});
      }
      std::string why;
      std::vector<Array> values;
      // The inputs a generated program wrote in place, by kernel input ordinal (MlxKernelExprIo::writtenInputs).
      std::vector<std::pair<int,Array>> writtenInputs;
      if(!supplier.empty()) {
        RandomGenerator* generator=nullptr;
        if(suppliedDraw(slot) && slot.runtimeRandomGenerator!=nullptr) {
          generator=stagedGenerator(graph,slot.runtimeRandomGenerator);
          graph.evaluationDrawn.insert(slot.runtimeRandomGenerator);
        }
        values=emitMlxNativeSupplier(slot,in,out,generator,stream,why); graph.suppliedSlots[i]=supplier;
      } else {
        // The dispatch kernel's RUNTIME_STATE inputs follow the slot's tensor
        // inputs (dispatchKernelOf), from the same central bytes every lowering
        // lane binds through the shared kernelspec::RuntimeStateStaging policy
        // (RuntimeStateStaging.h): GENERATOR words come from the staged copy,
        // which the bind then advances for the next one in order. A failed
        // emission below still only discards this never-committed graph, so
        // advancing the staged copy here rather than after emission changes
        // nothing observable (buildGraph's catch always rethrows, so the whole
        // graph -- including graph.staging -- is discarded without commit).
        const auto live=slot.args.runtimeIArgs();
        if(kernelspec::runtimeStateMemberNeedsGenerator(dispatch)) {
          if(slot.runtimeRandomGenerator==nullptr) THROW_EXCEPTION("central GENERATOR input has no live plan generator");
          if(graph.evaluationDrawn.count(slot.runtimeRandomGenerator))
            THROW_EXCEPTION("generated draw follows a native-supplied draw on one generator after admission");
        }
        const std::vector<std::vector<uint8_t>> operandBytes =
            graph.staging.bind(dispatch, slot.runtimeRandomGenerator, live, slot.args.runtimeTArgs());
        for(size_t state=0;state<dispatch.runtimeState.size();++state) {
          in.push_back(runtimeStateArray(operandBytes[state],dispatch.runtimeState[state],stream));
        }
        // An output the program reads before it writes it (an in-place record) reads the content its array held before
        // the slot; the inputs it writes in place come back through `io` (the lane's kernelspec::LaneInputWrite).
        MlxKernelExprIo io;
        io.priorOutput=[&](int output)->Array {
          NDArray* prior=s.array(slot.wiring.outputSlotIndices[output]);
          if(prior==nullptr) THROW_EXCEPTION("MLX output prior content is not bound");
          Array held=ndArrayToMlxArray(prior,stream);
          // A storage-view output is read as its view type, as the program writes it.
          if(output<static_cast<int>(dispatch.slot.outputs.size()) && dispatch.slot.outputs[output].liveType!=DataType::UNKNOWN)
            held=asStorageType(held,dtype(dispatch.slot.outputs[output].type),stream);
          return held;
        };
        values=emitMlxKernelExprSlot(slot,dispatch,in,out,stream,why,&io);
        writtenInputs=std::move(io.writtenInputs);
      }
      if(values.empty()) { if(why.empty()) why="KernelSpec has no executable MLX program"; THROW_EXCEPTION(why.c_str()); }
      if(values.size()!=static_cast<size_t>(slot.wiring.numOutputs)) THROW_EXCEPTION("MLX program output arity differs from its row");
      for(size_t o=0;o<values.size();++o) {
        std::string why;
        NDArray* outputArray=s.array(slot.wiring.outputSlotIndices[o]);
        // An output the plan elided (ADR-0141) is the slot executor's payload-less placeholder (ARRAY_EMPTY over its
        // logical extents): nothing reads it and it has no bytes to receive, so its value is never published -- the
        // lane bound it only so the program's arity holds (bindEmptyOutputs). No later slot consumes an elided output.
        if(o<dispatch.slot.optionalOutputs.size() && dispatch.slot.optionalOutputs[o]!=0 && outputArray!=nullptr &&
           outputArray->isEmpty())
          continue;
        Array value=values[o];
        // A storage-view output is held at the array's dtype from here on, so
        // consumers, matchesOutputContract and mlxArrayToNDArray see the dtype
        // the framework array has; the bits are unchanged (mx::view).
        if(o<dispatch.slot.outputs.size() && dispatch.slot.outputs[o].liveType!=DataType::UNKNOWN && outputArray!=nullptr)
          value=asStorageType(value,dtype(outputArray->dataType()),stream);
        if(!matchesOutputContract(value,outputArray,&why)) THROW_EXCEPTION(why.c_str());
        graph.outputArrays[slot.wiring.outputSlotIndices[o]]=value;
      }
      // The inputs the program wrote in place (kernelspec::LaneInputWrite), each the whole updated tensor of one plan
      // source. A source an earlier slot of this range produced is that output's value from here on (published with
      // the outputs, in program order); any other is an input array executeSegment copies the value into after them
      // (MlxGraph::writtenInputs). Either way a later slot that reads the source reads the write, as it would the
      // buffer native wrote.
      for(const auto& written : writtenInputs) {
        const int ordinal=written.first;
        // Kernel inputs past the slot's tensor inputs are RUNTIME_STATE operands: staged copies, never written back.
        if(ordinal<0 || ordinal>=slot.wiring.numInputs) THROW_EXCEPTION("MLX program wrote a runtime-state operand");
        const int source=slot.wiring.inputSourceIndices[ordinal];
        if(slot.wiring.inputSourceTypes!=nullptr && slot.wiring.inputSourceTypes[ordinal]==SOURCE_CONSTANT)
          THROW_EXCEPTION("MLX program wrote a plan constant in place");
        NDArray* target=s.array(source);
        if(target==nullptr) THROW_EXCEPTION("MLX written input is not bound to a framework array");
        Array value=written.second;
        // A storage-view operand is written as its view type; the array keeps its own dtype (as for an output).
        if(ordinal<static_cast<int>(dispatch.slot.inputs.size()) && dispatch.slot.inputs[ordinal].liveType!=DataType::UNKNOWN)
          value=asStorageType(value,dtype(target->dataType()),stream);
        std::string mismatch;
        if(!matchesOutputContract(value,target,&mismatch)) THROW_EXCEPTION(mismatch.c_str());
        if(producers.count(source)) {
          graph.outputArrays[source]=value;
        } else {
          graph.writtenInputs[source]=value;
          bindings.insert_or_assign(source,value);
        }
      }
      if(supplier.empty() && generatedDispatches!=nullptr) generatedDispatches->push_back(dispatch);
    } catch(const std::exception& e) { const std::string why=prefix+e.what(); THROW_EXCEPTION(why.c_str()); }
  }
  graph.valid=true;
  return graph;
}
}  // namespace graph
}  // namespace sd
#endif
