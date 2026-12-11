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

// The slot, as a value (RowDispatch.h section 1). Its own header so every
// contract describer can take the descriptor itself: RowDispatch.h includes
// the contract headers, and a contract header includes this one.

#ifndef LIBND4J_KERNELSPEC_SLOT_DESCRIPTOR_H
#define LIBND4J_KERNELSPEC_SLOT_DESCRIPTOR_H

#include <array/DataType.h>
// SlotFlags and FusedChain only: a descriptor holds no NativeSlot.
#include <graph/NativeSlotValues.h>
#include <graph/GraphCompilationPolicy.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/KernelSpec.h>
#include <ops/declarable/InputRole.h>
#include <ops/declarable/OpTraits.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// One tensor operand of a slot: what admission and emission may know about
// it. `values` holds the operand's elements (as doubles) only when admission
// may read them -- a constant external input or a frozen-constant slot's
// output feeding an axes / shape / index argument, exactly the sources the
// contract describers already accept. Everything else leaves it empty.
// DATA: a tensor operand of the op. RUNTIME_STATE: state the program reads
// that the plan refreshes before every replay through the existing
// external-input refresh path (a RandomGenerationContract program's root /
// node words, RandomStreamSource layout, or a per-call value such as a decode
// step's sampling seed: RuntimeStateContent); never baked into a graph or a
// plan-cache key (the POSITION_WORD contract). STATUS_RECORD: the device's
// kernel status record (execution/KernelStatusRecord.h), INT32
// [KERNEL_STATUS_WORDS], which a producer refusing an out-of-range request
// claims from its kernel (RowDispatch::kernelStatus). The lane binds it to the
// record its device owns; the plan never refreshes, stages, keys or reads it,
// and it carries no IArg (a binding-only operand, ADR-0194 section 6b).
enum class OperandRole : uint8_t { DATA = 0, RUNTIME_STATE = 1, STATUS_RECORD = 2 };

// What one RUNTIME_STATE operand holds (section 2b, runtimeStateBytes):
//   GENERATOR         UINT32 [4]: the draw's generator words, root lo/hi then
//                     node lo/hi.
//   STEP_SEED         UINT32 [2]: the token sampler's root seed for this call,
//                     as its two words lo then hi
//                     (a positive seed IArg, tokenSampleStepSeed(seed, step)
//                     in a decode loop), used as-is: the draw is
//                     tokenSampleUniform(stepSeed, row, draw).
//   GENERATED_OFFSET  INT32 [1]: the decode policy's generatedOffset for this
//                     call; the stop-id gate is generatedOffset < minNewTokens.
//   SHAPE_TABLE       INT32 or INT64 [words]: the runtime shape table
//                     (RuntimeShapeTable.h, ADR-0194) -- every slot input's and
//                     output's [offset, extents, strides], INT32 under the
//                     narrow index-width class and INT64 under the wide one,
//                     so a compiled program reads its extents as runtime values
//                     and never as constants of its text.
//   BOUND_WORDS       T [1], one operand per word (T: input 0's storage): a
//                     scalarBoundCompareInputs row's tArg bounds (clipbyvalue)
//                     as the words its body reads, v_lo, v_hi, c_lo, c_hi in
//                     that order (kernelspec::scalarBoundWordBits over
//                     clip_bound_words.h, the words native clips with), from
//                     the execution's live tArgs. A plan value: it never
//                     enters a compiled program's text or identity.
//   TOKEN_PARAMS      AccT [N]: runtime sampling/filter parameters (invTemperature,
//                     topK, topP, topK-1 for TOKEN_SAMPLER; penalties/minP/typicalP/
//                     xtc parameters for TOKEN_FILTER), so value-only config changes
//                     within one structural active/inactive class reuse one compiled
//                     pipeline.
enum class RuntimeStateContent : uint8_t {
  GENERATOR = 0,
  STEP_SEED,
  GENERATED_OFFSET,
  SHAPE_TABLE,
  BOUND_WORDS,
  TOKEN_PARAMS
};

struct SlotOperand {
  OperandRole role = OperandRole::DATA;
  // What the op reads this input as (ADR-0166 "Input roles"), stamped by RowDispatchDescribe from the op's own
  // declaration (OpDescriptor::inputRole). DATA on every output, every RUNTIME_STATE / STATUS_RECORD operand and every
  // input of an op-less slot. Delegation widens only a DATA operand (planDelegationOperandTypes); a non-DATA one takes
  // an exact value carrier, never a byte view or the data's compute type. A function of the op and its arguments, so it
  // enters no key.
  ::sd::ops::InputRole inputRole = ::sd::ops::InputRole::DATA;
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;    // logical extents
  std::vector<LongType> strides;  // element strides, one per axis
  LongType offset = 0;            // element offset from start of backing DataBuffer
  char order = 'c';
  // The block- or affine-quantized storage the operand holds (a packed ggml
  // weight: INT8 bytes of `quantFormat` blocks), from the op's declared
  // weight format (MatmulArgSpec::packedWeightFormatIArg names the iArg; the
  // packed operand is input 1). NONE: `type` alone describes the storage.
  QuantFormat quantFormat = QuantFormat::NONE;
  bool valuesKnown = false;
  std::vector<double> values;
  // The operand's values cannot change without a recompile: a constant
  // source, or an external shape control (dsp::isExternalShapeControlInput)
  // whose values are part of the segment identity. Only such an operand's
  // values bound an index graph's inputs (positionIndexBounds).
  bool valuesKeyed = false;
  // Keyed, but described without its array (admission from shape records):
  // the description built at compile time, which holds the values, decides.
  bool valuesPending = false;
  // The least and greatest of a keyed integer operand's values, when its
  // host-current array was read (keyedRangeKnown). positionIndexBounds
  // (RowDispatchTemplates.h) reads them; a contract describer reads `values`,
  // which this never widens.
  bool keyedRangeKnown = false;
  double keyedMin = 0.0;
  double keyedMax = 0.0;
  // The plan wiring, as a number: an input's source (>= 0 the flat output
  // index of the producing slot's output, < 0 external input -(id + 1)); an
  // output's own flat output index. Ranges match producer outputs to
  // consumer inputs by it (planDispatchRange). kUnwiredOperand when the
  // descriptor was not built from a plan.
  LongType id = kUnwiredOperand;
  static constexpr LongType kUnwiredOperand = static_cast<LongType>(-(1LL << 62));
  // The shapeInfo's ARRAY_EMPTY flag: the array holds no storage whatever its extents
  // (Nd4j.empty's rank-0 array, an omitted optional input, an elided optional output's
  // placeholder). `elements()` still reports the extents' product; `empty()` honors both.
  bool flaggedEmpty = false;
  // The storage view (ADR-0141 "A storage-view operand"): the dtype of the
  // array this operand binds to when the kernel reads and writes it as `type`,
  // a different element type of the SAME storage width (an equal-width bitcast
  // reads a HALF array as its INT16 bits). UNKNOWN: the bound array's dtype is
  // `type` itself. Set only through viewAsStorageInteger below. Every check of
  // a live array against this operand goes through operandBindsLive, and every
  // array a backend allocates for it takes operandLiveType -- never `type`
  // alone.
  DataType liveType = DataType::UNKNOWN;

  LongType elements() const;
  bool empty() const { return flaggedEmpty || elements() == 0; }
  // `values` holds every element: the values every execution the description
  // covers shares (a constant source or a keyed shape control describeSlot
  // read). False for a runtime operand and a pending keyed operand.
  bool holdsValues() const {
    return valuesKnown && static_cast<LongType>(values.size()) == (empty() ? 0 : elements());
  }
};

// Whether an array of dtype `live` binds to `operand`: its own element type,
// or the live dtype its storage view reads at the same storage width. The one
// accept rule for every lane's live-vs-compiled operand check.
bool operandBindsLive(const SlotOperand& operand, DataType live);

// The dtype of the array bound to `operand`: liveType for a storage view,
// otherwise `type`. What a backend allocates for the operand.
DataType operandLiveType(const SlotOperand& operand);

// Reads `operand` as the signed integer of its storage width (INT8/16/32/64)
// when its type is not an integer (a float of any width, BOOL), recording the
// live dtype in liveType; an integer operand is left as it is. false, with the
// operand unchanged, when no signed integer has that width.
bool viewAsStorageInteger(SlotOperand& operand);

// Everything the dispatcher reads about a slot. A plain value: no
// NativeSlot, NDArray or pointer field, so it can be built from a live plan
// slot, from bound eager arrays, from a carrier op's attributes, or from a
// row's sample literals, and the same dispatchSlot answers all four.
struct SlotDescriptor {
  // The identity metaOpRow(opHash, legacyFamily, legacyOpNum) resolves.
  LongType opHash = 0;
  int legacyFamily = 0;
  int legacyOpNum = -1;
  std::string opName;
  // Dispatch-by-row-pointer (ADR-0137/ADR-0139 addendum): when set,
  // dispatchSlot uses this row directly and never calls metaOpRow at all --
  // for a transient, unregistered KernelSpec (TransientElementwiseRow.h) a
  // caller already holds by pointer, which opHash/legacyFamily/legacyOpNum
  // alone cannot name (they default to 0/LEGACY_NOT_SET/-1 for such a row,
  // and a registry lookup on those defaults must never resolve it). nullptr
  // (the default): unchanged metaOpRow resolution, exactly as before this
  // field existed. Every rebuild of this descriptor along the Vulkan eager/
  // record path (vulkanCarrierDescriptor's compilationSlotDescriptor copy,
  // VulkanSegmentRecorder::recordOp's second dispatchSlot(described) call)
  // is a plain copy of this struct, so the field survives automatically; it
  // is never re-derived or cleared.
  const KernelSpec* resolvedRow = nullptr;

  std::vector<SlotOperand> inputs;   // tensor inputs, in slot order
  std::vector<SlotOperand> outputs;  // outputs, in slot order
  // The plan's per-output demand (NativeSlotWiring::optionalOutputMask; empty when the
  // slot carries none): 1 marks an output the compiler elided as declared but not
  // demanded, so admission sees the same elision the runtime's optional-output
  // placeholders honor (ADR-0141).
  std::vector<uint8_t> optionalOutputs;
  // Exact input-view equivalence, discovered without reading payload values.
  std::vector<std::pair<int, int>> sameInputViews;

  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<uint8_t> bArgs;  // 0 / 1, in slot order
  std::vector<DataType> dArgs;
  std::vector<std::string> sArgs;

  // The plan's per-slot value state the describers read (all plain values):
  // the slot's flags, its committed fused chain (member codes, constant
  // secondaries) and its op-trait mask.
  graph::SlotFlags flags;
  graph::FusedChain fusedChain;
  uint64_t opTraits = 0;

  // The device the plan layer chose for this slot (a value: a lane emitting
  // inside an MLIR pass rebuilds it from its carrier attributes).
  // Admission checks every table entry's capability requirement against it.
  DeviceProfile device;

  // The artifact policy of the plan admitting this slot (describeLaneSlot copies
  // the request's compilationPolicy()). An emission probe that compiles reads it
  // so admission follows the build's own bundle-only / bundle / export contract;
  // the emission probe's cache keys it (EmissionProbe.h, ProbeKey). Every
  // descriptor built outside a plan keeps the standalone default.
  graph::GraphCompilationPolicy compilation;

  // Non-empty when the slot could not be described (an operand whose shape
  // is not recorded yet, an unresolvable source). dispatchSlot answers such
  // a descriptor NATIVE with this reason; nothing is guessed.
  std::string rejection;
};

// The KernelSpec row a descriptor names: resolvedRow when set, else
// metaOpRow(opHash, legacyFamily, legacyOpNum). The one resolution
// dispatchSlot and every contract describer use.
const KernelSpec* slotRow(const SlotDescriptor& slot);

// Whether the slot's output shape is read from its input values: the
// per-instance resolved flag, or an op whose output element count is itself
// runtime data (OP_TRAIT_DYNAMIC_OUTPUT_SIZE). NativeSlot::hasValueDependentShape's
// rule over the descriptor's values.
bool slotHasValueDependentShape(const SlotDescriptor& slot);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SLOT_DESCRIPTOR_H
