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

//
// @author raver119@gmail.com
//

#ifndef LIBND4J_OPDESCRIPTOR_H
#define LIBND4J_OPDESCRIPTOR_H
#include <array/DataType.h>
#include <graph/generated/node_generated.h>
#include <helpers/helper_hash.h>
#include <ops/InputType.h>
#ifndef __JAVACPP_HACK__
#include <ops/declarable/InputRole.h>
#include <ops/declarable/OpTraits.h>
#include <system/PointerValidation.h>
#endif

#ifndef __JAVACPP_HACK__
#include <cstdlib>
#endif
#include <initializer_list>
#include <string>
#include <vector>
#include <utility>

namespace sd {

// Forward declarations only: this header is transitively included by every
// declarable op translation unit, so it must not pull in the much heavier
// graph/NativeDynamicShapePlan.h just to name the parameter types of
// OpDescriptor::ViewOffsetFn below.
class NDArray;
namespace graph {
struct NativeSlot;
}

namespace ops {

#ifndef __JAVACPP_HACK__
// Op-owned view-offset channel (OP_TRAIT_VIEW_PRODUCING). A VIEW_PRODUCING op
// registers one function (via OpDescriptor::setViewOffsetFn, typically from its
// own DECLARE_TYPES block) that computes its result view's element offset
// relative to input0's OWN offset -- not an absolute offset. The executor
// (NativeDynamicShapePlan_slotexec.cpp tryCreateViewForSlot /
// isExactExistingViewForSlot) calls this generically for ANY op carrying
// OP_TRAIT_VIEW_PRODUCING; it never special-cases an op name or a narrower
// trait such as OP_TRAIT_SLICE. A null function pointer (the default) means
// "the view always starts at input0's own offset" -- true for reshape,
// permute, transpose, squeeze, expand_dims, flatten_2d, reshape_as, and
// reshape_no_copy, none of which need to register anything. Ops whose view
// can start elsewhere (strided_slice, create_view) register their own
// op-local offset function. A negative return means "no view is possible for
// this call" (triggers the dense/copy fallback). NDArray and NativeSlot are
// forward-declared above rather than included: this header is transitively
// included by every declarable op translation unit, and pulling in the much
// heavier graph/NativeDynamicShapePlan.h here would be a disproportionate
// cost just to name two parameter types.
using ViewOffsetFn = LongType (*)(const sd::graph::NativeSlot& slot, NDArray* input0, NDArray** inputs,
                                   int numInputs);

// Op-owned VALUE-input classifier, set via OpDescriptor::setValueInputFn.
// Most ops with a fixed input layout declare VALUE inputs with the plain
// index-list setValueInputs instead; this callback exists only for an op
// whose VALUE/INDEX split cannot be written as a fixed list because an
// earlier optional input shifts a later one's position (lstmLayer's seqLen
// slides with hasBiases). Returns true iff the wired input at `index` is a
// VALUE operand given the call's B-arguments.
using ValueInputFn = bool (*)(int index, const std::vector<bool>& bArgs);

// FP8 legalization (ADR-0166, "FP8 legalization"). FLOAT8 / FLOAT8_E5M2 are storage types with no arithmetic
// kernel in the shared type lists (types.h keeps SD_FP8_TYPES_L out of them), so an op that admits FP8 only through
// ANY has no FP8 kernel of its own. The op declares in its own DECLARE_TYPES how DeclarableOp::execute runs a call
// holding FP8 arrays; nothing infers the mode from traits or from a list of rows.
//   NONE           the default: execute() leaves the call untouched.
//   STORAGE_COPY   the op moves elements without reading their values: every FP8 operand runs as a UINT8 view of
//                  its own bytes, so every code (NaN payloads, -0, subnormals, e5m2 infinities) is copied bit for bit.
//   WIDEN_COMPUTE  every FP8 operand that is not a VALUE input (ValueInputDtypeGuard converts those) converts
//                  exactly to FLOAT32 and every FP8 output is computed in FLOAT32, then rounded into its array once.
//   ACCUMULATOR    the accumulator opt-in: as WIDEN_COMPUTE, computing in max(FLOAT32, the result type of the
//                  non-FP8 floating inputs); the op admits a caller-supplied FP8 output on its floating outputs.
enum class Fp8Legalization : uint8_t { NONE = 0, STORAGE_COPY = 1, WIDEN_COMPUTE = 2, ACCUMULATOR = 3 };

// Per-call mode for an op whose legalization depends on its arguments (pad: a T-argument pad value is a number the
// byte view cannot encode; scatter_update: op codes 0-5 compute). It MUST be a pure function of the call's dtypes and
// arguments and never read array values or contents, so eager execution, DSP plan build and capture decide the
// same mode. A mode the op did not declare possible (setFp8LegalizationFn) throws, naming the op.
using Fp8LegalizationFn = Fp8Legalization (*)(const std::vector<DataType>& inputTypes,
                                              const std::vector<DataType>& outputTypes,
                                              const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                              const std::vector<bool>& bArgs);
#endif

class SD_LIB_EXPORT OpExecTrace {
 public:
  std::vector<const LongType*> *inputShapeBuffers;
  std::vector<const LongType*> *outputShapeBuffers;
  const std::string *opName;
  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<DataType> dArgs;
  std::vector<bool> bArgs;
  std::vector<std::string> sArguments;
  int opType = -1;


#ifndef __JAVACPP_HACK__
  OpExecTrace(std::vector<const LongType*> *inputShapeBuffers,
              std::vector<const LongType*> *outputShapeBuffers,
              const std::string *opName) {
    this->inputShapeBuffers = inputShapeBuffers;
    this->outputShapeBuffers = outputShapeBuffers;
    this->opName = opName;

  }

  OpExecTrace(std::vector<const LongType*> *inputShapeBuffers,
              std::vector<const LongType*> *outputShapeBuffers,
              const std::string *opName,
              std::vector<LongType> *iArgs,
              std::vector<double> *tArgs,
              std::vector<bool> *bArgs,
              std::vector<std::string> *sArgs,
              int opType) {
    this->inputShapeBuffers = inputShapeBuffers;
    this->outputShapeBuffers = outputShapeBuffers;
    this->opName = opName;
    this->opType = opType;
    for(size_t i = 0; i < tArgs->size(); i++) {
      this->tArgs.push_back(tArgs->at(i));
    }

    for(size_t i = 0; i < bArgs->size(); i++) {
      this->bArgs.push_back(bArgs->at(i));
    }

    for(size_t i = 0; i < iArgs->size(); i++) {
      this->iArgs.push_back(iArgs->at(i));
    }

    for(size_t i = 0; i < sArgs->size(); i++) {
      this->sArguments.push_back(sArgs->at(i));
    }

  }
#endif

  OpExecTrace() = default;

  ~OpExecTrace() {
    if (inputShapeBuffers != nullptr) {
      delete inputShapeBuffers;
      inputShapeBuffers = nullptr;
    }
    if (outputShapeBuffers != nullptr) {
      delete outputShapeBuffers;
      outputShapeBuffers = nullptr;
    }
  }



  std::vector<const LongType*>* getInputShapeBuffers() const { return inputShapeBuffers; }
  void setInputShapeBuffers(std::vector<const LongType*>* inputShapeBuffersIn) {
    OpExecTrace::inputShapeBuffers = inputShapeBuffersIn;
  }
  std::vector<const LongType*>* getOutputShapeBuffers() const { return outputShapeBuffers; }
  void setOutputShapeBuffers(std::vector<const LongType*>* outputShapeBuffersIn) {
    OpExecTrace::outputShapeBuffers = outputShapeBuffersIn;
  }
  const std::string* getOpName() const { return opName; }
  void setOpName(const std::string* opNameIn) { OpExecTrace::opName = opNameIn; }
  const std::vector<LongType>& getIArgs() const { return iArgs; }
  void setIArgs(const std::vector<LongType>& iArgsIn) { OpExecTrace::iArgs = iArgsIn; }
  const std::vector<double>& getTArgs() const { return tArgs; }
  void setTArgs(const std::vector<double>& tArgsIn) { OpExecTrace::tArgs = tArgsIn; }
  const std::vector<DataType>& getDArgs() const { return dArgs; }
  void setDArgs(const std::vector<DataType>& dArgsIn) { OpExecTrace::dArgs = dArgsIn; }
  const std::vector<bool>& getBArgs() const { return bArgs; }
  void setBArgs(const std::vector<bool>& bArgsIn) { OpExecTrace::bArgs = bArgsIn; }
  const std::vector<std::string>& getSArguments() const { return sArguments; }
  void setSArguments(const std::vector<std::string>& sArgumentsIn) { OpExecTrace::sArguments = sArgumentsIn; }
  int getOpType() const { return opType; }
  void setOpType(int opTypeIn) { OpExecTrace::opType = opTypeIn; }
};

/**
 *   This class is very basic info holder for ops. bean/pojo pretty much.
 *
 */
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT OpDescriptor {
 protected:
  /** Native-only input-mutation metadata, separate from ordinary outputs. */
  struct InputWriteGroup {
    std::vector<int> indices;
    std::vector<std::pair<int, int>> requiredInputs;  // (input index, minimum rank)
    int typeInput = -1;
    DataType requiredType = DataType::UNKNOWN;
  };

 protected:
  // opType for legacy XYZ ops
  int _opNum = 0;

  // opName for CustomOp
  std::string _opName;

  // hash is used for ops lookup in OpRegistrator
  LongType _hash = -1;

  // minimal required/expected number of inputs/outpus for this given op
  int _numInputs = 1;
  int _numOutputs = 1;

  // special flag for divergent ops - ops that CAN and WILL modify graph behavior. Literally: IF, CASE.
  bool _divergent = false;

  // flag, if this given op allows in-place execution
  bool _allowsInplace = true;

  // minimal required number of T-type arguments.
  // -1 as value means: not limited, variable number of arguments
  int _tArgs = 0;

  // minimal required number of Integer-type arguments.
  // -1 as value means: not limited, variable number of arguments
  int _iArgs = 0;

  // field for BooleanOps
  bool _scalar = false;

  // field for LogicOps
  bool _logic = false;

  // default InputType is numeric
  InputType _inputType = InputType_NUMERIC;

  bool _sameMode = false;
  std::vector<DataType> _allowedIns;
  std::vector<DataType> _allowedOuts;

  // optional per-input configuration
  SD_MAP_IMPL<int, std::vector<DataType>> _outputTypes;
  SD_MAP_IMPL<int, std::vector<DataType>> _inputTypes;

  // field for ops that allow data type override at runtime
  bool _dtypeOverride = false;

  // Op trait flags (see OpTraits enum). Native storage is 64-bit; the existing
  // 32-bit accessors remain for JavaCPP ABI compatibility.
  uint64_t _traits = 0;

#ifndef __JAVACPP_HACK__
  // Op-owned view-offset callback. See OpDescriptor::ViewOffsetFn above for
  // the contract; set/read via setViewOffsetFn/getViewOffsetFn. Guarded like
  // ViewOffsetFn itself: this is a pure native execution-plan contract, never
  // exposed to JavaCPP binding generation.
  ViewOffsetFn _viewOffsetFn = nullptr;
#endif

  // Leading iArgs that remain structural when later arguments are supplied as
  // tensor inputs. -1 means every iArg is structural.
  int _numStructuralIArgs = -1;

  // Unspecified preserves conservative shape-value synchronization for existing ops.
  bool _shapeValueInputsSpecified = false;
  std::vector<int> _shapeValueInputs;
  // When supplied, this many leading iArgs completely replace shape-value inputs.
  int _shapeValueIArgCount = -1;
  // Independent optional controls: an iArg may replace one tensor (axis)
  // without replacing another (sizes). Legacy declarations remain one group.
  struct ShapeValueInputGroup {
    std::vector<int> indices;
    int minWiredInputs;
    int replacingIArgCount;
  };
  std::vector<ShapeValueInputGroup> _shapeValueInputGroups;
  bool shapeValueInputMatches(int index, int numInputs, int numIArgs) const;
  // B-argument that enables the shape-value inputs (see
  // setShapeValueInputsArgumentGate). -1 leaves them ungated.
  int _shapeValueEnableBArg = -1;

  // Unspecified means every input value may be read on the host (see setHostReadInputs).
  bool _hostReadInputsSpecified = false;
  std::vector<int> _hostReadInputs;

  // VALUE inputs: operands computed alongside the output (DeclarableOp::execute
  // converts each to the op's compute dtype -- output 0's actual dtype -- before
  // the helper/native body runs, whenever its wired dtype differs). Distinct from
  // _shapeValueInputs above: that is about shape-COMPUTATION sync, this is about
  // compute-DTYPE conversion for a descriptor that admits a wider input dtype set
  // (ANY/INTEGER/BOOL) than the body actually computes in. An INDEX/SHAPE/AXIS/
  // CONDITION operand (lstmLayer's seqLen, moments'/reduce ops' axis vector) is
  // never listed here and is therefore never touched. Empty/null means "this op
  // does not use the mechanism" -- the default, zero-cost for every other op.
  std::vector<int> _valueInputs;
#ifndef __JAVACPP_HACK__
  ValueInputFn _valueInputFn = nullptr;
  // FP8 legalization declaration (see Fp8Legalization): the modes a call may take, one bit per mode, the fixed mode,
  // and the per-call policy (null when the op declared one fixed mode).
  uint8_t _fp8LegalizationModes = 0;
  Fp8Legalization _fp8Legalization = Fp8Legalization::NONE;
  Fp8LegalizationFn _fp8LegalizationFn = nullptr;
  // ADR-0203 section 6: the STRUCTURAL_MOVE default (setFp8MovementDefault). Its per-call policy resolves input roles,
  // which a free Fp8LegalizationFn cannot, so fp8LegalizationFor evaluates it on the descriptor itself.
  bool _fp8MovementDefault = false;
  // The op's INDEX / CONTROL declarations (see addInputRole), one group per call. A call wired with numInputs inputs
  // matches a group when minWiredInputs <= numInputs and, for maxWiredInputs >= 0, numInputs <= maxWiredInputs; a
  // negative index counts from numInputs.
  struct InputRoleGroup {
    InputRole role;
    std::vector<int> indices;
    int minWiredInputs;
    int maxWiredInputs;
  };
  std::vector<InputRoleGroup> _inputRoleGroups;
  static bool inputRoleGroupMatches(const InputRoleGroup& group, int index, int numInputs);
  InputRole resolvedInputRole(int index, int numInputs, int numIArgs, bool shapeValueGateOpen) const;
#endif

  std::vector<InputWriteGroup> _inputWriteGroups;
  // OP_TRAIT_STATEFUL came only from addInputWrites: the op is stateful through
  // the input tensors it updates (never constant-folded), not through its
  // context generator, so it consumes no random state.
  bool _statefulFromInputWritesOnly = false;
  // Argument gate of the input write groups (see setInputWritesArgumentGate).
  // -1 leaves the groups ungated.
  int _inputWritesEnableIArg = -1;
  LongType _inputWritesEnableIArgValue = 0;

  // Inputs whose buffers the op mutates in place (e.g. KV caches written at
  // cache_position). The write only happens when the op is wired with at least
  // _inPlaceWrittenMinInputs inputs (the input that enables the in-place mode
  // must be present); below that width the same indices may carry other roles.
  // A positive _inPlaceWrittenGroupStride repeats the pattern for every group of
  // that many inputs (index % stride is matched), e.g. batched (static, present)
  // pairs.
  std::vector<int> _inPlaceWrittenInputs;
  int _inPlaceWrittenMinInputs = 0;
  int _inPlaceWrittenGroupStride = 0;

  // Subset of in-place written inputs whose write unconditionally overwrites an
  // indexed slice (e.g. KV cache rows at cache_position or paged KV block slots)
  // without reading the pre-overwrite values of that slice, so re-executing the
  // same invocation on the same buffer after pre-capture warmup is idempotent
  // and does not require a full-buffer GPU backup copy during CUDA graph capture.
  std::vector<int> _idempotentInPlaceWrittenInputs;
  int _idempotentInPlaceWrittenMinInputs = 0;
  int _idempotentInPlaceWrittenGroupStride = 0;

  // Inputs that receive caller-owned, cross-device-sensitive state writes
  // (KV-cache tensors a kernel writes directly into the caller's own buffer
  // address, e.g. onnx_multi_head_attention's past_key/past_value), once the
  // op is wired with at least minInputs inputs. Deliberately its own list
  // rather than reusing _inPlaceWrittenInputs/writesInputInPlace above: that
  // mechanism feeds unrelated DSP write-tracking (mayWriteInput/
  // mayWriteAnyInput) and is set on ops (kv_scatter, paged_attention) that do
  // not need the cross-device-homing exclusion this one guards (the one
  // caller: writesCallerOwnedAttentionState in AttentionWriteContract.cpp).
  struct CallerOwnedStateWrite {
    int minInputs = 0;
    std::vector<int> indices;
  };
  std::vector<CallerOwnedStateWrite> _callerOwnedStateWrites;

  // Argument gate of a conditionally random OP_TRAIT_STATEFUL op (see
  // setRandomStateArgumentGate). -1 leaves that half of the gate open; with both
  // at -1 a STATEFUL op consumes its context generator on every call.
  int _randomStateProbabilityTArg = -1;
  int _randomStateEnableBArg = -1;

  bool checkDataTypesMatch(DataType needle, std::vector<DataType>& haystack) const;

 public:
  // default constructor
  OpDescriptor(int numInputs, int numOutputs, std::string opName, bool allowsInplace);

  // constructor for boolean ops
  OpDescriptor(int numInputs, std::string opName, bool isScalar);
  OpDescriptor(int numInputs, const char* opName, bool isScalar);

  // default constructor
  OpDescriptor(int numInputs, int numOutputs, const char* opName, bool allowsInplace);

  // constructor for configurable op
  OpDescriptor(int numInputs, int numOutputs, const char* opName, bool allowsInplace, int tArgs, int iArgs);

  // constructor for non-configurable divergent op
  OpDescriptor(int numInputs, int numOutputs, std::string opName, bool allowsInplace, bool divergent);

  // constructor for non-configurable divergent op
  OpDescriptor(int numInputs, int numOutputs, const char* opName, bool allowsInplace, bool divergent);

  // constructor for configurable divergent op
  OpDescriptor(int numInputs, int numOutputs, const char* opName, bool allowsInplace, bool divergent, int tArgs,
               int iArgs);

  // constructor for logical ops (while, scope, etc)
  OpDescriptor(const char* opName, bool isLogic);

  bool operator==(const OpDescriptor& other) const;

  // default destructor
  ~OpDescriptor() = default;

  // this method returns minimal expected number of T arguments
  int getNumberOfTArgs();

  // this method returns minimal expected number of Integer arguments
  int getNumberOfIArgs();

  // this method returns minimal expected number of inputs
  int getNumberOfInputs();

  // this method returns hash code for this operation
  LongType getHash();

  // this method returns minimal expected number of outputs
  int getNumberOfOutputs();

  // this method returns opName (can be empty)
  std::string* getOpName();

  // returns TRUE if this op is divergent. FALSE otherwise
  bool isDivergent();

  // returns TRUE if this op allows in-place execution
  bool allowsInplace();

  // this method allows you to enable/disable inplace call for a given op
  void allowInplace(bool reallyAllow);

  // this method returns opType (applicable for legacy XYZ ops only)
  int getOpNum();

  // this method allows to set specific opNum
  void setOpNum(int opNum);

  void setHash(LongType hash);

  InputType inputType();

  OpDescriptor* setInputType(InputType type);
  OpDescriptor* setAllowedInputTypes(const std::initializer_list<DataType>& dtype);
  OpDescriptor* setAllowedOutputTypes(const std::initializer_list<DataType>& dtype);
  OpDescriptor* setAllowedInputTypes(int index, const std::vector<DataType>& dtype);
  OpDescriptor* setAllowedOutputTypes(int index, const std::vector<DataType>& dtype);
  OpDescriptor* setAllowedInputTypes(int index, DataType dtype);
  OpDescriptor* setAllowedOutputTypes(int index, DataType dtype);
  OpDescriptor* setAllowedInputTypes(DataType dtype);
  OpDescriptor* setAllowedOutputTypes(DataType dtype);
  OpDescriptor* allowOverride(bool reallyAllow);
  OpDescriptor* setSameMode(bool reallySame);
  OpDescriptor* setInputType(int idx, DataType dtype);
  OpDescriptor* setOutputType(int idx, DataType dtype);

  std::vector<DataType> getOutputTypesForOutput(int index);
  std::vector<DataType> getInputTypesForInput(int index);



  bool checkInputMatch(int index, DataType dataType);
  // True when input `index`'s own type set (its per-index set, else the global one) lists `dataType` itself, not
  // through ANY or an empty set: the op declares that it reads that type there.
  bool namesInputType(int index, DataType dataType);
  bool checkOutputMatch(int index, DataType dataType);
  bool isSameMode();

  bool isInherit(int index);

  // ─── Op trait accessors ────────────────────────────────────────────────
  OpDescriptor* setTraits(uint32_t traits);
  OpDescriptor* addTraits(uint32_t traits);
  bool hasAllTraits(uint32_t traits) const;
  bool hasAnyTrait(uint32_t traits) const;
  uint32_t getTraits() const;
#ifndef __JAVACPP_HACK__
  // Native-only 64-bit overloads preserve the JavaCPP-facing ABI while allowing
  // intrinsic execution-state traits beyond the original 32-bit mask.
  OpDescriptor* setTraits(uint64_t traits);
  OpDescriptor* addTraits(uint64_t traits);
  bool hasAllTraits(uint64_t traits) const;
  bool hasAnyTrait(uint64_t traits) const;
  uint64_t getTraits64() const;

  // See ViewOffsetFn above for the contract. Returns the previously-set
  // function, or nullptr (meaning "offset 0") if none was registered.
  OpDescriptor* setViewOffsetFn(ViewOffsetFn fn);
  ViewOffsetFn getViewOffsetFn() const;

  // A group is active when every required input is present/nonempty, has its
  // declared minimum rank, and the optional type guard matches.
  // Missing optional write destinations are skipped. Declaring a group marks the
  // op OP_TRAIT_STATEFUL (never constant-folded); unless the op also declares that
  // trait itself it consumes no random state (consumesRandomState).
  OpDescriptor* addInputWrites(const std::initializer_list<int>& indices,
                               const std::initializer_list<std::pair<int, int>>& requiredInputs,
                               int typeInput = -1,
                               DataType requiredType = DataType::UNKNOWN);
  const std::vector<InputWriteGroup>& getInputWriteGroups() const;
  // An op whose write mode is selected by an I-argument (gated_delta_rule's commit
  // flag form, iArg 0 == 1) gates every input write group on it: the groups are
  // active only when I-argument `iArg` is present and equals `value`. Unlike the
  // groups' rank and dtype guards this is known before the arrays exist.
  OpDescriptor* setInputWritesArgumentGate(int iArg, LongType value);
  bool inputWritesEnabled(const LongType* iArgs, int numIArgs) const;
#endif

  OpDescriptor* setNumberOfStructuralIArgs(int count);
  int getNumberOfStructuralIArgs() const;
  int getNumberOfOrdinaryIArgs() const;

  // Values (not just dimensions) read by calculateOutputShape. An explicit empty
  // set denotes metadata-only inference; absent optional inputs need no sync.
  // A negative index counts from the wired input count (-1 is the last input);
  // a query that does not know the input count matches it conservatively.
  OpDescriptor* setShapeValueInputs(const std::initializer_list<int>& indices);
  OpDescriptor* setShapeValueInputs(const std::initializer_list<int>& indices, int replacingIArgCount);
  // Add an independent group, enabled only at this wired width and disabled
  // only by its own replacing iArg count. Groups are ORed; the setters above
  // replace/reset all groups. Queries without a wired width are conservative.
  OpDescriptor* addShapeValueInputs(const std::initializer_list<int>& indices, int minWiredInputs,
                                    int replacingIArgCount = -1);
  bool usesInputValuesForShape(int index) const;
  bool usesInputValuesForShape(int index, int numIArgs) const;
  bool hasShapeValueInputs(int numInputs, int numIArgs) const;

#ifndef __JAVACPP_HACK__
  // Backend-generic in-place-write metadata: `indices` are inputs whose buffers
  // this op writes in place whenever it is wired with at least
  // `minWiredInputs` inputs. Execution plans use this to know which external
  // inputs a captured graph mutates (write-device bookkeeping, write-back of
  // relocated captures) without hardcoding op names. `groupStride` > 0 repeats
  // the positions for every consecutive group of that many inputs.
  OpDescriptor* setInPlaceWrittenInputs(const std::initializer_list<int>& indices, int minWiredInputs,
                                        int groupStride = 0);
  bool writesInputInPlace(int index, int wiredInputs) const;
  bool hasInPlaceWrittenInputs() const;
  OpDescriptor* setIdempotentInPlaceWrittenInputs(const std::initializer_list<int>& indices, int minWiredInputs,
                                                  int groupStride = 0);
  bool writesInputIdempotently(int index, int wiredInputs) const;

  // Declares that inputs in `inputs` receive caller-owned, cross-device state
  // writes (e.g. KV-cache tensors written at cache_position) once the op is
  // wired with at least `minInputs` inputs. Additive: each call appends one
  // more entry, so an op with more than one such width/index group (none
  // today) can declare each independently. Read by writesCallerOwnedState,
  // the one place every caller-owned-state consumer (AttentionWriteContract.cpp's
  // writesCallerOwnedAttentionState) checks instead of hardcoding op names.
  OpDescriptor* addCallerOwnedStateWrite(int minInputs, std::initializer_list<int> inputs);
  bool writesCallerOwnedState(int index, int wiredInputs) const;
  // Either declaration form at a known wired width and frozen I-arguments, before
  // the arrays exist: positional writes (setInPlaceWrittenInputs) or, when the
  // argument gate is open (inputWritesEnabled), any input write group
  // (addInputWrites) naming `index` whose guard inputs are all wired. The groups'
  // rank and dtype guards need the arrays, so this answers "may write"; per-call
  // visitors (dsp::forEachOpWrittenInput) apply the guards.
  bool mayWriteInput(int index, int wiredInputs, const LongType* iArgs, int numIArgs) const;
  bool mayWriteAnyInput(int wiredInputs, const LongType* iArgs, int numIArgs) const;

  // Conditionally random ops. An OP_TRAIT_STATEFUL op that draws from (and then
  // advances) its context RandomGenerator only for some argument values - training
  // dropout - declares the gate here: the call consumes the generator iff
  // T-argument `probabilityTArg` is > 0 and B-argument `enableBArg` is true. An
  // absent argument reads as 0 / false; a negative index leaves that half of the
  // gate open. Plan compilers and eager executors resolve OP_TRAIT_STATEFUL per
  // call from the frozen arguments through consumesRandomState
  // (NativeSlot::resolveArgumentGatedRandomState), so a gated-off call stays
  // device-capturable and constant-foldable while a gated-on call always runs
  // against the live, advancing generator.
  OpDescriptor* setRandomStateArgumentGate(int probabilityTArg, int enableBArg);
  bool consumesRandomState(const double* tArgs, int numTArgs, const bool* bArgs, int numBArgs) const;

  // Shape-value inputs selected by a B-argument: concat reads its axis from the
  // last input only when B-argument 0 (isAxisInLastArr) is set, and otherwise
  // reads no input values. An absent B-argument reads as false. The queries
  // below resolve the gate and negative indices from the wired call; the
  // shorter overloads above, which lack them, treat the gate as open.
  OpDescriptor* setShapeValueInputsArgumentGate(int enableBArg);
  // True once setShapeValueInputs or addShapeValueInputs has run. Undeclared ops answer the queries
  // conservatively (every input), which suits a host sync but not a decision
  // that disables replay for a slot.
  bool declaresShapeValueInputs() const;
  bool usesInputValuesForShape(int index, int numInputs, int numIArgs, const bool* bArgs, int numBArgs) const;
  bool hasShapeValueInputs(int numInputs, int numIArgs, const bool* bArgs, int numBArgs) const;

  // The inputs whose values shape caches key on and shape inference reads on the
  // host. A tiny integral/BOOL tensor (a reshape target, slice bound or axis)
  // always qualifies; a tiny REAL tensor only at a declared shape-value index
  // (range's start/limit/delta), so an activation or sampling scalar never does.
  // Payload-sized tensors never qualify. DSP plans and the SameDiff shape caches
  // both resolve through these two, so their keys cannot disagree.
  static bool isSmallIntegralControl(DataType dtype, LongType length);
  bool isShapeValueControlInput(int index, int numInputs, int numIArgs, const bool* bArgs, int numBArgs,
                                DataType dtype, LongType length) const;

  // Inputs whose VALUES the execute path reads on the host on a device backend
  // (lin_space's start/stop, handed to the kernel as scalars). A captured device
  // graph bakes such values, so changing one must re-capture; every other input is
  // read by the kernels from device memory and stays live across replays (the
  // random ops' distribution parameters). Shape-value inputs are host-read by
  // definition and need not be listed. A negative index counts from the wired input
  // count. Undeclared ops answer conservatively: every input is host-read.
  OpDescriptor* setHostReadInputs(const std::initializer_list<int>& indices);
  bool declaresHostReadInputs() const;
  bool readsInputValueOnHost(int index, int numInputs, int numIArgs, const bool* bArgs, int numBArgs) const;

  // VALUE-input declaration (see _valueInputs above). setValueInputs covers the
  // common fixed-layout case; setValueInputFn is the escape hatch for an op whose
  // layout shifts with its own B-arguments (lstmLayer). isValueInput/hasValueInputs
  // are DeclarableOp::execute's only two call sites -- every other op pays one
  // hasValueInputs() bool check and nothing else.
  OpDescriptor* setValueInputs(const std::initializer_list<int>& indices);
  OpDescriptor* setValueInputFn(ValueInputFn fn);
  bool isValueInput(int index, const std::vector<bool>& bArgs) const;
  bool hasValueInputs() const;
  // The type every VALUE input converts to for one call: `outputType` (output
  // 0's), or for an OP_TRAIT_STAGED_FLOAT_OUTPUT op the join of the floating
  // VALUE inputs' types. `inputTypes` are the call's input types by position.
  DataType valueInputComputeType(DataType outputType, const std::vector<DataType>& inputTypes,
                                 const std::vector<bool>& bArgs) const;

  // FP8 legalization declaration (see Fp8Legalization). setFp8Legalization fixes the mode of every call;
  // setFp8LegalizationFn names every mode a call may take and the pure policy that picks one per call.
  OpDescriptor* setFp8Legalization(Fp8Legalization mode);
  OpDescriptor* setFp8LegalizationFn(const std::initializer_list<Fp8Legalization>& possibleModes,
                                     Fp8LegalizationFn fn);
  // ADR-0203 section 6, declared at registration for an OP_TRAIT_STRUCTURAL_MOVE op that declares nothing: modes
  // {STORAGE_COPY, WIDEN_COMPUTE}, STORAGE_COPY exactly when every DATA input (InputRole) and every output of the call
  // share one dtype. setFp8Legalization / setFp8LegalizationFn replace it.
  OpDescriptor* setFp8MovementDefault();
  bool declaresFp8Legalization() const;
  bool mayTakeFp8Legalization(Fp8Legalization mode) const;
  // One call's mode. Throws, naming the op, when the policy returns a mode the op did not declare possible.
  Fp8Legalization fp8LegalizationFor(const std::vector<DataType>& inputTypes, const std::vector<DataType>& outputTypes,
                                     const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                     const std::vector<bool>& bArgs) const;
  // Input roles (InputRole.h; ADR-0166 "Input roles"), the one authority every consumer reads: the FP8 guard, the
  // slot description (kernelspec::SlotOperand::inputRole) and, through it, lowering and delegation. The op declares
  // its INDEX and CONTROL inputs in its own DECLARE_TYPES: `indices` of every call wired with at least
  // `minWiredInputs` and, when `maxWiredInputs` >= 0, at most that many inputs (a negative index counts from the wired
  // count). An input read only for its shape or rank is declared SHAPE here; one whose values size an output is SHAPE
  // through the op's shape-value declaration instead. DATA is the default and is never declared.
  OpDescriptor* addInputRole(InputRole role, const std::initializer_list<int>& indices, int minWiredInputs,
                             int maxWiredInputs = -1);
  // One call's role for input `index` (0 <= index < numInputs, else it throws naming the op): a declared group, else a
  // shape-value input of this call (usesInputValuesForShape, its B-argument gate resolved) is SHAPE, else DATA.
  InputRole inputRole(int index, int numInputs, int numIArgs, const bool* bArgs, int numBArgs) const;
  InputRole inputRole(int index, int numInputs, int numIArgs, const std::vector<bool>& bArgs) const;
  // The call-free form (the coverage census): true when some call may resolve input `index` to a non-DATA role.
  bool mayBeNonDataInput(int index) const;
  // The registration contract, checked by DeclarableOp::initializeDescriptor. Throws, naming the op, when a group
  // declares DATA, is empty, has an invalid width range or an index no width in it can address, names a
  // VALUE input (setValueInputs, or input 0 of an activation), or meets a group of another role at one input of one
  // width.
  void validateInputRoles() const;
  // True when an input or output type list names FLOAT8 or FLOAT8_E5M2 itself: the op owns an FP8 kernel.
  bool namesFp8Type() const;
  // The registration contract, checked by DeclarableOp::initializeDescriptor. Throws, naming the op, when a declared
  // legalization meets OP_TRAIT_VIEW_PRODUCING, OP_TRAIT_CAST or OP_TRAIT_RETAINED_OUTPUT, an op that names an FP8
  // type, or ACCUMULATOR next to STORAGE_COPY.
  void validateFp8Legalization() const;
  static const char* fp8LegalizationName(Fp8Legalization mode);
#endif
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPDESCRIPTOR_H
