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
#include <system/PointerValidation.h>
#endif

#ifndef __JAVACPP_HACK__
#include <cstdlib>
#endif
#include <initializer_list>
#include <string>
#include <vector>

namespace sd {
namespace ops {

#ifndef __JAVACPP_HACK__
/**
 * Op trait flags — intrinsic properties of ops that replace scattered hardcoded lists.
 *
 * Set once at op registration time by the op's class hierarchy and DECLARE_TYPES
 * metadata. Consumers query traits via OpDescriptor instead of maintaining their
 * own brittle op-name sets.
 */
enum OpTraits : uint64_t {
  OP_TRAIT_NONE                   = 0,
  OP_TRAIT_UNARY_ELEMENTWISE      = 1 << 0,
  OP_TRAIT_BINARY_ELEMENTWISE     = 1 << 1,
  OP_TRAIT_TERNARY_ELEMENTWISE    = 1 << 2,
  OP_TRAIT_REDUCTION              = 1 << 3,
  OP_TRAIT_NORMALIZATION          = 1 << 4,
  OP_TRAIT_MATMUL                 = 1 << 5,
  OP_TRAIT_FULLY_WRITING          = 1 << 6,
  OP_TRAIT_VIEW_PRODUCING         = 1 << 7,
  OP_TRAIT_VALUE_DEPENDENT_SHAPE  = 1 << 8,
  OP_TRAIT_DATA_DEPENDENT         = 1 << 9,
  OP_TRAIT_SHAPE_ONLY_OUTPUT      = 1 << 10,
  OP_TRAIT_ACTIVATION             = 1 << 11,
  OP_TRAIT_COMPARISON             = 1 << 12,
  OP_TRAIT_LOGICAL                = 1 << 13,
  OP_TRAIT_IDENTITY               = 1 << 14,
  OP_TRAIT_DATA_MOVEMENT          = 1 << 15,
  OP_TRAIT_CONSTANT_GENERATION    = 1 << 16,
  OP_TRAIT_ATTENTION              = 1 << 17,
  OP_TRAIT_GATHER                 = 1 << 18,
  OP_TRAIT_GATHER_ND             = 1 << 19,
  OP_TRAIT_CONCAT                = 1 << 20,
  OP_TRAIT_SPLIT                 = 1 << 21,
  OP_TRAIT_SPLIT_V               = 1 << 22,
  OP_TRAIT_STACK                 = 1 << 23,
  OP_TRAIT_SLICE                 = 1 << 24,
  OP_TRAIT_TILE                  = 1 << 25,
  OP_TRAIT_SCATTER_ND            = 1 << 26,
  OP_TRAIT_SCATTER_ND_UPDATE     = 1 << 27,
  OP_TRAIT_CAST                  = 1 << 28,
  OP_TRAIT_BACKWARD              = 1 << 29,  // marks backprop / gradient ops (_bp suffix)
  OP_TRAIT_EXTERNAL_WORKSPACE    = 1 << 30,  // op uses external library workspace (cuBLAS, etc.) — capture-unsafe by default
  OP_TRAIT_DYNAMIC_OUTPUT_SIZE   = 1ULL << 31, // output size depends on runtime data (Where, NonZero) — non-capturable in CUDA graphs
  OP_TRAIT_STATEFUL              = 1ULL << 32, // observes or mutates implicit execution state — never constant-fold
  OP_TRAIT_ONEHOT                = 1ULL << 33, // one_hot: depth is EITHER a frozen iArg OR INPUT_VARIABLE(1), mutually exclusive by width
  // Op implements a host-orchestrated control loop around backend-owned plan/
  // kernel execution (variable-length, data-dependent branching driven by
  // per-step host readback) instead of a single bounded tensor-math kernel.
  // Such ops cannot be expressed as a Vulkan catalog/SPIR-V emitter recipe.
  // VulkanEagerExecutor::execute() special-cases this trait the same way it
  // already special-cases OP_TRAIT_VIEW_PRODUCING|OP_TRAIT_IDENTITY: instead
  // of requiring a catalog entry, it calls the op's own validateAndExecute()
  // directly (DeclarableOp grants VulkanEagerExecutor friend access for this).
  // This is a GENERIC, reusable escape hatch — any future host-orchestrated
  // op (not just autoregressive_decode) can opt in by adding this trait.
  OP_TRAIT_NATIVE_HOST_LOOP       = 1ULL << 34,
  // The op's OP_TRAIT_VALUE_DEPENDENT_SHAPE comes only from an OPTIONAL trailing
  // shape-control tensor (INPUT_VARIABLE(1), e.g. resize_* size): when that tensor
  // is wired (width > 1) the shape function reads its values, otherwise it reads the
  // same controls from frozen iArgs. A width==1 invocation with iArgs therefore has
  // an output shape determined by input shapes + arguments only. Plan compilers
  // resolve this per slot exactly like OP_TRAIT_ONEHOT; ops whose shape tensor is
  // mandatory (resize_bicubic) must not carry it.
  OP_TRAIT_OPTIONAL_SHAPE_TENSOR  = 1ULL << 35,
  // The op's CUDA/GPU implementation reads device-produced tensor data on the host
  // during execution: a branch, size, prefix or validation decision is made on the
  // host from values the stream has just produced. That host decision cannot be
  // recorded into a device graph capture (recorded work has not run, and a replay
  // would freeze the captured decision), so such an op can NEVER be captured and must
  // always execute live as a gap slot. Its output SIZE stays shape-function driven
  // (unlike OP_TRAIT_DYNAMIC_OUTPUT_SIZE), so it still participates in shape freezing
  // and functional replay, which re-executes the op live every step.
  // NativeSlot::requiresLiveHostExecution() is the single consumer.
  OP_TRAIT_HOST_READBACK          = 1ULL << 36,
  // HOST_READBACK is conditional on an optional tensor being wired beyond the
  // descriptor's minimum input count. Static argument forms (e.g. prefix scans)
  // remain device-capturable. NativeSlot resolves this from the actual wiring.
  OP_TRAIT_OPTIONAL_HOST_TENSOR   = 1ULL << 37,
};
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

  // Leading iArgs that remain structural when later arguments are supplied as
  // tensor inputs. -1 means every iArg is structural.
  int _numStructuralIArgs = -1;

  // Unspecified preserves conservative shape-value synchronization for existing ops.
  bool _shapeValueInputsSpecified = false;
  std::vector<int> _shapeValueInputs;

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
#endif

  OpDescriptor* setNumberOfStructuralIArgs(int count);
  int getNumberOfStructuralIArgs() const;
  int getNumberOfOrdinaryIArgs() const;

  // Values (not just dimensions) read by calculateOutputShape. An explicit empty
  // set denotes metadata-only inference; absent optional inputs need no sync.
  OpDescriptor* setShapeValueInputs(const std::initializer_list<int>& indices);
  bool usesInputValuesForShape(int index) const;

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
#endif
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPDESCRIPTOR_H
