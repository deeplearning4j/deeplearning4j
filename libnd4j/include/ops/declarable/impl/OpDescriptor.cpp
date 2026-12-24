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
// Created by raver119 on 13.10.2017.
//
#include <array/DataTypeUtils.h>
#include <ops/declarable/OpDescriptor.h>
#include <ops/declarable/SmallIntegralControl.h>
#include <stdexcept>
#include <string>
#include <system/common.h>
#include <utility>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

OpDescriptor::OpDescriptor(const char* opName, bool isLogic) {
  _logic = isLogic;
  _opName = opName;
  _hash = HashHelper::getInstance().getLongHash(_opName);
}

OpDescriptor::OpDescriptor(int numInputs, const char* opName, bool isScalar) {
  _numInputs = numInputs;
  _numOutputs = 1;

  _opName = opName;
  _hash = HashHelper::getInstance().getLongHash(_opName);

  _scalar = isScalar;
}

OpDescriptor::OpDescriptor(int numInputs, std::string opName, bool isScalar) {
  _numInputs = numInputs;
  _numOutputs = 1;

  _opName = opName;
  _hash = HashHelper::getInstance().getLongHash(_opName);

  _scalar = isScalar;
}

void OpDescriptor::allowInplace(bool reallyAllow) { _allowsInplace = reallyAllow; }

bool OpDescriptor::operator==(const OpDescriptor& other) const {
  if (_hash == -1 && other._hash == -1)
    return this->_opNum == other._opNum;
  else
    return this->_hash == other._hash;
}

OpDescriptor::OpDescriptor(int numInputs, int numOutputs, std::string opName, bool allowsInplace)
    : OpDescriptor(numInputs, numOutputs, opName.c_str(), allowsInplace) {
  //
}

void OpDescriptor::setHash(LongType hash) { _hash = hash; }

// default constructor
OpDescriptor::OpDescriptor(int numInputs, int numOutputs, const char* opName, bool allowsInplace) {
  _numInputs = numInputs;
  _numOutputs = numOutputs;

  std::string tmp(opName);
  _opName = tmp;
  _allowsInplace = allowsInplace;
  _hash = HashHelper::getInstance().getLongHash(tmp);
  _divergent = false;

  // just default value
}

// constructor for configurable op
OpDescriptor::OpDescriptor(int numInputs, int numOutputs, const char* opName, bool allowsInplace, int tArgs, int iArgs)
    : OpDescriptor(numInputs, numOutputs, opName, allowsInplace) {
  _tArgs = tArgs;
  _iArgs = iArgs;
}

// constructor for non-configurable divergent op
OpDescriptor::OpDescriptor(int numInputs, int numOutputs, std::string opName, bool allowsInplace, bool divergent)
    : OpDescriptor(numInputs, numOutputs, opName.c_str(), allowsInplace, divergent) {}

// constructor for non-configurable divergent op
OpDescriptor::OpDescriptor(int numInputs, int numOutputs, const char* opName, bool allowsInplace, bool divergent)
    : OpDescriptor(numInputs, numOutputs, opName, allowsInplace) {
  _divergent = divergent;
}

// constructor for configurable divergent op
OpDescriptor::OpDescriptor(int numInputs, int numOutputs, const char* opName, bool allowsInplace, bool divergent,
                           int tArgs, int iArgs)
    : OpDescriptor(numInputs, numOutputs, opName, allowsInplace, tArgs, iArgs) {
  _divergent = divergent;
}


int OpDescriptor::getNumberOfTArgs() { return _tArgs; }

int OpDescriptor::getNumberOfIArgs() { return _iArgs; }

int OpDescriptor::getNumberOfInputs() { return _numInputs; }

LongType OpDescriptor::getHash() { return _hash; }

int OpDescriptor::getNumberOfOutputs() { return _numOutputs; }

std::string* OpDescriptor::getOpName() { return &_opName; }

bool OpDescriptor::isDivergent() { return _divergent; }

void OpDescriptor::setOpNum(int opNum) { _opNum = opNum; }

bool OpDescriptor::allowsInplace() { return _allowsInplace; }

int OpDescriptor::getOpNum() { return _opNum; }

OpDescriptor* OpDescriptor::setInputType(const InputType type) {
  _inputType = type;
  return this;
}

InputType OpDescriptor::inputType() { return _inputType; }

OpDescriptor* OpDescriptor::setAllowedInputTypes(const std::initializer_list<DataType>& dtypes) {
  _allowedIns = dtypes;
  return this;
}

OpDescriptor* OpDescriptor::setAllowedOutputTypes(const std::initializer_list<DataType>& dtypes) {
  _allowedOuts = dtypes;
  return this;
}

OpDescriptor* OpDescriptor::allowOverride(bool allowOverride) {
  _dtypeOverride = allowOverride;
  return this;
}

OpDescriptor* OpDescriptor::setAllowedInputTypes(const DataType dtype) {
  _allowedIns.clear();
  _allowedIns.emplace_back(dtype);
  return this;
}

OpDescriptor* OpDescriptor::setAllowedOutputTypes(const DataType dtype) {
  _allowedOuts.clear();
  _allowedOuts.emplace_back(dtype);
  return this;
}

OpDescriptor* OpDescriptor::setInputType(const int idx, const DataType dtype) {
  _inputTypes[idx] = {dtype};
  return this;
}

OpDescriptor* OpDescriptor::setOutputType(const int idx, const DataType dtype) {
  _outputTypes[idx] = {dtype};
  return this;
}

OpDescriptor* OpDescriptor::setSameMode(const bool reallySame) {
  _sameMode = reallySame;
  return this;
}

OpDescriptor* OpDescriptor::setAllowedInputTypes(int index, const std::vector<DataType>& dtype) {
  _inputTypes[index] = dtype;
  return this;
}

OpDescriptor* OpDescriptor::setAllowedOutputTypes(int index, const std::vector<DataType>& dtype) {
  _outputTypes[index] = dtype;
  return this;
}

OpDescriptor* OpDescriptor::setAllowedInputTypes(int index, DataType dtype) {
  if (_inputTypes.count(index) == 0)
    _inputTypes[index] = {dtype};
  else
    _inputTypes[index].emplace_back(dtype);

  return this;
}

OpDescriptor* OpDescriptor::setAllowedOutputTypes(int index, DataType dtype) {
  if (_outputTypes.count(index) == 0)
    _outputTypes[index] = {dtype};
  else
    _outputTypes[index].emplace_back(dtype);

  return this;
}

bool OpDescriptor::checkDataTypesMatch(DataType needle, std::vector<DataType>& haystack) const {
  // if haystack is empty - INHERIT is occurs - any type is perfect?
  if (haystack.empty()) return true;

  // first we're checking for direct input type match
  if (std::find(haystack.begin(), haystack.end(), needle) == haystack.end()) {
    // if direct input match failed - we're checking for ANY as allowed input
    if (std::find(haystack.begin(), haystack.end(), ANY) == haystack.end())
      return false;
    else
      return true;
  } else {
    return true;
  }
}

bool OpDescriptor::checkInputMatch(int index, DataType dataType) {
  // we check for per-input types first
  if (_inputTypes.empty() || _inputTypes.count(index) == 0) {
    // checking global input types
    return checkDataTypesMatch(dataType, _allowedIns);
  } else {
    // checking data type for specified input
    auto& allowed = _inputTypes[index];
    return checkDataTypesMatch(dataType, allowed);
  }
  return true;
}

bool OpDescriptor::namesInputType(int index, DataType dataType) {
  const std::vector<DataType>& listed =
      (_inputTypes.empty() || _inputTypes.count(index) == 0) ? _allowedIns : _inputTypes[index];
  return std::find(listed.begin(), listed.end(), dataType) != listed.end();
}

bool OpDescriptor::checkOutputMatch(int index, DataType dataType) {
  // we check for per-output types first
  if (_outputTypes.empty() || _outputTypes.count(index) == 0) {
    // checking global output types
    return checkDataTypesMatch(dataType, _allowedOuts);
  } else {
    // checking data type for specified output
    auto allowed = _outputTypes[index];
    return checkDataTypesMatch(dataType, allowed);
  }
  return true;
}

bool OpDescriptor::isSameMode() { return _sameMode; }

bool OpDescriptor::isInherit(int index) {
  if (std::find(_allowedOuts.begin(), _allowedOuts.end(), INHERIT) != _allowedOuts.end()) return true;
  if (_outputTypes.count(index) > 0) {
    auto vec = _outputTypes[index];

    if (std::find(vec.begin(), vec.end(), INHERIT) != vec.end()) return true;
  }

  return false;
}

std::vector<DataType> OpDescriptor::getOutputTypesForOutput(int index) {
  if (_outputTypes.count(index) > 0)
    return _outputTypes.at(index);
  else
    return std::vector<DataType>();
}

std::vector<DataType> OpDescriptor::getInputTypesForInput(int index) {
  if (_inputTypes.count(index) > 0)
    return _inputTypes.at(index);
  else
    return std::vector<DataType>();
}
OpDescriptor* OpDescriptor::setTraits(uint32_t traits) {
  return setTraits(static_cast<uint64_t>(traits));
}

OpDescriptor* OpDescriptor::addTraits(uint32_t traits) {
  _traits |= traits;
  return this;
}

bool OpDescriptor::hasAllTraits(uint32_t traits) const {
  return (_traits & traits) == traits;
}

bool OpDescriptor::hasAnyTrait(uint32_t traits) const {
  return (_traits & traits) != 0;
}

uint32_t OpDescriptor::getTraits() const {
  return static_cast<uint32_t>(_traits);
}

OpDescriptor* OpDescriptor::setTraits(uint64_t traits) {
  _traits = traits;
  // An explicit OP_TRAIT_STATEFUL is the op's own (random) declaration; declared
  // input writes keep the op stateful through its state tensors either way.
  if ((traits & OP_TRAIT_STATEFUL) != 0) {
    _statefulFromInputWritesOnly = false;
  } else if (!_inputWriteGroups.empty()) {
    _traits |= OP_TRAIT_STATEFUL;
    _statefulFromInputWritesOnly = true;
  }
  return this;
}

OpDescriptor* OpDescriptor::addTraits(uint64_t traits) {
  _traits |= traits;
  if ((traits & OP_TRAIT_STATEFUL) != 0) _statefulFromInputWritesOnly = false;
  return this;
}

bool OpDescriptor::hasAllTraits(uint64_t traits) const {
  return (_traits & traits) == traits;
}

bool OpDescriptor::hasAnyTrait(uint64_t traits) const {
  return (_traits & traits) != 0;
}

uint64_t OpDescriptor::getTraits64() const {
  return _traits;
}

OpDescriptor* OpDescriptor::setViewOffsetFn(ViewOffsetFn fn) {
  _viewOffsetFn = fn;
  return this;
}

ViewOffsetFn OpDescriptor::getViewOffsetFn() const {
  return _viewOffsetFn;
}

OpDescriptor* OpDescriptor::addInputWrites(const std::initializer_list<int>& indices,
                                          const std::initializer_list<std::pair<int, int>>& requiredInputs,
                                          int typeInput, DataType requiredType) {
  if (indices.size() == 0) throw std::invalid_argument("Input write group must contain a destination");
  for (int index : indices) {
    if (index < 0) throw std::invalid_argument("Input write indices must be nonnegative");
  }
  for (const auto& required : requiredInputs) {
    if (required.first < 0 || required.second < 0)
      throw std::invalid_argument("Input write guards must have nonnegative indices and ranks");
  }
  if (typeInput < -1 || (typeInput >= 0 && requiredType == DataType::UNKNOWN)) {
    throw std::invalid_argument("Invalid input write dtype guard");
  }
  InputWriteGroup group;
  group.indices.assign(indices.begin(), indices.end());
  group.requiredInputs.assign(requiredInputs.begin(), requiredInputs.end());
  group.typeInput = typeInput;
  group.requiredType = requiredType;
  if ((_traits & OP_TRAIT_STATEFUL) == 0) _statefulFromInputWritesOnly = true;
  _traits |= OP_TRAIT_STATEFUL;
  for (const auto& existing : _inputWriteGroups) {
    if (existing.indices == group.indices && existing.requiredInputs == group.requiredInputs &&
        existing.typeInput == typeInput && existing.requiredType == requiredType) return this;
  }
  _inputWriteGroups.push_back(std::move(group));
  return this;
}

const std::vector<OpDescriptor::InputWriteGroup>& OpDescriptor::getInputWriteGroups() const {
  return _inputWriteGroups;
}

OpDescriptor* OpDescriptor::setInputWritesArgumentGate(int iArg, LongType value) {
  _inputWritesEnableIArg = iArg < 0 ? -1 : iArg;
  _inputWritesEnableIArgValue = value;
  return this;
}

bool OpDescriptor::inputWritesEnabled(const LongType* iArgs, int numIArgs) const {
  if (_inputWritesEnableIArg < 0) return true;
  return iArgs != nullptr && _inputWritesEnableIArg < numIArgs &&
         iArgs[_inputWritesEnableIArg] == _inputWritesEnableIArgValue;
}

OpDescriptor* OpDescriptor::setShapeValueInputs(const std::initializer_list<int>& indices) {
  return setShapeValueInputs(indices, -1);
}

namespace {

void validateShapeValueInputs(const std::initializer_list<int>& indices, const std::string& opName) {
  // Registration-time sanity check. There is no single "fixed" input count to
  // validate a non-negative index against: _numInputs stores the op's MINIMUM
  // required input count, and several ops (gather, permute, transpose, top_k)
  // deliberately declare a shape-value index at or beyond that minimum for an
  // optional control-tensor wiring (e.g. gather's _numInputs==1 but it declares
  // index 2 for its optional 3-input axis-tensor wiring). Validating against
  // _numInputs would reject those legitimate declarations. SD_MAX_RANK is the
  // real, op-agnostic ceiling instead: no wiring in this codebase ever carries
  // more than SD_MAX_RANK dimension-indexed inputs. create_view is the
  // widest legitimate declaration -- one base-tensor input at index 0 plus up
  // to SD_MAX_RANK per-dimension NDIndex-spec inputs at indices 1..SD_MAX_RANK
  // inclusive (see tensor/create_view.cpp) -- so index == SD_MAX_RANK is a
  // valid, reachable wiring and only index > SD_MAX_RANK cannot address any
  // real wiring and is almost certainly a typo.
  //
  // Negative indices use a distinct "counts from the end" convention
  // (see listsShapeValueInput) that is well-defined for any negative value,
  // so only non-negative indices are bounds-checked here.
  for (int index : indices) {
    if (index > SD_MAX_RANK) {
      throw std::invalid_argument(
          "OpDescriptor::setShapeValueInputs: shape-value input index " + std::to_string(index) +
          " is out of range for op '" + opName + "' (non-negative indices must be <= SD_MAX_RANK=" +
          std::to_string(SD_MAX_RANK) +
          "). This is almost certainly a typo in the op's DECLARE_TYPES block.");
    }
  }
}

// A negative entry counts from the wired input count; with that count unknown
// (numInputs < 0) it may name any input, so it matches.
bool listsShapeValueInput(const std::vector<int>& valueInputs, int index, int numInputs) {
  for (int valueInput : valueInputs) {
    if (valueInput >= 0 ? valueInput == index : numInputs < 0 || numInputs + valueInput == index) return true;
  }
  return false;
}

}  // namespace

OpDescriptor* OpDescriptor::setShapeValueInputs(const std::initializer_list<int>& indices, int replacingIArgCount) {
  validateShapeValueInputs(indices, _opName);
  _shapeValueInputs.assign(indices.begin(), indices.end());
  _shapeValueInputsSpecified = true;
  _shapeValueIArgCount = replacingIArgCount;
  _shapeValueInputGroups.clear();
  return this;
}

OpDescriptor* OpDescriptor::addShapeValueInputs(const std::initializer_list<int>& indices, int minWiredInputs,
                                                int replacingIArgCount) {
  validateShapeValueInputs(indices, _opName);
  if (minWiredInputs < 0 || replacingIArgCount < -1)
    throw std::invalid_argument("OpDescriptor::addShapeValueInputs: invalid wiring/argument gate for op '" + _opName + "'");
  _shapeValueInputsSpecified = true;
  _shapeValueInputGroups.push_back({std::vector<int>(indices), minWiredInputs, replacingIArgCount});
  return this;
}

bool OpDescriptor::shapeValueInputMatches(int index, int numInputs, int numIArgs) const {
  if (!_shapeValueInputsSpecified) return true;
  if (!(_shapeValueIArgCount >= 0 && numIArgs >= _shapeValueIArgCount) &&
      listsShapeValueInput(_shapeValueInputs, index, numInputs)) return true;
  for (const auto& group : _shapeValueInputGroups) {
    if (numInputs >= 0 && numInputs < group.minWiredInputs) continue;
    if (group.replacingIArgCount >= 0 && numIArgs >= group.replacingIArgCount) continue;
    if (listsShapeValueInput(group.indices, index, numInputs)) return true;
  }
  return false;
}

bool OpDescriptor::hasShapeValueInputs(int numInputs, int numIArgs) const {
  for (int i = 0; i < numInputs; ++i) {
    if (shapeValueInputMatches(i, numInputs, numIArgs)) return true;
  }
  return false;
}

bool OpDescriptor::usesInputValuesForShape(int index) const {
  return usesInputValuesForShape(index, -1);
}

bool OpDescriptor::usesInputValuesForShape(int index, int numIArgs) const {
  return shapeValueInputMatches(index, -1, numIArgs);
}

OpDescriptor* OpDescriptor::setShapeValueInputsArgumentGate(int enableBArg) {
  _shapeValueEnableBArg = enableBArg < 0 ? -1 : enableBArg;
  return this;
}

bool OpDescriptor::declaresShapeValueInputs() const { return _shapeValueInputsSpecified; }

bool OpDescriptor::usesInputValuesForShape(int index, int numInputs, int numIArgs, const bool* bArgs,
                                           int numBArgs) const {
  if (index < 0 || index >= numInputs) return false;
  if (_shapeValueEnableBArg >= 0 &&
      !(bArgs != nullptr && _shapeValueEnableBArg < numBArgs && bArgs[_shapeValueEnableBArg])) {
    return false;
  }
  return shapeValueInputMatches(index, numInputs, numIArgs);
}

bool OpDescriptor::hasShapeValueInputs(int numInputs, int numIArgs, const bool* bArgs, int numBArgs) const {
  for (int i = 0; i < numInputs; ++i) {
    if (usesInputValuesForShape(i, numInputs, numIArgs, bArgs, numBArgs)) return true;
  }
  return false;
}

namespace {
constexpr LongType kShapeValueControlMaxLength = 32;
}  // namespace

bool isSmallIntegralControlBounded(DataType dtype, LongType length, LongType minLength, LongType maxLength) {
  // Every plain integer storage width plus BOOL can carry a shape/count control;
  // quantized (QINT*) and placeholder (INHERIT/ANY/AUTO/UNKNOWN) types cannot.
  switch (dtype) {
    case BOOL:
    case INT8:
    case INT16:
    case INT32:
    case INT64:
    case UINT8:
    case UINT16:
    case UINT32:
    case UINT64:
      break;
    default:
      return false;
  }
  return length >= minLength && length <= maxLength;
}

bool OpDescriptor::isSmallIntegralControl(DataType dtype, LongType length) {
  // The shape-cache window: non-empty, at most kShapeValueControlMaxLength elements.
  return isSmallIntegralControlBounded(dtype, length, 1, kShapeValueControlMaxLength);
}

bool OpDescriptor::isShapeValueControlInput(int index, int numInputs, int numIArgs, const bool* bArgs,
                                            int numBArgs, DataType dtype, LongType length) const {
  if (DataTypeUtils::isS(dtype)) return false;
  const bool declared = declaresShapeValueInputs() &&
      usesInputValuesForShape(index, numInputs, numIArgs, bArgs, numBArgs);
  if (declaresShapeValueInputs() && !declared) return false;
  // An explicitly declared non-floating control (integer OR boolean -- BOOL is not
  // DataTypeUtils::isZ(), so it is matched by "not R" rather than "is Z") can contain
  // one count per data position, not just a rank-sized shape vector. Its complete
  // values define the shape key, at any length: only a declaration may waive the
  // small-control length cap below. An UNDECLARED op's small integral/BOOL input used
  // to be guessed into this role by isSmallIntegralControl(); that op-agnostic fallback
  // mixed ordinary data values of ANY op's small int/bool operand into the shape key
  // (spurious recompiles) while silently never matching INT8/INT16/UINT* controls (a
  // narrowing), and is why Where's 3-input (select) form -- which declares no shape-value
  // inputs at all and is not value-dependent -- let its condition/x/y operands get mixed
  // into computeSegmentShapeKey. Declarations only, now: an undeclared op always falls
  // through to "not R -> false" below, regardless of dtype or length.
  if (declared && !DataTypeUtils::isR(dtype)) return length >= 0;
  if (!DataTypeUtils::isR(dtype)) return false;
  // Floating-point shape-value controls (range start/limit/delta, relative_position_bias ALiBi scalar seqLen)
  // are scalars (length == 1); multi-element floating-point tensors (e.g. learned bias tables or rank-1 tensors)
  // carry payload data, never element-wise shape values.
  if (length != 1) return false;
  return declared;
}

OpDescriptor* OpDescriptor::setHostReadInputs(const std::initializer_list<int>& indices) {
  for (int index : indices) {
    if (index > SD_MAX_RANK)
      THROW_EXCEPTION(("OpDescriptor::setHostReadInputs: input index " + std::to_string(index) +
                       " is out of range for op '" + _opName + "'").c_str());
  }
  _hostReadInputs.assign(indices.begin(), indices.end());
  _hostReadInputsSpecified = true;
  return this;
}

bool OpDescriptor::declaresHostReadInputs() const { return _hostReadInputsSpecified; }

bool OpDescriptor::readsInputValueOnHost(int index, int numInputs, int numIArgs, const bool* bArgs,
                                         int numBArgs) const {
  if (index < 0 || index >= numInputs) return false;
  if (!_hostReadInputsSpecified) return true;
  // The shape function reads these on the host to size the output.
  if (usesInputValuesForShape(index, numInputs, numIArgs, bArgs, numBArgs)) return true;
  return listsShapeValueInput(_hostReadInputs, index, numInputs);
}

OpDescriptor* OpDescriptor::setInPlaceWrittenInputs(const std::initializer_list<int>& indices, int minWiredInputs,
                                                    int groupStride) {
  _inPlaceWrittenInputs.assign(indices.begin(), indices.end());
  _inPlaceWrittenMinInputs = minWiredInputs < 0 ? 0 : minWiredInputs;
  _inPlaceWrittenGroupStride = groupStride < 0 ? 0 : groupStride;
  return this;
}

bool OpDescriptor::writesInputInPlace(int index, int wiredInputs) const {
  if (_inPlaceWrittenInputs.empty() || index < 0 || wiredInputs < _inPlaceWrittenMinInputs || index >= wiredInputs)
    return false;
  const int position = _inPlaceWrittenGroupStride > 0 ? index % _inPlaceWrittenGroupStride : index;
  for (int written : _inPlaceWrittenInputs) {
    if (written == position) return true;
  }
  return false;
}

bool OpDescriptor::hasInPlaceWrittenInputs() const {
  return !_inPlaceWrittenInputs.empty();
}

OpDescriptor* OpDescriptor::setIdempotentInPlaceWrittenInputs(const std::initializer_list<int>& indices,
                                                              int minWiredInputs, int groupStride) {
  _idempotentInPlaceWrittenInputs.assign(indices.begin(), indices.end());
  _idempotentInPlaceWrittenMinInputs = minWiredInputs < 0 ? 0 : minWiredInputs;
  _idempotentInPlaceWrittenGroupStride = groupStride < 0 ? 0 : groupStride;
  return this;
}

bool OpDescriptor::writesInputIdempotently(int index, int wiredInputs) const {
  if (_idempotentInPlaceWrittenInputs.empty() || index < 0 || wiredInputs < _idempotentInPlaceWrittenMinInputs ||
      index >= wiredInputs)
    return false;
  const int position =
      _idempotentInPlaceWrittenGroupStride > 0 ? index % _idempotentInPlaceWrittenGroupStride : index;
  for (int written : _idempotentInPlaceWrittenInputs) {
    if (written == position) return true;
  }
  return false;
}

OpDescriptor* OpDescriptor::addCallerOwnedStateWrite(int minInputs, std::initializer_list<int> inputs) {
  _callerOwnedStateWrites.push_back({minInputs < 0 ? 0 : minInputs, std::vector<int>(inputs.begin(), inputs.end())});
  return this;
}

bool OpDescriptor::writesCallerOwnedState(int index, int wiredInputs) const {
  if (index < 0 || index >= wiredInputs) return false;
  for (const auto& entry : _callerOwnedStateWrites) {
    if (wiredInputs < entry.minInputs) continue;
    for (int written : entry.indices) {
      if (written == index) return true;
    }
  }
  return false;
}

bool OpDescriptor::mayWriteInput(int index, int wiredInputs, const LongType* iArgs, int numIArgs) const {
  if (writesInputInPlace(index, wiredInputs)) return true;
  if (index < 0 || index >= wiredInputs || !inputWritesEnabled(iArgs, numIArgs)) return false;
  for (const auto& group : _inputWriteGroups) {
    bool names = false;
    for (int written : group.indices) names = names || written == index;
    if (!names || group.typeInput >= wiredInputs) continue;
    bool guardsWired = true;
    for (const auto& required : group.requiredInputs) guardsWired = guardsWired && required.first < wiredInputs;
    if (guardsWired) return true;
  }
  return false;
}

bool OpDescriptor::mayWriteAnyInput(int wiredInputs, const LongType* iArgs, int numIArgs) const {
  if (_inPlaceWrittenInputs.empty() && _inputWriteGroups.empty()) return false;
  for (int index = 0; index < wiredInputs; ++index) {
    if (mayWriteInput(index, wiredInputs, iArgs, numIArgs)) return true;
  }
  return false;
}

OpDescriptor* OpDescriptor::setRandomStateArgumentGate(int probabilityTArg, int enableBArg) {
  _randomStateProbabilityTArg = probabilityTArg < 0 ? -1 : probabilityTArg;
  _randomStateEnableBArg = enableBArg < 0 ? -1 : enableBArg;
  return this;
}

bool OpDescriptor::consumesRandomState(const double* tArgs, int numTArgs, const bool* bArgs,
                                       int numBArgs) const {
  if ((_traits & OP_TRAIT_STATEFUL) == 0 || _statefulFromInputWritesOnly) return false;
  if (_randomStateProbabilityTArg >= 0) {
    const double probability = tArgs != nullptr && _randomStateProbabilityTArg < numTArgs
                                   ? tArgs[_randomStateProbabilityTArg]
                                   : 0.0;
    // NaN compares false: no draw (the op itself rejects a NaN probability).
    if (!(probability > 0.0)) return false;
  }
  if (_randomStateEnableBArg >= 0) {
    const bool enabled = bArgs != nullptr && _randomStateEnableBArg < numBArgs && bArgs[_randomStateEnableBArg];
    if (!enabled) return false;
  }
  return true;
}

OpDescriptor* OpDescriptor::setNumberOfStructuralIArgs(int count) {
  _numStructuralIArgs = count;
  return this;
}

int OpDescriptor::getNumberOfStructuralIArgs() const {
  return _numStructuralIArgs;
}

int OpDescriptor::getNumberOfOrdinaryIArgs() const {
  if (_iArgs < 0) return _iArgs;
  if (_numStructuralIArgs < 0) return 0;
  return _iArgs > _numStructuralIArgs ? _iArgs - _numStructuralIArgs : 0;
}

OpDescriptor* OpDescriptor::setValueInputs(const std::initializer_list<int>& indices) {
  _valueInputs.assign(indices.begin(), indices.end());
  return this;
}

OpDescriptor* OpDescriptor::setValueInputFn(ValueInputFn fn) {
  _valueInputFn = fn;
  return this;
}

// An activation is a pointwise function of input 0 (x, in the forward op and in every *_bp), computed in output
// 0's dtype, so input 0 is its VALUE input without a per-op declaration. Inputs after it keep their own contract:
// dropout's noise shape, LegacyScalarOp's scalar (which that op resolves through scalarOpComputeType).
bool OpDescriptor::isValueInput(int index, const std::vector<bool>& bArgs) const {
  if (_valueInputFn != nullptr) return _valueInputFn(index, bArgs);
  if (_valueInputs.empty()) return index == 0 && (_traits & OP_TRAIT_ACTIVATION) != 0;
  for (int valueIndex : _valueInputs) {
    if (valueIndex == index) return true;
  }
  return false;
}

bool OpDescriptor::hasValueInputs() const {
  return _valueInputFn != nullptr || !_valueInputs.empty() || (_traits & OP_TRAIT_ACTIVATION) != 0;
}

// An op with declared VALUE inputs computes in a type wide enough for every floating VALUE input
// (ADR-0166 DataTypeUtils::resultType) so ValueInputDtypeGuard never narrows a wider floating VALUE
// input down to a narrower output 0 (e.g. a FLOAT32/DOUBLE weight or upstream gradient beside a HALF
// gradient output).
//  - When OP_TRAIT_STAGED_FLOAT_OUTPUT is set (fused_gelu / fused_gelu_bp, whose StagedFloatOutputSignature
//    explicitly models Z(T(acc)) where T is the floating input join even when Z > T), the compute type is
//    that floating VALUE input join alone (falling back to outputType if none).
//  - For every other op with VALUE inputs and a floating outputType, the compute type is the ADR-0166 join
//    of outputType and every floating VALUE input (never narrowing any floating input or outputType).
//    ValueInputDtypeGuard stages any floating output narrower than that compute type and rounds it once.
//  - For a non-floating outputType (e.g. BOOL/integer output), outputType stands.
DataType OpDescriptor::valueInputComputeType(DataType outputType, const std::vector<DataType>& inputTypes,
                                             const std::vector<bool>& bArgs) const {
  if (!hasValueInputs()) return outputType;
  const bool widenFp8Values =
      declaresFp8Legalization() && !namesFp8Type() && !_fp8MovementDefault && _fp8LegalizationFn == nullptr &&
      _fp8Legalization != Fp8Legalization::STORAGE_COPY;
  DataType joined = DataType::UNKNOWN;
  for (size_t i = 0; i < inputTypes.size(); ++i) {
    DataType type = inputTypes[i];
    if (!DataTypeUtils::isR(type) || !isValueInput(static_cast<int>(i), bArgs)) continue;
    if (widenFp8Values && (type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2)) {
      type = DataTypeUtils::accumulatorType(type);
    }
    joined = joined == DataType::UNKNOWN ? type : DataTypeUtils::resultType(joined, type);
  }
  if ((_traits & OP_TRAIT_STAGED_FLOAT_OUTPUT) != 0) {
    return joined != DataType::UNKNOWN ? joined : outputType;
  }
  if (DataTypeUtils::isR(outputType) && joined != DataType::UNKNOWN) {
    return DataTypeUtils::resultType(outputType, joined);
  }
  return outputType;
}

namespace {
uint8_t fp8LegalizationBit(Fp8Legalization mode) { return static_cast<uint8_t>(1u << static_cast<unsigned>(mode)); }

bool listsFp8(const std::vector<DataType>& types) {
  for (DataType type : types)
    if (type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2) return true;
  return false;
}
}  // namespace

const char* OpDescriptor::fp8LegalizationName(Fp8Legalization mode) {
  switch (mode) {
    case Fp8Legalization::NONE: return "NONE";
    case Fp8Legalization::STORAGE_COPY: return "STORAGE_COPY";
    case Fp8Legalization::WIDEN_COMPUTE: return "WIDEN_COMPUTE";
    case Fp8Legalization::ACCUMULATOR: return "ACCUMULATOR";
  }
  return "?";
}

OpDescriptor* OpDescriptor::setFp8Legalization(Fp8Legalization mode) {
  _fp8Legalization = mode;
  _fp8LegalizationFn = nullptr;
  _fp8MovementDefault = false;
  _fp8LegalizationModes = fp8LegalizationBit(mode);
  return this;
}

OpDescriptor* OpDescriptor::setFp8MovementDefault() {
  _fp8Legalization = Fp8Legalization::NONE;
  _fp8LegalizationFn = nullptr;
  _fp8MovementDefault = true;
  _fp8LegalizationModes = static_cast<uint8_t>(fp8LegalizationBit(Fp8Legalization::STORAGE_COPY) |
                                               fp8LegalizationBit(Fp8Legalization::WIDEN_COMPUTE));
  return this;
}

OpDescriptor* OpDescriptor::setFp8LegalizationFn(const std::initializer_list<Fp8Legalization>& possibleModes,
                                                 Fp8LegalizationFn fn) {
  if (fn == nullptr)
    THROW_EXCEPTION(("OpDescriptor::setFp8LegalizationFn: op " + _opName + " passed a null policy").c_str());
  _fp8LegalizationModes = 0;
  for (Fp8Legalization mode : possibleModes) _fp8LegalizationModes |= fp8LegalizationBit(mode);
  _fp8Legalization = Fp8Legalization::NONE;
  _fp8LegalizationFn = fn;
  _fp8MovementDefault = false;
  return this;
}

// NONE alone, declared or not, is no legalization.
bool OpDescriptor::declaresFp8Legalization() const {
  return (_fp8LegalizationModes & static_cast<uint8_t>(~fp8LegalizationBit(Fp8Legalization::NONE))) != 0;
}

bool OpDescriptor::mayTakeFp8Legalization(Fp8Legalization mode) const {
  if (_fp8LegalizationFn == nullptr && !_fp8MovementDefault) return _fp8Legalization == mode;
  return (_fp8LegalizationModes & fp8LegalizationBit(mode)) != 0;
}

// ADR-0203 section 6: the STRUCTURAL_MOVE default, stack.cpp's rule made role-aware. Every output element is a copy of
// one input element or a constant fill, so a call whose every DATA input and every output share one dtype moves bytes
// (STORAGE_COPY: NaN payloads, -0, subnormals and e5m2 infinities copy bit for bit). Any other call converts values at
// the store, and a UINT8 view of an FP8 operand would be converted as its integer code, so it widens. INDEX, SHAPE and
// CONTROL inputs are read as numbers and do not decide the mode; neither does an absent input (UNKNOWN).
static Fp8Legalization fp8MovementDefaultFor(const OpDescriptor& descriptor, const std::vector<DataType>& inputTypes,
                                             const std::vector<DataType>& outputTypes,
                                             const std::vector<LongType>& iArgs, const std::vector<bool>& bArgs) {
  const int numInputs = static_cast<int>(inputTypes.size());
  const int numIArgs = static_cast<int>(iArgs.size());
  DataType shared = DataType::UNKNOWN;
  for (int i = 0; i < numInputs; ++i) {
    if (inputTypes[i] == DataType::UNKNOWN) continue;
    if (!isDataRole(descriptor.inputRole(i, numInputs, numIArgs, bArgs))) continue;
    if (shared == DataType::UNKNOWN)
      shared = inputTypes[i];
    else if (inputTypes[i] != shared)
      return Fp8Legalization::WIDEN_COMPUTE;
  }
  for (DataType type : outputTypes) {
    if (type == DataType::UNKNOWN) continue;
    if (shared == DataType::UNKNOWN)
      shared = type;
    else if (type != shared)
      return Fp8Legalization::WIDEN_COMPUTE;
  }
  return Fp8Legalization::STORAGE_COPY;
}

Fp8Legalization OpDescriptor::fp8LegalizationFor(const std::vector<DataType>& inputTypes,
                                                 const std::vector<DataType>& outputTypes,
                                                 const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                                 const std::vector<bool>& bArgs) const {
  if (_fp8MovementDefault) return fp8MovementDefaultFor(*this, inputTypes, outputTypes, iArgs, bArgs);
  if (_fp8LegalizationFn == nullptr) return _fp8Legalization;
  const Fp8Legalization mode = _fp8LegalizationFn(inputTypes, outputTypes, iArgs, tArgs, bArgs);
  if (!mayTakeFp8Legalization(mode))
    THROW_EXCEPTION(("FP8 legalization: op " + _opName + "'s policy chose " + fp8LegalizationName(mode) +
                     ", a mode the op did not declare possible in setFp8LegalizationFn")
                        .c_str());
  return mode;
}

OpDescriptor* OpDescriptor::addInputRole(InputRole role, const std::initializer_list<int>& indices, int minWiredInputs,
                                         int maxWiredInputs) {
  _inputRoleGroups.push_back({role, std::vector<int>(indices), minWiredInputs, maxWiredInputs});
  return this;
}

bool OpDescriptor::inputRoleGroupMatches(const InputRoleGroup& group, int index, int numInputs) {
  if (numInputs < group.minWiredInputs) return false;
  if (group.maxWiredInputs >= 0 && numInputs > group.maxWiredInputs) return false;
  for (int listed : group.indices)
    if ((listed >= 0 ? listed : numInputs + listed) == index) return true;
  return false;
}

InputRole OpDescriptor::resolvedInputRole(int index, int numInputs, int numIArgs, bool shapeValueGateOpen) const {
  if (index < 0 || index >= numInputs)
    THROW_EXCEPTION(("OpDescriptor::inputRole: op " + _opName + " has no input " + std::to_string(index) +
                     " in a call wired with " + std::to_string(numInputs) + " inputs")
                        .c_str());
  for (const auto& group : _inputRoleGroups)
    if (inputRoleGroupMatches(group, index, numInputs)) return group.role;
  // An op that declared no shape-value inputs answers that query conservatively (every input); a role is never
  // conservative, so only a declaration makes an input SHAPE.
  if (_shapeValueInputsSpecified && shapeValueGateOpen && shapeValueInputMatches(index, numInputs, numIArgs))
    return InputRole::SHAPE;
  return InputRole::DATA;
}

InputRole OpDescriptor::inputRole(int index, int numInputs, int numIArgs, const bool* bArgs, int numBArgs) const {
  const bool gateOpen = _shapeValueEnableBArg < 0 ||
                        (bArgs != nullptr && _shapeValueEnableBArg < numBArgs && bArgs[_shapeValueEnableBArg]);
  return resolvedInputRole(index, numInputs, numIArgs, gateOpen);
}

InputRole OpDescriptor::inputRole(int index, int numInputs, int numIArgs, const std::vector<bool>& bArgs) const {
  const bool gateOpen = _shapeValueEnableBArg < 0 ||
                        (static_cast<size_t>(_shapeValueEnableBArg) < bArgs.size() && bArgs[_shapeValueEnableBArg]);
  return resolvedInputRole(index, numInputs, numIArgs, gateOpen);
}

bool OpDescriptor::mayBeNonDataInput(int index) const {
  for (const auto& group : _inputRoleGroups)
    for (int listed : group.indices)
      if (listed < 0 || listed == index) return true;
  return _shapeValueInputsSpecified && usesInputValuesForShape(index);
}

void OpDescriptor::validateInputRoles() const {
  const std::string op = "Input roles: op " + _opName + " ";
  for (size_t g = 0; g < _inputRoleGroups.size(); ++g) {
    const InputRoleGroup& group = _inputRoleGroups[g];
    const std::string where = op + "group " + std::to_string(g) + " (" + inputRoleName(group.role) + ") ";
    if (group.role == InputRole::DATA)
      THROW_EXCEPTION((where + "declares DATA, the default role, which is never declared").c_str());
    if (group.indices.empty()) THROW_EXCEPTION((where + "names no input").c_str());
    if (group.minWiredInputs < 1 || (group.maxWiredInputs >= 0 && group.maxWiredInputs < group.minWiredInputs))
      THROW_EXCEPTION((where + "has an invalid wired-width range").c_str());
    const int widest = group.maxWiredInputs >= 0 ? group.maxWiredInputs : SD_MAX_RANK + 1;
    for (int listed : group.indices) {
      if (listed > SD_MAX_RANK || listed < -(SD_MAX_RANK + 1) || (listed >= 0 && listed >= widest))
        THROW_EXCEPTION((where + "names input " + std::to_string(listed) + ", which no width it covers has").c_str());
      if (listed >= 0 && isValueInput(listed, std::vector<bool>()))
        THROW_EXCEPTION((where + "names input " + std::to_string(listed) + ", a VALUE input (computed on)").c_str());
    }
  }
  // Two groups of different roles that one call matches at one input: checked at every width both cover.
  for (size_t a = 0; a < _inputRoleGroups.size(); ++a) {
    for (size_t b = a + 1; b < _inputRoleGroups.size(); ++b) {
      const InputRoleGroup& ga = _inputRoleGroups[a];
      const InputRoleGroup& gb = _inputRoleGroups[b];
      if (ga.role == gb.role) continue;
      const int lowest = ga.minWiredInputs > gb.minWiredInputs ? ga.minWiredInputs : gb.minWiredInputs;
      int highest = SD_MAX_RANK + 1;
      if (ga.maxWiredInputs >= 0 && ga.maxWiredInputs < highest) highest = ga.maxWiredInputs;
      if (gb.maxWiredInputs >= 0 && gb.maxWiredInputs < highest) highest = gb.maxWiredInputs;
      for (int width = lowest; width <= highest; ++width)
        for (int index = 0; index < width; ++index)
          if (inputRoleGroupMatches(ga, index, width) && inputRoleGroupMatches(gb, index, width))
            THROW_EXCEPTION((op + "declares input " + std::to_string(index) + " of a " + std::to_string(width) +
                             "-input call both " + inputRoleName(ga.role) + " and " + inputRoleName(gb.role))
                                .c_str());
    }
  }
}

bool OpDescriptor::namesFp8Type() const {
  if (listsFp8(_allowedIns) || listsFp8(_allowedOuts)) return true;
  for (const auto& entry : _inputTypes)
    if (listsFp8(entry.second)) return true;
  for (const auto& entry : _outputTypes)
    if (listsFp8(entry.second)) return true;
  return false;
}

void OpDescriptor::validateFp8Legalization() const {
  if (!declaresFp8Legalization()) return;
  const std::string op = "FP8 legalization: op " + _opName + " ";
  if ((_traits & (OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_CAST | OP_TRAIT_RETAINED_OUTPUT)) != 0)
    THROW_EXCEPTION((op + "declares a legalization but is VIEW_PRODUCING, CAST or RETAINED_OUTPUT: its output aliases "
                          "its input, reinterprets its dtype or keeps state across calls, so it must stay NONE")
                        .c_str());
  if (namesFp8Type())
    THROW_EXCEPTION((op + "names an FP8 type in its DECLARE_TYPES (an FP8 kernel of its own) and also declares a "
                          "legalization")
                        .c_str());
  if (mayTakeFp8Legalization(Fp8Legalization::ACCUMULATOR) && mayTakeFp8Legalization(Fp8Legalization::STORAGE_COPY))
    THROW_EXCEPTION((op + "declares both ACCUMULATOR and STORAGE_COPY").c_str());
}

SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
