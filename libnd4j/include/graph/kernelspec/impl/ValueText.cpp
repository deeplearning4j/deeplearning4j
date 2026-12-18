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

#include <graph/kernelspec/TransientElementwiseRow.h>
#include <graph/kernelspec/ValueText.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>

namespace sd {
namespace kernelspec {

namespace {
const char* const kHexDigits = "0123456789abcdef";
}  // namespace

// ── ValueTextWriter ─────────────────────────────────────────────────────────

void ValueTextWriter::integer(long long value) {
  _out += std::to_string(value);
  _out += ' ';
}

void ValueTextWriter::real(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  for (int shift = 60; shift >= 0; shift -= 4) _out += kHexDigits[(bits >> shift) & 0xF];
  _out += ' ';
}

void ValueTextWriter::text(const std::string& value) {
  _out += 's';
  for (unsigned char c : value) {
    _out += kHexDigits[c >> 4];
    _out += kHexDigits[c & 0xF];
  }
  _out += ' ';
}

void ValueTextWriter::types(const std::vector<DataType>& values) {
  integer(static_cast<long long>(values.size()));
  for (DataType type : values) integer(static_cast<long long>(type));
}

void ValueTextWriter::operand(const SlotOperand& operand) {
  integer(static_cast<long long>(operand.role));
  integer(static_cast<long long>(operand.type));
  // A storage view's real array dtype; type is then the equal-width integer view (SlotOperand::liveType).
  integer(static_cast<long long>(operand.liveType));
  integer(static_cast<long long>(operand.shape.size()));
  for (LongType extent : operand.shape) integer(extent);
  integer(static_cast<long long>(operand.strides.size()));
  for (LongType stride : operand.strides) integer(stride);
  integer(static_cast<long long>(operand.order));
  integer(static_cast<long long>(operand.quantFormat));
  flag(operand.flaggedEmpty);
  flag(operand.valuesKnown);
  flag(operand.valuesKeyed);
  flag(operand.valuesPending);
  flag(operand.keyedRangeKnown);
  real(operand.keyedMin);
  real(operand.keyedMax);
  integer(static_cast<long long>(operand.values.size()));
  for (double value : operand.values) real(value);
  // The plan wiring identity (SlotOperand::id): >= 0 a producing slot's flat output index, < 0 external input
  // -(id + 1), SlotOperand::kUnwiredOperand when none.
  integer(static_cast<long long>(operand.id));
}

void ValueTextWriter::operands(const std::vector<SlotOperand>& operands) {
  integer(static_cast<long long>(operands.size()));
  for (const SlotOperand& one : operands) operand(one);
}

void ValueTextWriter::flags(const graph::SlotFlags& flags) {
  for (bool value : {flags.outputShapeDependsOnInputValues, flags.needsIntLongSync, flags.isCustomOp,
                     flags.inPlaceFused, flags.isDynamicShape})
    flag(value);
  integer(flags.inPlaceFusedInputIdx);
  integer(flags.priorOutputInputs);
  integer(flags.ltEpilogueType);
  integer(flags.ltEpilogueBiasSourceIdx);
  integer(flags.structuralIArgCount);
  // The chain's full epilogue (EpiloguePlanRecord), every field.
  integer(flags.ltEpilogueResidualSourceIdx);
  integer(flags.ltEpilogueMember);
  const EpiloguePlanRecord& e = flags.ltEpilogue;
  for (long long value : {static_cast<long long>(e.producer), static_cast<long long>(e.bias),
                          static_cast<long long>(e.activation), static_cast<long long>(e.residual),
                          static_cast<long long>(e.clampNan), static_cast<long long>(e.hasBetaTerm),
                          static_cast<long long>(e.numerics), static_cast<long long>(e.activationNumerics),
                          static_cast<long long>(e.residualNumerics), static_cast<long long>(e.pickHazards),
                          static_cast<long long>(e.pickNanWinner), static_cast<long long>(e.pickTieWinner)})
    integer(value);
  for (double value : {e.alpha, e.betaTerm, e.activationScale, e.activationAlpha, e.clampLow, e.clampHigh,
                       e.clampLowCompare, e.clampHighCompare})
    real(value);
  integer(e.activationPending);
  integer(e.activationPendingSlot);
  integer(e.residualPendingSlot);
  integer(e.residualPendingOperand);
}

// Every member entry, not just the chain's length: the descriptor round-trips exactly.
void ValueTextWriter::fusedChain(const graph::FusedChain& chain) {
  for (bool value : {chain.isFusedChainHead, chain.fusedChainHasClip, chain.isFusedChainTail}) flag(value);
  integer(chain.fusedChainLength);
  for (int member = 0; member < graph::MAX_FUSED_CHAIN; ++member) {
    integer(chain.fusedChainOpCodes[member]);
    integer(chain.fusedChainSlots[member]);
    integer(chain.fusedChainSecondaryInputSources[member]);
    integer(chain.fusedChainSecondaryPolicy[member]);
    real(chain.fusedChainSecondaryConstant[member]);
  }
  real(chain.fusedChainClipMin);
  real(chain.fusedChainClipMax);
}

void ValueTextWriter::device(const DeviceProfile& device) {
  text(device.engine);
  text(device.deviceId);
  text(device.acceleratorName);
  integer(device.ordinal);
  types(device.storageTypes);
  types(device.computeTypes);
  for (bool capability : {device.fp16, device.bf16, device.fp8, device.fp64, device.int64, device.int8,
                          device.storage16, device.storage8, device.int8Dot, device.subgroups, device.atomics,
                          device.hostMemory, device.mapExtentsFromShapeTable})
    flag(capability);
  const auto& floating = device.floatEnvironment;
  for (bool property : {floating.arithmeticPreservesSubnormals, floating.comparisonsPreserveSubnormals,
                        floating.conversionsPreserveSubnormals, floating.halfConversionsPreserveSubnormals,
                        floating.bfloat16ConversionsPreserveSubnormals, floating.preservesSignedZero,
                        floating.preservesInfNan})
    flag(property);
  integer(device.subgroupSize);
  integer(device.maxWorkgroupSize);
  integer(device.maxGroupCountX);
  integer(device.sharedMemoryBytes);
  integer(device.fusedWorkingSetBytes);
  integer(device.registerFileBytes);
  integer(device.maxScanTileWidth);
  types(device.matrixUnitTypes);
  types(device.atomicTypes);
  integer(static_cast<long long>(device.quantizedFormats.size()));
  for (QuantFormat format : device.quantizedFormats) integer(static_cast<long long>(format));
  integer(static_cast<long long>(device.apis.size()));
  for (const auto& api : device.apis) {
    text(api.name);
    integer(api.revision);
  }
}

void ValueTextWriter::slot(const SlotDescriptor& slot) {
  integer(slot.opHash);
  integer(slot.legacyFamily);
  integer(slot.legacyOpNum);
  text(slot.opName);
  // A caller-resolved row has no (opHash, legacy) identity to re-derive it from, so the text names it;
  // resolvedRowByName restores the pointer.
  text(slot.resolvedRow != nullptr ? slot.resolvedRow->name : std::string());
  operands(slot.inputs);
  operands(slot.outputs);
  integer(static_cast<long long>(slot.optionalOutputs.size()));
  for (uint8_t value : slot.optionalOutputs) integer(value);
  integer(static_cast<long long>(slot.sameInputViews.size()));
  for (const auto& views : slot.sameInputViews) {
    integer(views.first);
    integer(views.second);
  }
  integer(static_cast<long long>(slot.iArgs.size()));
  for (LongType value : slot.iArgs) integer(value);
  integer(static_cast<long long>(slot.tArgs.size()));
  for (double value : slot.tArgs) real(value);
  integer(static_cast<long long>(slot.bArgs.size()));
  for (uint8_t value : slot.bArgs) integer(value);
  types(slot.dArgs);
  integer(static_cast<long long>(slot.sArgs.size()));
  for (const std::string& value : slot.sArgs) text(value);
  flags(slot.flags);
  fusedChain(slot.fusedChain);
  integer(static_cast<long long>(slot.opTraits));
  device(slot.device);
  text(slot.rejection);
}

std::string ValueTextWriter::str() const {
  if (!_out.empty() && _out.back() == ' ') return _out.substr(0, _out.size() - 1);
  return _out;
}

// ── ValueTextReader ─────────────────────────────────────────────────────────

int ValueTextReader::hexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

std::string ValueTextReader::token() {
  if (failed()) return {};
  if (_at >= _text.size()) {
    fail("ends early at byte " + std::to_string(_at));
    return {};
  }
  const size_t end = _text.find(' ', _at);
  const size_t stop = end == std::string::npos ? _text.size() : end;
  std::string value = _text.substr(_at, stop - _at);
  _at = stop == _text.size() ? stop : stop + 1;
  return value;
}

long long ValueTextReader::integer() {
  const std::string value = token();
  if (failed()) return 0;
  char* end = nullptr;
  const long long parsed = std::strtoll(value.c_str(), &end, 10);
  if (value.empty() || end == nullptr || *end != '\0') fail("token '" + value + "' is not an integer");
  return parsed;
}

size_t ValueTextReader::count() {
  const long long value = integer();
  if (!failed() && (value < 0 || static_cast<unsigned long long>(value) > _text.size()))
    fail("count " + std::to_string(value) + " is out of range");
  return failed() ? 0 : static_cast<size_t>(value);
}

double ValueTextReader::real() {
  const std::string value = token();
  if (failed()) return 0.0;
  if (value.size() != 16) {
    fail("token '" + value + "' is not a 64-bit pattern");
    return 0.0;
  }
  uint64_t bits = 0;
  for (char c : value) {
    const int digit = hexDigit(c);
    if (digit < 0) {
      fail("token '" + value + "' is not hexadecimal");
      return 0.0;
    }
    bits = (bits << 4) | static_cast<uint64_t>(digit);
  }
  double result = 0.0;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

std::string ValueTextReader::text() {
  const std::string value = token();
  if (failed()) return {};
  if (value.empty() || value[0] != 's' || (value.size() - 1) % 2 != 0) {
    fail("token '" + value + "' is not an encoded string");
    return {};
  }
  std::string result;
  for (size_t i = 1; i < value.size(); i += 2) {
    const int high = hexDigit(value[i]);
    const int low = hexDigit(value[i + 1]);
    if (high < 0 || low < 0) {
      fail("token '" + value + "' is not an encoded string");
      return {};
    }
    result += static_cast<char>((high << 4) | low);
  }
  return result;
}

std::vector<DataType> ValueTextReader::types() {
  std::vector<DataType> result(count());
  for (DataType& type : result) type = static_cast<DataType>(integer());
  return result;
}

SlotOperand ValueTextReader::operand() {
  SlotOperand result;
  result.role = static_cast<OperandRole>(integer());
  result.type = static_cast<DataType>(integer());
  result.liveType = static_cast<DataType>(integer());
  result.shape.resize(count());
  for (LongType& extent : result.shape) extent = static_cast<LongType>(integer());
  result.strides.resize(count());
  for (LongType& stride : result.strides) stride = static_cast<LongType>(integer());
  result.order = static_cast<char>(integer());
  result.quantFormat = static_cast<QuantFormat>(integer());
  result.flaggedEmpty = flag();
  result.valuesKnown = flag();
  result.valuesKeyed = flag();
  result.valuesPending = flag();
  result.keyedRangeKnown = flag();
  result.keyedMin = real();
  result.keyedMax = real();
  result.values.resize(count());
  for (double& value : result.values) value = real();
  result.id = static_cast<LongType>(integer());
  return result;
}

std::vector<SlotOperand> ValueTextReader::operands() {
  std::vector<SlotOperand> result(count());
  for (SlotOperand& one : result) one = operand();
  return result;
}

graph::SlotFlags ValueTextReader::flags() {
  graph::SlotFlags result;
  for (bool* value : {&result.outputShapeDependsOnInputValues, &result.needsIntLongSync, &result.isCustomOp,
                      &result.inPlaceFused, &result.isDynamicShape})
    *value = flag();
  result.inPlaceFusedInputIdx = static_cast<int>(integer());
  result.priorOutputInputs = static_cast<int>(integer());
  result.ltEpilogueType = static_cast<int>(integer());
  result.ltEpilogueBiasSourceIdx = static_cast<int>(integer());
  result.structuralIArgCount = static_cast<int>(integer());
  result.ltEpilogueResidualSourceIdx = static_cast<int>(integer());
  result.ltEpilogueMember = static_cast<int>(integer());
  EpiloguePlanRecord& e = result.ltEpilogue;
  e.producer = static_cast<uint8_t>(integer());
  e.bias = static_cast<uint8_t>(integer());
  e.activation = static_cast<uint8_t>(integer());
  e.residual = static_cast<uint8_t>(integer());
  e.clampNan = static_cast<uint8_t>(integer());
  e.hasBetaTerm = static_cast<uint8_t>(integer());
  e.numerics = static_cast<uint32_t>(integer());
  e.activationNumerics = static_cast<uint32_t>(integer());
  e.residualNumerics = static_cast<uint32_t>(integer());
  e.pickHazards = static_cast<uint32_t>(integer());
  e.pickNanWinner = static_cast<int32_t>(integer());
  e.pickTieWinner = static_cast<int32_t>(integer());
  e.alpha = real();
  e.betaTerm = real();
  e.activationScale = real();
  e.activationAlpha = real();
  e.clampLow = real();
  e.clampHigh = real();
  e.clampLowCompare = real();
  e.clampHighCompare = real();
  e.activationPending = static_cast<uint8_t>(integer());
  e.activationPendingSlot = static_cast<int32_t>(integer());
  e.residualPendingSlot = static_cast<int32_t>(integer());
  e.residualPendingOperand = static_cast<int32_t>(integer());
  return result;
}

graph::FusedChain ValueTextReader::fusedChain() {
  graph::FusedChain result;
  for (bool* value : {&result.isFusedChainHead, &result.fusedChainHasClip, &result.isFusedChainTail}) *value = flag();
  result.fusedChainLength = static_cast<int>(integer());
  for (int member = 0; member < graph::MAX_FUSED_CHAIN; ++member) {
    result.fusedChainOpCodes[member] = static_cast<int>(integer());
    result.fusedChainSlots[member] = static_cast<int>(integer());
    result.fusedChainSecondaryInputSources[member] = static_cast<int>(integer());
    result.fusedChainSecondaryPolicy[member] = static_cast<int8_t>(integer());
    result.fusedChainSecondaryConstant[member] = real();
  }
  result.fusedChainClipMin = real();
  result.fusedChainClipMax = real();
  return result;
}

DeviceProfile ValueTextReader::device() {
  DeviceProfile device;
  device.engine = text();
  device.deviceId = text();
  device.acceleratorName = text();
  device.ordinal = static_cast<int>(integer());
  device.storageTypes = types();
  device.computeTypes = types();
  for (bool* capability : {&device.fp16, &device.bf16, &device.fp8, &device.fp64, &device.int64, &device.int8,
                           &device.storage16, &device.storage8, &device.int8Dot, &device.subgroups, &device.atomics,
                           &device.hostMemory, &device.mapExtentsFromShapeTable})
    *capability = flag();
  auto& floating = device.floatEnvironment;
  for (bool* property : {&floating.arithmeticPreservesSubnormals, &floating.comparisonsPreserveSubnormals,
                         &floating.conversionsPreserveSubnormals, &floating.halfConversionsPreserveSubnormals,
                         &floating.bfloat16ConversionsPreserveSubnormals, &floating.preservesSignedZero,
                         &floating.preservesInfNan})
    *property = flag();
  device.subgroupSize = static_cast<int>(integer());
  device.maxWorkgroupSize = static_cast<int>(integer());
  device.maxGroupCountX = static_cast<LongType>(integer());
  device.sharedMemoryBytes = static_cast<LongType>(integer());
  device.fusedWorkingSetBytes = static_cast<LongType>(integer());
  device.registerFileBytes = static_cast<LongType>(integer());
  device.maxScanTileWidth = static_cast<LongType>(integer());
  device.matrixUnitTypes = types();
  device.atomicTypes = types();
  device.quantizedFormats.resize(count());
  for (QuantFormat& format : device.quantizedFormats) format = static_cast<QuantFormat>(integer());
  device.apis.resize(count());
  for (auto& api : device.apis) {
    api.name = text();
    api.revision = static_cast<int>(integer());
  }
  return device;
}

SlotDescriptor ValueTextReader::slot() {
  SlotDescriptor decoded;
  decoded.opHash = static_cast<LongType>(integer());
  decoded.legacyFamily = static_cast<int>(integer());
  decoded.legacyOpNum = static_cast<int>(integer());
  decoded.opName = text();
  const std::string resolvedRowName = text();
  if (!failed() && !resolvedRowName.empty()) {
    decoded.resolvedRow = resolvedRowByName(resolvedRowName);
    if (decoded.resolvedRow == nullptr)
      fail("names resolved row '" + resolvedRowName + "', which is neither transient nor registered");
  }
  decoded.inputs = operands();
  decoded.outputs = operands();
  decoded.optionalOutputs.resize(count());
  for (uint8_t& value : decoded.optionalOutputs) value = static_cast<uint8_t>(integer());
  const size_t viewPairs = count();
  for (size_t pair = 0; pair < viewPairs && !failed(); ++pair) {
    const long long first = integer(), second = integer();
    if (first < 0 || second <= first || static_cast<size_t>(second) >= decoded.inputs.size()) {
      fail("has an invalid input-view pair");
      break;
    }
    decoded.sameInputViews.emplace_back(static_cast<int>(first), static_cast<int>(second));
  }
  decoded.iArgs.resize(count());
  for (LongType& value : decoded.iArgs) value = static_cast<LongType>(integer());
  decoded.tArgs.resize(count());
  for (double& value : decoded.tArgs) value = real();
  decoded.bArgs.resize(count());
  for (uint8_t& value : decoded.bArgs) value = static_cast<uint8_t>(integer());
  decoded.dArgs = types();
  decoded.sArgs.resize(count());
  for (std::string& value : decoded.sArgs) value = text();
  decoded.flags = flags();
  decoded.fusedChain = fusedChain();
  decoded.opTraits = static_cast<uint64_t>(integer());
  decoded.device = device();
  decoded.rejection = text();
  return decoded;
}

}  // namespace kernelspec
}  // namespace sd
