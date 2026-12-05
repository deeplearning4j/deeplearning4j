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

#include <graph/dispatch/ConstantSourceInput.h>

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ArithmeticSequenceContract.h>
#include <graph/dispatch/ArithmeticSequenceContractSlot.h>

#include <utility>

namespace sd {
namespace kernelspec {

namespace {
// RowDispatchDescribe.cpp's kMaxDescribedValues: describeSlot keys a constant
// source's values only up to this length (and never a string array), so a
// value read here is never one the slot descriptor -- and so the dispatch's
// materialized plan -- left unkeyed.
constexpr LongType kMaxConstantSourceValues = LongType{1} << 16;
}  // namespace

NDArray* constantSourceHostInput(const graph::NativeSlot* slots, int slotIdx, int inputIdx, NDArray** outputSlots,
                                 int totalOutputSlots, NDArray** externalInputs, int numExternalInputs,
                                 std::string* reason) {
  auto decline = [reason](std::string why) -> NDArray* {
    if (reason != nullptr) *reason = std::move(why);
    return nullptr;
  };
  const std::string input = "input " + std::to_string(inputIdx);
  if (slots == nullptr || slotIdx < 0) return decline("the slot is outside the plan");
  const graph::NativeSlot& slot = slots[slotIdx];
  if (inputIdx < 0 || inputIdx >= slot.wiring.numInputs || slot.wiring.inputSourceIndices == nullptr)
    return decline(input + " is not wired");
  const std::string sourceReason = constantSourceAdmissionReason(slots, slotIdx, inputIdx);
  if (!sourceReason.empty()) return decline(sourceReason);
  const int src = slot.wiring.inputSourceIndices[inputIdx];
  NDArray* array = nullptr;
  if (src < 0) {
    const int extIdx = -(src + 1);
    array = externalInputs != nullptr && extIdx < numExternalInputs ? externalInputs[extIdx] : nullptr;
  } else {
    array = outputSlots != nullptr && src < totalOutputSlots ? outputSlots[src] : nullptr;
  }
  if (array == nullptr || !array->hasValidShapeInfo() || array->dataType() == DataType::UNKNOWN)
    return decline(input + " has no array");
  if (DataTypeUtils::isS(array->dataType())) return decline(input + " is a string array");
  if (array->isEmpty()) return array;
  if (array->lengthOf() > kMaxConstantSourceValues)
    return decline(input + " holds more values than a slot descriptor keys");
  // Host currency first, and the raw primary pointer, never NDArray::buffer():
  // on CUDA buffer() allocates a missing primary and copies device -> host
  // (DataBuffer::syncToPrimary), and e<T>() syncs a stale host copy
  // (preparePrimaryUse -> syncToHost). Asked in this order, every read the
  // caller then makes through e<T>() finds the host copy current: no transfer.
  if (!hostCurrentValues(array)) return decline(input + " has no host-current values");
  return array;
}

bool hostCurrentValues(NDArray* array) {
  return array != nullptr && array->isActualOnHostSide() && array->dataBuffer() != nullptr &&
         array->dataBuffer()->primary() != nullptr;
}

bool constantSourceExactScalar(NDArray* array, LongType index, double& value) {
  if (array == nullptr || index < 0 || index >= array->lengthOf()) return false;
  const DataType type = array->dataType();
  if (type == DataType::BOOL) {
    value = array->e<bool>(index) ? 1.0 : 0.0;
    return true;
  }
  if (DataTypeUtils::isR(type)) {
    value = array->e<double>(index);
    return true;
  }
  if (!DataTypeUtils::isZ(type)) return false;
  // An unsigned value past INT64_MAX does not survive e<LongType>; the double
  // read disagrees with it then, as it does for every magnitude >= 2^53.
  constexpr LongType kExactLimit = LongType{1} << 53;
  const LongType integer = array->e<LongType>(index);
  const double real = array->e<double>(index);
  if (integer <= -kExactLimit || integer >= kExactLimit || static_cast<double>(integer) != real) return false;
  value = real;
  return true;
}

}  // namespace kernelspec
}  // namespace sd
