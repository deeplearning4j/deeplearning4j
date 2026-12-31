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

#include <array/HostActualScalar.h>
#include <execution/KernelStatusRecord.h>
#include <graph/dispatch/CachePositionSlot.h>
#include <graph/dispatch/IndexMovementSlot.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/helpers/kv_window.h>

#include <string>

namespace sd {
namespace kernelspec {
namespace {

namespace kv = sd::ops::helpers;

// The op a slot runs: its resolved op's name, or the recorded name of a slot
// that carries no resolved op.
CachePositionOp cachePositionOpOf(const graph::NativeSlot& slot) {
  const std::string* name = slot.ident.op != nullptr ? slot.ident.op->getOpName() : &slot.ident.opName;
  if (name == nullptr) return CachePositionOp::NONE;
  if (*name == "onnx_multi_head_attention") return CachePositionOp::ONNX_MULTI_HEAD_ATTENTION;
  if (*name == "dot_product_attention_v2") return CachePositionOp::DOT_PRODUCT_ATTENTION_V2;
  return CachePositionOp::NONE;
}

const char* opNameOf(CachePositionOp op) {
  return op == CachePositionOp::ONNX_MULTI_HEAD_ATTENTION ? "onnx_multi_head_attention" : "dot_product_attention_v2";
}

int positionOperandOf(CachePositionOp op) {
  return op == CachePositionOp::ONNX_MULTI_HEAD_ATTENTION ? kv::ONNX_MHA_CACHE_POSITION_INPUT
                                                          : kv::DPA_V2_CACHE_POSITION_INPUT;
}

}  // namespace

CachePositionGuard describeCachePositionGuard(const graph::NativeSlot& slot) {
  CachePositionGuard guard;
  const CachePositionOp op = cachePositionOpOf(slot);
  if (op == CachePositionOp::NONE) return guard;
  // Both ops read the position only from a call that wires it (block.width() > the position input).
  const int position = positionOperandOf(op);
  if (slot.wiring.numInputs <= position || slot.wiring.inputSourceTypes == nullptr ||
      slot.wiring.inputSourceIndices == nullptr) {
    return guard;
  }
  guard.op = op;
  guard.guardCase = planSourceCaseOf(slot, position);
  guard.kvQuantFormat = static_cast<LongType>(kv::KVQuantFormat::INT8);
  if (op == CachePositionOp::DOT_PRODUCT_ATTENTION_V2 && slot.args.iArgs != nullptr &&
      slot.args.numIArgs > kv::DPA_V2_KV_QUANT_FORMAT_IARG) {
    guard.kvQuantFormat = slot.args.iArgs[kv::DPA_V2_KV_QUANT_FORMAT_IARG];
  }
  return guard;
}

HostGuardVerdict checkCachePositionOnHost(const graph::NativeSlot& slot, const CachePositionGuard& guard,
                                          NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                          int numExternalInputs) {
  if (guard.op == CachePositionOp::NONE || guard.guardCase == IndexCheckGuardCase::NONE)
    return HostGuardVerdict::holds();
  // Slot input `operand` as this call binds it.
  auto input = [&](int operand) -> NDArray* {
    if (operand >= slot.wiring.numInputs || slot.wiring.inputSourceIndices == nullptr) return nullptr;
    const int src = slot.wiring.inputSourceIndices[operand];
    if (src < 0) {
      const int extIdx = -(src + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && src < totalOutputSlots) ? outputSlots[src] : nullptr;
  };
  const char* opName = opNameOf(guard.op);
  const int positionOperand = positionOperandOf(guard.op);
  NDArray* position = input(positionOperand);

  // Whether this call writes in place, and the two windows it writes, from the
  // writers' own decode. A call that does not write in place has no window.
  kv::KvWindowPair windows;
  if (guard.op == CachePositionOp::ONNX_MULTI_HEAD_ATTENTION) {
    NDArray* key = input(kv::ONNX_MHA_KEY_INPUT);
    NDArray* value = input(kv::ONNX_MHA_VALUE_INPUT);
    NDArray* pastKey = input(kv::ONNX_MHA_PAST_KEY_INPUT);
    NDArray* pastValue = input(kv::ONNX_MHA_PAST_VALUE_INPUT);
    // Pasts that are not rank-4 BHSD are refused by the op itself before any write.
    if (key == nullptr || value == nullptr || !kv::onnxMhaPastPresent(pastKey) ||
        !kv::onnxMhaPastPresent(pastValue) || pastKey->rankOf() != 4 || pastValue->rankOf() != 4 ||
        !kv::onnxMhaCachePositionUsable(position, pastKey->sizeAt(0))) {
      return HostGuardVerdict::holds();
    }
    windows = kv::describeOnnxMhaKvWindows(key, value, pastKey, pastValue);
  } else {
    NDArray* query = input(kv::DPA_V2_QUERY_INPUT);
    NDArray* value = input(kv::DPA_V2_VALUE_INPUT);
    NDArray* key = input(kv::DPA_V2_KEY_INPUT);
    NDArray* keyCache = input(kv::DPA_V2_KEY_CACHE_INPUT);
    NDArray* valueCache = input(kv::DPA_V2_VALUE_CACHE_INPUT);
    if (query == nullptr || key == nullptr || value == nullptr ||
        !kv::dpaV2WritesKvInPlace(keyCache, valueCache, position)) {
      return HostGuardVerdict::holds();
    }
    if (!kv::dpaV2KvQuantFormatKnown(guard.kvQuantFormat)) {
      return HostGuardVerdict::violation(std::string(opName) + ": unsupported KV quantization format " +
                                         std::to_string(guard.kvQuantFormat) +
                                         " (I_ARG(1)); the quantised KV path decodes INT8 (0), FP8_E4M3 (1), "
                                         "FP8_E5M2 (2) or INT4 (3)");
    }
    windows = kv::describeDpaV2KvWindows(query->rankOf(), key, value, keyCache, valueCache, guard.kvQuantFormat);
  }

  // The position is read on the host only when its host copy is current, with
  // no coherence call. A device-resident position is never read here: the
  // writers' kernels validate it and record the refusal.
  if (!position->isActualOnHostSide()) {
    return HostGuardVerdict::onDevice(std::string(opName) + ": the cache position (input " +
                                      std::to_string(positionOperand) + ") is device-resident");
  }
  if (position->lengthOf() <= 1) {
    LongType positionValue = 0;
    if (!readHostActualScalarAsLong(position, &positionValue)) {
      return HostGuardVerdict::violation(std::string(opName) + ": the cache position (input " +
                                         std::to_string(positionOperand) +
                                         ") is not a numeric scalar with a host buffer");
    }
    if (!windows.key.admits(positionValue))
      return HostGuardVerdict::violation(describeKernelStatus(windows.key.refusal(positionValue)));
    if (!windows.value.admits(positionValue))
      return HostGuardVerdict::violation(describeKernelStatus(windows.value.refusal(positionValue)));
    return HostGuardVerdict::holds();
  }
  const DataType posType = position->dataType();
  if (!isIntegerScalarType(posType) || position->buffer() == nullptr) {
    return HostGuardVerdict::violation(std::string(opName) + ": the cache position (input " +
                                       std::to_string(positionOperand) +
                                       ") is not an integer vector with a host buffer");
  }
  const LongType count = position->lengthOf();
  const LongType elemStride = position->rankOf() >= 1 ? position->strideAt(0) : 1;
  const size_t elemSize = DataTypeUtils::sizeOfElement(posType);
  const auto* bytes = reinterpret_cast<const uint8_t*>(position->buffer());
  for (LongType b = 0; b < count; ++b) {
    const LongType posVal = integerScalarAsLong(bytes + static_cast<size_t>(b * elemStride) * elemSize, posType);
    if (!windows.key.admits(posVal))
      return HostGuardVerdict::violation(describeKernelStatus(windows.key.refusal(posVal)));
    if (!windows.value.admits(posVal))
      return HostGuardVerdict::violation(describeKernelStatus(windows.value.refusal(posVal)));
  }
  return HostGuardVerdict::holds();
}

}  // namespace kernelspec
}  // namespace sd
