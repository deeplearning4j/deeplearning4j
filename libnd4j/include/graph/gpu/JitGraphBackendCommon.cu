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
// Shared planning / layout / execution / cache logic for JIT graph backends
// (NVRTC, PTX). See JitGraphBackendCommon.h for the generated-kernel ABI.
//


#include <graph/gpu/JitGraphBackendCommon.h>
#include <graph/DspDiagnostics.h>
#include <graph/LegacyOpTypeCodes.h>
#include <execution/LaunchContext.h>
#include <execution/cuda/LaunchDims.h>
#include <system/common.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <numeric>
#include <string>
#include <unordered_set>

namespace sd {
namespace graph {

namespace {

bool isLogicalNotOp(const std::string& opName) {
  // boolean_not is the only declared spelling (Java BooleanNot and LogicalNot
  // both report opName "boolean_not").
  return opName == "boolean_not";
}

NDArray* resolveBinding(int binding, NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots) {
  if (binding < 0) {
    const int ext = -(binding + 1);
    return (externalInputs && ext < numExternalInputs) ? externalInputs[ext] : nullptr;
  }
  return (outputSlots && binding < totalOutputSlots) ? outputSlots[binding] : nullptr;
}

std::vector<LongType> shapeOf(NDArray* array) {
  const int rank = array->rankOf();
  std::vector<LongType> shape(static_cast<size_t>(rank));
  for (int d = 0; d < rank; ++d) shape[d] = array->sizeAt(d);
  return shape;
}

std::vector<LongType> stripLeadingOnes(const std::vector<LongType>& shape) {
  size_t first = 0;
  while (first < shape.size() && shape[first] == 1) ++first;
  return std::vector<LongType>(shape.begin() + static_cast<std::ptrdiff_t>(first), shape.end());
}

std::string shapeString(const std::vector<LongType>& shape) {
  std::string s = "[";
  for (size_t d = 0; d < shape.size(); ++d) {
    if (d) s += ",";
    s += std::to_string(shape[d]);
  }
  return s + "]";
}

// Right-aligned numpy broadcast of `shape` into `acc`; false when incompatible.
bool broadcastInto(std::vector<LongType>& acc, const std::vector<LongType>& shape) {
  if (shape.size() > acc.size()) acc.insert(acc.begin(), shape.size() - acc.size(), 1);
  const size_t offset = acc.size() - shape.size();
  for (size_t k = 0; k < shape.size(); ++k) {
    LongType& a = acc[offset + k];
    const LongType e = shape[k];
    if (a == e || e == 1) continue;
    if (a == 1) {
      a = e;
      continue;
    }
    return false;
  }
  return true;
}

// Element strides of `array` over the iteration domain (stride 0 on a
// broadcast dimension); false when the array does not broadcast to it.
bool stridesOverDomain(NDArray* array, const std::vector<LongType>& domain,
                       std::vector<LongType>& strides) {
  const int rank = array->rankOf();
  const int domainRank = static_cast<int>(domain.size());
  strides.assign(domain.size(), 0);
  for (int k = 0; k < rank; ++k) {
    const LongType extent = array->sizeAt(k);
    const int d = domainRank - rank + k;
    if (d < 0) {
      if (extent != 1) return false;
      continue;
    }
    if (extent == domain[d]) {
      strides[d] = extent == 1 ? 0 : array->strideAt(k);
    } else if (extent != 1) {
      return false;
    }
  }
  return true;
}

// Byte range [lo, hi) an array's own layout touches.
void byteRange(NDArray* array, uintptr_t& lo, uintptr_t& hi) {
  const auto base = reinterpret_cast<uintptr_t>(array->specialBuffer());
  LongType minOff = 0, maxOff = 0;
  for (int k = 0; k < array->rankOf(); ++k) {
    const LongType extent = array->sizeAt(k);
    const LongType stride = array->strideAt(k);
    if (extent <= 0) {
      lo = hi = base;
      return;
    }
    if (stride > 0) maxOff += (extent - 1) * stride;
    else minOff += (extent - 1) * stride;
  }
  const auto elem = static_cast<LongType>(sizeof(float));
  lo = base + static_cast<uintptr_t>(minOff * elem);
  hi = base + static_cast<uintptr_t>((maxOff + 1) * elem);
}

}  // namespace

size_t jitKernelParamBytes(size_t numArrayArgs) {
  // pointers + n + rank + flat + shape + one stride table per pointer.
  const size_t dims = sizeof(LongType) * JIT_MAX_RANK;
  return numArrayArgs * sizeof(void*) + sizeof(long long) + 2 * sizeof(int) +
         dims * (numArrayArgs + 1);
}

TritonOpCategory jitOpCategory(const NativeSlot& slot) {
  if (slot.legacy.legacyOpType == LEGACY_NOT_SET && slot.ident.opName == "tf_atan2")
    return TritonOpCategory::BINARY_ELEMENTWISE;
  return getOpCategoryFromName(slot.ident.opName);
}

bool jitIsLegacyScalarPowSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_SCALAR && slot.legacy.legacyOpNum == kJitLegacyScalarPow;
}

bool jitIsDeclarableClipByValueSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_NOT_SET &&
         (slot.ident.opName == "clipbyvalue" || slot.ident.opName == "ClipByValue");
}

bool jitIsLegacyClipByValueSlot(const NativeSlot& slot) {
  return slot.legacy.legacyOpType == LEGACY_TRANSFORM_SAME &&
         slot.legacy.legacyOpNum == kJitLegacyTransformSameClipByValue;
}

bool jitScalarOperandIsTArg(const NativeSlot& slot) {
  return slot.wiring.numInputs == 1 && slot.args.numTArgs >= 1 && slot.args.tArgs != nullptr;
}

int jitSlotReadCount(const NativeSlot& slot) {
  const auto cat = jitOpCategory(slot);
  if (!isNvrtcJittable(cat)) return -1;
  if (cat == TritonOpCategory::LOGICAL && isLogicalNotOp(slot.ident.opName)) return 1;
  return categoryInputCount(cat);
}

bool jitCanFuseSegment(NativeSlot* slots, int start, int end) {
  // Every slot must be a per-element op the generators lower. View-producing
  // and data-movement ops (reshape, permute, slice, gather, concat, ...) remap
  // indices and are SHAPE_MANIPULATION / DATA_MOVEMENT, which isNvrtcJittable
  // rejects; admitting one would compile wrong math, so the whole range is
  // rejected and buildSegments runs those ops native.
  int fusible = 0;
  for (int i = start; i <= end; i++) {
    const auto& slot = slots[i];
    auto cat = jitOpCategory(slot);
    const int readCount = jitSlotReadCount(slot);
    if (readCount < 0) {
      DSP_DIAG(JIT,
               "jitCanFuseSegment: segment [%d-%d] contains non-jittable op '%s' "
               "(category=%d) at slot %d — segment ineligible for JIT fusion",
               start, end, slot.ident.opName.c_str(), static_cast<int>(cat), i);
      return false;
    }
    // The generated kernel reads exactly readCount tensor operands and writes
    // one value per element; anything else would need a substituted operand.
    if (slot.wiring.numInputs < readCount ||
        (readCount > 0 && slot.wiring.inputSourceIndices == nullptr) ||
        slot.wiring.numOutputs != 1 || slot.wiring.outputSlotIndices == nullptr) {
      DSP_DIAG(JIT,
               "jitCanFuseSegment: op '%s' at slot %d has %d inputs / %d outputs; the "
               "elementwise kernel needs %d inputs and exactly one output — segment "
               "ineligible for JIT fusion",
               slot.ident.opName.c_str(), i, slot.wiring.numInputs, slot.wiring.numOutputs,
               readCount);
      return false;
    }
    // Ternary (where/select) with an externally-bound condition: a where
    // condition is a BOOL mask and every JIT operand is bound as FLOAT32, so
    // the slot is rejected at admission and runs native (gap op). Slot-produced
    // conditions are float-encoded 0/1 SSA values and remain fusible.
    if (cat == TritonOpCategory::TERNARY && slot.wiring.inputSourceIndices[0] < 0) {
      DSP_DIAG(JIT,
               "jitCanFuseSegment: ternary op '%s' at slot %d has an externally-bound "
               "condition (ext[%d]) — a BOOL condition binding is not expressible in a "
               "FLOAT32 JIT kernel; segment must not fuse (ternary runs native)",
               slot.ident.opName.c_str(), i, -(slot.wiring.inputSourceIndices[0] + 1));
      return false;
    }
    fusible++;
  }
  return fusible >= JIT_MIN_FUSIBLE_OPS;
}

bool jitPlanSegment(NativeSlot* slots, int start, int end, int totalSlots,
                    const int* requestedOutputSlotIndices, int numRequestedOutputs,
                    JitSegmentPlan& plan, std::string& reason) {
  plan.inputBindings.clear();
  plan.outputSlotIndices.clear();
  reason.clear();
  if (!slots || start < 0 || end < start) {
    reason = "JIT plan requires concrete segment wiring";
    return false;
  }
  // Consumers outside the segment decide which outputs must be written; an
  // unknown slot count could drop an output a later op reads, and writing
  // every intermediate could clobber a buffer the planner reuses.
  if (totalSlots <= end) {
    reason = "JIT plan requires the plan's total slot count (got " + std::to_string(totalSlots) +
             " for segment ending at slot " + std::to_string(end) + ")";
    return false;
  }

  std::unordered_set<int> producedInSegment;
  for (int si = start; si <= end; ++si) {
    const auto& wiring = slots[si].wiring;
    if (wiring.numOutputs != 1 || !wiring.outputSlotIndices ||
        (wiring.numInputs > 0 && !wiring.inputSourceIndices)) {
      reason = "slot " + std::to_string(si) + " ('" + slots[si].ident.opName +
               "') does not have concrete single-output wiring";
      return false;
    }
    producedInSegment.insert(wiring.outputSlotIndices[0]);
  }

  std::unordered_set<int> producedSoFar;
  std::unordered_set<int> boundInputs;
  std::vector<int> segmentOutputs;
  for (int si = start; si <= end; ++si) {
    const auto& slot = slots[si];
    const int readCount = jitSlotReadCount(slot);
    if (readCount < 0 || slot.wiring.numInputs < readCount || slot.wiring.numOutputs != 1) {
      reason = "slot " + std::to_string(si) + " ('" + slot.ident.opName +
               "') is not a single-output elementwise op with its operands wired";
      return false;
    }
    for (int i = 0; i < readCount; ++i) {
      const int src = slot.wiring.inputSourceIndices[i];
      if (src >= 0 && producedInSegment.count(src)) {
        if (!producedSoFar.count(src)) {
          reason = "slot " + std::to_string(si) + " reads output slot " + std::to_string(src) +
                   " before the segment produces it";
          return false;
        }
        continue;  // register value inside the kernel
      }
      // External input or an output produced before this segment: bound as a
      // kernel parameter.
      if (boundInputs.insert(src).second) plan.inputBindings.push_back(src);
    }
    const int out = slot.wiring.outputSlotIndices[0];
    if (out < 0) {
      reason = "slot " + std::to_string(si) + " has no output slot";
      return false;
    }
    if (producedSoFar.insert(out).second) segmentOutputs.push_back(out);
  }

  std::unordered_set<int> requested;
  if (requestedOutputSlotIndices) {
    for (int r = 0; r < numRequestedOutputs; ++r) requested.insert(requestedOutputSlotIndices[r]);
  }
  for (int out : segmentOutputs) {
    bool consumedAnywhere = false;
    bool consumedOutside = false;
    for (int j = 0; j < totalSlots && !consumedOutside; ++j) {
      const auto& wiring = slots[j].wiring;
      if (!wiring.inputSourceIndices) continue;
      for (int k = 0; k < wiring.numInputs; ++k) {
        if (wiring.inputSourceIndices[k] != out) continue;
        consumedAnywhere = true;
        if (j < start || j > end) {
          consumedOutside = true;
          break;
        }
      }
    }
    if (requested.count(out) || consumedOutside || !consumedAnywhere) {
      plan.outputSlotIndices.push_back(out);
    }
  }
  if (plan.outputSlotIndices.empty()) {
    reason = "segment produces no externally visible output";
    return false;
  }
  return true;
}

void jitAppendArgMap(const JitSegmentPlan& plan, JitCompiledKernel& kernel) {
  for (int binding : plan.inputBindings) {
    JitCompiledKernel::ArgMapping am;
    am.slotIndex = binding;
    am.isOutput = false;
    kernel.argMap.push_back(am);
  }
  for (int out : plan.outputSlotIndices) {
    JitCompiledKernel::ArgMapping am;
    am.slotIndex = out;
    am.isOutput = true;
    kernel.argMap.push_back(am);
  }
}

bool jitValidateFloatTensorBindings(
    NativeSlot* slots, int start, int end,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    std::string& reason) {
  reason.clear();
  if (!slots || start < 0 || end < start) {
    reason = "FLOAT32-only JIT requires concrete segment wiring";
    return false;
  }

  auto check = [&](int slot, const char* role, int binding) {
    NDArray* array = resolveBinding(binding, externalInputs, numExternalInputs, outputSlots,
                                    totalOutputSlots);
    if (array && array->dataType() == DataType::FLOAT32) return true;
    reason = "FLOAT32-only JIT tensor contract rejected: slot=" + std::to_string(slot) +
        ", " + role + " binding=" + std::to_string(binding) +
        (binding < 0 ? " (external)" : " (output slot)") +
        ", dtype=" + (array ? std::to_string(static_cast<int>(array->dataType()))
                             : std::string("missing")) + "; required FLOAT32";
    return false;
  };

  for (int si = start; si <= end; ++si) {
    const auto& wiring = slots[si].wiring;
    const int readCount = jitSlotReadCount(slots[si]);
    if (readCount < 0 || wiring.numInputs < readCount ||
        (readCount > 0 && !wiring.inputSourceIndices) ||
        wiring.numOutputs <= 0 || !wiring.outputSlotIndices) {
      reason = "FLOAT32-only JIT requires concrete tensor bindings at slot=" + std::to_string(si);
      return false;
    }
    // Only the operands the kernel reads are bound; an unread operand (for
    // example clip bounds on the tArg form) never reaches the kernel.
    for (int i = 0; i < readCount; ++i) {
      if (!check(si, "input", wiring.inputSourceIndices[i])) return false;
    }
    // Intermediate outputs matter too: a cast/comparison cannot silently become
    // FLOAT32 SSA simply because only the final output is a kernel parameter.
    for (int o = 0; o < wiring.numOutputs; ++o) {
      if (!check(si, "output", wiring.outputSlotIndices[o])) return false;
    }
  }
  return true;
}

bool jitBuildLaunchLayout(NativeSlot* slots, int start, int end,
                          const std::vector<JitCompiledKernel::ArgMapping>& argMap,
                          NDArray** externalInputs, int numExternalInputs,
                          NDArray** outputSlots, int totalOutputSlots,
                          JitLaunchLayout& layout, std::string& reason) {
  reason.clear();
  layout = JitLaunchLayout();
  auto resolve = [&](int binding) {
    return resolveBinding(binding, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  };

  // 1. Every slot computes out = op(broadcast(inputs)); the iteration domain is
  //    the broadcast of every slot output.
  std::vector<LongType> domain;
  for (int si = start; si <= end; ++si) {
    const auto& slot = slots[si];
    const int readCount = jitSlotReadCount(slot);
    std::vector<LongType> operandShape;
    for (int i = 0; i < readCount; ++i) {
      NDArray* in = resolve(slot.wiring.inputSourceIndices[i]);
      if (!in) {
        reason = "slot " + std::to_string(si) + " input " + std::to_string(i) + " has no array";
        return false;
      }
      if (!broadcastInto(operandShape, shapeOf(in))) {
        reason = "slot " + std::to_string(si) + " ('" + slot.ident.opName +
                 "') inputs are not broadcast-compatible (input " + std::to_string(i) + " shape " +
                 shapeString(shapeOf(in)) + ")";
        return false;
      }
    }
    NDArray* out = resolve(slot.wiring.outputSlotIndices[0]);
    if (!out) {
      reason = "slot " + std::to_string(si) + " output has no array";
      return false;
    }
    const auto outShape = shapeOf(out);
    if (stripLeadingOnes(operandShape) != stripLeadingOnes(outShape)) {
      reason = "slot " + std::to_string(si) + " ('" + slot.ident.opName + "') output shape " +
               shapeString(outShape) + " is not the broadcast of its inputs " +
               shapeString(operandShape) + "; not an elementwise layout";
      return false;
    }
    if (!broadcastInto(domain, outShape)) {
      reason = "slot " + std::to_string(si) + " output shape " + shapeString(outShape) +
               " does not broadcast with the segment domain " + shapeString(domain);
      return false;
    }
  }

  LongType n = 1;
  for (LongType e : domain) n *= e;
  layout.n = n;
  const size_t numArgs = argMap.size();
  layout.pointers.assign(numArgs, nullptr);
  layout.strides.assign(numArgs, std::vector<LongType>(JIT_MAX_RANK, 0));
  if (n == 0) return true;  // empty domain: nothing to launch

  // 2. Per-operand strides over the domain.
  std::vector<NDArray*> arrays(numArgs, nullptr);
  std::vector<std::vector<LongType>> strides(numArgs);
  int firstOutput = -1;
  for (size_t j = 0; j < numArgs; ++j) {
    NDArray* array = resolve(argMap[j].slotIndex);
    if (!array || array->specialBuffer() == nullptr) {
      reason = "kernel argument binding " + std::to_string(argMap[j].slotIndex) +
               " has no device buffer";
      return false;
    }
    if (!stridesOverDomain(array, domain, strides[j])) {
      reason = "kernel argument binding " + std::to_string(argMap[j].slotIndex) + " shape " +
               shapeString(shapeOf(array)) + " does not broadcast to the segment domain " +
               shapeString(domain);
      return false;
    }
    arrays[j] = array;
    layout.pointers[j] = array->specialBuffer();
    if (argMap[j].isOutput && firstOutput < 0) firstOutput = static_cast<int>(j);
  }

  // 3. Drop extent-1 dimensions, order dimensions by the first output's
  //    strides (outermost first) and coalesce dimensions that are contiguous
  //    for every operand. Elementwise iteration order is free, so any order
  //    of the domain dimensions visits each element exactly once.
  std::vector<int> dims;
  for (int d = 0; d < static_cast<int>(domain.size()); ++d) {
    if (domain[d] != 1) dims.push_back(d);
  }
  if (firstOutput >= 0) {
    const auto& key = strides[firstOutput];
    std::stable_sort(dims.begin(), dims.end(), [&](int a, int b) { return key[a] > key[b]; });
  }
  std::vector<LongType> extents;
  std::vector<std::vector<LongType>> merged(numArgs);
  for (int d : dims) {
    bool merge = !extents.empty();
    for (size_t j = 0; merge && j < numArgs; ++j) {
      if (merged[j].back() != strides[j][d] * domain[d]) merge = false;
    }
    if (merge) {
      extents.back() *= domain[d];
      for (size_t j = 0; j < numArgs; ++j) merged[j].back() = strides[j][d];
    } else {
      extents.push_back(domain[d]);
      for (size_t j = 0; j < numArgs; ++j) merged[j].push_back(strides[j][d]);
    }
  }
  const int rank = static_cast<int>(extents.size());
  if (rank > JIT_MAX_RANK) {
    reason = "segment layout needs " + std::to_string(rank) +
             " non-coalescable dimensions; the JIT kernel indexes at most " +
             std::to_string(JIT_MAX_RANK);
    return false;
  }
  layout.rank = rank;
  bool flat = true;
  for (int k = 0; k < rank; ++k) {
    layout.shape[k] = extents[rank - 1 - k];  // innermost first
    for (size_t j = 0; j < numArgs; ++j) {
      layout.strides[j][k] = merged[j][rank - 1 - k];
    }
  }
  if (rank > 1) flat = false;
  for (size_t j = 0; flat && rank == 1 && j < numArgs; ++j) {
    if (merged[j][0] != 1) flat = false;
  }
  layout.flat = flat ? 1 : 0;

  // 4. Aliasing. Each thread loads all of its operands before storing, so an
  //    output may share storage with an input only when both are addressed
  //    identically and no element is visited by two threads (no stride-0
  //    dimension). Any other overlap is a cross-thread read/write race.
  for (size_t o = 0; o < numArgs; ++o) {
    if (!argMap[o].isOutput) continue;
    uintptr_t oLo = 0, oHi = 0;
    byteRange(arrays[o], oLo, oHi);
    const bool outputHasBroadcast =
        std::find(merged[o].begin(), merged[o].end(), 0) != merged[o].end();
    for (size_t a = 0; a < numArgs; ++a) {
      if (a == o) continue;
      uintptr_t aLo = 0, aHi = 0;
      byteRange(arrays[a], aLo, aHi);
      if (oLo >= aHi || aLo >= oHi) continue;
      const bool inPlace = !argMap[a].isOutput && layout.pointers[a] == layout.pointers[o] &&
                           merged[a] == merged[o] && !outputHasBroadcast;
      if (!inPlace) {
        reason = "output binding " + std::to_string(argMap[o].slotIndex) + " overlaps " +
                 (argMap[a].isOutput ? "output" : "input") + " binding " +
                 std::to_string(argMap[a].slotIndex) +
                 " with a different element mapping; a fused kernel would race";
        return false;
      }
    }
  }
  return true;
}

Status jitExecuteSegment(
    const JitSegmentCacheKey& key,
    std::unordered_map<JitSegmentCacheKey, JitCompiledKernel, JitSegmentCacheHash>& cache,
    std::mutex& cacheMtx,
    const char* backendName,
    NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    void* stream) {

  auto failSegment = [&](const std::string& reason) {
    const std::string message =
        reason + " [" + backendName + " JIT segment " +
        std::to_string(key.startSlot) + "-" +
        std::to_string(key.endSlot) + ", DSP status=KERNEL_FAILURE (50)]";
    auto* errorReference = LaunchContext::defaultContext()->errorReference();
    errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorReference->setErrorMessage(message);
    return Status::KERNEL_FAILURE;
  };

  std::string dtypeReason;
  if (!jitValidateFloatTensorBindings(slots, key.startSlot, key.endSlot,
                                     externalInputs, numExternalInputs,
                                     outputSlots, totalOutputSlots, dtypeReason)) {
    DSP_DIAG(EXECUTE, "%s: %s", backendName, dtypeReason.c_str());
    return failSegment(dtypeReason);
  }

  JitCompiledKernel* compiled = nullptr;
  {
    std::lock_guard<std::mutex> lock(cacheMtx);
    auto it = cache.find(key);
    if (it == cache.end()) {
      DSP_DIAG(EXECUTE, "%s::executeSegment: no compiled kernel for segment [%d-%d]",
               backendName, key.startSlot, key.endSlot);
      return failSegment("compiled kernel is absent from the shape/device cache");
    }
    compiled = &it->second;
  }

  // Resolve and validate the cached artifact's pointer arguments against the
  // live arrays; a stale mapping must never reinterpret non-FLOAT storage.
  std::vector<NDArray*> reads;
  std::vector<NDArray*> writes;
  std::unordered_set<NDArray*> written;
  for (auto& am : compiled->argMap) {
    if (!am.isOutput) continue;
    NDArray* arr = resolveBinding(am.slotIndex, externalInputs, numExternalInputs, outputSlots,
                                  totalOutputSlots);
    if (arr && arr->lengthOf() > 0 && written.insert(arr).second) writes.push_back(arr);
  }
  std::unordered_set<NDArray*> seen(written);
  for (auto& am : compiled->argMap) {
    NDArray* arr = resolveBinding(am.slotIndex, externalInputs, numExternalInputs, outputSlots,
                                  totalOutputSlots);
    if (!arr) {
      DSP_DIAG(EXECUTE, "%s::executeSegment: null array for arg slot %d", backendName, am.slotIndex);
      return failSegment(
          "kernel argument resolved to a null array: slot=" +
          std::to_string(am.slotIndex) +
          (am.slotIndex < 0
               ? ", externalIndex=" + std::to_string(-(am.slotIndex + 1))
               : std::string()));
    }
    if (arr->dataType() != DataType::FLOAT32) {
      const std::string reason = "FLOAT32-only JIT cached argument rejected: binding=" +
          std::to_string(am.slotIndex) + ", dtype=" +
          std::to_string(static_cast<int>(arr->dataType()));
      DSP_DIAG(EXECUTE, "%s: %s", backendName, reason.c_str());
      return failSegment(reason);
    }
    // An in-place array is registered once, as written.
    if (!am.isOutput && arr->lengthOf() > 0 && seen.insert(arr).second) reads.push_back(arr);
  }
  // Device copies must be current before their pointers are read.
  if (!reads.empty() || !writes.empty()) NDArray::prepareSpecialUse(writes, reads);

  // The kernel may be reused across live shapes (symbolic shape keys), so the
  // layout is always recomputed from the arrays bound to this execution.
  JitLaunchLayout layout;
  std::string layoutReason;
  if (!jitBuildLaunchLayout(slots, key.startSlot, key.endSlot, compiled->argMap,
                            externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                            layout, layoutReason)) {
    DSP_DIAG(EXECUTE, "%s: %s", backendName, layoutReason.c_str());
    return failSegment("JIT launch layout rejected: " + layoutReason);
  }
  if (layout.n == 0) return Status::OK;  // empty domain: nothing to compute

  // cuLaunchKernel expects kernelParams[i] to POINT TO the i-th parameter
  // value; JitDims parameters point at JIT_MAX_RANK contiguous LongType values.
  long long nParam = static_cast<long long>(layout.n);
  int rankParam = layout.rank;
  int flatParam = layout.flat;
  std::vector<void*> argPtrs;
  argPtrs.reserve(2 * layout.pointers.size() + 4);
  for (size_t i = 0; i < layout.pointers.size(); ++i) argPtrs.push_back(&layout.pointers[i]);
  argPtrs.push_back(&nParam);
  argPtrs.push_back(&rankParam);
  argPtrs.push_back(&flatParam);
  argPtrs.push_back(layout.shape);
  for (auto& s : layout.strides) argPtrs.push_back(s.data());

  dim3 launchDims;
  try {
    launchDims = getGridStrideLaunchDims("jit_elementwise", layout.n);
  } catch (const std::exception& e) {
    return failSegment(std::string("jit_elementwise launch dimensions rejected: ") + e.what());
  }

  // Dereference stream pointer (NativeDynamicShapePlan passes void* to cudaStream_t)
  void* actualStream = (stream != nullptr) ? *static_cast<void**>(stream) : nullptr;

  bool ok = GpuKernelLauncher::launchKernel(
      compiled->kernelFunction,
      launchDims.x, 1, 1,
      launchDims.y, 1, 1,
      launchDims.z, actualStream,
      argPtrs.data(),
      static_cast<int>(argPtrs.size()));

  if (!ok) {
    DSP_DIAG(EXECUTE, "%s::executeSegment: kernel launch failed for segment [%d-%d]",
             backendName, key.startSlot, key.endSlot);
    return failSegment(
        "GpuKernelLauncher::launchKernel failed: grid=" +
        std::to_string(launchDims.x) + ", block=" +
        std::to_string(launchDims.y) + ", args=" +
        std::to_string(argPtrs.size()) + ", elements=" +
        std::to_string(layout.n));
  }

  NDArray::registerSpecialUse(writes, reads);
  return Status::OK;
}

void jitInvalidateCache(
    std::unordered_map<JitSegmentCacheKey, JitCompiledKernel, JitSegmentCacheHash>& cache,
    std::mutex& cacheMtx,
    std::vector<CompilationAuditEntry>& lastAudit) {
  std::lock_guard<std::mutex> lock(cacheMtx);
  for (auto& entry : cache) {
    if (entry.second.gpuModule) {
      GpuKernelLauncher::unloadModule(entry.second.gpuModule);
    }
  }
  cache.clear();
  lastAudit.clear();
}

}  // namespace graph
}  // namespace sd
