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

#include <array/DataTypeUtils.h>
#include <graph/FusedKernelAbi.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/shape.h>

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace {
// The whole addressed storage interval, including negative strides. buffer() already points at
// the view's logical origin. CpuIRBuilder biases every index by -minimum, and the descriptor base
// is shifted by minimum (not by NDArray::offset() again). This keeps memref indices nonnegative.
// `minimum` / the span itself are kernelspec::stridedSpanOf's checked `low` / `high - low + 1`
// (ADR-0141 "One strided element address") -- the same computation CpuKernelExprLane.cpp's
// argumentBase hook reads to bias the in-kernel offset back the other way.
bool addressedElementSpan(NDArray* arr, int64_t& minimum, int64_t& span) {
  minimum = 0;
  span = 0;
  // isEmpty(), not lengthOf() <= 0: an ARRAY_EMPTY-flagged array keeps its logical extents
  // (lengthOf() is their product), e.g. the slot executor's placeholder for an elided optional
  // output, yet holds no elements.
  if (arr->isEmpty()) return true;
  const int rank = arr->rankOf();
  const LongType* shapeOf = arr->shapeOf();
  const LongType* stridesOf = arr->stridesOf();
  const std::vector<LongType> shape(shapeOf, shapeOf + rank);
  const std::vector<LongType> strides(stridesOf, stridesOf + rank);
  const kernelspec::StridedSpan reach = kernelspec::stridedSpanOf(shape, strides);
  if (!reach.valid) return false;
  const int64_t limit = std::numeric_limits<int64_t>::max();
  if (reach.high > limit + reach.low - 1 || arr->offset() < -reach.low) return false;
  minimum = reach.low;
  span = reach.high - reach.low + 1;
  return true;
}

}  // namespace

NDArray* resolveFusedKernelArgument(const ArgMapping& mapping, NDArray** externalInputs,
                                    int numExternalInputs, NDArray** outputSlots,
                                    int totalOutputSlots) {
  if (mapping.sourceIndex < 0) {
    const int index = -(mapping.sourceIndex + 1);
    return externalInputs != nullptr && index < numExternalInputs ? externalInputs[index] : nullptr;
  }
  return outputSlots != nullptr && mapping.sourceIndex < totalOutputSlots
             ? outputSlots[mapping.sourceIndex] : nullptr;
}

bool isFusedKernelBindableArgument(NDArray* array) {
  // Bindable as a flat memref: HALF/BFLOAT16/FLOAT32/DOUBLE, BOOL, every fixed-width
  // signed/unsigned integer, and FLOAT8/FLOAT8_E5M2 (bound as their one-byte code, like UINT8;
  // the FP8 compositions in ConversionCompositions.h decode/encode that byte) -- exactly the
  // dtypes the central element table knows (ElementTypeTable.h, ADR-0154). All of them have a
  // well-defined, densely-packed element size (DataTypeUtils::sizeOfElement), so the span
  // arithmetic below is dtype-generic; a type the table does not know (strings, UTF8, QINT*,
  // ...) has no fixed element size and is declined here. This used to be a hand-maintained case
  // list that once silently lost its INT16/INT32/INT64 cases to an unrelated edit adding the FP8
  // cases (proc-11816); elementTypeInfo(type).known() cannot drop a case by accident.
  if (array == nullptr || !kernelspec::elementTypeInfo(array->dataType()).known()) return false;
  // A zero-element argument -- whether explicitly flagged ArrayType::EMPTY or
  // merely a non-empty-flagged shape with a zero extent (NDArray::isEmpty() treats lengthOf()==0
  // as empty either way, see NDArray.h) -- binds trivially and must be admitted, not declined.
  // addressedElementSpan() above already special-cases lengthOf() <= 0 as minimum=0, span=0, and
  // FusedKernelArguments::pack's basePtr = buffer() + 0 never dereferences anything for a
  // zero-span descriptor, so there is no real buffer requirement to enforce here. Declining a
  // zero-length argument only forced every zero-extent segment (including a zero-element RNG
  // draw that ADR-0126 requires to draw nothing and leave the generator unchanged) off the CPU
  // MLIR lane entirely, rejecting the whole segment instead of compiling a zero-iteration body.
  // isEmpty() covers both forms named above; lengthOf() alone misses the flagged one, whose
  // extents are kept (the slot executor's elided optional-output placeholder: no buffer).
  if (array->isEmpty()) return true;
  if (array->dataBuffer() == nullptr || array->offset() < 0) return false;
  const int rank = array->rankOf();
  std::vector<LongType> shape(static_cast<size_t>(rank));
  std::vector<LongType> strides(static_cast<size_t>(rank));
  for (int d = 0; d < rank; d++) {
    shape[static_cast<size_t>(d)] = array->sizeAt(d);
    strides[static_cast<size_t>(d)] = array->stridesOf()[d];
  }
  const kernelspec::StridedSpan reach = kernelspec::stridedSpanOf(shape, strides);
  if (!reach.valid) return false;
  const LongType limit = std::numeric_limits<LongType>::max();
  if (reach.high > limit + reach.low - 1 || array->offset() < -reach.low) return false;
  const LongType maximum = reach.high;
  const size_t elementSize = static_cast<size_t>(DataTypeUtils::sizeOfElement(array->dataType()));
  const size_t storageElements = array->dataBuffer()->getLenInBytes() / elementSize;
  return static_cast<size_t>(array->offset()) < storageElements &&
         static_cast<size_t>(maximum) < storageElements - static_cast<size_t>(array->offset());
}

namespace {
NDArray* resolveBoundArgument(const ArgMapping& mapping, NDArray** externalInputs,
                              int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                              std::string* reason) {
  NDArray* array = resolveFusedKernelArgument(mapping, externalInputs, numExternalInputs,
                                              outputSlots, totalOutputSlots);
  if (array == nullptr) {
    *reason = "argument sourceIndex=" + std::to_string(mapping.sourceIndex) + " is unresolved";
  } else if (!isFusedKernelBindableArgument(array)) {
    // Zero-length arrays are bindable (see isFusedKernelBindableArgument); reaching here with a
    // non-null array means a non-zero-length array failed the dtype/buffer/span checks instead.
    *reason = "argument sourceIndex=" + std::to_string(mapping.sourceIndex) +
              " is not an array of a dtype the fused-kernel ABI binds, with a valid "
              "addressed span (dtype=" +
              DataTypeUtils::asString(array->dataType()) + ")";
    array = nullptr;
  }
  return array;
}

// Byte interval [first, second) of a bound argument's addressed storage (its span is valid:
// isFusedKernelBindableArgument admitted it).
std::pair<uintptr_t, uintptr_t> addressedByteRange(NDArray* array) {
  int64_t minimum = 0, span = 0;
  addressedElementSpan(array, minimum, span);
  const auto elementBytes = static_cast<uintptr_t>(DataTypeUtils::sizeOfElement(array->dataType()));
  const uintptr_t first = reinterpret_cast<uintptr_t>(array->buffer()) -
                          static_cast<uintptr_t>(-minimum) * elementBytes;
  return {first, first + static_cast<uintptr_t>(span) * elementBytes};
}

// The (shared, delta) half of a FusedKernelBinding::aliasing record; false for an unrelated pair.
// Overlapping pairs record only the direction of rhs's base relative to lhs's (-1, 0, +1): no
// emission reads a byte distance, so keying it would recompile every time a view's offset moves
// (a KV-cache write at row t against a read of the whole cache; ADR-0141 "Runtime operand
// offsets"). Zero still separates an exact in-place pair from a partial overlap.
bool relateArguments(NDArray* lhs, NDArray* rhs, LongType* shared, LongType* delta) {
  const bool sameBuffer = lhs->dataBuffer() == rhs->dataBuffer();
  const auto left = addressedByteRange(lhs), right = addressedByteRange(rhs);
  const bool overlaps = left.first < right.second && right.first < left.second;
  if (!sameBuffer && !overlaps) return false;
  *shared = sameBuffer ? 1 : 0;
  if (!overlaps) {
    *delta = kFusedKernelDisjoint;
  } else {
    const auto lhsBase = reinterpret_cast<uintptr_t>(lhs->buffer());
    const auto rhsBase = reinterpret_cast<uintptr_t>(rhs->buffer());
    *delta = rhsBase == lhsBase ? 0 : (rhsBase > lhsBase ? 1 : -1);
  }
  return true;
}

bool resolveBoundArguments(const std::vector<ArgMapping>& mappings, NDArray** externalInputs,
                           int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                           std::vector<NDArray*>* arrays, std::string* reason) {
  arrays->clear();
  arrays->reserve(mappings.size());
  for (const ArgMapping& mapping : mappings) {
    NDArray* array = resolveBoundArgument(mapping, externalInputs, numExternalInputs, outputSlots,
                                          totalOutputSlots, reason);
    if (array == nullptr) return false;
    arrays->push_back(array);
  }
  return true;
}
}  // namespace

bool sameFusedKernelArguments(const std::vector<ArgMapping>& lhs,
                              const std::vector<ArgMapping>& rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (lhs[i].sourceIndex != rhs[i].sourceIndex || lhs[i].isOutput != rhs[i].isOutput) return false;
  }
  return true;
}

bool captureFusedKernelBinding(const std::vector<ArgMapping>& mappings, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               FusedKernelBinding* binding, std::string* reason) {
  std::vector<NDArray*> arrays;
  if (!resolveBoundArguments(mappings, externalInputs, numExternalInputs, outputSlots,
                             totalOutputSlots, &arrays, reason)) {
    return false;
  }
  binding->layouts.clear();
  binding->aliasing.clear();
  binding->layouts.reserve(arrays.size());
  for (NDArray* array : arrays) {
    const LongType* info = array->shapeInfo();
    binding->layouts.emplace_back(info, info + shape::shapeInfoLength(array->rankOf()));
  }
  for (size_t i = 0; i < arrays.size(); ++i) {
    for (size_t j = i + 1; j < arrays.size(); ++j) {
      LongType shared = 0, delta = 0;
      if (!relateArguments(arrays[i], arrays[j], &shared, &delta)) continue;
      binding->aliasing.insert(binding->aliasing.end(),
                               {static_cast<LongType>(i), static_cast<LongType>(j), shared, delta});
    }
  }
  return true;
}

bool sameFusedKernelBinding(const FusedKernelBinding& compiled, const FusedKernelBinding& live) {
  if (compiled.layouts.size() != live.layouts.size() || compiled.aliasing != live.aliasing) return false;
  for (size_t i = 0; i < compiled.layouts.size(); ++i) {
    const std::vector<LongType>& lhs = compiled.layouts[i];
    const std::vector<LongType>& rhs = live.layouts[i];
    if (lhs.size() != rhs.size()) return false;
    if (lhs.empty()) continue;
    // ADR-0194 R4: only the compiled side's record projects (every(): every word exactly).
    if (!sameCanonicalBindingLayout(lhs.data(), rhs.data(), compiled.baked, i)) return false;
  }
  return true;
}

bool fusedKernelBindingMatches(const std::vector<ArgMapping>& mappings,
                               const FusedKernelBinding& binding, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots) {
  if (binding.layouts.size() != mappings.size()) return false;
  std::vector<NDArray*> arrays;
  std::string reason;
  if (!resolveBoundArguments(mappings, externalInputs, numExternalInputs, outputSlots,
                             totalOutputSlots, &arrays, &reason)) {
    return false;
  }
  for (size_t i = 0; i < arrays.size(); ++i) {
    const auto length = static_cast<size_t>(shape::shapeInfoLength(arrays[i]->rankOf()));
    // ADR-0194 R4: the layout through the compiled kernel's record (every(): every word exactly).
    if (binding.layouts[i].size() != length ||
        !sameCanonicalBindingLayout(binding.layouts[i].data(), arrays[i]->shapeInfo(), binding.baked, i)) {
      return false;
    }
  }
  size_t next = 0;
  for (size_t i = 0; i < arrays.size(); ++i) {
    for (size_t j = i + 1; j < arrays.size(); ++j) {
      LongType shared = 0, delta = 0;
      if (!relateArguments(arrays[i], arrays[j], &shared, &delta)) continue;
      if (next + 4 > binding.aliasing.size() ||
          binding.aliasing[next] != static_cast<LongType>(i) ||
          binding.aliasing[next + 1] != static_cast<LongType>(j) ||
          binding.aliasing[next + 2] != shared || binding.aliasing[next + 3] != delta) {
        return false;
      }
      next += 4;
    }
  }
  return next == binding.aliasing.size();
}

bool bindFusedKernelArguments(const std::vector<ArgMapping>& mappings, NDArray** externalInputs,
                              int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                              std::vector<NDArray*>* inputs, std::vector<NDArray*>* outputs,
                              std::string* reason) {
  inputs->clear();
  outputs->clear();
  for (const ArgMapping& mapping : mappings) {
    NDArray* array = resolveBoundArgument(mapping, externalInputs, numExternalInputs, outputSlots,
                                          totalOutputSlots, reason);
    if (array == nullptr) return false;
    (mapping.isOutput ? outputs : inputs)->push_back(array);
  }
  return true;
}

bool FusedKernelArguments::pack(const std::vector<NDArray*>& inputs,
                                const std::vector<NDArray*>& outputs,
                                const std::vector<NDArray*>& scratch, NDArray* randomState) {
  const std::vector<NDArray*> randomStateGroup =
      randomState != nullptr ? std::vector<NDArray*>{randomState} : std::vector<NDArray*>{};
  descriptors_.assign(inputs.size() + outputs.size() + scratch.size() + randomStateGroup.size(), MemRefDescriptor{});
  entries_.clear();
  entries_.reserve(descriptors_.size() * 5 + 1);
  elements_ = 0;
  if (!inputs.empty() && inputs[0] != nullptr) {
    elements_ = inputs[0]->lengthOf();
  } else if (!outputs.empty() && outputs[0] != nullptr) {
    elements_ = outputs[0]->lengthOf();
  }

  size_t next = 0;
  for (const std::vector<NDArray*>* group : {&inputs, &outputs, &scratch, &randomStateGroup}) {
    for (NDArray* arr : *group) {
      if (arr == nullptr) return false;
      int64_t minimum = 0, span = 0;
      if (!addressedElementSpan(arr, minimum, span)) return false;
      MemRefDescriptor& desc = descriptors_[next++];
      desc.basePtr = static_cast<int8_t*>(arr->buffer()) +
                     minimum * DataTypeUtils::sizeOfElement(arr->dataType());
      desc.alignedPtr = desc.basePtr;
      desc.offset = 0;
      desc.sizes[0] = span;
      desc.strides[0] = 1;
      entries_.push_back(&desc.basePtr);
      entries_.push_back(&desc.alignedPtr);
      entries_.push_back(&desc.offset);
      entries_.push_back(&desc.sizes[0]);
      entries_.push_back(&desc.strides[0]);
    }
  }
  entries_.push_back(&elements_);
  return true;
}

}  // namespace graph
}  // namespace sd
