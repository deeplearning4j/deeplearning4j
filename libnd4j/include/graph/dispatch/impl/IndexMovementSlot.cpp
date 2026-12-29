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
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/dispatch/CachePositionSlot.h>
#include <graph/dispatch/IndexMovementSlot.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/dispatch/IndexReadSlot.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/dispatch/LayoutContractSlot.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/segment_semantics.h>
#include <system/type_boilerplate.h>
#include <types/float8.h>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
namespace {

// IndexCheckGuard::axis for the full-coordinate-tuple family: component k of
// each index row is checked against shapeRef.sizeAt(k). It lies outside every
// axis value an op can carry, so plain gather's own negative axis (-1 is its
// last axis) never reads as component-wise.
constexpr int kComponentWiseAxis = std::numeric_limits<int>::min();

// Verified bit-identical (by direct read) to helpers/cpu/scatter.cpp's own
// checkIndices_ template and to gather.cpp/gatherNd.cpp's own
// gatherCountBadIndices_/gatherNdCountBadIndices_ -- copied, not re-derived,
// so this guard and native can never silently diverge. A pure host loop over
// a host-actual index array: no device buffer is touched and no coherence call
// is made, so it is safe from any lane's host-side guard evaluation, inside or
// outside capture/replay. Device-resident indices never reach it
// (DEVICE_RESIDENT): the gather/scatter kernels record them.
template <typename T>
static sd::LongType countBadIndexMovementElementsFromShape(NDArray* indices, const sd::LongType* zShapeInfo, int axis) {
  const sd::LongType len = indices->lengthOf();
  if (len <= 0) return 0;
  const auto x = indices->bufferAsT<T>();
  const auto xShapeInfo = indices->shapeInfo();
  const auto xRank = shape::rank(xShapeInfo);
  const auto* xShape = shape::shapeOf(xShapeInfo);
  const auto* xStride = shape::stride(xShapeInfo);
  const sd::LongType fixedAxisSize =
      axis == kComponentWiseAxis ? 0 : shape::sizeAt(zShapeInfo, axis);
  // Avoid std::function heap allocation + thread-pool dispatch for small index
  // tensors (e.g. 1-element decode input_ids / gather indices).
  constexpr sd::LongType kSerialThreshold = 4096;
  if (len <= kSerialThreshold) {
    sd::LongType bad = 0;
    if (axis != kComponentWiseAxis && (xRank == 0 || (xRank == 1 && xStride[0] == 1))) {
      for (sd::LongType i = 0; i < len; ++i) {
        const sd::LongType currentInd = static_cast<sd::LongType>(x[i]);
        if (currentInd < 0 || currentInd >= fixedAxisSize) ++bad;
      }
      return bad;
    }
    sd::LongType xCoords[SD_MAX_RANK];
    for (sd::LongType i = 0; i < len; ++i) {
      INDEX2COORDS(i, xRank, xShape, xCoords);
      sd::LongType xOffset;
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      const sd::LongType currentInd = static_cast<sd::LongType>(x[xOffset]);
      const sd::LongType limit =
          axis == kComponentWiseAxis ? shape::sizeAt(zShapeInfo, xCoords[xRank - 1]) : fixedAxisSize;
      if (currentInd < 0 || currentInd >= limit) ++bad;
    }
    return bad;
  }
  std::atomic<int64_t> numOfBadIndx{0};
  auto func = PRAGMA_THREADS_FOR {
    sd::LongType xCoords[SD_MAX_RANK];
    for (auto i = start; i < stop; i++) {
      INDEX2COORDS(i, xRank, xShape, xCoords);
      sd::LongType xOffset;
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      const sd::LongType currentInd = static_cast<sd::LongType>(x[xOffset]);
      const sd::LongType limit =
          axis == kComponentWiseAxis ? shape::sizeAt(zShapeInfo, xCoords[xRank - 1]) : fixedAxisSize;
      if (currentInd < 0 || currentInd >= limit) {
        ++numOfBadIndx;
      }
    }
  };
  samediff::Threads::parallel_for(func, 0, len);
  return numOfBadIndx;
}

template <typename T>
static sd::LongType countBadIndexMovementElements(NDArray* indices, NDArray* shapeRef, int axis) {
  return countBadIndexMovementElementsFromShape<T>(indices, shapeRef->shapeInfo(), axis);
}

std::string upperCaseOpName(const std::string& name) {
  std::string opName = name.empty() ? std::string("scatter") : name;
  for (auto& c : opName) c = static_cast<char>(::toupper(static_cast<unsigned char>(c)));
  return opName;
}

IndexCheckGuardCase stricterCase(IndexCheckGuardCase a, IndexCheckGuardCase b) {
  return static_cast<uint8_t>(b) > static_cast<uint8_t>(a) ? b : a;
}

// The ids of any integer type, rank and strides in logical (C) order, the
// sequence native's segment validation reads (helpers/cpu/segment.cpp).
template <typename I>
static void readSegmentIds(NDArray* ids, std::vector<LongType>* out) {
  out->resize(static_cast<size_t>(ids->lengthOf()));
  const auto* shapeInfo = ids->shapeInfo();
  ops::helpers::segment_sem::host::readIds<I>(ids->bufferAsT<I>(), ids->lengthOf(), shape::rank(shapeInfo),
                                              shape::shapeOf(shapeInfo), shape::stride(shapeInfo), out->data());
}

// The segment rules of IndexCheckGuard (IndexMovement.h), with the
// predicates and messages of segment_*.cpp / unsorted_segment_*.cpp
// (helpers/segment_semantics.h sortedIdViolation / rangeIdViolation). The ids
// and the numSegments tensor are read only from a host-current copy, with no
// coherence call; a device-resident one makes the verdict DEVICE_RESIDENT and
// is left to the segment kernels.
HostGuardVerdict checkSegmentIdsOnHost(const IndexCheckGuard& guard, NDArray* ids, NDArray* output,
                                       NDArray* countTensor) {
  namespace sem = ops::helpers::segment_sem;
  const std::string& op = guard.opName;
  if (output == nullptr && !guard.rowShapedSegments)
    return HostGuardVerdict::violation(op + ": the segment check's output shape is unavailable");
  if (ids == nullptr) return HostGuardVerdict::violation(op + ": the segment ids are unavailable");
  std::vector<LongType> values;
  if (!ids->isEmpty()) {
    if (!ids->isActualOnHostSide()) return HostGuardVerdict::onDevice(op + ": the segment ids are device-resident");
    if (ids->dataBuffer() == nullptr || ids->dataBuffer()->primary() == nullptr)
      return HostGuardVerdict::violation(op + ": the segment ids have no host buffer");
    BUILD_SINGLE_SELECTOR(ids->dataType(), readSegmentIds, (ids, &values), SD_INTEGER_TYPES);
  }
  // numSegments from its tensor (guard.countOperand), read as the ids are.
  auto tensorCount = [&](LongType* classes) -> HostGuardVerdict {
    if (countTensor == nullptr || countTensor->lengthOf() < 1)
      return HostGuardVerdict::violation(op + ": the number of segments is unavailable");
    if (!countTensor->isActualOnHostSide())
      return HostGuardVerdict::onDevice(op + ": the number of segments is device-resident");
    if (!readHostActualScalarAsLong(countTensor, classes))
      return HostGuardVerdict::violation(op + ": the number of segments is not a numeric scalar");
    return HostGuardVerdict::holds();
  };
  const auto n = static_cast<LongType>(values.size());
  if (guard.rowShapedSegments && !guard.sortedSegments) {
    // unsorted_segment_prod_bp: [0, numSegments), with the op's message; no
    // output extent to hold the ids to (z is shaped like the data).
    LongType classes = guard.countLiteral;
    if (guard.countOperand >= 0) {
      HostGuardVerdict counted = tensorCount(&classes);
      if (counted.outcome != HostGuardOutcome::HOLDS) return counted;
    } else if (!guard.countGiven) {
      return HostGuardVerdict::violation(op + ": the number of segments is given by neither input 3 nor iArg 0");
    }
    const LongType wrong = sem::host::firstRangeViolation(values.data(), n, classes);
    if (wrong >= 0)
      return HostGuardVerdict::violation(op + ": segment indices should be in range [0, " + std::to_string(classes) +
                                         "), but the id " + std::to_string(values[static_cast<size_t>(wrong)]) +
                                         " is not.");
    return HostGuardVerdict::holds();
  }
  if (guard.rowShapedSegments) {
    // segment_softmax.cpp: sorted first, then [0, K), with the op's messages.
    const LongType bad = sem::host::firstSortedViolation(values.data(), n);
    if (bad >= 0)
      return HostGuardVerdict::violation(op + ": segmentIds must be non-negative and sorted, but the id " +
                                         std::to_string(values[static_cast<size_t>(bad)]) + " follows the id " +
                                         std::to_string(sem::idBefore(values.data(), bad)));
    if (!guard.countGiven) return HostGuardVerdict::violation(op + ": the number of segments K is given by no iArg 0");
    const LongType wrong = sem::host::firstRangeViolation(values.data(), n, guard.countLiteral);
    if (wrong >= 0)
      return HostGuardVerdict::violation(op + ": segmentIds must be in [0, K = " + std::to_string(guard.countLiteral) +
                                         "), but the id " + std::to_string(values[static_cast<size_t>(wrong)]) +
                                         " is not");
    return HostGuardVerdict::holds();
  }
  const LongType segments = output->rankOf() < 1 ? 1 : output->sizeAt(0);
  if (guard.sortedSegments) {
    const LongType bad = sem::host::firstSortedViolation(values.data(), n);
    if (bad >= 0)
      return HostGuardVerdict::violation(
          op + ": segment indices should be non-negative and arranged in ascending order, but the id " +
          std::to_string(values[static_cast<size_t>(bad)]) + " follows the id " +
          std::to_string(sem::idBefore(values.data(), bad)) + ".");
    const LongType named = n > 0 ? values[static_cast<size_t>(n - 1)] + 1 : 0;
    if (named != segments)
      return HostGuardVerdict::violation(op + ": the output holds " + std::to_string(segments) +
                                         " segments, but the ids name " + std::to_string(named) + ".");
    return HostGuardVerdict::holds();
  }
  LongType classes = guard.countLiteral;
  if (guard.countOperand >= 0) {
    HostGuardVerdict counted = tensorCount(&classes);
    if (counted.outcome != HostGuardOutcome::HOLDS) return counted;
  } else if (!guard.countGiven) {
    return HostGuardVerdict::violation(op + ": the number of segments is given by neither input 2 nor iArg 0");
  }
  if (classes < 0)
    return HostGuardVerdict::violation(op + ": the number of segments should not be negative, but it is " +
                                       std::to_string(classes) + ".");
  const LongType bad = sem::host::firstRangeViolation(values.data(), n, classes);
  if (bad >= 0)
    return HostGuardVerdict::violation(op + ": segment indices should be in range [0, " + std::to_string(classes) +
                                       "), but the id " + std::to_string(values[static_cast<size_t>(bad)]) +
                                       " is not.");
  if (classes != segments)
    return HostGuardVerdict::violation(op + ": the output holds " + std::to_string(segments) +
                                       " segments, but the number of segments is " + std::to_string(classes) + ".");
  return HostGuardVerdict::holds();
}

// A sorted segment op's output extent is defined by its ids: its shape function
// (segment_sum.cpp et al.) reads the last id and states last + 1 classes, and
// every compiled lane grows the output to that extent AFTER this guard runs
// (kernelspec::growDataDependentOutputs, ahead of the launch). At guard time the
// output slot still holds the previous call's extent, so the ids are held to the
// extent the shape function states over THIS call's live operands instead -- the
// same call, over the same operands, that grow makes. For such a slot that extent
// is last + 1 by construction, so the comparison in checkSegmentIdsOnHost
// becomes a consistency check of the shape function against the ids, while the
// sortedness and non-negativity checks stay exactly as they are. A slot whose
// extent cannot be derived fails closed with the reason.
HostGuardVerdict checkHostShapedSortedSegmentOnHost(const graph::NativeSlot& slot, const IndexCheckGuard& guard,
                                                    NDArray** outputSlots, int totalOutputSlots,
                                                    NDArray** externalInputs, int numExternalInputs) {
  auto live = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  const std::string& op = guard.opName;
  NDArray* ids = live(guard.indexSrc);
  if (ids == nullptr) return HostGuardVerdict::violation(op + ": the segment ids are unavailable");
  if (slot.wiring.inputSourceIndices == nullptr)
    return HostGuardVerdict::violation(op + ": the segment slot has no input wiring");

  std::vector<NDArray*> inputs(static_cast<size_t>(slot.wiring.numInputs), nullptr);
  for (int i = 0; i < slot.wiring.numInputs; ++i) inputs[static_cast<size_t>(i)] = live(slot.wiring.inputSourceIndices[i]);

  // The shape function reads the last id on the host: only from a host-current
  // copy, as checkSegmentIdsOnHost reads the ids. Device-resident ids are the
  // segment kernels' case.
  if (!ids->isEmpty()) {
    if (!ids->isActualOnHostSide()) return HostGuardVerdict::onDevice(op + ": the segment ids are device-resident");
    if (ids->dataBuffer() == nullptr || ids->dataBuffer()->primary() == nullptr)
      return HostGuardVerdict::violation(op + ": the segment ids have no host buffer");
  }
  std::string reason;
  const LongType* derived = hostShapedOutputShapeInfo(slot, inputs, {}, 0, reason);
  if (derived == nullptr)
    return HostGuardVerdict::violation(op + ": the output extent cannot be derived from the ids: " + reason);

  // Shape-only stand-in (no payload): checkSegmentIdsOnHost reads its extent alone.
  NDArray extent(nullptr, const_cast<LongType*>(derived), LaunchContext::defaultContext(), false, 0);
  return checkIndexMovementOnHost(guard, ids, &extent, nullptr);
}

template <typename T>
static bool polygammaHasBadN_(NDArray* arr) {
  const auto* buf = arr->bufferAsT<T>();
  const auto* shapeInfo = arr->shapeInfo();
  const int rank = shape::rank(shapeInfo);
  const auto* dims = shape::shapeOf(shapeInfo);
  const auto* strides = shape::stride(shapeInfo);
  const LongType len = arr->lengthOf();
  LongType coords[SD_MAX_RANK];
  for (LongType i = 0; i < len; ++i) {
    INDEX2COORDS(i, rank, dims, coords);
    LongType offset = 0;
    COORDS2INDEX(rank, strides, coords, offset);
    if (static_cast<double>(buf[offset]) < 0.0) return true;
  }
  return false;
}

template <typename T>
static bool polygammaHasBadX_(NDArray* arr) {
  const auto* buf = arr->bufferAsT<T>();
  const auto* shapeInfo = arr->shapeInfo();
  const int rank = shape::rank(shapeInfo);
  const auto* dims = shape::shapeOf(shapeInfo);
  const auto* strides = shape::stride(shapeInfo);
  const LongType len = arr->lengthOf();
  LongType coords[SD_MAX_RANK];
  for (LongType i = 0; i < len; ++i) {
    INDEX2COORDS(i, rank, dims, coords);
    LongType offset = 0;
    COORDS2INDEX(rank, strides, coords, offset);
    if (!(static_cast<double>(buf[offset]) > 0.0)) return true;
  }
  return false;
}

HostGuardVerdict checkPolygammaOnHost(const graph::NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots,
                                      NDArray** externalInputs, int numExternalInputs) {
  auto live = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  if (slot.wiring.inputSourceIndices == nullptr || slot.wiring.numInputs < 2) return HostGuardVerdict::holds();
  NDArray* nArr = live(slot.wiring.inputSourceIndices[0]);
  NDArray* xArr = live(slot.wiring.inputSourceIndices[1]);
  HostGuardVerdict verdict;
  if (nArr != nullptr && !nArr->isEmpty() && DataTypeUtils::isR(nArr->dataType())) {
    if (!nArr->isActualOnHostSide() || nArr->dataBuffer() == nullptr || nArr->dataBuffer()->primary() == nullptr) {
      verdict = HostGuardVerdict::onDevice("polygamma: n is device-resident");
    } else {
      bool bad = false;
      BUILD_SINGLE_SELECTOR(nArr->dataType(), bad = polygammaHasBadN_, (nArr), SD_FLOAT_TYPES);
      if (bad) return HostGuardVerdict::violation("POLYGAMMA op: all elements of n array must be >= 0 !");
    }
  }
  if (xArr != nullptr && !xArr->isEmpty() && DataTypeUtils::isR(xArr->dataType())) {
    if (!xArr->isActualOnHostSide() || xArr->dataBuffer() == nullptr || xArr->dataBuffer()->primary() == nullptr) {
      if (!verdict.deviceResident()) verdict = HostGuardVerdict::onDevice("polygamma: x is device-resident");
    } else {
      bool bad = false;
      BUILD_SINGLE_SELECTOR(xArr->dataType(), bad = polygammaHasBadX_, (xArr), SD_FLOAT_TYPES);
      if (bad) return HostGuardVerdict::violation("POLYGAMMA op: all elements of x array must be > 0 !");
    }
  }
  return verdict;
}

// The entries of a host-actual array in logical order, each the value NDArray::e<LongType>(i) gives -- the read of
// native's invert_permutation loop (helpers/cpu/invertPermutation.cpp) -- through the array's own shape and strides,
// with no coherence call. `Stored` is the element type the buffer holds, `Held` the type its value is converted from:
// the same type, except for an FP8 code, which converts through the float it holds (NDArray.hXX fp8ElementAs).
template <typename Stored, typename Held>
static void readEntriesAsLong_(NDArray* arr, std::vector<LongType>* out) {
  const auto* buf = reinterpret_cast<const Stored*>(arr->buffer());
  const auto* shapeInfo = arr->shapeInfo();
  const int rank = shape::rank(shapeInfo);
  const auto* dims = shape::shapeOf(shapeInfo);
  const auto* strides = shape::stride(shapeInfo);
  const LongType len = arr->lengthOf();
  out->resize(static_cast<size_t>(len));
  LongType coords[SD_MAX_RANK];
  for (LongType i = 0; i < len; ++i) {
    INDEX2COORDS(i, rank, dims, coords);
    LongType offset = 0;
    COORDS2INDEX(rank, strides, coords, offset);
    Held held = static_cast<Held>(buf[offset]);
    (*out)[static_cast<size_t>(i)] = TemplatedGetter<Held, LongType>::get(&held, 0);
  }
}

template <typename T>
static void readCommonEntriesAsLong_(NDArray* arr, std::vector<LongType>* out) {
  readEntriesAsLong_<T, T>(arr, out);
}

// invert_permutation's per-call value guard, with native's own predicates, order and messages
// (helpers/cpu/invertPermutation.cpp): in element order, an entry outside [0, length) is refused before a repeated
// one. A device-resident input is not read: the row's program drops a key outside [0, length) and reads no memory a
// value names, the contract of native's device kernel (helpers/cuda/transforms.cu), which validates nothing.
HostGuardVerdict checkInvertPermutationOnHost(const graph::NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots,
                                              NDArray** externalInputs, int numExternalInputs) {
  if (slot.wiring.inputSourceIndices == nullptr || slot.wiring.numInputs < 1) return HostGuardVerdict::holds();
  const int srcIdx = slot.wiring.inputSourceIndices[0];
  NDArray* input = nullptr;
  if (srcIdx < 0) {
    const int extIdx = -(srcIdx + 1);
    if (externalInputs != nullptr && extIdx < numExternalInputs) input = externalInputs[extIdx];
  } else if (outputSlots != nullptr && srcIdx < totalOutputSlots) {
    input = outputSlots[srcIdx];
  }
  if (input == nullptr || input->isEmpty() || input->isS()) return HostGuardVerdict::holds();
  if (!input->isActualOnHostSide() || input->dataBuffer() == nullptr || input->dataBuffer()->primary() == nullptr)
    return HostGuardVerdict::onDevice("invert_permutation: the input is device-resident");
  std::vector<LongType> entries;
  const DataType type = input->dataType();
  if (type == DataType::FLOAT8) {
    readEntriesAsLong_<float8, float>(input, &entries);
  } else if (type == DataType::FLOAT8_E5M2) {
    readEntriesAsLong_<float8_e5m2, float>(input, &entries);
  } else {
    BUILD_SINGLE_SELECTOR(type, readCommonEntriesAsLong_, (input, &entries), SD_COMMON_TYPES_ALL);
  }
  const LongType length = input->lengthOf();
  if (static_cast<LongType>(entries.size()) != length)
    return HostGuardVerdict::violation("invert_permutation: the input's " + DataTypeUtils::asString(type) +
                                       " entries cannot be read as a permutation");
  std::vector<uint8_t> seen(static_cast<size_t>(length), 0);
  for (LongType i = 0; i < length; ++i) {
    const LongType entry = entries[static_cast<size_t>(i)];
    if (entry < 0 || entry >= length)
      return HostGuardVerdict::violation(
          "helpers::invertPermutation function: element of input array is out of range (0, length-1) !");
    if (seen[static_cast<size_t>(entry)])
      return HostGuardVerdict::violation("helpers::invertPermutation function: input array contains duplicates !");
    seen[static_cast<size_t>(entry)] = 1;
  }
  return HostGuardVerdict::holds();
}

// The operand of a gru / gru_bp call that holds its sequence lengths, -1 when the call passes none (B_ARG(1),
// generic/nn/recurrent/gru.cpp): the last input of gru, the one before dLdh of gru_bp.
int gruSequenceLengthsOperand(const KernelSpec* row, const graph::NativeSlot& slot) {
  if (row == nullptr || (row->name != "gru" && row->name != "gru_bp")) return -1;
  if (slot.args.bArgs == nullptr || slot.args.numBArgs < 2 || !slot.args.bArgs[1]) return -1;
  const int operand = slot.wiring.numInputs - (row->name == "gru_bp" ? 2 : 1);
  return operand >= 1 ? operand : -1;
}

// gru's and gru_bp's per-call sequence-length guard, native's REQUIRE (gru.cpp validGruLengths): an integer [batch]
// tensor whose values lie in [0, time], x being [time, batch, nIn]. The type and shape are read from the arrays'
// own metadata; a device-resident tensor's values are not read, and the rows' programs then run every length as
// native's recurrence would (a step is live while it is below the row's length).
HostGuardVerdict checkGruSequenceLengthsOnHost(const graph::NativeSlot& slot, int lengthsOperand, bool isBackprop,
                                               NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                               int numExternalInputs) {
  auto live = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  if (slot.wiring.inputSourceIndices == nullptr || lengthsOperand < 1 || lengthsOperand >= slot.wiring.numInputs)
    return HostGuardVerdict::holds();
  NDArray* x = live(slot.wiring.inputSourceIndices[0]);
  NDArray* lengths = live(slot.wiring.inputSourceIndices[lengthsOperand]);
  if (x == nullptr || lengths == nullptr || x->rankOf() != 3) return HostGuardVerdict::holds();
  const std::string refusal = isBackprop ? "GRU_BP: invalid sequence_lens"
                                         : "GRU: sequence_lens must be an integer [batch] with values in [0,time]";
  const LongType time = x->sizeAt(0);
  const LongType batch = x->sizeAt(1);
  if (!lengths->isZ() || lengths->rankOf() != 1 || lengths->lengthOf() != batch)
    return HostGuardVerdict::violation(refusal);
  if (lengths->isEmpty()) return HostGuardVerdict::holds();
  if (!lengths->isActualOnHostSide() || lengths->dataBuffer() == nullptr || lengths->dataBuffer()->primary() == nullptr)
    return HostGuardVerdict::onDevice(std::string(isBackprop ? "gru_bp" : "gru") + ": sequence_lens is device-resident");
  std::vector<LongType> entries;
  BUILD_SINGLE_SELECTOR(lengths->dataType(), readCommonEntriesAsLong_, (lengths, &entries), SD_COMMON_TYPES_ALL);
  if (static_cast<LongType>(entries.size()) != batch) return HostGuardVerdict::violation(refusal);
  for (LongType length : entries)
    if (length < 0 || length > time) return HostGuardVerdict::violation(refusal);
  return HostGuardVerdict::holds();
}

// reverse_sequence's per-call bounds guard, matching generic/transforms/reverseSequence.cpp:43-72:
// every host-actual sequence length must lie in [0, input->sizeAt(seqDim)].
HostGuardVerdict checkReverseSequenceLengthsOnHost(const graph::NativeSlot& slot, NDArray** outputSlots,
                                                   int totalOutputSlots, NDArray** externalInputs,
                                                   int numExternalInputs) {
  auto live = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  if (slot.wiring.inputSourceIndices == nullptr || slot.wiring.numInputs < 2) return HostGuardVerdict::holds();
  NDArray* x = live(slot.wiring.inputSourceIndices[0]);
  NDArray* lengths = live(slot.wiring.inputSourceIndices[1]);
  if (x == nullptr || lengths == nullptr || x->rankOf() <= 1) return HostGuardVerdict::holds();
  const int rank = x->rankOf();
  LongType seqDim = (slot.args.iArgs != nullptr && slot.args.numIArgs > 0) ? slot.args.iArgs[0] : 1;
  LongType batchDim = (slot.args.iArgs != nullptr && slot.args.numIArgs > 1) ? slot.args.iArgs[1] : 0;
  if (seqDim < -rank || seqDim >= rank || batchDim < -rank || batchDim >= rank) return HostGuardVerdict::holds();
  if (seqDim < 0) seqDim += rank;
  if (batchDim < 0) batchDim += rank;
  if (seqDim == batchDim) return HostGuardVerdict::holds();
  const LongType batch = x->sizeAt(batchDim);
  const LongType seqMax = x->sizeAt(seqDim);
  if (lengths->rankOf() != 1 || lengths->lengthOf() != batch) return HostGuardVerdict::holds();
  if (lengths->isEmpty()) return HostGuardVerdict::holds();
  if (!lengths->isActualOnHostSide() || lengths->dataBuffer() == nullptr || lengths->dataBuffer()->primary() == nullptr)
    return HostGuardVerdict::onDevice("reverse_sequence: seqLengths is device-resident");
  std::vector<LongType> entries;
  BUILD_SINGLE_SELECTOR(lengths->dataType(), readCommonEntriesAsLong_, (lengths, &entries), SD_COMMON_TYPES_ALL);
  for (LongType length : entries) {
    if (length < 0) {
      return HostGuardVerdict::violation("REVERSE_SEQUENCE operation: sequence lengths must be nonnegative !");
    }
    if (length > seqMax) {
      return HostGuardVerdict::violation(
          "REVERSE_SEQUENSE operation: max element in seqLengths array must be not greater than value of seqDim "
          "dimension of input array !");
    }
  }
  return HostGuardVerdict::holds();
}

// confusion_matrix's per-call bounds guard, matching generic/parity_ops/confusion_matrix.cpp:56-76:
// every host-actual label and prediction must lie in [0, numClasses) where numClasses = output->sizeAt(0).
// Device-resident operands are not read on host and are checked by the lowered gather bounds record.
HostGuardVerdict checkConfusionMatrixOnHost(const graph::NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots,
                                            NDArray** externalInputs, int numExternalInputs) {
  auto live = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  if (slot.wiring.inputSourceIndices == nullptr || slot.wiring.numInputs < 2 ||
      slot.wiring.outputSlotIndices == nullptr || slot.wiring.numOutputs < 1) {
    return HostGuardVerdict::holds();
  }
  NDArray* labels = live(slot.wiring.inputSourceIndices[0]);
  NDArray* predictions = live(slot.wiring.inputSourceIndices[1]);
  NDArray* output = live(slot.wiring.outputSlotIndices[0]);
  if (labels == nullptr || predictions == nullptr || output == nullptr || output->rankOf() != 2) {
    return HostGuardVerdict::holds();
  }
  const LongType numClasses = output->sizeAt(0);
  bool anyDeviceResident = false;
  auto checkVector = [&](NDArray* arr, const char* which) -> HostGuardVerdict {
    if (arr->isEmpty() || arr->lengthOf() == 0) return HostGuardVerdict::holds();
    if (!arr->isActualOnHostSide() || arr->dataBuffer() == nullptr || arr->dataBuffer()->primary() == nullptr) {
      anyDeviceResident = true;
      return HostGuardVerdict::holds();
    }
    std::vector<LongType> entries;
    const DataType type = arr->dataType();
    if (type == DataType::FLOAT8) {
      readEntriesAsLong_<float8, float>(arr, &entries);
    } else if (type == DataType::FLOAT8_E5M2) {
      readEntriesAsLong_<float8_e5m2, float>(arr, &entries);
    } else {
      BUILD_SINGLE_SELECTOR(type, readCommonEntriesAsLong_, (arr, &entries), SD_COMMON_TYPES_ALL);
    }
    if (static_cast<LongType>(entries.size()) != arr->lengthOf()) {
      return HostGuardVerdict::violation(std::string("CONFUSION_MATRIX: ") + which + " entries cannot be read");
    }
    for (LongType v : entries) {
      if (v < 0) {
        return HostGuardVerdict::violation(std::string("CONFUSION_MATRIX: ") + which + " contains negative values !");
      }
      if (v >= numClasses) {
        return HostGuardVerdict::violation(
            "CONFUSION_MATRIX: labels and predictions must be below the number of classes " +
            std::to_string(numClasses) + ", but found " + std::to_string(v));
      }
    }
    return HostGuardVerdict::holds();
  };
  HostGuardVerdict v0 = checkVector(labels, "Labels");
  if (v0.violated()) return v0;
  HostGuardVerdict v1 = checkVector(predictions, "Predictions");
  if (v1.violated()) return v1;
  if (anyDeviceResident) return HostGuardVerdict::onDevice("confusion_matrix: labels/predictions are device-resident");
  return HostGuardVerdict::holds();
}

// modelopt_fp8_linear / modelopt_nvfp4_linear per-call contract & host-current scale guard
// (matching generic/nn/modelopt_{fp8,nvfp4}_linear.cpp and helpers/modelopt_linear.h:367-390):
// rejects output-input storage aliasing, output dtype mismatch against floatOutput/dArg, and any
// non-positive or non-finite host-current scale before a device kernel launches.
HostGuardVerdict checkModelOptLinearOnHost(const graph::NativeSlot& slot, bool isNvfp4, NDArray** outputSlots,
                                           int totalOutputSlots, NDArray** externalInputs, int numExternalInputs) {
  auto live = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  if (slot.wiring.inputSourceIndices == nullptr || slot.wiring.numInputs < 4 ||
      slot.wiring.outputSlotIndices == nullptr || slot.wiring.numOutputs < 1) {
    return HostGuardVerdict::holds();
  }
  NDArray* x = live(slot.wiring.inputSourceIndices[0]);
  NDArray* w = live(slot.wiring.inputSourceIndices[1]);
  NDArray* scale = live(slot.wiring.inputSourceIndices[2]);
  NDArray* secondScale = live(slot.wiring.inputSourceIndices[3]);
  NDArray* z = live(slot.wiring.outputSlotIndices[0]);
  if (x == nullptr || w == nullptr || scale == nullptr || secondScale == nullptr || z == nullptr) {
    return HostGuardVerdict::holds();
  }
  const std::string opName = isNvfp4 ? "modelopt_nvfp4_linear" : "modelopt_fp8_linear";
  auto overlaps = [](void* p, size_t pn, void* q, size_t qn) {
    if (!p || !q || !pn || !qn) return false;
    const auto a = reinterpret_cast<uintptr_t>(p);
    const auto b = reinterpret_cast<uintptr_t>(q);
    return a <= b ? (b - a < pn) : (a - b < qn);
  };
  auto aliases = [&](NDArray* a, NDArray* b) {
    if (a == b) return true;
    auto* ab = a->dataBuffer();
    auto* bb = b->dataBuffer();
    if (!ab || !bb) return false;
    if (ab == bb) return true;
    return overlaps(ab->primary(), ab->getLenInBytes(), bb->primary(), bb->getLenInBytes()) ||
           overlaps(ab->special(), ab->getLenInBytes(), bb->special(), bb->getLenInBytes());
  };
  for (NDArray* in : {x, w, scale, secondScale}) {
    if (aliases(z, in)) {
      return HostGuardVerdict::violation(opName + ": output must not alias any input");
    }
  }
  const LongType floatOut = (slot.args.iArgs != nullptr && slot.args.numIArgs >= 1) ? slot.args.iArgs[0] : -1;
  if (floatOut != 0 && floatOut != 1) {
    return HostGuardVerdict::violation(opName + ": floatOutput must be 0 or 1");
  }
  DataType expectedOut = floatOut ? DataType::FLOAT32 : x->dataType();
  if (slot.args.numDArgs == 1 && slot.args.dArgs != nullptr) {
    const DataType requested = slot.args.dArgs[0];
    if (floatOut == 1 && requested != DataType::FLOAT32) {
      return HostGuardVerdict::violation(opName + ": floatOutput=1 conflicts with non-FLOAT32 DArg");
    }
    expectedOut = requested;
  } else if (slot.args.numDArgs > 1) {
    return HostGuardVerdict::violation(opName + ": at most one DArg is allowed");
  }
  if (z->dataType() != expectedOut) {
    return HostGuardVerdict::violation(opName + ": output dtype mismatch");
  }
  auto validScale = [](float v) { return v > 0.0f && v <= std::numeric_limits<float>::max(); };
  bool anyDeviceResident = false;
  if (!secondScale->isEmpty() && secondScale->dataType() == DataType::FLOAT32) {
    if (secondScale->isActualOnHostSide() && secondScale->dataBuffer() != nullptr &&
        secondScale->dataBuffer()->primary() != nullptr) {
      const float secVal = secondScale->bufferAsT<float>()[0];
      if (!validScale(secVal)) {
        return HostGuardVerdict::violation("ModelOpt linear: global/input scale must be positive and finite");
      }
    } else {
      anyDeviceResident = true;
    }
  }
  if (!scale->isEmpty()) {
    if (scale->isActualOnHostSide() && scale->dataBuffer() != nullptr && scale->dataBuffer()->primary() != nullptr) {
      const int rank = scale->rankOf();
      const LongType* shapeOf = scale->shapeOf();
      const LongType* strides = scale->stridesOf();
      const LongType length = scale->lengthOf();
      if (isNvfp4 && scale->dataType() == DataType::FLOAT8) {
        const auto* values = scale->bufferAsT<float8>();
        for (LongType linear = 0; linear < length; ++linear) {
          LongType coords[SD_MAX_RANK];
          INDEX2COORDS(linear, rank, shapeOf, coords);
          LongType offset = 0;
          COORDS2INDEX(rank, strides, coords, offset);
          if (!validScale(static_cast<float>(values[offset]))) {
            return HostGuardVerdict::violation("ModelOpt NVFP4 linear: block scale must be positive and finite");
          }
        }
      } else if (!isNvfp4 && scale->dataType() == DataType::FLOAT32) {
        const auto* values = scale->bufferAsT<float>();
        for (LongType linear = 0; linear < length; ++linear) {
          LongType coords[SD_MAX_RANK];
          INDEX2COORDS(linear, rank, shapeOf, coords);
          LongType offset = 0;
          COORDS2INDEX(rank, strides, coords, offset);
          if (!validScale(values[offset])) {
            return HostGuardVerdict::violation("ModelOpt FP8 linear: weight scale must be positive and finite");
          }
        }
      }
    } else {
      anyDeviceResident = true;
    }
  }
  if (anyDeviceResident) return HostGuardVerdict::onDevice(opName + ": scale is device-resident");
  return HostGuardVerdict::holds();
}

HostGuardVerdict checkCompatSparseToDenseOnHost(const graph::NativeSlot& slot, NDArray** outputSlots,
                                                int totalOutputSlots, NDArray** externalInputs,
                                                int numExternalInputs) {
  if (slot.wiring.numInputs < 3 || slot.wiring.numOutputs < 1 || slot.wiring.inputSourceIndices == nullptr ||
      slot.wiring.outputSlotIndices == nullptr) {
    return HostGuardVerdict::holds();
  }
  auto live = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  NDArray* indices = live(slot.wiring.inputSourceIndices[0]);
  NDArray* output = live(slot.wiring.outputSlotIndices[0]);
  if (indices == nullptr || output == nullptr || indices->isEmpty()) return HostGuardVerdict::holds();
  if (!indices->isActualOnHostSide())
    return HostGuardVerdict::onDevice("COMPAT_SPARSE_TO_DENSE OP: indices are device-resident");
  if (indices->dataBuffer() == nullptr || indices->dataBuffer()->primary() == nullptr)
    return HostGuardVerdict::violation("COMPAT_SPARSE_TO_DENSE OP: indices have no host buffer");
  const int refRank = output->rankOf();
  if (refRank < 1) return HostGuardVerdict::holds();
  int axis = kComponentWiseAxis;
  if (indices->rankOf() <= 1 && refRank == 1) {
    axis = 0;
  } else if (indices->rankOf() != 2 || indices->sizeAt(1) != refRank) {
    return HostGuardVerdict::holds();
  }
  sd::LongType numBad = 0;
  BUILD_SINGLE_SELECTOR(indices->dataType(), numBad = countBadIndexMovementElements, (indices, output, axis),
                        SD_INTEGER_TYPES);
  if (numBad == 0) return HostGuardVerdict::holds();
  return HostGuardVerdict::violation(
      "COMPAT_SPARSE_TO_DENSE OP: please check elements of indices-array, total number of wrong elements is " +
      std::to_string(numBad) + "!");
}

}  // namespace
}  // namespace kernelspec
}  // namespace sd

namespace sd {
namespace kernelspec {

namespace {

HostGuardVerdict checkIndexMovementOnHostWithShapeInfo(const IndexCheckGuard& guard, NDArray* indices,
                                                       const LongType* shapeRefInfo, NDArray* shapeRefArr,
                                                       NDArray* axisTensor) {
  if (guard.guardCase == IndexCheckGuardCase::NONE) return HostGuardVerdict::holds();
  if (guard.segment != SegmentReduction::NONE || guard.rowShapedSegments)
    return checkSegmentIdsOnHost(guard, indices, shapeRefArr, axisTensor);
  if (shapeRefInfo == nullptr)
    return HostGuardVerdict::violation(guard.opNameUpper + " OP: index-check shape metadata is unavailable");
  if (!guard.literalIndicesPresent && indices == nullptr)
    return HostGuardVerdict::violation(guard.opNameUpper + " OP: index-check values are unavailable");
  if (!guard.literalIndicesPresent && indices->isEmpty()) return HostGuardVerdict::holds();
  const int refRank = shape::rank(shapeRefInfo);
  int axis = guard.axis;
  if (guard.axisOperand >= 0) {
    if (axisTensor == nullptr || axisTensor->lengthOf() < 1)
      return HostGuardVerdict::violation(guard.opNameUpper + " OP: index-check axis value is unavailable");
    // The checked extent is sizeAt(the axis value): a device-resident axis is
    // not read here (no coherence call, no sync).
    if (!axisTensor->isActualOnHostSide())
      return HostGuardVerdict::onDevice(guard.opNameUpper + " OP: the index-check axis is device-resident");
    LongType axisValue = 0;
    if (!readHostActualScalarAsLong(axisTensor, &axisValue))
      return HostGuardVerdict::violation(guard.opNameUpper + " OP: the index-check axis is not a numeric scalar");
    axis = static_cast<int>(axisValue);
  }
  const int requestedAxis = axis;
  if (axis == kComponentWiseAxis) {
    // Native rejects a coordinate tuple deeper than the checked array's rank
    // before its own index check runs; the count below would read past it.
    if (indices->rankOf() < 1 || indices->sizeAt(-1) > refRank) {
      return HostGuardVerdict::violation(
          guard.opNameUpper + " OP: the last dimension of indices array must be <= rank of the checked array, " +
          "but got " + std::to_string(indices->rankOf() < 1 ? 0 : indices->sizeAt(-1)) + " and " +
          std::to_string(refRank) + " correspondingly!");
    }
  } else {
    // gather.cpp normalizes a negative axis against its data rank before
    // checking (intArgs[0] < 0 -> += inputRank) and rejects one still outside it.
    if (axis < 0) axis += refRank;
    if (axis < 0 || axis >= refRank) {
      return HostGuardVerdict::violation(guard.opNameUpper + " OP: axis " + std::to_string(requestedAxis) +
                                         " is outside the checked array's rank " + std::to_string(refRank) + "!");
    }
  }
  sd::LongType numOfBadIndx = 0;
  if (guard.literalIndicesPresent) {
    const LongType axisExtent = shape::sizeAt(shapeRefInfo, axis);
    for (LongType index : guard.literalIndices)
      if (index < 0 || index >= axisExtent) ++numOfBadIndx;
  } else {
    // The count reads the host buffer only when its host copy is current, with
    // no coherence call. Device-resident indices are the device record's case:
    // the gather/scatter kernels validate every index and record the first
    // out-of-range one (execution/KernelStatusRecord.h), surfaced at the next
    // op or the plan exit.
    if (!indices->isActualOnHostSide())
      return HostGuardVerdict::onDevice(guard.opNameUpper + " OP: the index-check values are device-resident");
    if (indices->dataBuffer() == nullptr || indices->dataBuffer()->primary() == nullptr)
      return HostGuardVerdict::violation(guard.opNameUpper + " OP: the index-check values have no host buffer");
    BUILD_SINGLE_SELECTOR(indices->dataType(), numOfBadIndx = countBadIndexMovementElementsFromShape,
                          (indices, shapeRefInfo, axis), SD_INTEGER_TYPES);
  }
  if (numOfBadIndx == 0) return HostGuardVerdict::holds();
  return HostGuardVerdict::violation(guard.opNameUpper +
                                     " OP: please check elements of indices-array, total number of wrong elements is " +
                                     std::to_string(numOfBadIndx) + "!");
}

}  // namespace

HostGuardVerdict checkIndexMovementOnHost(const IndexCheckGuard& guard, NDArray* indices, NDArray* shapeRef,
                                          NDArray* axisTensor) {
  return checkIndexMovementOnHostWithShapeInfo(
      guard, indices, shapeRef != nullptr ? shapeRef->shapeInfo() : nullptr, shapeRef, axisTensor);
}

HostGuardVerdict checkIndexMovementOnHost(const IndexCheckGuard& guard, NDArray** outputSlots, int totalOutputSlots,
                                          NDArray** externalInputs, int numExternalInputs) {
  if (guard.guardCase == IndexCheckGuardCase::NONE) return HostGuardVerdict::holds();
  auto resolve = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
    }
    return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  };
  // A segment guard's tensor argument is its numSegments input, a gather
  // guard's its axis input (checkIndexMovementOnHost's contract).
  NDArray* control = nullptr;
  if (guard.segment != SegmentReduction::NONE || guard.rowShapedSegments) {
    if (guard.countOperand >= 0) control = resolve(guard.countSrc);
  } else if (guard.axisOperand >= 0) {
    control = resolve(guard.axisSrc);
  }
  return checkIndexMovementOnHost(guard, guard.literalIndicesPresent ? nullptr : resolve(guard.indexSrc),
                                  resolve(guard.shapeRefSrc), control);
}

IndexCheckGuardCase planSourceCaseOf(const graph::NativeSlot& slot, int operand) {
  switch (static_cast<graph::NativeSourceType>(slot.wiring.inputSourceTypes[operand])) {
    case graph::SOURCE_CONSTANT:
      return IndexCheckGuardCase::FROZEN_CONSTANT;
    case graph::SOURCE_VARIABLE:
    case graph::SOURCE_PLACEHOLDER:
      return IndexCheckGuardCase::EXTERNAL_INPUT;
    default:
      return IndexCheckGuardCase::DEVICE_PRODUCED;
  }
}

IndexCheckGuard describeIndexCheckGuard(const graph::NativeSlot& slot) {
  IndexCheckGuard guard;
  const auto* row = metaOpRow(slot);
  if (row == nullptr || row->category != KernelCategory::DATA_MOVEMENT ||
      row->sourceCoordKind != SourceCoordKind::INDIRECT) {
    return guard;
  }

  const IndexMovement& mv = row->indexMovement;
  // zeroFillOutOfRange rows (per_layer_embedding, csr_edge_gather(_bp)) keep
  // their own zero-fill contract and clampOutOfRange rows (legacy_pull_rows)
  // their clamp, so neither reaches this guard; tadIArgs rows
  // (scatter_update) carry no index tensor for this guard to validate.
  if (mv.zeroFillOutOfRange || mv.clampOutOfRange || mv.tadIArgs) return guard;
  if (mv.indexOperand < 0) return guard;

  // Row-shaped segment programs. The backprops validate no id -- a row whose
  // id names no segment reads nothing and stores 0, inside the program --
  // except unsorted_segment_prod_bp, whose ids must lie in [0, numSegments),
  // numSegments read from input 3 when the op has four inputs
  // (block.width() == 4), from iArg 0 otherwise. segment_softmax validates
  // its ids sorted, then in [0, K), K = iArg 0.
  const bool validatingGradient = mv.segmentRows == SegmentRowForm::GRADIENT &&
                                  mv.segment == SegmentReduction::PROD && !mv.sortedSegments;
  if ((mv.segmentRows == SegmentRowForm::GRADIENT && !validatingGradient) ||
      mv.segmentRows == SegmentRowForm::SOFTMAX_GRADIENT) {
    return guard;
  }
  if (mv.segmentRows != SegmentRowForm::NONE) {
    const int ids = mv.indexOperand;
    if (ids >= slot.wiring.numInputs || slot.wiring.inputSourceTypes == nullptr ||
        slot.wiring.inputSourceIndices == nullptr) {
      return guard;
    }
    guard.rowShapedSegments = true;
    guard.sortedSegments = mv.segmentRows == SegmentRowForm::SOFTMAX;
    guard.indexOperand = ids;
    guard.indexSrc = slot.wiring.inputSourceIndices[ids];
    if (slot.wiring.numOutputs > 0 && slot.wiring.outputSlotIndices != nullptr) {
      guard.shapeRefIsOutput = true;
      guard.shapeRefSrc = slot.wiring.outputSlotIndices[0];
    }
    guard.opName = row->name;
    guard.opNameUpper = upperCaseOpName(row->name);
    guard.guardCase = planSourceCaseOf(slot, ids);
    if (validatingGradient && slot.wiring.numInputs == 4) {
      guard.countOperand = 3;
      guard.countSrc = slot.wiring.inputSourceIndices[3];
      guard.guardCase = stricterCase(guard.guardCase, planSourceCaseOf(slot, 3));
    } else if (slot.args.iArgs != nullptr && slot.args.numIArgs > 0) {
      guard.countLiteral = static_cast<LongType>(slot.args.iArgs[0]);
      guard.countGiven = true;
    }
    return guard;
  }

  // Segment rows: always guarded (native validates every call), against the
  // slot's own output -- the extent the shape function sized from these ids
  // (sorted) or from numSegments (unsorted). unsorted_segment_*.cpp reads
  // numSegments from input 2 exactly when the op has three inputs
  // (block.width() == 3), from iArg 0 otherwise.
  if (mv.segment != SegmentReduction::NONE) {
    // ADR-0204 (a): DROP_OUTSIDE keys add nothing and record nothing -- the
    // program's hit test drops them (ScatterIndexTemplates.h's segment hit
    // graph), and native's own ops drop or clamp the same values -- so no
    // guard validates them and no guard text exists for them either.
    if (mv.keyDomain == SegmentKeyDomain::DROP_OUTSIDE) return guard;
    const int ids = mv.indexOperand;
    if (ids >= slot.wiring.numInputs || slot.wiring.inputSourceTypes == nullptr ||
        slot.wiring.inputSourceIndices == nullptr || slot.wiring.numOutputs <= 0 ||
        slot.wiring.outputSlotIndices == nullptr) {
      return guard;
    }
    guard.segment = mv.segment;
    guard.sortedSegments = mv.sortedSegments;
    guard.indexOperand = ids;
    guard.shapeRefIsOutput = true;
    guard.indexSrc = slot.wiring.inputSourceIndices[ids];
    guard.shapeRefSrc = slot.wiring.outputSlotIndices[0];
    guard.opName = row->name;
    guard.opNameUpper = upperCaseOpName(row->name);
    guard.guardCase = planSourceCaseOf(slot, ids);
    if (!mv.sortedSegments) {
      if (slot.wiring.numInputs == 3) {
        guard.countOperand = 2;
        guard.countSrc = slot.wiring.inputSourceIndices[2];
        guard.guardCase = stricterCase(guard.guardCase, planSourceCaseOf(slot, 2));
      } else if (slot.args.iArgs != nullptr && slot.args.numIArgs > 0) {
        guard.countLiteral = static_cast<LongType>(slot.args.iArgs[0]);
        guard.countGiven = true;
      }
    }
    return guard;
  }

  // checkIndices bArg convention verified by direct read of every native op
  // this covers: GATHER direction reads B_ARG(0) (gather.cpp/gatherNd.cpp);
  // SCATTER direction reads B_ARG(1) (lock is B_ARG(0); scatter_add.cpp and
  // every sibling). With the bArg absent, the single-axis GATHER row (plain
  // gather: `getBArguments()->empty() ? true : B_ARG(0)`) checks; gather_nd
  // (`... ? false : B_ARG(0)`) and every SCATTER row do not.
  const int checkArg = mv.direction == IndexDirection::GATHER ? 0 : 1;
  const bool checkByDefault = mv.direction == IndexDirection::GATHER && mv.indexDepth == 0;
  const bool checkIndicesRequested = (slot.args.bArgs != nullptr && slot.args.numBArgs > checkArg)
                                         ? static_cast<bool>(slot.args.bArgs[checkArg])
                                         : checkByDefault;
  if (!checkIndicesRequested) return guard;

  // axis: indexDepth > 0 is the full-coordinate-tuple family
  // (kComponentWiseAxis: the component comes from the index row itself -- see
  // countBadIndexMovementElements); otherwise SCATTER's single-axis family
  // carries its fixed axis on the row itself (KernelSpecUpdaterScatterRows.h:
  // 0), while GATHER's single-axis family (plain `gather`) reads its axis at
  // runtime: from its axis tensor when wired (gather.cpp reads
  // INPUT_VARIABLE(2) whenever block.width() > 2), otherwise from iArg(0)
  // (`input->sizeAt(intArgs[0])`), possibly negative -- checkIndexMovementOnHost
  // normalizes it against the data operand's rank exactly as gather.cpp does.
  int axis;
  int axisOperand = -1;
  if (mv.indexDepth > 0) {
    axis = kComponentWiseAxis;
  } else if (mv.direction == IndexDirection::GATHER) {
    axisOperand = indexReadAxisInput(slot);
    axis = (axisOperand < 0 && slot.args.numIArgs > 0 && slot.args.iArgs != nullptr)
               ? static_cast<int>(slot.args.iArgs[0])
               : 0;
  } else {
    axis = mv.axis;
  }

  // SCATTER directions always bound-check against this slot's own output
  // (native's own helpers::checkIndices call sites in scatter_add.cpp,
  // scatter_upd.cpp, scatter_nd.cpp, scatter_nd_update.cpp, etc. always pass
  // `output`, never a data input). GATHER directions bound-check against
  // their own data input (gather.cpp/gatherNd.cpp check against `input`,
  // i.e. mv.dataOperand), never the output.
  const bool shapeRefIsOutput = mv.direction == IndexDirection::SCATTER;
  if (!shapeRefIsOutput && mv.dataOperand < 0) return IndexCheckGuard{};

  const int indexOperand = mv.indexOperand;
  const bool literalIndices = indexOperand >= slot.wiring.numInputs && mv.direction == IndexDirection::GATHER &&
                              mv.indexDepth == 0 && slot.args.iArgs && slot.args.numIArgs >= 2;
  if ((!literalIndices && (indexOperand >= slot.wiring.numInputs || slot.wiring.inputSourceTypes == nullptr)) ||
      slot.wiring.inputSourceIndices == nullptr) {
    return IndexCheckGuard{};
  }
  if (shapeRefIsOutput) {
    if (slot.wiring.numOutputs <= 0 || slot.wiring.outputSlotIndices == nullptr) return IndexCheckGuard{};
  } else if (mv.dataOperand >= slot.wiring.numInputs) {
    return IndexCheckGuard{};
  }

  // Resolve both operands into the shared plan-source convention once here
  // (while `slot` is in scope), so a cached guard never needs the slot
  // again -- only the two generic (internalSlotOutputs, externalInputs)
  // arrays every lane's own resolve() already takes.
  guard.indexOperand = indexOperand;
  guard.shapeRefIsOutput = shapeRefIsOutput;
  guard.shapeRefOperand = shapeRefIsOutput ? -1 : mv.dataOperand;
  guard.indexSrc = literalIndices ? -1 : slot.wiring.inputSourceIndices[indexOperand];
  guard.shapeRefSrc =
      shapeRefIsOutput ? slot.wiring.outputSlotIndices[0] : slot.wiring.inputSourceIndices[mv.dataOperand];
  guard.axis = axis;
  guard.axisOperand = axisOperand;
  guard.axisSrc = axisOperand >= 0 ? slot.wiring.inputSourceIndices[axisOperand] : -1;
  guard.opNameUpper = upperCaseOpName(row->name);
  if (literalIndices) {
    guard.guardCase = IndexCheckGuardCase::FROZEN_CONSTANT;
    guard.literalIndicesPresent = true;
    guard.literalIndices.assign(slot.args.iArgs + 1, slot.args.iArgs + slot.args.numIArgs);
    return guard;
  }

  guard.guardCase = planSourceCaseOf(slot, indexOperand);
  // The checked extent is sizeAt(axis tensor's value), so a placeholder axis
  // over constant ids still needs the per-replay re-check and a device-produced
  // axis declines exactly as device-produced ids do: the stricter case wins.
  if (axisOperand >= 0 && axisOperand < slot.wiring.numInputs)
    guard.guardCase = stricterCase(guard.guardCase, planSourceCaseOf(slot, axisOperand));
  return guard;
}

namespace {

struct CachedSlotGuardMeta {
  LongType opHash = 0;
  const void* opPtr = nullptr;
  int numInputs = 0;
  int numOutputs = 0;
  const int* inputSourceIndices = nullptr;
  const void* inputSourceTypes = nullptr;
  const int* outputSlotIndices = nullptr;
  const LongType* iArgs = nullptr;
  int numIArgs = 0;
  const bool* bArgs = nullptr;
  int numBArgs = 0;
  std::string opName;
  IndexCheckGuard indexGuard;
  bool extentDefinedByIds = false;
  CachePositionGuard positionGuard;
  bool isBandMask = false;
  bool isPolygamma = false;
  bool isInvertPermutation = false;
  bool isConfusionMatrix = false;
  bool isCompatSparseToDense = false;
  bool isModelOptFp8 = false;
  bool isModelOptNvfp4 = false;
  bool isReproducibleMatmul = false;
  // gru / gru_bp with sequence lengths: the operand that holds them, else -1
  int gruLengthsOperand = -1;
  bool gruLengthsBackprop = false;
  bool isReverseSequence = false;
  bool hasOnlyIndexGuard = false;
  // Producer slot & output ordinal for internal shapeRefSrc (>= 0). Compiled
  // segments may reclaim/elide strictly internal intermediate outputSlots_
  // between replays while keeping the producer's shapeCache.cachedOutputShapes
  // intact, so index-bounds validation can still read the exact shapeInfo.
  int shapeRefProducerSlot = -1;
  int shapeRefProducerOutIdx = -1;
  // Cached verified verdict for immutable/content-versioned index guards
  // (e.g. 122x gather(shape_of(...), const_idx) in transformer decode graphs).
  bool verifiedIndexHolds = false;
  bool verifiedIndicesEmpty = false;
  const NDArray* verifiedShapeRef = nullptr;
  const ConstantShapeBuffer* verifiedRefShapeBuf = nullptr;
  const LongType* verifiedRefShape = nullptr;
  const NDArray* verifiedIndices = nullptr;
  const DataBuffer* verifiedIndicesDb = nullptr;
  uint64_t verifiedIndicesGen = 0;
  LongType verifiedIndicesTick = 0;
  const NDArray* verifiedAxis = nullptr;
  const DataBuffer* verifiedAxisDb = nullptr;
  uint64_t verifiedAxisGen = 0;
  LongType verifiedAxisTick = 0;
};

struct CachedPlanGuardTable {
  const graph::NativeSlot* slots = nullptr;
  int totalSlots = 0;
  std::vector<uint8_t> populated;
  std::vector<CachedSlotGuardMeta> entries;
};

struct GuardTlsState {
  std::vector<CachedPlanGuardTable> guardTables;
  const graph::NativeSlot* lastSlots = nullptr;
  int lastTotalSlots = 0;
  size_t lastTableIdx = 0;
};

inline CachedPlanGuardTable* getGuardTableForPlan(const graph::NativeSlot* slots, int totalSlots) {
  static thread_local GuardTlsState tl_state;
  if (tl_state.lastSlots == slots && tl_state.lastTotalSlots == totalSlots &&
      tl_state.lastTableIdx < tl_state.guardTables.size() &&
      tl_state.guardTables[tl_state.lastTableIdx].slots == slots &&
      tl_state.guardTables[tl_state.lastTableIdx].totalSlots == totalSlots) {
    return &tl_state.guardTables[tl_state.lastTableIdx];
  }
  for (size_t ti = 0; ti < tl_state.guardTables.size(); ++ti) {
    if (tl_state.guardTables[ti].slots == slots && tl_state.guardTables[ti].totalSlots == totalSlots) {
      tl_state.lastSlots = slots;
      tl_state.lastTotalSlots = totalSlots;
      tl_state.lastTableIdx = ti;
      return &tl_state.guardTables[ti];
    }
  }
  if (tl_state.guardTables.size() >= 16) tl_state.guardTables.clear();
  CachedPlanGuardTable fresh;
  fresh.slots = slots;
  fresh.totalSlots = totalSlots;
  fresh.populated.assign(static_cast<size_t>(totalSlots), 0);
  fresh.entries.resize(static_cast<size_t>(totalSlots));
  tl_state.guardTables.push_back(std::move(fresh));
  tl_state.lastTableIdx = tl_state.guardTables.size() - 1;
  tl_state.lastSlots = slots;
  tl_state.lastTotalSlots = totalSlots;
  return &tl_state.guardTables.back();
}

HostGuardVerdict checkSlotRuntimeGuardsWithTable(CachedPlanGuardTable& table, const graph::NativeSlot* slots,
                                                 int slotIdx, int totalSlots, NDArray** outputSlots,
                                                 int totalOutputSlots, NDArray** externalInputs,
                                                 int numExternalInputs) {
  const graph::NativeSlot& slot = slots[slotIdx];
  CachedSlotGuardMeta& meta = table.entries[static_cast<size_t>(slotIdx)];
  const bool hit = table.populated[static_cast<size_t>(slotIdx)] != 0 &&
                   meta.opHash == slot.ident.opHash &&
                   meta.opPtr == static_cast<const void*>(slot.ident.op) &&
                   meta.numInputs == slot.wiring.numInputs &&
                   meta.numOutputs == slot.wiring.numOutputs &&
                   meta.inputSourceIndices == slot.wiring.inputSourceIndices &&
                   meta.inputSourceTypes == static_cast<const void*>(slot.wiring.inputSourceTypes) &&
                   meta.outputSlotIndices == slot.wiring.outputSlotIndices &&
                   meta.iArgs == slot.args.iArgs &&
                   meta.numIArgs == slot.args.numIArgs &&
                   meta.bArgs == slot.args.bArgs &&
                   meta.numBArgs == slot.args.numBArgs &&
                   (meta.opPtr != nullptr || meta.opName == slot.ident.opName);
  if (!hit) {
    CachedSlotGuardMeta freshMeta;
    freshMeta.opHash = slot.ident.opHash;
    freshMeta.opPtr = static_cast<const void*>(slot.ident.op);
    freshMeta.numInputs = slot.wiring.numInputs;
    freshMeta.numOutputs = slot.wiring.numOutputs;
    freshMeta.inputSourceIndices = slot.wiring.inputSourceIndices;
    freshMeta.inputSourceTypes = static_cast<const void*>(slot.wiring.inputSourceTypes);
    freshMeta.outputSlotIndices = slot.wiring.outputSlotIndices;
    freshMeta.iArgs = slot.args.iArgs;
    freshMeta.numIArgs = slot.args.numIArgs;
    freshMeta.bArgs = slot.args.bArgs;
    freshMeta.numBArgs = slot.args.numBArgs;
    freshMeta.opName = slot.ident.opName;
    freshMeta.indexGuard = describeIndexCheckGuard(slot);
    if (freshMeta.indexGuard.guardCase != IndexCheckGuardCase::NONE &&
        freshMeta.indexGuard.guardCase != IndexCheckGuardCase::DEVICE_PRODUCED) {
      freshMeta.extentDefinedByIds =
          freshMeta.indexGuard.sortedSegments && !freshMeta.indexGuard.rowShapedSegments && hostShapesDataDependentExtent(slot);
      if (freshMeta.indexGuard.shapeRefSrc >= 0) {
        const int targetOutSlot = freshMeta.indexGuard.shapeRefSrc;
        const int searchLimit = std::min(slotIdx + 1, totalSlots);
        for (int p = searchLimit - 1; p >= 0 && freshMeta.shapeRefProducerSlot < 0; --p) {
          const auto& prod = slots[p];
          if (prod.wiring.outputSlotIndices == nullptr) continue;
          for (int o = 0; o < prod.wiring.numOutputs; ++o) {
            if (prod.wiring.outputSlotIndices[o] == targetOutSlot) {
              freshMeta.shapeRefProducerSlot = p;
              freshMeta.shapeRefProducerOutIdx = o;
              break;
            }
          }
        }
      }
    }
    freshMeta.positionGuard = describeCachePositionGuard(slot);
    const KernelSpec* row = metaOpRow(slot);
    freshMeta.isBandMask = (row != nullptr && row->layoutExpansion == LayoutExpansion::BAND_MASK && slot.wiring.numInputs == 3);
    freshMeta.isPolygamma = (row != nullptr && row->name == "polygamma" && slot.wiring.numInputs >= 2);
    freshMeta.isInvertPermutation = (row != nullptr && row->name == "invert_permutation" && slot.wiring.numInputs >= 1);
    freshMeta.isConfusionMatrix = (row != nullptr && row->name == "confusion_matrix" && slot.wiring.numInputs >= 2);
    freshMeta.isCompatSparseToDense =
        (row != nullptr && row->name == "compat_sparse_to_dense" && slot.wiring.numInputs >= 3);
    freshMeta.isModelOptFp8 = (row != nullptr && row->name == "modelopt_fp8_linear" && slot.wiring.numInputs >= 4);
    freshMeta.isModelOptNvfp4 = (row != nullptr && row->name == "modelopt_nvfp4_linear" && slot.wiring.numInputs >= 4);
    freshMeta.isReproducibleMatmul =
        (row != nullptr && row->name == "matmul" && slot.wiring.numInputs >= 2 && slot.wiring.numOutputs >= 1 &&
         slot.args.iArgs != nullptr && slot.args.numIArgs >= 4 && slot.args.iArgs[3] != 0);
    freshMeta.gruLengthsOperand = gruSequenceLengthsOperand(row, slot);
    freshMeta.gruLengthsBackprop = (row != nullptr && row->name == "gru_bp");
    freshMeta.isReverseSequence = (row != nullptr && row->name == "reverse_sequence" && slot.wiring.numInputs >= 2);
    freshMeta.hasOnlyIndexGuard =
        (freshMeta.indexGuard.guardCase != IndexCheckGuardCase::NONE &&
         freshMeta.indexGuard.guardCase != IndexCheckGuardCase::DEVICE_PRODUCED) &&
        !freshMeta.isReproducibleMatmul &&
        freshMeta.positionGuard.guardCase != IndexCheckGuardCase::FROZEN_CONSTANT &&
        freshMeta.positionGuard.guardCase != IndexCheckGuardCase::EXTERNAL_INPUT &&
        !freshMeta.isBandMask && !freshMeta.isPolygamma && !freshMeta.isInvertPermutation &&
        !freshMeta.isConfusionMatrix && !freshMeta.isCompatSparseToDense &&
        !freshMeta.isModelOptFp8 && !freshMeta.isModelOptNvfp4 &&
        freshMeta.gruLengthsOperand < 0 && !freshMeta.isReverseSequence;
    meta = std::move(freshMeta);
    table.populated[static_cast<size_t>(slotIdx)] = 1;
  }

  // A host-actual violation returns at once; otherwise a device-resident value
  // of any guard makes the slot's verdict DEVICE_RESIDENT.
  HostGuardVerdict verdict;

  if (meta.isReproducibleMatmul && slot.wiring.inputSourceIndices != nullptr &&
      slot.wiring.outputSlotIndices != nullptr) {
    auto live = [&](int srcIdx) -> NDArray* {
      if (srcIdx < 0) {
        const int extIdx = -(srcIdx + 1);
        return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
      }
      return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
    };
    NDArray* x = live(slot.wiring.inputSourceIndices[0]);
    NDArray* y = live(slot.wiring.inputSourceIndices[1]);
    NDArray* z = live(slot.wiring.outputSlotIndices[0]);
    if (z != nullptr && z->getDataBuffer() != nullptr &&
        ((x != nullptr && x->getDataBuffer() == z->getDataBuffer()) ||
         (y != nullptr && y->getDataBuffer() == z->getDataBuffer()))) {
      return HostGuardVerdict::violation("MATMUL SERIAL_FMA: output must not alias an input");
    }
  }

  if (meta.indexGuard.guardCase != IndexCheckGuardCase::NONE &&
      meta.indexGuard.guardCase != IndexCheckGuardCase::DEVICE_PRODUCED) {
    bool indexFastVerified = false;
    const bool canCacheIndexGuard =
        !meta.extentDefinedByIds &&
        meta.indexGuard.segment == SegmentReduction::NONE &&
        !meta.indexGuard.rowShapedSegments;
    NDArray* shapeRefArr = nullptr;
    const LongType* shapeRefInfo = nullptr;
    NDArray* indicesArr = nullptr;
    NDArray* axisArr = nullptr;
    const DataBuffer* idxDb = nullptr;
    const DataBuffer* axisDb = nullptr;
    auto resolveSrc = [&](int srcIdx) -> NDArray* {
      if (srcIdx < 0) {
        const int extIdx = -(srcIdx + 1);
        return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
      }
      return (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
    };
    shapeRefArr = resolveSrc(meta.indexGuard.shapeRefSrc);
    if (shapeRefArr != nullptr) {
      shapeRefInfo = shapeRefArr->shapeInfo();
    } else if (meta.shapeRefProducerSlot >= 0 && meta.shapeRefProducerSlot < totalSlots &&
               meta.shapeRefProducerOutIdx >= 0) {
      const auto& prod = slots[meta.shapeRefProducerSlot];
      if (meta.shapeRefProducerOutIdx < static_cast<int>(prod.shapeCache.cachedOutputShapes.size())) {
        shapeRefInfo = prod.shapeCache.cachedOutputShapes[static_cast<size_t>(meta.shapeRefProducerOutIdx)];
      }
      if (shapeRefInfo == nullptr &&
          meta.shapeRefProducerOutIdx < static_cast<int>(prod.shapeCache.staticOutputShapeInfos.size()) &&
          !prod.shapeCache.staticOutputShapeInfos[static_cast<size_t>(meta.shapeRefProducerOutIdx)].empty()) {
        shapeRefInfo = prod.shapeCache.staticOutputShapeInfos[static_cast<size_t>(meta.shapeRefProducerOutIdx)].data();
      }
    }
    indicesArr = meta.indexGuard.literalIndicesPresent ? nullptr : resolveSrc(meta.indexGuard.indexSrc);
    axisArr = meta.indexGuard.axisOperand >= 0 ? resolveSrc(meta.indexGuard.axisSrc) : nullptr;
    if (canCacheIndexGuard) {
      idxDb = indicesArr != nullptr ? indicesArr->dataBuffer() : nullptr;
      axisDb = axisArr != nullptr ? axisArr->dataBuffer() : nullptr;
      const bool shapeRefMatches =
          (shapeRefArr != nullptr && shapeRefArr == meta.verifiedShapeRef &&
           ((meta.verifiedRefShapeBuf != nullptr && shapeRefArr->shapeInfoConstBuffer() == meta.verifiedRefShapeBuf) ||
            shapeRefArr->shapeInfo() == meta.verifiedRefShape)) ||
          (shapeRefArr == nullptr && meta.verifiedShapeRef == nullptr &&
           shapeRefInfo != nullptr && shapeRefInfo == meta.verifiedRefShape);
      if (meta.verifiedIndexHolds && shapeRefMatches &&
          indicesArr == meta.verifiedIndices && idxDb == meta.verifiedIndicesDb &&
          axisArr == meta.verifiedAxis && axisDb == meta.verifiedAxisDb) {
        const bool idxTrackable =
            meta.indexGuard.literalIndicesPresent ||
            (meta.verifiedIndicesEmpty && indicesArr != nullptr && indicesArr->isEmpty()) ||
            (idxDb != nullptr &&
#if defined(SD_CUDA) || defined(SD_VULKAN)
             true
#else
             idxDb->tracksContentWrites()
#endif
             && idxDb->isPrimaryActual() &&
             idxDb->contentGeneration() == meta.verifiedIndicesGen &&
             idxDb->lastWriteTick() == meta.verifiedIndicesTick);
        const bool axisTrackable =
            axisArr == nullptr ||
            (axisDb != nullptr &&
#if defined(SD_CUDA) || defined(SD_VULKAN)
             true
#else
             axisDb->tracksContentWrites()
#endif
             && axisDb->isPrimaryActual() &&
             axisDb->contentGeneration() == meta.verifiedAxisGen &&
             axisDb->lastWriteTick() == meta.verifiedAxisTick);
        if (idxTrackable && axisTrackable) {
          if (meta.hasOnlyIndexGuard) return HostGuardVerdict::holds();
          indexFastVerified = true;
        }
      }
    }
    if (!indexFastVerified) {
      HostGuardVerdict idxVerdict;
      if (meta.extentDefinedByIds) {
        idxVerdict = checkHostShapedSortedSegmentOnHost(slot, meta.indexGuard, outputSlots, totalOutputSlots,
                                                        externalInputs, numExternalInputs);
      } else if (meta.indexGuard.segment != SegmentReduction::NONE || meta.indexGuard.rowShapedSegments) {
        idxVerdict = checkIndexMovementOnHost(meta.indexGuard, outputSlots, totalOutputSlots, externalInputs,
                                              numExternalInputs);
      } else {
        idxVerdict = checkIndexMovementOnHostWithShapeInfo(meta.indexGuard, indicesArr, shapeRefInfo, shapeRefArr,
                                                           axisArr);
      }
      foldVerdict(verdict, idxVerdict);
      if (verdict.violated()) return verdict;
      if (canCacheIndexGuard && !idxVerdict.deviceResident() && shapeRefInfo != nullptr) {
        const bool idxEmpty = !meta.indexGuard.literalIndicesPresent &&
                              indicesArr != nullptr && indicesArr->isEmpty();
        const bool idxTrackable =
            meta.indexGuard.literalIndicesPresent || idxEmpty ||
            (idxDb != nullptr &&
#if defined(SD_CUDA) || defined(SD_VULKAN)
             true
#else
             idxDb->tracksContentWrites()
#endif
             && idxDb->isPrimaryActual());
        const bool axisTrackable =
            axisArr == nullptr ||
            (axisDb != nullptr &&
#if defined(SD_CUDA) || defined(SD_VULKAN)
             true
#else
             axisDb->tracksContentWrites()
#endif
             && axisDb->isPrimaryActual());
        if (idxTrackable && axisTrackable) {
          meta.verifiedShapeRef = shapeRefArr;
          meta.verifiedRefShapeBuf = shapeRefArr != nullptr ? shapeRefArr->shapeInfoConstBuffer() : nullptr;
          meta.verifiedRefShape = shapeRefInfo;
          meta.verifiedIndices = indicesArr;
          meta.verifiedIndicesDb = idxDb;
          meta.verifiedIndicesEmpty = idxEmpty;
          meta.verifiedIndicesGen = idxDb != nullptr ? idxDb->contentGeneration() : 0;
          meta.verifiedIndicesTick = idxDb != nullptr ? idxDb->lastWriteTick() : 0;
          meta.verifiedAxis = axisArr;
          meta.verifiedAxisDb = axisDb;
          meta.verifiedAxisGen = axisDb != nullptr ? axisDb->contentGeneration() : 0;
          meta.verifiedAxisTick = axisDb != nullptr ? axisDb->lastWriteTick() : 0;
          meta.verifiedIndexHolds = true;
        } else {
          meta.verifiedIndexHolds = false;
        }
      } else {
        meta.verifiedIndexHolds = false;
      }
    }
  }

  if (meta.positionGuard.guardCase == IndexCheckGuardCase::FROZEN_CONSTANT ||
      meta.positionGuard.guardCase == IndexCheckGuardCase::EXTERNAL_INPUT) {
    foldVerdict(verdict, checkCachePositionOnHost(slot, meta.positionGuard, outputSlots, totalOutputSlots, externalInputs,
                                                  numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (meta.isPolygamma) {
    foldVerdict(verdict, checkPolygammaOnHost(slot, outputSlots, totalOutputSlots, externalInputs, numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (meta.isInvertPermutation) {
    foldVerdict(verdict,
                checkInvertPermutationOnHost(slot, outputSlots, totalOutputSlots, externalInputs, numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (meta.isConfusionMatrix) {
    foldVerdict(verdict,
                checkConfusionMatrixOnHost(slot, outputSlots, totalOutputSlots, externalInputs, numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (meta.isCompatSparseToDense) {
    foldVerdict(verdict, checkCompatSparseToDenseOnHost(slot, outputSlots, totalOutputSlots, externalInputs,
                                                        numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (meta.isModelOptFp8 || meta.isModelOptNvfp4) {
    foldVerdict(verdict, checkModelOptLinearOnHost(slot, meta.isModelOptNvfp4, outputSlots, totalOutputSlots,
                                                   externalInputs, numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (meta.gruLengthsOperand >= 0) {
    foldVerdict(verdict, checkGruSequenceLengthsOnHost(slot, meta.gruLengthsOperand, meta.gruLengthsBackprop, outputSlots,
                                                      totalOutputSlots, externalInputs, numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (meta.isReverseSequence) {
    foldVerdict(verdict, checkReverseSequenceLengthsOnHost(slot, outputSlots, totalOutputSlots, externalInputs,
                                                           numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (!meta.isBandMask) return verdict;
  const LayoutContract layout = describeLayoutContract(describeSlot(
      DeviceProfile{}, slots, slotIdx, totalSlots, outputSlots, totalOutputSlots, externalInputs, numExternalInputs));
  if (!layout.supported()) {
    const std::string op = slot.ident.opName.empty() ? std::string("matrix_band_part") : slot.ident.opName;
    return HostGuardVerdict::violation(op + ": the tensor-bound runtime guard cannot be evaluated: " + layout.reason);
  }
  if (layout.runtimeGuards.empty()) return verdict;
  foldVerdict(verdict, checkLayoutRuntimeGuardsOnHost(layout, slot, outputSlots, totalOutputSlots, externalInputs,
                                                      numExternalInputs));
  return verdict;
}

}  // namespace

HostGuardVerdict checkSlotRuntimeGuardsOnHost(const graph::NativeSlot* slots, int slotIdx, int totalSlots,
                                              NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                              int numExternalInputs) {
  if (slots == nullptr || slotIdx < 0 || slotIdx >= totalSlots)
    return HostGuardVerdict::violation("runtime guard check: slot " + std::to_string(slotIdx) + " is outside the plan");
  CachedPlanGuardTable* table = getGuardTableForPlan(slots, totalSlots);
  return checkSlotRuntimeGuardsWithTable(*table, slots, slotIdx, totalSlots, outputSlots, totalOutputSlots,
                                         externalInputs, numExternalInputs);
}

HostGuardVerdict checkSlotRuntimeGuardsOnHostBatch(const graph::NativeSlot* slots, const int* slotIndices,
                                                   int numSlotIndices, int totalSlots, NDArray** outputSlots,
                                                   int totalOutputSlots, NDArray** externalInputs,
                                                   int numExternalInputs) {
  if (slotIndices == nullptr || numSlotIndices <= 0) return HostGuardVerdict::holds();
  if (slots == nullptr || totalSlots <= 0) {
    return HostGuardVerdict::violation("runtime guard check: slot " + std::to_string(slotIndices[0]) +
                                       " is outside the plan");
  }
  CachedPlanGuardTable* table = getGuardTableForPlan(slots, totalSlots);
  for (int i = 0; i < numSlotIndices; ++i) {
    const int slotIdx = slotIndices[i];
    if (slotIdx < 0 || slotIdx >= totalSlots) {
      return HostGuardVerdict::violation("runtime guard check: slot " + std::to_string(slotIdx) +
                                         " is outside the plan");
    }
    const HostGuardVerdict verdict = checkSlotRuntimeGuardsWithTable(
        *table, slots, slotIdx, totalSlots, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
    if (verdict.violated()) return verdict;
  }
  return HostGuardVerdict::holds();
}

}  // namespace kernelspec
}  // namespace sd

