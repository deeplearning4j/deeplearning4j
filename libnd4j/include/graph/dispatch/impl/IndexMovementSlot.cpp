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
#include <atomic>
#include <cctype>
#include <limits>
#include <string>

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
static sd::LongType countBadIndexMovementElements(NDArray* indices, NDArray* shapeRef, int axis) {
  std::atomic<int64_t> numOfBadIndx{0};
  const auto x = indices->bufferAsT<T>();
  const auto xShapeInfo = indices->shapeInfo();
  const auto zShapeInfo = shapeRef->shapeInfo();
  const auto xRank = shape::rank(xShapeInfo);
  const auto* xShape = shape::shapeOf(xShapeInfo);
  const auto* xStride = shape::stride(xShapeInfo);
  auto func = PRAGMA_THREADS_FOR {
    sd::LongType xCoords[SD_MAX_RANK];
    for (auto i = start; i < stop; i++) {
      INDEX2COORDS(i, xRank, xShape, xCoords);
      sd::LongType xOffset;
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      const sd::LongType currentInd = static_cast<sd::LongType>(x[xOffset]);
      if (currentInd < 0 ||
          currentInd >= shape::sizeAt(zShapeInfo, axis == kComponentWiseAxis ? xCoords[xRank - 1] : axis)) {
        ++numOfBadIndx;
      }
    }
  };
  samediff::Threads::parallel_for(func, 0, indices->lengthOf());
  return numOfBadIndx;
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

}  // namespace
}  // namespace kernelspec
}  // namespace sd

namespace sd {
namespace kernelspec {

HostGuardVerdict checkIndexMovementOnHost(const IndexCheckGuard& guard, NDArray* indices, NDArray* shapeRef,
                                          NDArray* axisTensor) {
  if (guard.guardCase == IndexCheckGuardCase::NONE) return HostGuardVerdict::holds();
  if (guard.segment != SegmentReduction::NONE || guard.rowShapedSegments)
    return checkSegmentIdsOnHost(guard, indices, shapeRef, axisTensor);
  if (shapeRef == nullptr)
    return HostGuardVerdict::violation(guard.opNameUpper + " OP: index-check shape metadata is unavailable");
  if (!guard.literalIndicesPresent && indices == nullptr)
    return HostGuardVerdict::violation(guard.opNameUpper + " OP: index-check values are unavailable");
  if (!guard.literalIndicesPresent && indices->isEmpty()) return HostGuardVerdict::holds();
  const int refRank = shapeRef->rankOf();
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
    for (LongType index : guard.literalIndices)
      if (index < 0 || index >= shapeRef->sizeAt(axis)) ++numOfBadIndx;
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
    BUILD_SINGLE_SELECTOR(indices->dataType(), numOfBadIndx = countBadIndexMovementElements,
                          (indices, shapeRef, axis), SD_INTEGER_TYPES);
  }
  if (numOfBadIndx == 0) return HostGuardVerdict::holds();
  return HostGuardVerdict::violation(guard.opNameUpper +
                                     " OP: please check elements of indices-array, total number of wrong elements is " +
                                     std::to_string(numOfBadIndx) + "!");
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

HostGuardVerdict checkSlotRuntimeGuardsOnHost(const graph::NativeSlot* slots, int slotIdx, int totalSlots,
                                              NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                              int numExternalInputs) {
  if (slots == nullptr || slotIdx < 0 || slotIdx >= totalSlots)
    return HostGuardVerdict::violation("runtime guard check: slot " + std::to_string(slotIdx) + " is outside the plan");
  const graph::NativeSlot& slot = slots[slotIdx];
  // Cache the static row+wiring decode (indexGuard, positionGuard, isBandMask)
  // per slot pointer, validated on every structural field that those decoders read.
  // Eliminates 3x KernelSpec registry lookups + string uppercasing per guarded slot
  // on every steady-state replay step.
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
  };
  static thread_local std::unordered_map<const graph::NativeSlot*, CachedSlotGuardMeta> tl_guardMetaCache;
  if (tl_guardMetaCache.size() > 4096) tl_guardMetaCache.clear();
  auto it = tl_guardMetaCache.find(&slot);
  const bool hit = it != tl_guardMetaCache.end() &&
                   it->second.opHash == slot.ident.opHash &&
                   it->second.opPtr == static_cast<const void*>(slot.ident.op) &&
                   it->second.numInputs == slot.wiring.numInputs &&
                   it->second.numOutputs == slot.wiring.numOutputs &&
                   it->second.inputSourceIndices == slot.wiring.inputSourceIndices &&
                   it->second.inputSourceTypes == static_cast<const void*>(slot.wiring.inputSourceTypes) &&
                   it->second.outputSlotIndices == slot.wiring.outputSlotIndices &&
                   it->second.iArgs == slot.args.iArgs &&
                   it->second.numIArgs == slot.args.numIArgs &&
                   it->second.bArgs == slot.args.bArgs &&
                   it->second.numBArgs == slot.args.numBArgs &&
                   it->second.opName == slot.ident.opName;
  if (!hit) {
    CachedSlotGuardMeta meta;
    meta.opHash = slot.ident.opHash;
    meta.opPtr = static_cast<const void*>(slot.ident.op);
    meta.numInputs = slot.wiring.numInputs;
    meta.numOutputs = slot.wiring.numOutputs;
    meta.inputSourceIndices = slot.wiring.inputSourceIndices;
    meta.inputSourceTypes = static_cast<const void*>(slot.wiring.inputSourceTypes);
    meta.outputSlotIndices = slot.wiring.outputSlotIndices;
    meta.iArgs = slot.args.iArgs;
    meta.numIArgs = slot.args.numIArgs;
    meta.bArgs = slot.args.bArgs;
    meta.numBArgs = slot.args.numBArgs;
    meta.opName = slot.ident.opName;
    meta.indexGuard = describeIndexCheckGuard(slot);
    if (meta.indexGuard.guardCase != IndexCheckGuardCase::NONE &&
        meta.indexGuard.guardCase != IndexCheckGuardCase::DEVICE_PRODUCED) {
      meta.extentDefinedByIds =
          meta.indexGuard.sortedSegments && !meta.indexGuard.rowShapedSegments && hostShapesDataDependentExtent(slot);
    }
    meta.positionGuard = describeCachePositionGuard(slot);
    const KernelSpec* row = metaOpRow(slot);
    meta.isBandMask = (row != nullptr && row->layoutExpansion == LayoutExpansion::BAND_MASK && slot.wiring.numInputs == 3);
    it = tl_guardMetaCache.insert_or_assign(&slot, std::move(meta)).first;
  }
  const CachedSlotGuardMeta& meta = it->second;

  // A host-actual violation returns at once; otherwise a device-resident value
  // of any guard makes the slot's verdict DEVICE_RESIDENT.
  HostGuardVerdict verdict;

  if (meta.indexGuard.guardCase != IndexCheckGuardCase::NONE &&
      meta.indexGuard.guardCase != IndexCheckGuardCase::DEVICE_PRODUCED) {
    foldVerdict(verdict,
                meta.extentDefinedByIds
                    ? checkHostShapedSortedSegmentOnHost(slot, meta.indexGuard, outputSlots, totalOutputSlots,
                                                         externalInputs, numExternalInputs)
                    : checkIndexMovementOnHost(meta.indexGuard, outputSlots, totalOutputSlots, externalInputs,
                                               numExternalInputs));
    if (verdict.violated()) return verdict;
  }

  if (meta.positionGuard.guardCase == IndexCheckGuardCase::FROZEN_CONSTANT ||
      meta.positionGuard.guardCase == IndexCheckGuardCase::EXTERNAL_INPUT) {
    foldVerdict(verdict, checkCachePositionOnHost(slot, meta.positionGuard, outputSlots, totalOutputSlots, externalInputs,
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

}  // namespace kernelspec
}  // namespace sd

