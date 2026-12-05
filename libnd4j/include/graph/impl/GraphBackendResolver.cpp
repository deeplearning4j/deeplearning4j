/* ******************************************************************************
 * Copyright (c) 2026
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/NativeDynamicShapePlan.h>
#include <graph/GraphBackendResolver.h>
#include <graph/DspDiagnostics.h>
#include <graph/dispatch/SegmentEmissionIdentity.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>

#include <sstream>

namespace sd {
namespace graph {

void GraphBackendResolver::recordLoweredSegmentIdentity(
    const GraphBackend& backend, NativeSlot* slots, int start, int end,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots) {
  if (!DSP_DIAG_ENABLED(COMPILE)) return;
  const uint64_t identity = kernelspec::segmentEmissionIdentity(
      slots, start, end, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  DSP_DIAG(COMPILE, "SEGMENT_EMISSION_IDENTITY backend=%s slots=[%d-%d] identity=0x%016llx",
           backend.name(), start, end, static_cast<unsigned long long>(identity));
}

std::string GraphBackendResolver::compilationFailureMessage(
    const GraphBackend& backend, const GraphBackendRequest& request,
    NativeSlot* slots, int start, int end, NDArray** externalInputs,
    int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
    int totalSlots, const std::vector<CompilationAuditEntry>& audit,
    const std::string& reason) {
  std::ostringstream message;
  // Emit the failure reason before the per-slot signature dump so ErrorReference's
  // fixed message buffer never truncates the actual root cause on large segments.
  message << "ADR-0141 admitted compilation failed: lane=" << backend.name()
          << " range=[" << start << '-' << end << "]"
          << "; reason=" << (reason.empty() ? "compileSegment returned false after admission" : reason);

  // Metadata only. Precompile/seal need not have live output arrays yet, so
  // resolve internal bindings from the producing slot's cached shape first.
  auto outputShape = [&](int flatIndex) -> const LongType* {
    if (flatIndex < 0) return nullptr;
    for (int si = 0; slots != nullptr && si < totalSlots; ++si) {
      const NativeSlot& producer = slots[si];
      for (int oi = 0; producer.wiring.outputSlotIndices != nullptr &&
                       oi < producer.wiring.numOutputs; ++oi) {
        if (producer.wiring.outputSlotIndices[oi] == flatIndex &&
            oi < static_cast<int>(producer.shapeCache.cachedOutputShapes.size()) &&
            producer.shapeCache.cachedOutputShapes[oi] != nullptr) {
          return producer.shapeCache.cachedOutputShapes[oi];
        }
      }
    }
    if (outputSlots != nullptr && flatIndex < totalOutputSlots && outputSlots[flatIndex] != nullptr) {
      return outputSlots[flatIndex]->shapeInfo();
    }
    return nullptr;
  };
  auto inputShape = [&](int source) -> const LongType* {
    if (source >= 0) return outputShape(source);
    const LongType index = -static_cast<LongType>(source) - 1;
    if (index < numExternalInputs && externalInputs != nullptr && externalInputs[index] != nullptr) {
      return externalInputs[index]->shapeInfo();
    }
    if (index < request.numExternalInputShapeInfos && request.externalInputShapeInfos != nullptr) {
      return request.externalInputShapeInfos[index];
    }
    return nullptr;
  };
  auto describeShape = [&](const LongType* info) {
    if (info == nullptr) {
      message << "UNKNOWN(unresolved)";
      return;
    }
    message << DataTypeUtils::asString(ArrayOptions::dataType(info)) << '{';
    const int rank = shape::rank(info);
    for (int dim = 0; dim < rank; ++dim) {
      if (dim != 0) message << ',';
      message << shape::sizeAt(info, dim) << ':' << shape::stride(info)[dim];
    }
    message << ";order=" << shape::order(info) << '}';
  };
  for (int si = start; slots != nullptr && si >= 0 && si <= end && si < totalSlots; ++si) {
    const NativeSlot& slot = slots[si];
    const kernelspec::KernelSpec* row = kernelspec::metaOpRow(slot);
    message << "; slot=" << si << " row=" << (row != nullptr ? row->name : slot.ident.opName)
            << " identity=(" << slot.ident.opHash << ',' << slot.legacy.legacyOpType
            << ',' << slot.legacy.legacyOpNum << ") signature=(";
    for (int ii = 0; ii < slot.wiring.numInputs; ++ii) {
      if (ii != 0) message << ',';
      describeShape(slot.wiring.inputSourceIndices != nullptr
                        ? inputShape(slot.wiring.inputSourceIndices[ii]) : nullptr);
    }
    message << ")->(";
    for (int oi = 0; oi < slot.wiring.numOutputs; ++oi) {
      if (oi != 0) message << ',';
      const LongType* info = oi < static_cast<int>(slot.shapeCache.cachedOutputShapes.size())
                                 ? slot.shapeCache.cachedOutputShapes[oi] : nullptr;
      if (info == nullptr && slot.wiring.outputSlotIndices != nullptr) {
        info = outputShape(slot.wiring.outputSlotIndices[oi]);
      }
      describeShape(info);
    }
    message << ')';
  }
  for (const CompilationAuditEntry& entry : audit) {
    if (!entry.reason.empty()) {
      message << "; audit[slot=" << entry.slotIndex << " op=" << entry.opName << "]=" << entry.reason;
    }
  }
  return message.str();
}

}  // namespace graph
}  // namespace sd
