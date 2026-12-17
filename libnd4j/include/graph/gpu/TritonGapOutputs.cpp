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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <graph/gpu/TritonGapOutputs.h>

#if HAVE_TRITON

#include <array/ArrayOptions.h>
#include <array/ShapeList.h>
#include <execution/LaunchContext.h>
#include <graph/Context.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCommon.h>
#include <graph/NativeSlotRegion.h>
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>

#include <exception>
#include <vector>

namespace sd {
namespace graph {

bool tritonRevalidateOutputsAfterGap(NativeSlot* slots, int gapFirst, int kernelFirst, int kernelLast,
                                     NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                     int totalOutputSlots, NDArray** slotArrayCache,
                                     const std::function<std::string(int slotIndex, int inputIndex)>& drainGapProducer,
                                     std::string& failure) {
  failure.clear();
  bool gapProducerDrained = false;
  for (int si = kernelFirst; si <= kernelLast; si++) {
    auto& slot = slots[si];
    // Check if any input comes from the gap range
    bool hasInputFromGap = false;
    for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
      int srcIdx = slot.wiring.inputSourceIndices[inp];
      if (srcIdx >= 0 && srcIdx >= gapFirst && srcIdx < kernelFirst) {
        hasInputFromGap = true;
        break;
      }
    }
    if (!hasInputFromGap) continue;

    // Resolve actual input arrays (post-gap, so shapes are correct)
    std::vector<NDArray*> inputArrays(slot.wiring.numInputs, nullptr);
    bool allInputsAvailable = true;
    for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
      int srcIdx = slot.wiring.inputSourceIndices[inp];
      inputArrays[inp] = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      if (inputArrays[inp] == nullptr) {
        allInputsAvailable = false;
        break;
      }
    }
    if (!allInputsAvailable) continue;

    // Value-dependent shape functions read gap-produced control values on the host, so the gap's device work must
    // be visible there first: the rule executeSegmentSlotBySlot applies before its own shape inference. Drained once,
    // and only for an input the shape function will read.
    if (slot.flags.outputShapeDependsOnInputValues && !gapProducerDrained) {
      const bool scansRuntimeTensorValues = slot.hasDynamicOutputSize();
      int pendingInput = -1;
      for (int inp = 0; inp < slot.wiring.numInputs && pendingInput < 0; inp++) {
        if (slot.wiring.inputSourceIndices[inp] < 0 ||
            (!scansRuntimeTensorValues && !dsp::isShapeValueControlInput(slot, inp, inputArrays[inp]))) {
          continue;
        }
        auto* controlBuffer = inputArrays[inp]->dataBuffer();
        if (controlBuffer != nullptr && !controlBuffer->isClosed() &&
            (scansRuntimeTensorValues ||
             (controlBuffer->isSpecialActual() && !controlBuffer->isPrimaryActual()))) {
          pendingInput = inp;
        }
      }
      if (pendingInput >= 0) {
        failure = drainGapProducer(si, pendingInput);
        if (!failure.empty()) return false;
        gapProducerDrained = true;
      }
    }

    // Build input shape list and run shape inference
    ShapeList inputShapes;
    for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
      inputShapes.push_back(inputArrays[inp]->shapeInfo());
    }

    Context inferCtx(1);
    for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
      inferCtx.setInputArray(inp, inputArrays[inp]);
    }
    setSlotArguments(inferCtx, slot.args, slot.legacy.legacyOpType);

    ShapeList* inferredShapes = nullptr;
    try {
      inferredShapes = slot.ident.op->calculateOutputShape(&inputShapes, inferCtx);
    } catch (const std::exception& e) {
      safeSetErrorContext(1, e.what());
      DSP_DIAG(SHAPE, "POST_GAP_RESHAPE: slot %d (%s) shape inference threw, outputs keep their "
               "pre-allocated shapes: %s",
               si, slot.ident.opName.c_str(), e.what());
      continue;
    } catch (...) {
      safeSetErrorContext(1, "TritonGraphBackend: post-gap output shape inference failed");
      DSP_DIAG(SHAPE, "POST_GAP_RESHAPE: slot %d (%s) shape inference threw a non-std exception, "
               "outputs keep their pre-allocated shapes",
               si, slot.ident.opName.c_str());
      continue;
    }
    if (inferredShapes == nullptr || inferredShapes->size() == 0) {
      delete inferredShapes;
      continue;
    }

    // Check each output — fix shape if mismatched
    for (int o = 0; o < slot.wiring.numOutputs && o < static_cast<int>(inferredShapes->size()); o++) {
      int outSlotIdx = slot.wiring.outputSlotIndices[o];
      if (outSlotIdx < 0 || outSlotIdx >= totalOutputSlots) continue;

      const LongType* inferredShape = inferredShapes->at(o);
      NDArray* existingOut = outputSlots[outSlotIdx];
      if (existingOut == nullptr) continue;

      // Compare shapes — skip if already correct
      if (shape::equalsSoft(existingOut->shapeInfo(), inferredShape)) continue;

      auto dt = ArrayOptions::dataType(inferredShape);
      auto order = shape::order(inferredShape);
      LongType rank = shape::rank(inferredShape);
      std::vector<LongType> newShapeVec(rank);
      for (int d = 0; d < rank; d++) newShapeVec[d] = inferredShape[d + 1];

      // Compute element counts
      LongType existingLen = existingOut->lengthOf();
      LongType inferredLen = 1;
      for (int d = 0; d < rank; d++) inferredLen *= newShapeVec[d];

      DSP_DIAG(SHAPE, "POST_GAP_RESHAPE: slot %d (%s) output slot %d shape mismatch: "
               "existing=%s inferred=%s existingLen=%lld inferredLen=%lld",
               si, slot.ident.opName.c_str(), outSlotIdx,
               ShapeUtils::shapeAsString(existingOut).c_str(),
               ShapeUtils::shapeAsString(inferredShape).c_str(),
               (long long)existingLen, (long long)inferredLen);

      if (inferredLen == existingLen && existingOut->dataBuffer() != nullptr) {
        // Same element count: a view of the same buffer with the correct shape, so the device address the launcher
        // binds (argument tables, captured graphs, mirrors) stays valid.
        auto* reshapedArr = new NDArray(existingOut->dataBuffer(), order, newShapeVec);
        reshapedArr->tickWriteDevice();  // Mark device as current
        outputSlots[outSlotIdx] = reshapedArr;
        if (slotArrayCache) {
          slotArrayCache[outSlotIdx] = reshapedArr;
        }
      } else {
        // Different element count: must allocate a new buffer
        auto* newArr = new NDArray(order, newShapeVec, dt, LaunchContext::defaultContext());
        outputSlots[outSlotIdx] = newArr;
        if (slotArrayCache) {
          slotArrayCache[outSlotIdx] = newArr;
        }
      }
    }
    delete inferredShapes;
  }
  return true;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
