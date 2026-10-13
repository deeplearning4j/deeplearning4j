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

#include <config.h>

#if HAVE_MLX

#include <graph/cpu/MlxGraphBackend.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include <algorithm>
#include <cctype>
#include <mutex>

// MLX C++ API
#include <mlx/mlx.h>

namespace mx = mlx::core;

namespace sd {
namespace graph {

MlxGraphBackend::MlxGraphBackend() = default;
MlxGraphBackend::~MlxGraphBackend() = default;

MlxGraphBackend& MlxGraphBackend::getInstance() {
  static MlxGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new MlxGraphBackend();
  });
  return *instance;
}

bool MlxGraphBackend::isAvailable() const {
  if (availabilityChecked_) return available_;
  availabilityChecked_ = true;

  try {
    // Trivial MLX op + eval to verify Metal works
    auto a = mx::array({1.0f, 2.0f, 3.0f});
    auto b = mx::array({4.0f, 5.0f, 6.0f});
    auto c = mx::add(a, b);
    mx::eval(c);

    // Verify result
    auto* data = c.data<float>();
    if (data[0] != 5.0f || data[1] != 7.0f || data[2] != 9.0f) {
      DSP_DIAG(BACKEND, "MlxGraphBackend: Metal compute verification failed");
      available_ = false;
      return false;
    }

    DSP_DIAG(BACKEND, "MlxGraphBackend: Metal compute verified OK");
    available_ = true;
  } catch (...) {
    safeSetErrorContext(1, "MlxGraphBackend: Metal availability verification failed");
    DSP_DIAG(BACKEND, "MlxGraphBackend: Metal not available (exception during verification)");
    available_ = false;
  }

  return available_;
}

bool MlxGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_MLX ||
         request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int MlxGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_MLX ? 1000 : 700;
}

bool MlxGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  if (dsp::hasNonLegacyMatmulArithmetic(slots, start, end)) return false;
  if (end < start) return false;
  int segSize = end - start + 1;
  if (segSize < 2) return false;

  for (int i = start; i <= end; i++) {
    if (!MlxIRBuilder::isMlxMappable(slots[i].ident.opName)) {
      DSP_DIAG(BACKEND, "MlxGraphBackend::canFuseSegment: unmappable op '%s' at slot %d",
               slots[i].ident.opName.c_str(), i);
      return false;
    }
    std::string reason;
    if (!MlxIRBuilder::isSlotContractSupported(slots[i], -1, &reason)) {
      DSP_DIAG(BACKEND, "MlxGraphBackend::canFuseSegment: slot %d (op '%s') rejected: %s",
               i, slots[i].ident.opName.c_str(), reason.c_str());
      return false;
    }
  }

  DSP_DIAG(SEGMENT, "MlxGraphBackend::canFuseSegment [%d-%d]: all %d ops mappable", start, end, segSize);
  return true;
}

bool MlxGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                      NDArray** externalInputs, int numExternalInputs,
                                      NDArray** outputSlots, int totalOutputSlots,
                                      LongType shapeKey,
                                      int totalSlots,
                                      int* requestedOutputSlotIndices,
                                      int numRequestedOutputs) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;

  if (seg.compiledGraphBackendArtifactOwner == this &&
      seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    auto existing = std::static_pointer_cast<CompiledSegment>(seg.compiledGraphBackendArtifact);
    std::lock_guard<std::mutex> registryLock(cacheMtx_);
    std::lock_guard<std::mutex> executionLock(*existing->executionMtx);
    if (existing->valid) {
      lastCompilationAudit_ = existing->compilationAudit;
      DSP_DIAG(JIT, "MlxGraphBackend::compileSegment [%d-%d]: segment artifact HIT (shapeKey=0x%llx)",
               startSlot, endSlot, (long long)shapeKey);
      return true;
    }
  }

  DSP_DIAG(COMPILE, "MlxGraphBackend::compileSegment [%d-%d]: artifact MISS, compiling (shapeKey=0x%llx)",
           startSlot, endSlot, (long long)shapeKey);

  // Analyze the segment
  auto analysis = MlxIRBuilder::analyzeSegment(slots, startSlot, endSlot, totalSlots,
                                                externalInputs, numExternalInputs,
                                                outputSlots, totalOutputSlots);

  if (!analysis.canCompile) {
    DSP_DIAG(COMPILE, "MlxGraphBackend: cannot compile segment [%d-%d]: %s",
              startSlot, endSlot, analysis.failureReason.c_str());
    return false;
  }

  // Trial build: MLX infers result dtypes and shapes lazily, so every emitter
  // and every framework output contract is checked here, before the segment is
  // admitted. Nothing is evaluated.
  MlxIRBuilder::MlxGraph trialGraph;
  try {
    trialGraph = irBuilder_.buildGraph(slots, startSlot, endSlot, totalSlots,
                                       externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots);
  } catch (const std::exception& e) {
    DSP_DIAG(COMPILE, "MlxGraphBackend: building the MLX graph for segment [%d-%d] threw: %s",
             startSlot, endSlot, e.what());
    return false;
  }

  if (!trialGraph.valid) {
    DSP_DIAG(COMPILE, "MlxGraphBackend: failed to build MLX graph for segment [%d-%d]",
              startSlot, endSlot);
    return false;
  }

  for (int si = startSlot; si <= endSlot; si++) {
    for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
      const int outIdx = slots[si].wiring.outputSlotIndices[o];
      auto it = trialGraph.outputArrays.find(outIdx);
      if (it == trialGraph.outputArrays.end()) {
        DSP_DIAG(COMPILE, "MlxGraphBackend: segment [%d-%d] slot %d output %d has no MLX result",
                 startSlot, endSlot, si, outIdx);
        return false;
      }
      NDArray* output = (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots) ? outputSlots[outIdx] : nullptr;
      std::string reason;
      if (!MlxIRBuilder::matchesOutputContract(it->second, output, &reason)) {
        DSP_DIAG(COMPILE, "MlxGraphBackend: segment [%d-%d] slot %d (op '%s') output %d rejected: %s",
                 startSlot, endSlot, si, slots[si].ident.opName.c_str(), outIdx, reason.c_str());
        return false;
      }
    }
  }

  auto compiled = std::make_shared<CompiledSegment>();
  compiled->shapeKey = shapeKey;
  compiled->valid = true;
  compiled->totalSlots = totalSlots;

  // Reconstruct arg ordering via shared buildArgMappings() (GraphBackendCommon.h)
  compiled->argMappings = buildArgMappings(
      slots, startSlot, endSlot,
      externalInputs, numExternalInputs,
      outputSlots, totalOutputSlots, totalSlots,
      MlxIRBuilder::computeExternallyVisibleOutputs);

  // Every slot passed admission and the trial build, so the whole segment is compiled.
  for (int i = startSlot; i <= endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    entry.wasCompiled = true;
    compiled->compilationAudit.push_back(entry);
  }

  lastCompilationAudit_ = compiled->compilationAudit;

  DSP_DIAG(COMPILE, "MlxGraphBackend: compiled segment [%d-%d] with %d buffer args (%d ops fused)",
            startSlot, endSlot, static_cast<int>(compiled->argMappings.size()),
            endSlot - startSlot + 1);

  {
    std::lock_guard<std::mutex> registryLock(cacheMtx_);
    compiledArtifacts_.erase(
        std::remove_if(compiledArtifacts_.begin(), compiledArtifacts_.end(),
                       [](const std::weak_ptr<CompiledSegment>& artifact) {
                         return artifact.expired();
                       }),
        compiledArtifacts_.end());
    compiledArtifacts_.push_back(compiled);
  }
  seg.compilationAudit = compiled->compilationAudit;
  seg.setCompiledGraphBackendArtifact(this, shapeKey, compiled);
  seg.def.shapeKeyState.markCompiled(shapeKey);
  return true;
}

Status MlxGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        void* stream) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;

  if (seg.compiledGraphBackendArtifactOwner != this || !seg.compiledGraphBackendArtifact) {
    DSP_DIAG(EXECUTE, "MlxGraphBackend::executeSegment [%d-%d]: no owned compiled artifact",
             startSlot, endSlot);
    return Status::BAD_GRAPH;
  }
  auto compiled = std::static_pointer_cast<CompiledSegment>(seg.compiledGraphBackendArtifact);
  std::lock_guard<std::mutex> executionLock(*compiled->executionMtx);
  if (!compiled->valid ||
      compiled->shapeKey != seg.def.shapeKeyState.compiledShapeKey ||
      seg.compiledGraphBackendArtifactShapeKey != compiled->shapeKey) {
    DSP_DIAG(EXECUTE, "MlxGraphBackend::executeSegment [%d-%d]: stale compiled artifact",
             startSlot, endSlot);
    return Status::BAD_GRAPH;
  }

  auto fail = [&](const std::string& reason) {
    const std::string message =
        reason + " [MLX segment " + std::to_string(startSlot) + "-" +
        std::to_string(endSlot) + ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  };

  DSP_DIAG(EXECUTE, "MlxGraphBackend::executeSegment [%d-%d]: executing MLX graph", startSlot, endSlot);

  // Build from the current inputs: an MLX array copies its source buffer when
  // constructed, so a graph built at compile time would replay compile-time data.
  // Inputs are snapshotted before any output is written, so in-place outputs
  // cannot feed back into later results.
  try {
    auto graph = irBuilder_.buildGraph(slots, startSlot, endSlot, compiled->totalSlots,
                                       externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots);
    if (!graph.valid) return fail("MLX graph rebuild from the current inputs failed");

    // Every framework slot output is materialized.
    for (auto& [outIdx, mlxArr] : graph.outputArrays) {
      if (outIdx < 0 || outIdx >= totalOutputSlots || !outputSlots || !outputSlots[outIdx]) {
        return fail("framework output slot " + std::to_string(outIdx) + " is absent");
      }
      MlxIRBuilder::mlxArrayToNDArray(mlxArr, outputSlots[outIdx]);
    }
  } catch (const std::exception& e) {
    DSP_DIAG(EXECUTE, "MlxGraphBackend: execution failed for segment [%d-%d]: %s",
              startSlot, endSlot, e.what());
    return fail(std::string("MLX graph build/evaluation/copyback threw: ") + e.what());
  }

  return Status::OK;
}

void MlxGraphBackend::invalidateCache() {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  for (auto& weakArtifact : compiledArtifacts_) {
    if (auto artifact = weakArtifact.lock()) artifact->invalidate();
  }
  compiledArtifacts_.clear();
}

std::vector<CompilationAuditEntry> MlxGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
