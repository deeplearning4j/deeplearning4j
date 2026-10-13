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

#if HAVE_MLIR

#include <graph/cpu/MlirCpuGraphBackend.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <helpers/shape.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <cctype>
#include <mutex>

namespace sd {
namespace graph {

namespace {
NDArray* resolveKernelArgument(const ArgMapping& mapping, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots,
                               int totalOutputSlots) {
  if (mapping.sourceIndex < 0) {
    const int index = -(mapping.sourceIndex + 1);
    return externalInputs != nullptr && index < numExternalInputs ? externalInputs[index] : nullptr;
  }
  return outputSlots != nullptr && mapping.sourceIndex < totalOutputSlots
             ? outputSlots[mapping.sourceIndex] : nullptr;
}

bool sameArgMappings(const std::vector<ArgMapping>& lhs, const std::vector<ArgMapping>& rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (lhs[i].sourceIndex != rhs[i].sourceIndex || lhs[i].isOutput != rhs[i].isOutput) return false;
  }
  return true;
}
}  // namespace

bool MlirCpuGraphBackend::CompiledSegment::matchesLiveLayouts(
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots) const {
  if (argLayouts.size() != argMappings.size()) return false;
  for (size_t i = 0; i < argMappings.size(); ++i) {
    auto* array = resolveKernelArgument(argMappings[i], externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots);
    if (array == nullptr || !CpuIRBuilder::isFlatF32MemrefCompatible(array)) return false;
    const auto length = shape::shapeInfoLength(array->rankOf());
    if (argLayouts[i].size() != static_cast<size_t>(length) ||
        !std::equal(argLayouts[i].begin(), argLayouts[i].end(), array->shapeInfo())) return false;
  }
  return true;
}

MlirCpuGraphBackend::MlirCpuGraphBackend() = default;
MlirCpuGraphBackend::~MlirCpuGraphBackend() = default;

MlirCpuGraphBackend& MlirCpuGraphBackend::getInstance() {
  static MlirCpuGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new MlirCpuGraphBackend();
  });
  return *instance;
}

bool MlirCpuGraphBackend::isAvailable() const {
  return sd::mlir_runtime::MLIREngine::getInstance().initialize();
}

bool MlirCpuGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int MlirCpuGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  (void)request;
  return 100;
}

bool MlirCpuGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  if (dsp::hasNonLegacyMatmulArithmetic(slots, start, end)) return false;
  if (end < start) return false;
  int segSize = end - start + 1;
  if (segSize < 2) return false;  // Need at least 2 ops to be worth fusing

  // Check all ops are MLIR-mappable
  for (int i = start; i <= end; i++) {
    if (!CpuIRBuilder::isMlirMappable(slots[i].ident.opName)) {
      DSP_DIAG(BACKEND, "MlirCpuGraphBackend::canFuseSegment: unmappable op '%s' at slot %d",
               slots[i].ident.opName.c_str(), i);
      return false;
    }
  }

  DSP_DIAG(SEGMENT, "MlirCpuGraphBackend::canFuseSegment [%d-%d]: all %d ops mappable", start, end, segSize);
  return true;
}

bool MlirCpuGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs,
                                          NDArray** outputSlots, int totalOutputSlots,
                                          LongType shapeKey,
                                          int totalSlots,
                                          int* requestedOutputSlotIndices,
                                          int numRequestedOutputs) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;

  SegmentCacheKey key{startSlot, endSlot, shapeKey};

  // Admission also validates live aliasing and addressed spans, including on
  // cache hits. A matching shape alone is not proof of a compatible kernel.
  // Analyze the segment
  auto analysis = CpuIRBuilder::analyzeSegment(slots, startSlot, endSlot, totalSlots,
                                                externalInputs, numExternalInputs,
                                                outputSlots, totalOutputSlots);

  if (!analysis.canCompile) {
    DSP_DIAG(COMPILE, "MlirCpuGraphBackend: cannot compile segment [%d-%d]: %s",
              startSlot, endSlot, analysis.failureReason.c_str());
    return false;
  }

  auto argMappings = buildArgMappings(
      slots, startSlot, endSlot, externalInputs, numExternalInputs,
      outputSlots, totalOutputSlots, totalSlots, CpuIRBuilder::computeExternallyVisibleOutputs);
  std::vector<std::vector<LongType>> argLayouts;
  argLayouts.reserve(argMappings.size());
  for (const auto& mapping : argMappings) {
    auto* array = resolveKernelArgument(mapping, externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots);
    if (array == nullptr) return false;
    const auto* info = array->shapeInfo();
    argLayouts.emplace_back(info, info + shape::shapeInfoLength(array->rankOf()));
  }
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto found = cache_.find(key);
    if (found != cache_.end()) {
      for (const auto& variant : found->second) {
        if (variant->valid && sameArgMappings(variant->argMappings, argMappings) &&
            variant->argLayouts == argLayouts) {
          lastCompilationAudit_ = variant->compilationAudit;
          return true;
        }
      }
    }
  }

  DSP_DIAG(COMPILE, "MlirCpuGraphBackend::compileSegment [%d-%d]: layout cache MISS (shapeKey=0x%llx)",
           startSlot, endSlot, (long long)shapeKey);

  // Build MLIR module
  auto& engine = sd::mlir_runtime::MLIREngine::getInstance();
  if (!engine.isInitialized() && !engine.initialize()) {
    DSP_DIAG(BACKEND, "MlirCpuGraphBackend: failed to initialize MLIREngine");
    return false;
  }

  auto module = irBuilder_.buildModule(engine.getContext(), slots, startSlot, endSlot,
                                       totalSlots, externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots);
  if (!module) {
    DSP_DIAG(COMPILE, "MlirCpuGraphBackend: failed to build MLIR module for segment [%d-%d]",
              startSlot, endSlot);
    return false;
  }

  // Compile through MLIREngine's CPU pipeline
  auto kernel = engine.compileModule(std::move(module), "fused_kernel");
  if (!kernel || !kernel->isValid()) {
    DSP_DIAG(JIT, "MlirCpuGraphBackend: failed to JIT-compile segment [%d-%d]",
              startSlot, endSlot);
    return false;
  }

  // Build argument mapping (must match the order CpuIRBuilder used)
  CompiledSegment compiled;
  compiled.kernel = kernel;
  compiled.shapeKey = shapeKey;
  compiled.valid = true;

  compiled.argMappings = std::move(argMappings);
  compiled.argLayouts = std::move(argLayouts);
  compiled.totalSlots = totalSlots;

  // Build compilation audit
  for (int i = startSlot; i <= endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    entry.wasCompiled = CpuIRBuilder::isMlirMappable(slots[i].ident.opName);
    if (!entry.wasCompiled) {
      entry.reason = "unsupported op category";
    }
    compiled.compilationAudit.push_back(entry);
  }

  DSP_DIAG(COMPILE, "MlirCpuGraphBackend: compiled segment [%d-%d] with %d buffer args (%d ops fused)",
            startSlot, endSlot, static_cast<int>(compiled.argMappings.size()),
            endSlot - startSlot + 1);

  // Cache the result
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    lastCompilationAudit_ = compiled.compilationAudit;
    cache_[key].push_back(std::make_shared<CompiledSegment>(std::move(compiled)));
  }

  return true;
}

Status MlirCpuGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                            NDArray** externalInputs, int numExternalInputs,
                                            NDArray** outputSlots, int totalOutputSlots,
                                            void* stream) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;
  auto fail = [&](const std::string& reason) {
    const std::string message =
        reason + " [MLIR CPU segment " + std::to_string(startSlot) + "-" +
        std::to_string(endSlot) + ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  };
  SegmentCacheKey key{startSlot, endSlot, seg.def.shapeKeyState.compiledShapeKey};

  // Retain the kernel while executing: cache invalidation on another thread
  // must not destroy this invocation's kernel or its argument metadata.
  std::shared_ptr<CompiledSegment> compiled;
  int totalSlots = 0;
  auto lookup = [&]() {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto found = cache_.find(key);
    if (found == cache_.end() || found->second.empty()) return false;
    totalSlots = found->second.front()->totalSlots;
    for (const auto& variant : found->second) {
      if (variant->valid && variant->matchesLiveLayouts(externalInputs, numExternalInputs,
                                                       outputSlots, totalOutputSlots)) {
        compiled = variant;
        break;
      }
    }
    return true;
  };
  if (!lookup()) return fail("compiled MLIR JIT kernel is absent from the segment cache");
  // Pointer aliasing can change while extents/strides remain identical. A
  // cached addressing program does not waive its native aliasing contract.
  const auto live = CpuIRBuilder::analyzeSegment(slots, startSlot, endSlot, totalSlots,
      externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  if (!live.canCompile) return fail("live MLIR CPU contract changed: " + live.failureReason);
  if (!compiled) {
    // Same extents with new strides/order need a different addressing program.
    // Compile that variant once; an existing matching variant is reused above.
    if (!compileSegment(seg, slots, externalInputs, numExternalInputs, outputSlots,
                        totalOutputSlots, key.shapeKey, totalSlots) || !lookup() || !compiled) {
      return fail("failed to compile the live MLIR CPU argument layout");
    }
  }

  if (!compiled->kernel || !compiled->kernel->isValid()) {
    DSP_DIAG(EXECUTE, "MlirCpuGraphBackend::executeSegment [%d-%d]: kernel invalid", startSlot, endSlot);
    return fail("compiled MLIR JIT kernel handle is null or invalid");
  }

  DSP_DIAG(EXECUTE, "MlirCpuGraphBackend::executeSegment [%d-%d]: executing with %d args",
           startSlot, endSlot, (int)compiled->argMappings.size());

  // Wire NDArray buffers to kernel arguments in the same order as compilation
  std::vector<NDArray*> inputArrays;
  std::vector<NDArray*> outputArrays;

  for (auto& mapping : compiled->argMappings) {
    NDArray* arr = resolveKernelArgument(mapping, externalInputs, numExternalInputs,
                                         outputSlots, totalOutputSlots);

    if (!arr) {
      DSP_DIAG(EXECUTE, "MlirCpuGraphBackend: null array for arg sourceIndex=%d in segment [%d-%d]",
                mapping.sourceIndex, startSlot, endSlot);
      return fail("JIT kernel argument resolved to a null array: sourceIndex=" +
                  std::to_string(mapping.sourceIndex));
    }

    // The selected variant bakes this array's logical strides into its kernel.
    // Bind its addressed span, including offset/F-order/negative-stride views.
    if (!CpuIRBuilder::isFlatF32MemrefCompatible(arr)) {
      return fail("JIT kernel argument sourceIndex=" + std::to_string(mapping.sourceIndex) +
                  " is not a non-empty FLOAT32 array with a valid addressed span (dtype=" +
                  std::to_string(static_cast<int>(arr->dataType())) + ")");
    }

    if (mapping.isOutput) {
      outputArrays.push_back(arr);
    } else {
      inputArrays.push_back(arr);
    }
  }

  // Execute the JIT kernel
  bool ok = compiled->kernel->execute(inputArrays, outputArrays);
  if (!ok) {
    DSP_DIAG(EXECUTE, "MlirCpuGraphBackend: JIT execution failed for segment [%d-%d]",
              startSlot, endSlot);
    return fail("compiled MLIR JIT kernel execution returned false");
  }

  return Status::OK;
}

void MlirCpuGraphBackend::invalidateCache() {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  cache_.clear();
}

std::vector<CompilationAuditEntry> MlirCpuGraphBackend::getLastCompilationAudit() const {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  return lastCompilationAudit_;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
