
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

#if HAVE_TRITON

#include <graph/gpu/TritonGraphBackend.h>
#include <graph/gpu/TritonGraphBackend_internal.h>
#include <graph/gpu/TritonIRBuilder.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/DspCudaDispatch.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspConstants.h>
#include <system/Environment.h>
#include <system/common.h>
#include <helpers/logger.h>

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Verifier.h>

#include <llvm/Support/raw_ostream.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

namespace sd {
namespace graph {

using namespace triton_internal;

// Utility: get platform-independent temp directory
static std::string getTempDir() {
  // Try environment variables first (works on Linux, macOS, Windows)
  const char* tempEnv = std::getenv(dsp::ENV_TMPDIR);
  if (!tempEnv) tempEnv = std::getenv(dsp::ENV_TMP);
  if (!tempEnv) tempEnv = std::getenv(dsp::ENV_TEMP);
  if (!tempEnv) tempEnv = std::getenv(dsp::ENV_USERPROFILE);  // Windows fallback
  
  if (tempEnv && strlen(tempEnv) > 0) {
    std::string path(tempEnv);
    // Ensure path ends with separator
    if (path.back() != '/' && path.back() != '\\') {
#ifdef _WIN32
      path += '\\';
#else
      path += '/';
#endif
    }
    return path;
  }
  
  // Default fallbacks
#ifdef _WIN32
  return "C:\\temp\\";
#else
  return "/tmp/";
#endif
}

// Utility: report MLIR verification failure with error message
static void reportMLIRVerificationFailure(mlir::ModuleOp mod, int startSlot, int endSlot, const std::string& context = "") {
  std::string irDump;
  llvm::raw_string_ostream os(irDump);
  mod->print(os, mlir::OpPrintingFlags().enableDebugInfo());

  // Use configurable dump dir to avoid /tmp pollution
  std::string dumpDir = sd::Environment::getInstance().tritonDumpDir();
  if (dumpDir.empty()) {
    std::string cfgCacheDir = sd::Environment::getInstance().triton().cacheDir();
    if (!cfgCacheDir.empty()) {
      dumpDir = cfgCacheDir;
    } else {
      std::string home = sd::Environment::getInstance().homeDirectory();
      dumpDir = home.empty() ? getTempDir() : home + "/.kompile/cache/triton";
    }
  }
  if (!dumpDir.empty() && dumpDir.back() != '/' && dumpDir.back() != '\\') dumpDir += '/';
  // Ensure directory exists
  std::filesystem::create_directories(dumpDir);
  std::string failPath = dumpDir + "triton_ir_verify_fail_" +
                         std::to_string(startSlot) + "_" + std::to_string(endSlot) + ".mlir";
  
  FILE* f = fopen(failPath.c_str(), "w");
  if (f) { 
    fprintf(f, "%s", irDump.c_str()); 
    fclose(f);
    DSP_DIAG(COMPILE, "TritonGraphBackend: MLIR verification FAILED for [%d-%d]. IR dumped to %s (%d bytes)%s",
              startSlot, endSlot, failPath.c_str(), static_cast<int>(irDump.size()),
              context.empty() ? "" : (" " + context).c_str());
  } else {
    DSP_DIAG(COMPILE, "TritonGraphBackend: MLIR verification FAILED for [%d-%d]%s (could not write IR dump)",
              startSlot, endSlot, 
              context.empty() ? "" : (" " + context).c_str());
  }
}

// Fused stores that race other accesses to shared (colored) storage.
//
// Buffer coloring shares storage between slots by SEQUENTIAL liveness: a later
// slot may take a buffer as soon as the last reader of the previous value has
// run. A fused kernel does not run its ops in slot order. Ops in one launch
// phase run concurrently across programs, ordered only by the RAW barriers the
// IR builder derives from slot wiring, so a store into a reused buffer can race
// an earlier op's load (WAR) or store (WAW) in the same kernel.
// Observed on a Qwen3.5 padded prefill: cast 1545 writes slot 1571, matmul 1546
// reads it as A, and the absorbed epilogue multiply 1550 writes slot 1576 into
// the same storage in the same phase, so programs overwrite A rows that other
// programs are still reading in their K loop. The launch-time alias scratch
// (overlappingOutputArgs) only redirects outputs that overlap INPUT arguments;
// two kernel outputs sharing storage are not covered.
//
// The check reads the built module: only its args say which values are stored
// or loaded (the rest stay in registers), and only its sections and launch
// phases say which ops run concurrently. Separate phase launches are ordered by
// the stream. A redirected output reaches its real storage only when the launch
// copies it back after the last phase, in argument order, so it is overwritten
// by no store of the kernel and by every redirected output copied back after it:
// two redirected outputs conflict only when the earlier slot is copied back last.
// A pair is exempt when both accesses are lane-local - per-element ops in the
// same ELEMENTWISE/IDENTITY section touching the same dense span the size of the
// section's domain - because element i then belongs to the same program and
// thread for both ops.
//
// Returns the first slot of every hazard-free piece after the first; empty when
// the range is hazard-free.
static std::vector<int> findStorageHazardCuts(NativeSlot* slots, int startSlot, int endSlot,
                                              const TritonIRModule& irModule,
                                              NDArray** externalInputs, int numExternalInputs,
                                              NDArray** outputSlots, int totalOutputSlots) {
  std::vector<int> cuts;
  if (endSlot <= startSlot) return cuts;

  auto resolve = [&](int slotIndex) -> NDArray* {
    if (slotIndex < 0 ? externalInputs == nullptr : outputSlots == nullptr) return nullptr;
    return resolveRangeArray(slotIndex, externalInputs, numExternalInputs,
                             outputSlots, totalOutputSlots);
  };

  struct StorageAccess {
    intptr_t lo = 0;
    intptr_t hi = 0;
    int slotIdx = 0;
    LongType elements = 0;
    size_t elemBytes = 0;
    bool dense = false;
    bool write = false;
    bool laneLocal = false;
    bool redirected = false;
    bool storeless = false;
    // A redirected output's argument index: its place in the copy-back order.
    int copyRank = -1;
  };

  // Device byte span an array can touch. Reads the buffer's own device
  // pointer: NDArray::specialBuffer() would migrate the array.
  auto storageSpan = [&](int slotIdx, StorageAccess& access) -> bool {
    NDArray* arr = resolve(slotIdx);
    if (arr == nullptr || !arr->hasValidShapeInfo() || arr->isEmpty()) return false;
    DataBuffer* buffer = arr->getDataBuffer();
    if (buffer == nullptr || buffer->special() == nullptr) return false;
    const size_t elemBytes = arr->sizeOfT();
    if (elemBytes == 0) return false;
    LongType minOffset = 0;
    LongType maxOffset = 0;
    LongType denseStride = 1;
    bool dense = true;
    for (int d = arr->rankOf() - 1; d >= 0; d--) {
      const LongType size = arr->sizeAt(d);
      if (size <= 1) continue;
      const LongType stride = arr->strideAt(d);
      const LongType reach = (size - 1) * stride;
      if (reach < 0) {
        minOffset += reach;
      } else {
        maxOffset += reach;
      }
      if (stride != denseStride) dense = false;
      denseStride *= size;
    }
    const intptr_t bytes = static_cast<intptr_t>(elemBytes);
    const intptr_t base = reinterpret_cast<intptr_t>(buffer->special()) +
                          static_cast<intptr_t>(arr->offset()) * bytes;
    access.lo = base + static_cast<intptr_t>(minOffset) * bytes;
    access.hi = base + static_cast<intptr_t>(maxOffset + 1) * bytes;
    access.slotIdx = slotIdx;
    access.elements = arr->lengthOf();
    access.elemBytes = elemBytes;
    access.dense = dense;
    return true;
  };

  // Output args the launch redirects through alias scratch, decided as
  // overlappingOutputArgs decides them: [base, base + length) of an output
  // overlaps that of an input arg.
  const size_t argCount = irModule.args.size();
  int unresolvedArgs = 0;
  std::vector<intptr_t> argLo(argCount, 0);
  std::vector<intptr_t> argHi(argCount, 0);
  for (size_t a = 0; a < argCount; a++) {
    NDArray* arr = resolve(irModule.args[a].slotIndex);
    if (arr == nullptr || !arr->hasValidShapeInfo()) {
      unresolvedArgs++;
      continue;
    }
    if (arr->isEmpty()) continue;
    DataBuffer* buffer = arr->getDataBuffer();
    if (buffer == nullptr || buffer->special() == nullptr) {
      unresolvedArgs++;
      continue;
    }
    const intptr_t bytes = static_cast<intptr_t>(arr->sizeOfT());
    argLo[a] = reinterpret_cast<intptr_t>(buffer->special()) +
               static_cast<intptr_t>(arr->offset()) * bytes;
    argHi[a] = argLo[a] + static_cast<intptr_t>(arr->lengthOf()) * bytes;
  }
  std::unordered_set<int> inputArgs;
  std::unordered_set<int> outputArgs;
  // Redirected output slot -> argument index, which orders the copy-backs.
  std::unordered_map<int, int> redirectedOutputs;
  for (size_t o = 0; o < argCount; o++) {
    const auto& arg = irModule.args[o];
    (arg.isOutput ? outputArgs : inputArgs).insert(arg.slotIndex);
    if (!arg.isOutput || argLo[o] == argHi[o]) continue;
    for (size_t i = 0; i < argCount; i++) {
      if (irModule.args[i].isOutput || argLo[i] == argHi[i]) continue;
      if (argLo[o] < argHi[i] && argLo[i] < argHi[o]) {
        redirectedOutputs.emplace(arg.slotIndex, static_cast<int>(o));
        break;
      }
    }
  }
  // A module without args: count every output as stored and every input as loaded.
  const bool argsKnown = argCount > 0;

  // Section and launch phase of every slot; -1 when the module does not say.
  const int slotCount = endSlot - startSlot + 1;
  const int sectionCount = static_cast<int>(irModule.sections.size());
  std::vector<int> sectionOfSlot(slotCount, -1);
  std::vector<LongType> sectionDomain(sectionCount, 0);
  for (int k = 0; k < sectionCount; k++) {
    const auto& section = irModule.sections[k];
    for (int s = std::max(section.startSlot, startSlot); s <= std::min(section.endSlot, endSlot); s++) {
      sectionOfSlot[s - startSlot] = k;
      for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
        const int output = slots[s].wiring.outputSlotIndices[o];
        NDArray* arr = output >= 0 ? resolve(output) : nullptr;
        if (arr != nullptr && arr->hasValidShapeInfo()) {
          sectionDomain[k] = std::max(sectionDomain[k], arr->lengthOf());
        }
      }
    }
  }
  std::vector<int> phaseOfSlot(slotCount, 0);
  if (irModule.useMultiPhaseLaunch && !irModule.launchPhases.empty()) {
    std::fill(phaseOfSlot.begin(), phaseOfSlot.end(), -1);
    for (int p = 0; p < static_cast<int>(irModule.launchPhases.size()); p++) {
      const auto& phase = irModule.launchPhases[p];
      for (int k = std::max(phase.startSection, 0); k <= std::min(phase.endSection, sectionCount - 1); k++) {
        const auto& section = irModule.sections[k];
        for (int s = std::max(section.startSlot, startSlot); s <= std::min(section.endSlot, endSlot); s++) {
          phaseOfSlot[s - startSlot] = p;
        }
      }
    }
  }

  auto isPerElementCategory = [](TritonOpCategory category) -> bool {
    switch (category) {
      case TritonOpCategory::BINARY_ELEMENTWISE:
      case TritonOpCategory::UNARY_ELEMENTWISE:
      case TritonOpCategory::COMPARISON:
      case TritonOpCategory::LOGICAL:
      case TritonOpCategory::TERNARY:
      case TritonOpCategory::IDENTITY:
      case TritonOpCategory::CAST:
        return true;
      default:
        return false;
    }
  };

  std::vector<std::vector<StorageAccess>> accessesOfSlot(slotCount);
  for (int s = startSlot; s <= endSlot; s++) {
    const NativeSlot& slot = slots[s];
    auto& accesses = accessesOfSlot[s - startSlot];
    const int sectionIndex = sectionOfSlot[s - startSlot];
    const bool perElementOp = sectionIndex >= 0 &&
        (irModule.sections[sectionIndex].type == KernelSectionType::ELEMENTWISE ||
         irModule.sections[sectionIndex].type == KernelSectionType::IDENTITY) &&
        isPerElementCategory(getOpCategoryFromName(slot.ident.opName));
    const LongType domain = sectionIndex >= 0 ? sectionDomain[sectionIndex] : 0;
    // Every input's span, loaded or not: a view's output aliases its input.
    std::vector<StorageAccess> inputSpans;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      const int source = slot.wiring.inputSourceIndices[i];
      StorageAccess access;
      if (!storageSpan(source, access)) continue;
      inputSpans.push_back(access);
      if (!argsKnown || inputArgs.count(source) > 0 || outputArgs.count(source) > 0) {
        accesses.push_back(access);
      }
    }
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      const int output = slot.wiring.outputSlotIndices[o];
      if (output < 0 || (argsKnown && outputArgs.count(output) == 0)) continue;
      StorageAccess access;
      if (!storageSpan(output, access)) continue;
      access.write = true;
      const auto redirect = redirectedOutputs.find(output);
      if (redirect != redirectedOutputs.end()) {
        access.redirected = true;
        access.copyRank = redirect->second;
      }
      // A view or identity whose output lies inside its own input stores nothing.
      if (slot.aliasesInput()) {
        for (const auto& input : inputSpans) {
          if (input.lo <= access.lo && access.hi <= input.hi) {
            access.storeless = true;
            break;
          }
        }
      }
      accesses.push_back(access);
    }
    for (auto& access : accesses) {
      access.laneLocal = perElementOp && access.dense && access.elements == domain;
    }
  }

  // Whether a store of the later slot conflicts with an earlier slot's access.
  auto conflicts = [&](int earlierSlot, const StorageAccess& earlier,
                       int laterSlot, const StorageAccess& later) -> bool {
    if (earlier.storeless || earlier.lo >= later.hi || later.lo >= earlier.hi) return false;
    const bool earlierRedirected = earlier.write && earlier.redirected;
    if (later.redirected) return earlierRedirected && earlier.copyRank > later.copyRank;
    if (earlierRedirected) return true;
    const int earlierPhase = phaseOfSlot[earlierSlot - startSlot];
    const int laterPhase = phaseOfSlot[laterSlot - startSlot];
    if (earlierPhase >= 0 && laterPhase >= 0 && earlierPhase < laterPhase) return false;
    const int section = sectionOfSlot[laterSlot - startSlot];
    return !(earlier.laneLocal && later.laneLocal && section >= 0 &&
             sectionOfSlot[earlierSlot - startSlot] == section &&
             earlier.lo == later.lo && earlier.hi == later.hi &&
             earlier.elemBytes == later.elemBytes && earlier.elements == later.elements);
  };

  // Slots [windowStart, b) hold no hazard among themselves.
  int windowStart = startSlot;
  for (int b = startSlot + 1; b <= endSlot; b++) {
    int conflictSlot = -1;
    const StorageAccess* conflictWrite = nullptr;
    const StorageAccess* conflictAccess = nullptr;
    for (const auto& write : accessesOfSlot[b - startSlot]) {
      if (!write.write || write.storeless) continue;
      // Only a later conflict than the one already found can move the cut.
      for (int a = b - 1; a >= windowStart && a > conflictSlot; a--) {
        for (const auto& access : accessesOfSlot[a - startSlot]) {
          if (conflicts(a, access, b, write)) {
            conflictSlot = a;
            conflictWrite = &write;
            conflictAccess = &access;
            break;
          }
        }
      }
    }
    if (conflictSlot < 0) continue;
    // Prefer the start of b's section so whole sections stay together.
    const int sectionIndex = sectionOfSlot[b - startSlot];
    const int sectionStart = sectionIndex >= 0 ? irModule.sections[sectionIndex].startSlot : b;
    const int cut = std::max(sectionStart, conflictSlot + 1);
    const char* accessKind = !conflictAccess->write ? "read"
                             : conflictAccess->redirected ? "redirected write" : "write";
    DSP_DIAG(COMPILE, "TritonGraphBackend: storage hazard in range [%d-%d]: slot %d (%s) %s "
             "slot %d [0x%llx-0x%llx) over slot %d (%s) %s of slot %d [0x%llx-0x%llx) "
             "(phases %d/%d); cutting [%d-%d] before slot %d",
             startSlot, endSlot, b, slots[b].ident.opName.c_str(),
             conflictWrite->redirected ? "copies back" : "writes", conflictWrite->slotIdx,
             static_cast<unsigned long long>(conflictWrite->lo),
             static_cast<unsigned long long>(conflictWrite->hi),
             conflictSlot, slots[conflictSlot].ident.opName.c_str(), accessKind,
             conflictAccess->slotIdx,
             static_cast<unsigned long long>(conflictAccess->lo),
             static_cast<unsigned long long>(conflictAccess->hi),
             phaseOfSlot[conflictSlot - startSlot], phaseOfSlot[b - startSlot],
             windowStart, cut - 1, cut);
    cuts.push_back(cut);
    windowStart = cut;
  }
  if (!cuts.empty() || unresolvedArgs > 0) {
    DSP_DIAG(COMPILE, "TritonGraphBackend: storage-hazard check [%d-%d]: %d cut(s), "
             "%d of %d arg span(s) unresolved",
             startSlot, endSlot, static_cast<int>(cuts.size()), unresolvedArgs,
             static_cast<int>(argCount));
  }
  return cuts;
}

TritonGraphBackend::CompiledKernel TritonGraphBackend::compileToGpuBinary(
    NativeSlot* slots, int startSlot, int endSlot,
    int totalSlots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    int* requestedOutputSlotIndices,
    int numRequestedOutputs) {
  CompiledKernel result;
  auto now = []() { return std::chrono::steady_clock::now(); };
  auto elapsedMs = [&](const std::chrono::steady_clock::time_point& t0) -> long long {
    return static_cast<long long>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now() - t0).count());
  };
  const auto tCompileStart = now();
  DSP_DIAG(COMPILE, "TritonGraphBackend: compileToGpuBinary START [%d-%d]", startSlot, endSlot);

  // Build Triton IR
  const auto tIrStart = now();
  TritonIRBuilder localBuilder;
  TritonIRModule irModule;
  try {
    irModule = localBuilder.buildModule(slots, startSlot, endSlot,
                                             totalSlots,
                                             externalInputs, numExternalInputs,
                                             outputSlots, totalOutputSlots,
                                             requestedOutputSlotIndices,
                                             numRequestedOutputs);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(COMPILE, "TritonGraphBackend: buildModule EXCEPTION for [%d-%d]: %s",
             startSlot, endSlot, e.what());
    irModule.valid = false;
  }
  const long long irBuildMs = elapsedMs(tIrStart);
  auto cleanupModule = [&irModule]() {
    if (irModule.mlirModule) {
      auto* mod = static_cast<mlir::ModuleOp*>(irModule.mlirModule);
      mod->erase();
      delete mod;
      irModule.mlirModule = nullptr;
    }
    // Free the MLIRContext that owns all MLIR memory for this compilation.
    // Each sub-segment creates a new MLIRContext (~10-100MB for large kernels);
    // failing to free it causes unbounded memory growth during multi-sub-segment
    // compilation of VLM-scale graphs (3840 ops → many sub-segments).
    if (irModule.mlirContext) {
      delete static_cast<mlir::MLIRContext*>(irModule.mlirContext);
      irModule.mlirContext = nullptr;
    }
  };

  if (!irModule.valid) {
    dspClearLastCudaError();  // Clear sticky CUDA errors from failed IR build
    // Build op list for the failed range
    std::string failedOps;
    for (int s = startSlot; s <= endSlot; s++) {
      if (!failedOps.empty()) failedOps += ",";
      failedOps += slots[s].ident.opName;
    }
    DSP_DIAG(COMPILE, "TritonGraphBackend: IR build FAILED for [%d-%d] after %lld ms "
             "(numExtInputs=%d, numOutputSlots=%d, ops: %s)",
             startSlot, endSlot, irBuildMs, numExternalInputs, totalOutputSlots, failedOps.c_str());
    cleanupModule();
    return result;
  }
  DSP_DIAG(COMPILE, "TritonGraphBackend: IR build OK [%d-%d] in %lld ms "
           "(args=%d, indirect=%d, cooperative=%d, multiPhase=%d(%d phases), grid=%ux%ux%u, block=%ux%ux%u)",
           startSlot, endSlot, irBuildMs,
           static_cast<int>(irModule.args.size()),
           irModule.useIndirectArgs ? 1 : 0, irModule.useCooperativeLaunch ? 1 : 0,
           irModule.useMultiPhaseLaunch ? 1 : 0,
           static_cast<int>(irModule.launchPhases.size()),
           irModule.gridX, irModule.gridY, irModule.gridZ,
           irModule.blockX, irModule.blockY, irModule.blockZ);

  // A range whose fused stores race shared storage is recompiled as pieces.
  result.storageHazardCuts = findStorageHazardCuts(slots, startSlot, endSlot, irModule,
                                                   externalInputs, numExternalInputs,
                                                   outputSlots, totalOutputSlots);
  if (!result.storageHazardCuts.empty()) {
    cleanupModule();
    return result;
  }

  // Early MLIR verification — skip the mlir::verify() call.
  // Triton 3.6's SymbolTable trait verifier produces false-positive errors for
  // tt.func inside builtin.module (the parent HAS the trait, but the verifier's
  // trait lookup sometimes fails depending on dialect registration order).
  // The final mlir::verify() in TritonTargetDispatch::compile() catches real
  // structural issues after the full compilation pipeline.
  {
    auto* mod = static_cast<mlir::ModuleOp*>(irModule.mlirModule);

    // Dump MLIR IR of first few compiled kernels for debugging
    static std::atomic<int> irDumpCount{0};
    if (irDumpCount.load(std::memory_order_relaxed) < 10) {
      std::string irDump;
      llvm::raw_string_ostream os(irDump);
      mod->print(os);
      char fname[512];
      int dumpIdx = irDumpCount.fetch_add(1, std::memory_order_relaxed);
      {
        std::string dumpDir = sd::Environment::getInstance().tritonDumpDir();
        if (dumpDir.empty()) dumpDir = getTempDir();
        if (!dumpDir.empty() && dumpDir.back() != '/' && dumpDir.back() != '\\') dumpDir += '/';
        snprintf(fname, sizeof(fname), "%striton_ir_dump_%03d_slots_%d_%d.mlir",
                 dumpDir.c_str(), dumpIdx, startSlot, endSlot);
      }
      FILE* f = fopen(fname, "w");
      if (f) {
        fprintf(f, "// Kernel: %s\n", irModule.kernelName.c_str());
        fprintf(f, "// Slots: [%d-%d]\n", startSlot, endSlot);
        fprintf(f, "// Args: %d (indirect=%d)\n",
                static_cast<int>(irModule.args.size()), irModule.useIndirectArgs ? 1 : 0);
        fprintf(f, "// Grid: %ux%ux%u Block: %ux%ux%u\n",
                irModule.gridX, irModule.gridY, irModule.gridZ,
                irModule.blockX, irModule.blockY, irModule.blockZ);
        fprintf(f, "// Args detail:\n");
        for (int a = 0; a < static_cast<int>(irModule.args.size()); a++) {
          auto& arg = irModule.args[a];
          fprintf(f, "//   [%d] slot=%d output=%d dtype=%d shape=[",
                  a, arg.slotIndex, arg.isOutput ? 1 : 0, static_cast<int>(arg.dtype));
          for (size_t d = 0; d < arg.shape.size(); d++) {
            if (d > 0) fprintf(f, ",");
            fprintf(f, "%lld", (long long)arg.shape[d]);
          }
          fprintf(f, "]\n");
        }
        fprintf(f, "\n%s", irDump.c_str());
        fclose(f);
        DSP_DIAG(COMPILE, "TritonGraphBackend: dumped MLIR IR to %s (%d bytes)",
                 fname, static_cast<int>(irDump.size()));
      }
      // irDumpCount already incremented via fetch_add above
    }
  }

  // ── Early cooperative launch capacity check ──
  // Reject BEFORE the expensive TTIR→PTX compilation (which can take 30+ minutes
  // for large fused kernels) if the required grid clearly exceeds what the GPU
  // can support for cooperative launch. We estimate blocks/SM from both thread
  // occupancy (maxThreadsPerSM / threadsPerBlock) and shared memory occupancy
  // (maxSharedPerSM / estimatedSharedMemBytes). The estimate is conservative
  // (may allow some cases that will fail post-compile) but catches the common
  // case of 400+ blocks on 128 SMs with large shared memory per block.
  if (dspIsCudaBuild() && irModule.useCooperativeLaunch) {
    unsigned long long requiredBlocks =
        static_cast<unsigned long long>(std::max(1u, irModule.gridX)) *
        static_cast<unsigned long long>(std::max(1u, irModule.gridY)) *
        static_cast<unsigned long long>(std::max(1u, irModule.gridZ));
    if (irModule.requiredGrid > 0) {
      requiredBlocks = std::max(requiredBlocks,
                                static_cast<unsigned long long>(std::max(1, irModule.requiredGrid)));
    }

    int currentDevice = tritonGetCurrentDevice();
    if (currentDevice >= 0) {
      int smCount = 0;
      int maxThreadsPerSM = 0;
      int maxSharedPerSM = 0;
      tritonDriverDeviceGetAttribute(&smCount,        TRITON_CU_DEV_ATTR_MULTIPROCESSOR_COUNT, currentDevice);
      tritonDriverDeviceGetAttribute(&maxThreadsPerSM, TRITON_CU_DEV_ATTR_MAX_THREADS_PER_MULTIPROCESSOR, currentDevice);
      tritonDriverDeviceGetAttribute(&maxSharedPerSM,  TRITON_CU_DEV_ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, currentDevice);

      // Compute blocks/SM upper bound from BOTH thread and shared memory occupancy.
      // The actual occupancy is min(thread limit, shared memory limit).
      int threadsPerBlock = std::max(1, irModule.numWarps) * 32;
      int blocksPerSmByThreads = (maxThreadsPerSM > 0 && threadsPerBlock > 0)
          ? (maxThreadsPerSM / threadsPerBlock)
          : 16;

      int blocksPerSmBySmem = 16;  // default if no estimate
      if (irModule.estimatedSharedMemBytes > 0 && maxSharedPerSM > 0) {
        blocksPerSmBySmem = maxSharedPerSM / irModule.estimatedSharedMemBytes;
      }

      int blocksPerSmEstimate = std::max(1, std::min(blocksPerSmByThreads, blocksPerSmBySmem));

      unsigned long long maxPossibleBlocks =
          static_cast<unsigned long long>(smCount) * blocksPerSmEstimate;
      if (smCount > 0 && requiredBlocks > maxPossibleBlocks) {
        DSP_DIAG(COMPILE, "TritonGraphBackend: EARLY REJECT cooperative launch for [%d-%d]: "
                 "requiredBlocks=%llu exceeds max=%llu "
                 "(smCount=%d, blocksPerSm<=%d [threads: %d/%d=%d, smem: %d/%d=%d]). "
                 "Skipping expensive compilation.",
                 startSlot, endSlot,
                 requiredBlocks, maxPossibleBlocks,
                 smCount, blocksPerSmEstimate,
                 maxThreadsPerSM, threadsPerBlock, blocksPerSmByThreads,
                 maxSharedPerSM, irModule.estimatedSharedMemBytes, blocksPerSmBySmem);
        cleanupModule();
        return result;
      }
      DSP_DIAG(COMPILE, "TritonGraphBackend: cooperative launch pre-check OK for [%d-%d]: "
               "requiredBlocks=%llu, maxPossible=%llu (smCount=%d, blocksPerSm<=%d)",
               startSlot, endSlot, requiredBlocks, maxPossibleBlocks,
               smCount, blocksPerSmEstimate);
    }
  }

  // Build compilation audit
  for (int i = startSlot; i <= endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    entry.wasCompiled = TritonIRBuilder::isTritonMappable(slots[i].ident.opName);
    if (!entry.wasCompiled) {
      entry.isNativeHandled = true;
      entry.reason = "unmappable op (not in Triton op table), handled via native ordered execution";
    }
    result.audit.push_back(entry);
  }

  // Capture TTIR text for deterministic cache-key generation.
  std::string ttirText;
  {
    auto* mod = static_cast<mlir::ModuleOp*>(irModule.mlirModule);
    llvm::raw_string_ostream os(ttirText);
    mod->print(os);
  }

  auto& env = sd::Environment::getInstance();
  int compileNumWarps = irModule.numWarps;
  int compileNumStages = irModule.numStages;
  if (env.tritonNumWarps() > 0) {
    compileNumWarps = std::max(1, std::min(env.tritonNumWarps(), 32));
  }
  if (env.tritonNumStages() > 0) {
    compileNumStages = std::max(1, std::min(env.tritonNumStages(), 16));
  }
  if (compileNumWarps != irModule.numWarps || compileNumStages != irModule.numStages) {
    DSP_DIAG(COMPILE, "TritonGraphBackend: compile option overrides for [%d-%d]: warps %d->%d, stages %d->%d",
             startSlot, endSlot,
             irModule.numWarps, compileNumWarps,
             irModule.numStages, compileNumStages);
  }

  const std::string cacheHash = computeDiskCacheHash(ttirText,
                                                      compileNumWarps, compileNumStages);

  TritonCompiledBinary binary = {nullptr, 0, TritonGpuTarget::UNKNOWN, "", compileNumWarps, 0};
  const std::string archOverride = env.tritonOverrideArch();
  auto loadBinaryFromBasePath = [&](const std::string& basePath,
                                    const char* sourceLabel,
                                    TritonCompiledBinary& out) -> bool {
    const std::string ptxPath = basePath + ".ptx";
    const std::string metaPath = basePath + ".meta";

    std::ifstream ptxFile(ptxPath, std::ios::binary);
    if (!ptxFile.good()) return false;

    std::string ptxText((std::istreambuf_iterator<char>(ptxFile)),
                        std::istreambuf_iterator<char>());
    if (ptxText.empty()) return false;
    if (ptxText.back() != '\0') ptxText.push_back('\0');

    int metaNumWarps = compileNumWarps;
    int metaSharedMem = 0;
    bool metaSharedMemPresent = false;
    int metaGlobalScratchBytes = 0;
    int metaGlobalScratchAlignment = 128;
    std::string metaKernelName;

    std::ifstream metaFile(metaPath);
    if (metaFile.good()) {
      std::string line;
      while (std::getline(metaFile, line)) {
        size_t eqPos = line.find('=');
        if (eqPos == std::string::npos) continue;
        const std::string key = line.substr(0, eqPos);
        const std::string value = line.substr(eqPos + 1);
        if (key == "numWarps") {
          parseIntValue(value, metaNumWarps);
        } else if (key == "sharedMemBytes") {
          parseIntValue(value, metaSharedMem);
          metaSharedMemPresent = true;
        } else if (key == "globalScratchBytes") {
          parseIntValue(value, metaGlobalScratchBytes);
        } else if (key == "globalScratchAlignment") {
          parseIntValue(value, metaGlobalScratchAlignment);
        } else if (key == "kernelName") {
          metaKernelName = value;
        }
      }
    }

    if (!metaKernelName.empty() && metaKernelName != irModule.kernelName) {
      return false;
    }

    // Only reject entries where sharedMemBytes metadata was missing entirely
    // (pre-metadata era). sharedMemBytes=0 is valid for element-wise kernels
    // that declare extern .shared (Triton convention) but don't use it.
    if (!metaSharedMemPresent && metaSharedMem == 0 && ptxUsesExternSharedMemory(ptxText)) {
      DSP_DIAG(JIT, "TritonGraphBackend: %s entry for [%d-%d] is stale "
             "(extern shared PTX with no sharedMemBytes metadata); ignoring",
             sourceLabel, startSlot, endSlot);
      return false;
    }

    out.data = new char[ptxText.size()];
    std::memcpy(out.data, ptxText.data(), ptxText.size());
    out.size = ptxText.size() - 1;  // Excludes null terminator
    out.target = TritonTargetDispatch::detectTarget();
    out.targetArch = TritonTargetDispatch::getTargetArch();
    if (!archOverride.empty()) {
      out.targetArch = archOverride;
    }
    out.numWarps = metaNumWarps;
    out.sharedMemBytes = metaSharedMem;
    out.globalScratchBytes = metaGlobalScratchBytes;
    out.globalScratchAlignment = metaGlobalScratchAlignment;
    DSP_DIAG(JIT, "TritonGraphBackend: %s HIT for sub-segment [%d-%d] (%zu bytes)",
             sourceLabel, startSlot, endSlot, out.size);
    return true;
  };

  auto dumpKernelArtifacts = [&](const TritonCompiledBinary& dumpBinary) {
    if (!env.tritonKernelDump() || dumpBinary.data == nullptr || dumpBinary.size == 0) return;
    const std::string dumpDir = configuredOrDefaultTritonDir(
        env.tritonDumpDir(), env.homeDirectory(), "triton_dump");
    if (!ensureDiskCacheDir(dumpDir)) return;

    const std::string basePath = dumpDir + "/ttir_" + cacheHash;
    {
      std::ofstream ttirOut(basePath + ".ttir", std::ios::trunc);
      if (ttirOut.good()) {
        ttirOut << ttirText;
      }
    }
    {
      std::ofstream ptxOut(basePath + ".ptx", std::ios::binary | std::ios::trunc);
      if (ptxOut.good()) {
        ptxOut.write(static_cast<const char*>(dumpBinary.data),
                     static_cast<std::streamsize>(dumpBinary.size));
      }
    }
    {
      std::ofstream metaOut(basePath + ".meta", std::ios::trunc);
      if (metaOut.good()) {
        metaOut << "targetArch=" << dumpBinary.targetArch << "\n";
        metaOut << "numWarps=" << dumpBinary.numWarps << "\n";
        metaOut << "sharedMemBytes=" << dumpBinary.sharedMemBytes << "\n";
        metaOut << "globalScratchBytes=" << dumpBinary.globalScratchBytes << "\n";
        metaOut << "globalScratchAlignment=" << dumpBinary.globalScratchAlignment << "\n";
        metaOut << "kernelName=" << irModule.kernelName << "\n";
        metaOut << "numStages=" << compileNumStages << "\n";
        metaOut << "numCTAs=" << std::max(1, env.tritonNumCTAs()) << "\n";
        metaOut << "maxNreg=" << std::max(0, env.tritonMaxNreg()) << "\n";
      }
    }
  };

  // ── Shared module cache: one loaded module per (device, content) ──
  // cacheHash is the Triton disk cache's content key: the same TTIR and compile
  // parameters on the same device produce the same module, so a resident one
  // is shared (no compile, no disk read) instead of loading a copy per segment.
  // Kernel-override and always-compile loads exist to bypass reuse: they are
  // never served to another kernel (installed under a private key).
  const bool shareModule = !env.tritonKernelOverride() && !env.tritonAlwaysCompile();
  // The module loads into the current device's context and is accounted to
  // that device; an unresolved device cannot be loaded or accounted.
  const int moduleDevice = tritonGetCurrentDevice();
  if (moduleDevice < 0 || moduleDevice >= kMaxTritonDevices) {
    dspClearLastCudaError();
    DSP_DIAG(COMPILE, "TritonGraphBackend: cannot resolve the current GPU device for [%d-%d] "
             "(device=%d); the module cannot be loaded or accounted",
             startSlot, endSlot, moduleDevice);
    cleanupModule();
    return result;
  }

  const unsigned int launchBlockY = std::max(1u, irModule.blockY);
  const unsigned int launchBlockZ = std::max(1u, irModule.blockZ);
  // Cooperative kernels need every block co-resident: reject the fused range
  // (adaptive splitting retries) when the device cannot hold the grid.
  auto cooperativeCapacityOk = [&](void* kernelFunc) -> bool {
    if (!dspIsCudaBuild() || binary.target != TritonGpuTarget::NVIDIA ||
        !irModule.useCooperativeLaunch) {
      return true;
    }
    const unsigned int requestedSharedMem =
        binary.sharedMemBytes > 0 ? static_cast<unsigned int>(binary.sharedMemBytes) : 0u;
    const unsigned int launchBlockX = static_cast<unsigned int>(std::max(1, binary.numWarps) * 32);
    unsigned long long requiredBlocks = static_cast<unsigned long long>(std::max(1u, irModule.gridX)) *
                                        static_cast<unsigned long long>(std::max(1u, irModule.gridY)) *
                                        static_cast<unsigned long long>(std::max(1u, irModule.gridZ));
    if (irModule.requiredGrid > 0) {
      requiredBlocks = std::max(requiredBlocks,
                                static_cast<unsigned long long>(std::max(1, irModule.requiredGrid)));
    }

    bool coopSupported = false;
    long long maxCoopBlocks = 0;
    int blocksPerSm = 0;
    int smCount = 0;
    const bool capacityKnown = queryCudaCooperativeLaunchCapacity(
        kernelFunc,
        launchBlockX, launchBlockY, launchBlockZ,
        requestedSharedMem,
        &coopSupported, &maxCoopBlocks, &blocksPerSm, &smCount);

    if (!capacityKnown) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: cooperative launch capacity check unavailable for [%d-%d]; "
               "continuing with runtime launch validation",
               startSlot, endSlot);
      return true;
    }
    if (!coopSupported) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: cooperative launch required for [%d-%d], "
               "but current CUDA device does not support cooperative launch",
               startSlot, endSlot);
      return false;
    }
    if (maxCoopBlocks <= 0 ||
        requiredBlocks > static_cast<unsigned long long>(maxCoopBlocks)) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: cooperative launch capacity exceeded for [%d-%d] "
               "(requiredBlocks=%llu, maxBlocks=%lld, smCount=%d, blocksPerSm=%d, "
               "grid=%ux%ux%u, block=%ux%ux%u, sharedMem=%u). "
               "Rejecting this fused range so adaptive splitting can retry.",
               startSlot, endSlot,
               static_cast<unsigned long long>(requiredBlocks), maxCoopBlocks,
               smCount, blocksPerSm,
               irModule.gridX, irModule.gridY, irModule.gridZ,
               launchBlockX, launchBlockY, launchBlockZ,
               requestedSharedMem);
      return false;
    }
    return true;
  };

  if (shareModule) {
    result.module = acquireSharedModule(moduleDevice, cacheHash);
  }
  if (result.module) {
    // Shared hit: the binary's launch metadata comes from the shared module
    // (identical for every holder of the key); nothing is compiled or read.
    binary.target = TritonTargetDispatch::detectTarget();
    binary.numWarps = result.module->numWarps;
    binary.sharedMemBytes = result.module->sharedMemBytes;
    binary.globalScratchBytes = result.module->globalScratchBytes;
    binary.globalScratchAlignment = result.module->globalScratchAlignment;
    DSP_DIAG(JIT, "TritonGraphBackend: shared module HIT for [%d-%d] on device %d (hash=%s, %zu bytes): "
             "no compile, no disk-cache read",
             startSlot, endSlot, moduleDevice, cacheHash.c_str(), result.module->moduleBytes);
    if (!cooperativeCapacityOk(result.kernelFunction())) {
      result.module.reset();
      cleanupModule();
      return result;
    }
  }

  if (!result.module) {
    // No resident module for this content on this device: kernel override,
    // then the Triton disk cache, then a real compile.
    const auto tBinaryStageStart = now();
    bool loadedFromOverride = false;
    if (env.tritonKernelOverride()) {
      const std::string overrideDir = configuredOrDefaultTritonDir(
          env.tritonOverrideDir(), env.homeDirectory(), "triton_override");
      const std::string basePath = overrideDir + "/ttir_" + cacheHash;
      loadedFromOverride = loadBinaryFromBasePath(basePath, "override", binary);
    }

    const bool alwaysCompile = env.tritonAlwaysCompile();
    bool loadedFromDiskCache = false;
    if (!loadedFromOverride && !alwaysCompile) {
      loadedFromDiskCache = loadBinaryFromDiskCache(startSlot, endSlot, cacheHash, irModule, binary);
    }

    if (!loadedFromOverride && !loadedFromDiskCache) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: TTIR->PTX compile START [%d-%d]", startSlot, endSlot);
      const auto tCompileStageStart = now();
      binary = TritonTargetDispatch::compile(irModule.mlirModule, compileNumWarps, compileNumStages);
      DSP_DIAG(COMPILE, "TritonGraphBackend: TTIR->PTX compile %s [%d-%d] in %lld ms "
               "(ptxBytes=%zu, warps=%d, smem=%d)",
               binary.data != nullptr ? "DONE" : "FAILED",
               startSlot, endSlot, elapsedMs(tCompileStageStart),
               binary.size, binary.numWarps, binary.sharedMemBytes);
      if (binary.data) {
        env.triton().recordModuleCompile();
        if (!alwaysCompile) {
          writeBinaryToDiskCache(startSlot, endSlot, cacheHash, irModule, binary);
        }
      }
    } else if (loadedFromOverride) {
      DSP_DIAG(JIT, "TritonGraphBackend: override load DONE [%d-%d] in %lld ms "
               "(ptxBytes=%zu, warps=%d, smem=%d)",
               startSlot, endSlot, elapsedMs(tBinaryStageStart),
               binary.size, binary.numWarps, binary.sharedMemBytes);
    } else {
      env.triton().recordModuleDiskLoad();
      DSP_DIAG(JIT, "TritonGraphBackend: PTX cache load DONE [%d-%d] in %lld ms "
               "(ptxBytes=%zu, warps=%d, smem=%d)",
               startSlot, endSlot, elapsedMs(tBinaryStageStart),
               binary.size, binary.numWarps, binary.sharedMemBytes);
    }

    dumpKernelArtifacts(binary);

    if (!binary.data) {
      dspClearLastCudaError();  // Clear sticky CUDA errors from failed compilation
      DSP_DIAG(COMPILE, "TritonGraphBackend: Triton compilation FAILED for segment [%d-%d] "
               "(totalElapsed=%lld ms)",
               startSlot, endSlot, elapsedMs(tCompileStart));
      cleanupModule();
      return result;
    }

    // Load binary into driver module
    void* loadedModule = TritonTargetDispatch::loadModule(binary);
    if (!loadedModule) {
      dspClearLastCudaError();  // Clear sticky CUDA errors from failed module load
      DSP_DIAG(COMPILE, "TritonGraphBackend: module load failed for segment [%d-%d]", startSlot, endSlot);
      delete[] static_cast<char*>(binary.data);
      cleanupModule();
      return result;
    }

    // Until installSharedModule takes it, the module is this function's own:
    // every rejection below unloads it directly (it was never accounted).
    auto rejectLoadedModule = [&]() {
      TritonTargetDispatch::unloadModule(loadedModule);
      delete[] static_cast<char*>(binary.data);
      cleanupModule();
    };

    // Get kernel function
    void* loadedFunction = TritonTargetDispatch::getKernelFunction(loadedModule, irModule.kernelName);
    if (!loadedFunction) {
      dspClearLastCudaError();  // Clear sticky CUDA errors
      DSP_DIAG(COMPILE, "TritonGraphBackend: kernel function '%s' not found in module", irModule.kernelName.c_str());
      rejectLoadedModule();
      return result;
    }

    if (dspIsCudaBuild() && binary.target == TritonGpuTarget::NVIDIA) {
      const unsigned int requestedSharedMem =
          binary.sharedMemBytes > 0 ? static_cast<unsigned int>(binary.sharedMemBytes) : 0u;
      if (!configureCudaKernelSharedMemory(loadedFunction, requestedSharedMem)) {
        DSP_DIAG(COMPILE, "TritonGraphBackend: shared memory setup failed for segment [%d-%d] "
                  "(requested=%u bytes)",
                  startSlot, endSlot, requestedSharedMem);
        rejectLoadedModule();
        return result;
      }
    }

    if (!cooperativeCapacityOk(loadedFunction)) {
      rejectLoadedModule();
      return result;
    }

    // Track the module ONCE per (device, content): installSharedModule accounts
    // its bytes (binary size as proxy) and keeps the reload metadata (key,
    // kernel name) on the shared module, so any holder can reload it from the
    // disk cache after an LRU eviction. A concurrent compile of the same
    // content that installed first is shared instead (this load is unloaded).
    result.module = installSharedModule(moduleDevice, cacheHash, irModule.kernelName, shareModule,
                                        loadedModule, loadedFunction, binary);
    if (!result.module) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: shared module install failed for segment [%d-%d] "
               "on device %d", startSlot, endSlot, moduleDevice);
      rejectLoadedModule();
      return result;
    }
  }

  // Set launch config
  result.gridX = irModule.gridX;
  result.gridY = irModule.gridY;
  result.gridZ = irModule.gridZ;
  // Triton 3.6.0's AllocateWarpGroups pass may change the warp count during compilation.
  // blockX MUST match the actual compiled warp count, not the pre-compilation IR builder value.
  result.blockX = binary.numWarps * 32;
  result.blockY = irModule.blockY;
  result.blockZ = irModule.blockZ;
  result.sharedMemBytes = binary.sharedMemBytes;
  result.globalScratchBytes = binary.globalScratchBytes > 0
      ? static_cast<unsigned int>(binary.globalScratchBytes) : 0u;
  result.globalScratchAlignment = binary.globalScratchAlignment > 0
      ? static_cast<unsigned int>(binary.globalScratchAlignment) : 128u;
  result.numWarps = binary.numWarps;
  result.argSlotMapping = irModule.args;
  result.useCooperativeLaunch = irModule.useCooperativeLaunch;
  result.useDynamicGrid = irModule.useDynamicGrid;
  result.useIndirectArgs = irModule.useIndirectArgs;
  result.useMultiPhaseLaunch = irModule.useMultiPhaseLaunch;
  result.launchPhases = irModule.launchPhases;

  // Clean up
  delete[] static_cast<char*>(binary.data);
  cleanupModule();
  DSP_DIAG(COMPILE, "TritonGraphBackend: compileToGpuBinary DONE [%d-%d] total=%lld ms",
           startSlot, endSlot, elapsedMs(tCompileStart));

  return result;
}

}  // namespace graph
}  // namespace sd

#endif // HAVE_TRITON
