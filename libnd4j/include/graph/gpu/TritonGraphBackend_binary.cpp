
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
#include <graph/gpu/TritonKernelExprLane.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/TritonTargetTraits.h>
#include <graph/gpu/DspCudaDispatch.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspConstants.h>
#include <graph/KernelArtifactLayouts.h>
#include <graph/KernelArtifactStore.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <system/Environment.h>
#include <system/common.h>
#include <helpers/logger.h>

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>

#include <llvm/Support/raw_ostream.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

using namespace triton_internal;

// Utility: report MLIR verification failure with error message
static void reportMLIRVerificationFailure(mlir::ModuleOp mod, int startSlot, int endSlot, const std::string& context = "") {
  std::string irDump;
  llvm::raw_string_ostream os(irDump);
  mod->print(os, mlir::OpPrintingFlags().enableDebugInfo());

  // Failure diagnostic: written whether or not a dump dir is configured (TritonDiskCacheLayout.h).
  std::string dumpDir = sd::graph::tritonDiagnosticDir();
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

TritonGraphBackend::CompiledKernel TritonGraphBackend::compileToGpuBinary(
    TritonIRModule& irModule, NativeSlot* slots, int startSlot, int endSlot, const GraphCompilationPolicy& policy) {
  CompiledKernel result;
  const bool runtimeCompilationAllowed = policy.runtimeCompilationAllowed;
  const std::string& bundleDir = policy.runtimeArtifactDirectory;
  const std::string& exportDir = policy.artifactOutputDirectory;
  auto now = []() { return std::chrono::steady_clock::now(); };
  auto elapsedMs = [&](const std::chrono::steady_clock::time_point& t0) -> long long {
    return static_cast<long long>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now() - t0).count());
  };
  const auto tCompileStart = now();
  DSP_DIAG(COMPILE, "TritonGraphBackend: compileToGpuBinary START [%d-%d] kernel=%s",
           startSlot, endSlot, irModule.kernelName.c_str());

  // The stage module is consumed: every return below releases its MLIR module
  // and the MLIRContext that owns all of its memory (~10-100MB for large
  // kernels; keeping them grows memory without bound across many stages).
  auto cleanupModule = [&irModule]() { releaseTritonIRModule(irModule); };

  const bool hasDirectPtx = !irModule.directPtx.empty();
  if (!irModule.valid || (!hasDirectPtx && irModule.mlirModule == nullptr)) {
    dspClearLastCudaError();
    std::string ops;
    for (int s = startSlot; s <= endSlot; s++) {
      if (!ops.empty()) ops += ",";
      ops += slots[s].ident.opName;
    }
    // ADR-0141: carry the emitter's specific reason so the caller can THROW
    // with a cause instead of silently routing native.
    result.failureReason = irModule.failureReason.empty()
        ? std::string("the emitted stage module is invalid and carries no reason")
        : irModule.failureReason;
    DSP_DIAG(COMPILE, "TritonGraphBackend: stage module INVALID for [%d-%d] (ops: %s, reason: %s)",
             startSlot, endSlot, ops.c_str(), result.failureReason.c_str());
    cleanupModule();
    return result;
  }
  DSP_DIAG(COMPILE, "TritonGraphBackend: stage module [%d-%d] "
           "(args=%d, indirect=%d, wideIndex=%d, grid=%ux%ux%u, block=%ux%ux%u)",
           startSlot, endSlot,
           static_cast<int>(irModule.args.size()),
           irModule.useIndirectArgs ? 1 : 0, irModule.useWideIndex ? 1 : 0,
           irModule.gridX, irModule.gridY, irModule.gridZ,
           irModule.blockX, irModule.blockY, irModule.blockZ);

  // Early MLIR verification — skip the mlir::verify() call.
  // Triton 3.6's SymbolTable trait verifier produces false-positive errors for
  // tt.func inside builtin.module (the parent HAS the trait, but the verifier's
  // trait lookup sometimes fails depending on dialect registration order).
  // The final mlir::verify() in TritonTargetDispatch::compile() catches real
  // structural issues after the full compilation pipeline.
  if (!hasDirectPtx) {
    auto* mod = static_cast<mlir::ModuleOp*>(irModule.mlirModule);

    // Dump MLIR IR of the first few compiled kernels -- only with a dump dir
    // configured (ND4J_TRITON_DUMP_DIR / nd4j.triton.dumpDir), like the TTGIR dump.
    static std::atomic<int> irDumpCount{0};
    const std::string configuredDumpDir = sd::Environment::getInstance().tritonDumpDir();
    if (!configuredDumpDir.empty() && irDumpCount.load(std::memory_order_relaxed) < 10) {
      std::string irDump;
      llvm::raw_string_ostream os(irDump);
      mod->print(os);
      char fname[512];
      int dumpIdx = irDumpCount.fetch_add(1, std::memory_order_relaxed);
      {
        std::string dumpDir = configuredDumpDir;
        if (dumpDir.back() != '/' && dumpDir.back() != '\\') dumpDir += '/';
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

  // Capture TTIR (or direct PTX) text for deterministic cache-key generation.
  std::string ttirText;
  if (hasDirectPtx) {
    ttirText = irModule.directPtx;
  } else {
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

  // The module loads into the current device's context and is accounted to
  // that device; an unresolved device cannot be loaded or accounted. It is also
  // the device whose lowering inputs the cache key and the compile read.
  const int moduleDevice = tritonGetCurrentDevice();
  if (moduleDevice < 0 || moduleDevice >= kMaxTritonDevices) {
    dspClearLastCudaError();
    DSP_DIAG(COMPILE, "TritonGraphBackend: cannot resolve the current GPU device for [%d-%d] "
             "(device=%d); the module cannot be loaded or accounted",
             startSlot, endSlot, moduleDevice);
    result.failureReason = "cannot resolve the current GPU device for module load/accounting";
    cleanupModule();
    return result;
  }

  const std::string cacheHash = computeDiskCacheHash(ttirText,
                                                      compileNumWarps, compileNumStages, moduleDevice);

  TritonCompiledBinary binary = {nullptr, 0, TritonGpuTarget::UNKNOWN, "", compileNumWarps, 0};

  // Every dump file is published atomically (KernelArtifactStore::atomicWrite): a dump directory may coincide
  // with the cache directory, and a concurrent cache read must see either the previous complete file or the new
  // one, never a torn mix.
  auto publishDumpFile = [](const std::string& path, const char* data, size_t size) {
    KernelArtifactStore::atomicWrite(path, data, size);
  };

  auto dumpKernelArtifacts = [&](const TritonCompiledBinary& dumpBinary) {
    if (!env.tritonKernelDump() || dumpBinary.data == nullptr || dumpBinary.size == 0) return;
    const std::string dumpDir = configuredOrDefaultTritonDir(
        env.tritonDumpDir(), env.homeDirectory(), "triton_dump");
    if (!KernelArtifactStore::ensureDir(dumpDir)) return;

    const std::string basePath = dumpDir + "/ttir_" + cacheHash;
    publishDumpFile(basePath + ".ttir", ttirText.data(), ttirText.size());
    publishDumpFile(basePath + ".ptx", static_cast<const char*>(dumpBinary.data), dumpBinary.size);
    std::ostringstream meta;
    meta << "targetArch=" << dumpBinary.targetArch << "\n";
    meta << "numWarps=" << dumpBinary.numWarps << "\n";
    meta << "sharedMemBytes=" << dumpBinary.sharedMemBytes << "\n";
    meta << "globalScratchBytes=" << dumpBinary.globalScratchBytes << "\n";
    meta << "globalScratchAlignment=" << dumpBinary.globalScratchAlignment << "\n";
    meta << "threadsPerWarp=" << dumpBinary.threadsPerWarp << "\n";
    meta << "kernelName=" << irModule.kernelName << "\n";
    meta << "numStages=" << compileNumStages << "\n";
    meta << "numCTAs=" << std::max(1, env.tritonNumCTAs()) << "\n";
    meta << "maxNreg=" << std::max(0, env.tritonMaxNreg()) << "\n";
    const std::string metaStr = meta.str();
    publishDumpFile(basePath + ".meta", metaStr.data(), metaStr.size());
  };

  // ── Shared module cache: one loaded module per (device, content) ──
  // cacheHash is the Triton disk cache's content key: the same TTIR and compile
  // parameters on the same device produce the same module, so a resident one
  // is shared (no compile, no disk read) instead of loading a copy per segment.
  // Kernel-override and always-compile loads exist to bypass reuse: they are
  // never served to another kernel (installed under a private key).
  const bool shareModule = !env.tritonKernelOverride() && !env.tritonAlwaysCompile();

  // Single-flight deduplication per (device, content key): when parallel compile workers
  // emit identical layer kernels concurrently (same cacheHash after slot-independent naming),
  // only the first worker compiles / loads from disk and calls cuModuleLoadDataEx; concurrent
  // workers wait for it to install the shared module and then take an instant shared hit.
  struct SingleFlightSlot {
    static std::mutex& mutex() {
      static std::mutex m;
      return m;
    }
    static std::condition_variable& cv() {
      static std::condition_variable c;
      return c;
    }
    static std::unordered_set<std::string>& inFlight() {
      static auto* s = new std::unordered_set<std::string>();
      return *s;
    }

    std::string key;
    bool owned = false;

    void release() {
      if (!owned) return;
      {
        std::lock_guard<std::mutex> lock(mutex());
        inFlight().erase(key);
      }
      owned = false;
      cv().notify_all();
    }
    ~SingleFlightSlot() { release(); }
  };

  SingleFlightSlot singleFlight;
  if (shareModule) {
    const std::string flightKey = std::to_string(moduleDevice) + ":" + cacheHash;
    for (;;) {
      result.module = acquireSharedModule(moduleDevice, cacheHash);
      if (result.module) break;
      std::unique_lock<std::mutex> lock(SingleFlightSlot::mutex());
      if (SingleFlightSlot::inFlight().count(flightKey) == 0) {
        SingleFlightSlot::inFlight().insert(flightKey);
        singleFlight.key = flightKey;
        singleFlight.owned = true;
        break;
      }
      SingleFlightSlot::cv().wait(lock, [&]() {
        return SingleFlightSlot::inFlight().count(flightKey) == 0;
      });
    }
    // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, triton): the shared module cache, keyed by device + content.
    kernelspec::witnessSharedModuleLookup(kernelspec::kEngineTriton, startSlot, endSlot, moduleDevice, cacheHash,
                                          result.module != nullptr);
  }
  if (result.module) {
    // Shared hit: the binary's launch metadata comes from the shared module
    // (identical for every holder of the key); nothing is compiled or read.
    binary.target = TritonTargetTraits::currentTarget();
    binary.numWarps = result.module->numWarps;
    binary.sharedMemBytes = result.module->sharedMemBytes;
    binary.globalScratchBytes = result.module->globalScratchBytes;
    binary.globalScratchAlignment = result.module->globalScratchAlignment;
    binary.threadsPerWarp = result.module->threadsPerWarp;
    if (!exportDir.empty()) {
      // Offline bundle generation publishes the binary behind the returned kernel even when another plan in
      // this process loaded it: the resident module's retained host copy is exactly those bytes.
      TritonCompiledBinary resident = {nullptr, 0, TritonGpuTarget::UNKNOWN, "", 0, 0};
      const bool exported = copySharedModuleBinary(result.module.get(), resident) &&
                            exportBinaryToDirectory(exportDir, cacheHash, irModule, resident);
      delete[] static_cast<char*>(resident.data);
      if (!exported) {
        result.module.reset();
        result.failureReason = "bundle export of resident Triton kernel " + cacheHash + " ('" +
                               irModule.kernelName + "') to " + exportDir + " failed";
        DSP_DIAG(COMPILE, "TritonGraphBackend: [%d-%d] %s", startSlot, endSlot, result.failureReason.c_str());
        cleanupModule();
        return result;
      }
    }
  }

  if (!result.module) {
    // No resident module for this content on this device: kernel override,
    // then the policy's bundle, then the Triton disk cache, then a real compile
    // (only when the policy allows runtime compilation).
    const auto tBinaryStageStart = now();
    std::string compilerDiagnostics;
    bool loadedFromOverride = false;
    if (env.tritonKernelOverride()) {
      loadedFromOverride = loadOverrideBinary(cacheHash, irModule.kernelName, compileNumWarps, binary);
    }

    const bool alwaysCompile = env.tritonAlwaysCompile();
    // A bundle is the policy's explicit artifact source, so always-compile (a
    // disk-cache bypass) does not skip it.
    bool loadedFromBundle = false;
    if (!loadedFromOverride && !bundleDir.empty()) {
      loadedFromBundle = loadBinaryFromBundle(bundleDir, cacheHash, irModule.kernelName, irModule.numWarps, binary);
    }
    bool loadedFromDiskCache = false;
    if (!loadedFromOverride && !loadedFromBundle && !alwaysCompile) {
      loadedFromDiskCache = loadBinaryFromDiskCache(cacheHash, irModule.kernelName, irModule.numWarps, binary);
    }

    // A real TTIR compile into `binary`, published to the disk cache unless
    // always-compile is set. Also the recovery path when the driver rejects a
    // disk-cache entry below.
    auto compileFresh = [&]() {
      if (!runtimeCompilationAllowed) {
        // Bundle-only: no code generation at run time. `binary` stays empty and
        // the caller reports the missing artifact.
        compilerDiagnostics = "runtime compilation is forbidden (bundle-only policy) and no kernel-override, "
                              "bundle or disk-cache artifact " + cacheHash + " is servable" +
                              (bundleDir.empty() ? std::string(" (the policy names no bundle directory)")
                                                 : " (bundle " + bundleDir + ")");
        DSP_DIAG(COMPILE, "TritonGraphBackend: [%d-%d] %s", startSlot, endSlot, compilerDiagnostics.c_str());
        return;
      }
      DSP_DIAG(COMPILE, "TritonGraphBackend: %s compile START [%d-%d]",
               hasDirectPtx ? "direct-PTX" : "TTIR->PTX", startSlot, endSlot);
      const auto tCompileStageStart = now();
      if (hasDirectPtx) {
        const size_t ptxBytes = irModule.directPtx.size();
        auto* buf = new char[ptxBytes + 1];
        std::memcpy(buf, irModule.directPtx.data(), ptxBytes);
        buf[ptxBytes] = '\0';
        binary.data = buf;
        binary.size = ptxBytes + 1;
        binary.target = TritonTargetTraits::currentTarget();
        binary.targetArch = TritonTargetTraits::currentArch();
        binary.numWarps = irModule.numWarps;
        binary.sharedMemBytes = static_cast<int>(irModule.sharedMemBytes);
        binary.globalScratchBytes = 0;
        binary.globalScratchAlignment = 128;
        binary.threadsPerWarp = 32;
      } else {
        mlir::ScopedDiagnosticHandler capture(static_cast<mlir::MLIRContext*>(irModule.mlirContext),
            [&](mlir::Diagnostic& diagnostic) {
              llvm::raw_string_ostream os(compilerDiagnostics);
              diagnostic.print(os);
              os << '\n';
              return mlir::failure();  // Preserve delivery to the existing diagnostic handlers.
            });
        binary = TritonTargetDispatch::compile(irModule.mlirModule, compileNumWarps, compileNumStages, moduleDevice);
      }
      DSP_DIAG(COMPILE, "TritonGraphBackend: TTIR->PTX compile %s [%d-%d] in %lld ms "
               "(ptxBytes=%zu, warps=%d, smem=%d)",
               binary.data != nullptr ? "DONE" : "FAILED",
               startSlot, endSlot, elapsedMs(tCompileStageStart),
               binary.size, binary.numWarps, binary.sharedMemBytes);
      if (binary.data) {
        env.triton().recordModuleCompile();
        if (!alwaysCompile) {
          writeBinaryToDiskCache(cacheHash, irModule, binary);
        }
      }
    };

    if (!loadedFromOverride && !loadedFromBundle && !loadedFromDiskCache) {
      compileFresh();
    } else if (loadedFromBundle) {
      env.triton().recordModuleDiskLoad();
      DSP_DIAG(JIT, "TritonGraphBackend: bundle load DONE [%d-%d] in %lld ms "
               "(ptxBytes=%zu, warps=%d, smem=%d, bundle=%s)",
               startSlot, endSlot, elapsedMs(tBinaryStageStart),
               binary.size, binary.numWarps, binary.sharedMemBytes, bundleDir.c_str());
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
      result.failureReason = "Triton target compilation produced no GPU binary for kernel '" +
                             irModule.kernelName + "' (target=" +
                             std::to_string(static_cast<int>(binary.target)) + ")";
      if (!compilerDiagnostics.empty()) result.failureReason += ": " + compilerDiagnostics;
      cleanupModule();
      return result;
    }

    // Load binary into driver module
    void* loadedModule = TritonTargetDispatch::loadModule(binary, moduleDevice);
    if (!loadedModule && (loadedFromDiskCache || loadedFromBundle)) {
      // The entry passed every store gate but this driver cannot load it
      // (a newer PTX ISA than the installed driver JITs, a truncated or foreign
      // payload). A disk-cache entry would fail every later process the same
      // way, so it is evicted; a bundle is immutable and is never touched. The
      // kernel is recompiled from its TTIR once (refused under bundle-only).
      dspClearLastCudaError();
      DSP_DIAG(COMPILE, "TritonGraphBackend: driver rejected %s entry %s for [%d-%d]; %s",
               loadedFromBundle ? "bundle" : "disk-cache", cacheHash.c_str(), startSlot, endSlot,
               loadedFromBundle ? "recompiling" : "evicting it and recompiling");
      if (loadedFromDiskCache) KernelArtifactStore::evict(tritonKernelArtifactLayout(), cacheHash);
      loadedFromBundle = false;
      delete[] static_cast<char*>(binary.data);
      binary.data = nullptr;
      binary.size = 0;
      loadedFromDiskCache = false;
      compilerDiagnostics.clear();
      compileFresh();
      if (!binary.data) {
        dspClearLastCudaError();
        result.failureReason = "GPU driver rejected the cached/bundled Triton binary for kernel '" +
                               irModule.kernelName + "' and the recompile produced no binary";
        if (!compilerDiagnostics.empty()) result.failureReason += ": " + compilerDiagnostics;
        cleanupModule();
        return result;
      }
      dumpKernelArtifacts(binary);
      loadedModule = TritonTargetDispatch::loadModule(binary, moduleDevice);
    }
    if (!loadedModule) {
      dspClearLastCudaError();  // Clear sticky CUDA errors from failed module load
      DSP_DIAG(COMPILE, "TritonGraphBackend: module load failed for segment [%d-%d]", startSlot, endSlot);
      result.failureReason = "GPU driver module load failed for the compiled Triton binary";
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
      result.failureReason = "kernel function '" + irModule.kernelName + "' not found in the loaded module";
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
        {
          char reasonBuf[160];
          snprintf(reasonBuf, sizeof(reasonBuf),
                   "CUDA dynamic shared memory configuration failed (requested=%u bytes)", requestedSharedMem);
          result.failureReason = reasonBuf;
        }
        rejectLoadedModule();
        return result;
      }
    }

    // Offline bundle generation publishes the exact binary the driver accepted,
    // whichever source served it; a failed write fails the compile.
    if (!exportDir.empty() && !exportBinaryToDirectory(exportDir, cacheHash, irModule, binary)) {
      result.failureReason = "bundle export of Triton kernel " + cacheHash + " ('" + irModule.kernelName +
                             "') to " + exportDir + " failed";
      DSP_DIAG(COMPILE, "TritonGraphBackend: [%d-%d] %s", startSlot, endSlot, result.failureReason.c_str());
      rejectLoadedModule();
      return result;
    }

    // Track the module ONCE per (device, content): installSharedModule accounts
    // its bytes (binary size as proxy) and keeps the reload metadata (key,
    // kernel name, host binary copy) on the shared module, so any holder can
    // reload it after an LRU eviction. A concurrent compile of the same
    // content that installed first is shared instead (this load is unloaded).
    result.module = installSharedModule(moduleDevice, cacheHash, irModule.kernelName, shareModule,
                                        loadedModule, loadedFunction, binary);
    if (!result.module) {
      DSP_DIAG(COMPILE, "TritonGraphBackend: shared module install failed for segment [%d-%d] "
               "on device %d", startSlot, endSlot, moduleDevice);
      result.failureReason = "shared module install/residency accounting failed";
      rejectLoadedModule();
      return result;
    }
    singleFlight.release();
  }

  // Set launch config
  result.gridX = irModule.gridX;
  result.gridY = irModule.gridY;
  result.gridZ = irModule.gridZ;
  // Triton 3.6.0's AllocateWarpGroups pass may change the warp count during compilation.
  // blockX MUST match the actual compiled warp count, not the pre-compilation IR builder value,
  // times the subgroup width the kernel was lowered for (64 on AMD CDNA, the annotated size on Intel).
  result.blockX = binary.numWarps * binary.threadsPerWarp;
  result.blockY = irModule.blockY;
  result.blockZ = irModule.blockZ;
  result.sharedMemBytes = binary.sharedMemBytes;
  result.globalScratchBytes = binary.globalScratchBytes > 0
      ? static_cast<unsigned int>(binary.globalScratchBytes) : 0u;
  result.globalScratchAlignment = binary.globalScratchAlignment > 0
      ? static_cast<unsigned int>(binary.globalScratchAlignment) : 128u;
  result.numWarps = binary.numWarps;
  result.argSlotMapping = irModule.args;
  result.useDynamicGrid = irModule.useDynamicGrid;
  result.useIndirectArgs = irModule.useIndirectArgs;
  result.useWideIndex = irModule.useWideIndex;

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
