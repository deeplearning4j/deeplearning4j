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


#include <graph/gpu/NvrtcGraphBackend.h>
#include <graph/DspDiagnostics.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/gpu/NvrtcEagerMath.h>
#include <graph/gpu/OpCategoryTable.h>
#include <helpers/DebugHelper.h>
#include <system/common.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <climits>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

// ---- Singleton ----

NvrtcGraphBackend& NvrtcGraphBackend::getInstance() {
  static NvrtcGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new NvrtcGraphBackend();
  });
  return *instance;
}

NvrtcGraphBackend::NvrtcGraphBackend() = default;

NvrtcGraphBackend::~NvrtcGraphBackend() {
  invalidateCache();
}

// ---- Availability ----

// NVRTC is linked into every CUDA build, so its presence proves nothing about
// this lane. The lane works only when the driver loads the CUBIN compileSegment
// emits (a PTX-translating driver such as ZLUDA does not load SASS). Probe once
// per device with the production compile options: compile, load, and resolve a
// trivial kernel. No launch and no synchronization; the probe module is never
// unloaded (cuModuleUnload synchronizes) and is released with the context.
bool NvrtcGraphBackend::isAvailable() const {
  static std::mutex probeMtx;
  static std::unordered_map<int, bool> probedDevices;

  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    cudaGetLastError();
    DSP_DIAG(BACKEND, "NvrtcGraphBackend: unavailable: no current CUDA device");
    return false;
  }

  std::lock_guard<std::mutex> lock(probeMtx);
  auto it = probedDevices.find(device);
  if (it != probedDevices.end()) return it->second;

  // Module loading is not legal inside a capture region. Resolution precedes
  // capture, so an unprobed device here is reported unavailable without
  // recording a verdict; the next resolution outside capture probes it.
  if (DebugHelper::inGraphCapture(nullptr)) {
    DSP_DIAG(BACKEND, "NvrtcGraphBackend: device %d not probed: resolution inside graph capture",
             device);
    return false;
  }

  std::string reason;
  auto probe = [&]() -> bool {
    // Binds the primary context on threads that have not entered the runtime.
    if (cudaSetDevice(device) != cudaSuccess) {
      cudaGetLastError();
      reason = "cudaSetDevice failed";
      return false;
    }
    const std::string computeArch = getComputeArch();
    if (computeArch.empty()) {
      reason = "compute capability query failed";
      return false;
    }
    static const char* kProbeSource =
        "extern \"C\" __global__ void nvrtc_probe(float* p) { p[0] = 0.0f; }\n";
    nvrtcProgram prog;
    nvrtcResult res = nvrtcCreateProgram(&prog, kProbeSource, "nvrtc_probe.cu", 0, nullptr, nullptr);
    if (res != NVRTC_SUCCESS) {
      reason = std::string("nvrtcCreateProgram: ") + nvrtcGetErrorString(res);
      return false;
    }
    const std::string arch = "--gpu-architecture=" + computeArch;
    std::vector<const char*> opts = {arch.c_str()};
    nvrtc_eager::appendIeeeCompileOptions(opts);
    res = nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    size_t cubinSize = 0;
    if (res == NVRTC_SUCCESS) res = nvrtcGetCUBINSize(prog, &cubinSize);
    std::vector<char> cubin;
    if (res == NVRTC_SUCCESS && cubinSize > 0) {
      cubin.resize(cubinSize);
      res = nvrtcGetCUBIN(prog, cubin.data());
    }
    nvrtcDestroyProgram(&prog);
    if (res != NVRTC_SUCCESS) {
      reason = "compile for " + computeArch + ": " + nvrtcGetErrorString(res);
      return false;
    }
    if (cubin.empty()) {
      reason = "NVRTC produced no CUBIN for " + computeArch;
      return false;
    }
    void* module = GpuKernelLauncher::loadPtxModule(cubin.data(), cubin.size());
    if (module == nullptr) {
      reason = "the driver rejected the " + computeArch + " CUBIN";
      return false;
    }
    if (GpuKernelLauncher::getKernelFunc(module, "nvrtc_probe") == nullptr) {
      reason = "probe kernel not resolvable in the loaded " + computeArch + " module";
      return false;
    }
    return true;
  };

  const bool usable = probe();
  probedDevices[device] = usable;
  if (usable) {
    DSP_DIAG(BACKEND, "NvrtcGraphBackend: device %d available", device);
  } else {
    DSP_DIAG(BACKEND, "NvrtcGraphBackend: device %d unavailable: %s", device, reason.c_str());
  }
  return usable;
}

bool NvrtcGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_NVRTC_JIT ||
         request.executionMode == GraphExecutionMode::GEM_AUTO;
}

int NvrtcGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_NVRTC_JIT ? 1000 : 600;
}

// ---- Compute arch ----

// Empty when the current device's compute capability cannot be queried.
std::string NvrtcGraphBackend::getComputeArch() {
  int device = 0;
  int major = 0;
  int minor = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    cudaGetLastError();
    return "";
  }
  // Use sm_XX (not compute_XX) so NVRTC generates CUBIN directly.
  // This avoids PTX version mismatch between toolkit and driver
  // (e.g., NVRTC 12.9 emits PTX 8.8 but driver 570.x only JITs PTX ≤8.7).
  return "sm_" + std::to_string(major * 10 + minor);
}

// ---- CUDA C expression generation (category-based dispatch) ----

// Binary/unary lowering lives in NvrtcEagerMath.h so the generated code
// computes the eager sd_* math (clamped exp, epsilon log, IEEE divide, eager
// NaN ordering for min/max/clamps, bit-exact tArg literals) and an unmappable
// op returns "" (loud decline, never a silent substitute).
static std::string generateBinaryExpr(const std::string& opName,
                                       const std::string& a, const std::string& b) {
  return nvrtc_eager::binaryExpr("NvrtcGraphBackend", opName, a, b);
}

static std::string generateUnaryExpr(const std::string& opName, const std::string& val,
                                      const NativeSlot& slot) {
  return nvrtc_eager::unaryExpr("NvrtcGraphBackend", opName, val, slot);
}

static std::string generateComparisonExpr(const std::string& opName,
                                           const std::string& a, const std::string& b) {
  // Exact declared names only. "Equals"/"NotEquals" are DECLARE_SYNs of the
  // eq_scalar/neq_scalar BOOLEAN_OPs (one reduced condition), not of the
  // per-element equals/not_equals, so they never select this lowering.
  if (opName == "greater")
    return "(" + a + " > " + b + " ? 1.0f : 0.0f)";
  if (opName == "greater_equal")
    return "(" + a + " >= " + b + " ? 1.0f : 0.0f)";
  if (opName == "less")
    return "(" + a + " < " + b + " ? 1.0f : 0.0f)";
  if (opName == "less_equal")
    return "(" + a + " <= " + b + " ? 1.0f : 0.0f)";
  if (opName == "equals")
    return "(" + a + " == " + b + " ? 1.0f : 0.0f)";
  if (opName == "not_equals")
    return "(" + a + " != " + b + " ? 1.0f : 0.0f)";
  // Unmappable comparison op: empty string = loud source-gen failure.
  DSP_DIAG(COMPILE,
           "NvrtcGraphBackend: no comparison lowering for op '%s' — failing "
           "source generation (backend must not silently substitute)",
           opName.c_str());
  return "";
}

static std::string generateLogicalExpr(const std::string& opName,
                                        const std::string& a, const std::string& b) {
  // Exact declared names only (Java BooleanAnd/Or/Xor/Not and LogicalNot all
  // report the boolean_* opName).
  if (opName == "boolean_and")
    return "((" + a + " != 0.0f && " + b + " != 0.0f) ? 1.0f : 0.0f)";
  if (opName == "boolean_or")
    return "((" + a + " != 0.0f || " + b + " != 0.0f) ? 1.0f : 0.0f)";
  if (opName == "boolean_not")
    return "(" + a + " == 0.0f ? 1.0f : 0.0f)";
  if (opName == "boolean_xor")
    return "(((" + a + " != 0.0f) != (" + b + " != 0.0f)) ? 1.0f : 0.0f)";
  // Unmappable logical op: empty string = loud source-gen failure.
  DSP_DIAG(COMPILE,
           "NvrtcGraphBackend: no logical lowering for op '%s' — failing "
           "source generation (backend must not silently substitute)",
           opName.c_str());
  return "";
}

static std::string generateTernaryExpr(const std::string& opName,
                                        const std::string& cond,
                                        const std::string& trueVal,
                                        const std::string& falseVal) {
  return "(" + cond + " != 0.0f ? " + trueVal + " : " + falseVal + ")";
}

/**
 * Dispatch to the appropriate expression generator based on op category.
 */
static std::string opToCudaExpr(TritonOpCategory cat, const std::string& opName,
                                 const std::string& primary,
                                 const std::string& secondary,
                                 const std::string& tertiary,
                                 const NativeSlot& slot) {
  switch (cat) {
    case TritonOpCategory::BINARY_ELEMENTWISE:
      return generateBinaryExpr(opName, primary, secondary);
    case TritonOpCategory::UNARY_ELEMENTWISE:
      return generateUnaryExpr(opName, primary, slot);
    case TritonOpCategory::COMPARISON:
      return generateComparisonExpr(opName, primary, secondary);
    case TritonOpCategory::LOGICAL:
      return generateLogicalExpr(opName, primary, secondary);
    case TritonOpCategory::TERNARY:
      return generateTernaryExpr(opName, primary, secondary, tertiary);
    case TritonOpCategory::CAST:
    case TritonOpCategory::IDENTITY:
      return primary;  // pass-through
    default:
      DSP_DIAG(COMPILE,
               "NvrtcGraphBackend: no expression lowering for category %d (op '%s')",
               static_cast<int>(cat), opName.c_str());
      return "";  // loud decline — resolver retries the next backend
  }
}

// ---- Segment fusibility ----

bool NvrtcGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  if (!jitCanFuseSegment(slots, start, end)) return false;
  // Admission also proves every op has an eager-exact lowering, so an op the
  // generator cannot express runs native instead of failing the compile
  // after the segment was admitted.
  for (int si = start; si <= end; ++si) {
    const auto& slot = slots[si];
    const auto cat = jitOpCategory(slot);
    if (opToCudaExpr(cat, slot.ident.opName, "a", "b", "c", slot).empty()) {
      DSP_DIAG(JIT,
               "NvrtcGraphBackend::canFuseSegment: op '%s' at slot %d has no eager-exact "
               "NVRTC lowering — segment [%d-%d] not admitted",
               slot.ident.opName.c_str(), si, start, end);
      return false;
    }
  }
  return true;
}

// ---- CUDA C source generation ----

std::string NvrtcGraphBackend::generateCudaSource(
    NativeSlot* slots, int startSlot, int endSlot,
    const JitSegmentPlan& plan,
    JitCompiledKernel& result) {
  // Inputs (external arrays or outputs of earlier segments) and written
  // outputs are kernel parameters in the plan's order; every other value is
  // a per-element register (t<slot>). The kernel follows the shared JIT ABI:
  // a 64-bit grid-stride loop over the iteration domain, with each operand
  // addressed through its own strides (0 on broadcast dimensions), so
  // broadcast operands and strided views are read and written correctly.
  // No __restrict__: an output may legally alias an identically laid out
  // input (in-place), which jitBuildLaunchLayout admits.
  result.argMap.clear();
  jitAppendArgMap(plan, result);
  const int numIn = static_cast<int>(plan.inputBindings.size());
  const int numOut = static_cast<int>(plan.outputSlotIndices.size());
  const int numArgs = numIn + numOut;

  std::unordered_map<int, std::string> values;  // binding / output slot -> expression
  for (int p = 0; p < numIn; ++p) values[plan.inputBindings[p]] = "x" + std::to_string(p);

  std::ostringstream src;
  src << nvrtc_eager::prelude();
  src << "struct JitDims { long long v[" << JIT_MAX_RANK << "]; };\n";
  src << "extern \"C\" __global__ void nvrtc_fused_kernel(\n";
  for (int p = 0; p < numIn; ++p) src << "    const float* in" << p << ",\n";
  for (int o = 0; o < numOut; ++o) src << "    float* out" << o << ",\n";
  src << "    const long long n,\n";
  src << "    const int rank,\n";
  src << "    const int flat,\n";
  src << "    const JitDims shape";
  for (int j = 0; j < numArgs; ++j) src << ",\n    const JitDims st" << j;
  src << ") {\n";
  src << "  const long long step = (long long)blockDim.x * (long long)gridDim.x;\n";
  src << "  for (long long i = (long long)blockIdx.x * (long long)blockDim.x + threadIdx.x;"
         " i < n; i += step) {\n";
  for (int j = 0; j < numArgs; ++j) src << "    long long o" << j << " = 0;\n";
  src << "    if (flat) {\n";
  for (int j = 0; j < numArgs; ++j) src << "      o" << j << " = i;\n";
  src << "    } else {\n";
  src << "      long long rem = i;\n";
  src << "      for (int k = 0; k < rank; ++k) {\n";
  src << "        const long long e = shape.v[k];\n";
  src << "        const long long c = rem % e;\n";
  src << "        rem /= e;\n";
  for (int j = 0; j < numArgs; ++j) src << "        o" << j << " += c * st" << j << ".v[k];\n";
  src << "      }\n";
  src << "    }\n";
  for (int p = 0; p < numIn; ++p) {
    src << "    const float x" << p << " = in" << p << "[o" << p << "];\n";
  }

  for (int si = startSlot; si <= endSlot; si++) {
    auto& slot = slots[si];
    const auto cat = jitOpCategory(slot);
    const int readCount = jitSlotReadCount(slot);
    std::string operands[3] = {"0.0f", "0.0f", "0.0f"};
    for (int i = 0; i < readCount && i < 3; ++i) {
      const int srcIdx = slot.wiring.inputSourceIndices[i];
      auto it = values.find(srcIdx);
      if (it == values.end()) {
        DSP_DIAG(COMPILE,
                 "NvrtcGraphBackend: slot %d ('%s') operand %d (binding %d) is not bound "
                 "in segment [%d-%d]; declining",
                 si, slot.ident.opName.c_str(), i, srcIdx, startSlot, endSlot);
        return "";
      }
      operands[i] = it->second;
    }
    const std::string expr =
        opToCudaExpr(cat, slot.ident.opName, operands[0], operands[1], operands[2], slot);
    if (expr.empty()) {
      DSP_DIAG(COMPILE,
               "NvrtcGraphBackend: source generation failed at slot %d — no lowering for "
               "op '%s' (category %d); backend declines rather than compiling wrong math",
               si, slot.ident.opName.c_str(), static_cast<int>(cat));
      return "";
    }
    const std::string var = "t" + std::to_string(si);
    src << "    const float " << var << " = " << expr << ";\n";
    values[slot.wiring.outputSlotIndices[0]] = var;
  }

  for (int o = 0; o < numOut; ++o) {
    auto it = values.find(plan.outputSlotIndices[o]);
    if (it == values.end()) {
      DSP_DIAG(COMPILE, "NvrtcGraphBackend: planned output slot %d has no value; declining",
               plan.outputSlotIndices[o]);
      return "";
    }
    src << "    out" << o << "[o" << (numIn + o) << "] = " << it->second << ";\n";
  }
  src << "  }\n";
  src << "}\n";

  // pointers + n + rank + flat + shape + one stride table per pointer
  result.numArgs = 2 * numArgs + 4;
  return src.str();
}

// ---- Compilation ----

bool NvrtcGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        LongType shapeKey,
                                        int totalSlots,
                                        int* requestedOutputSlotIndices,
                                        int numRequestedOutputs) {
  // Admission precedes cache hits, code generation, and module loading.
  std::string dtypeReason;
  if (!jitValidateFloatTensorBindings(slots, seg.def.startSlot, seg.def.endSlot,
                                     externalInputs, numExternalInputs,
                                     outputSlots, totalOutputSlots, dtypeReason)) {
    CompilationAuditEntry entry;
    entry.slotIndex = seg.def.startSlot;
    entry.wasCompiled = false;
    entry.reason = dtypeReason;
    lastCompilationAudit_ = {entry};
    DSP_DIAG(COMPILE, "NvrtcGraphBackend: %s", dtypeReason.c_str());
    return false;
  }

  auto decline = [&](const std::string& reason) {
    CompilationAuditEntry entry;
    entry.slotIndex = seg.def.startSlot;
    entry.wasCompiled = false;
    entry.reason = reason;
    lastCompilationAudit_ = {entry};
    DSP_DIAG(COMPILE, "NvrtcGraphBackend: segment [%d-%d] declined: %s",
             seg.def.startSlot, seg.def.endSlot, reason.c_str());
    return false;
  };

  // Bindings and every output the rest of the plan (or the caller) reads.
  JitSegmentPlan plan;
  std::string planReason;
  if (!jitPlanSegment(slots, seg.def.startSlot, seg.def.endSlot, totalSlots,
                      requestedOutputSlotIndices, numRequestedOutputs, plan, planReason)) {
    return decline(planReason);
  }
  JitCompiledKernel compiled;
  jitAppendArgMap(plan, compiled);
  if (jitKernelParamBytes(compiled.argMap.size()) > JIT_MAX_KERNEL_PARAM_BYTES) {
    return decline("kernel needs " + std::to_string(jitKernelParamBytes(compiled.argMap.size())) +
                   " parameter bytes for " + std::to_string(compiled.argMap.size()) +
                   " tensors; limit is " + std::to_string(JIT_MAX_KERNEL_PARAM_BYTES));
  }
  // The concrete arrays must fit the elementwise layout contract (broadcast,
  // rank, aliasing); execute re-derives the layout from the live arrays.
  {
    JitLaunchLayout layout;
    std::string layoutReason;
    if (!jitBuildLaunchLayout(slots, seg.def.startSlot, seg.def.endSlot, compiled.argMap,
                              externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                              layout, layoutReason)) {
      return decline(layoutReason);
    }
  }

  // ── Device management (mirrors TritonGraphBackend::compileSegment) ─────────
  // Determine the target compile device.  On async precompile threads the
  // CUDA runtime may not have been initialized at all — cudaSetDevice ensures
  // the primary context exists before any driver API calls (cuModuleLoadDataEx).
  int activeDevice = -1;
  cudaGetDevice(&activeDevice);
  int targetDevice = (seg.def.startSlot >= 0) ? slots[seg.def.startSlot].targetDeviceId : -1;
  int compileDevice = (targetDevice >= 0) ? targetDevice : activeDevice;
  cudaSetDevice(compileDevice);

  JitSegmentCacheKey key{seg.def.startSlot, seg.def.endSlot, shapeKey};
  key.deviceId = compileDevice;

  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      lastCompilationAudit_ = it->second.audit;
      return true;
    }
  }

  // Generate CUDA C source (fills compiled.argMap from the plan)
  std::string cudaSrc = generateCudaSource(slots, seg.def.startSlot, seg.def.endSlot,
                                            plan, compiled);

  if (cudaSrc.empty()) {
    return decline("CUDA source generation failed (an op has no eager-exact lowering)");
  }

  // Build audit: source generation succeeded, so every slot was lowered.
  for (int i = seg.def.startSlot; i <= seg.def.endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    entry.wasCompiled = true;
    compiled.audit.push_back(entry);
  }

  const std::string computeArch = getComputeArch();
  if (computeArch.empty()) {
    return decline("compute capability query failed for device " + std::to_string(compileDevice));
  }

  // Compile with NVRTC
  nvrtcProgram prog;
  nvrtcResult nvRes = nvrtcCreateProgram(&prog, cudaSrc.c_str(),
                                          "nvrtc_fused_kernel.cu",
                                          0, nullptr, nullptr);
  if (nvRes != NVRTC_SUCCESS) {
    return decline(std::string("nvrtcCreateProgram failed: ") + nvrtcGetErrorString(nvRes));
  }

  std::string arch = "--gpu-architecture=" + computeArch;

  // IEEE division/sqrt and denormals pinned explicitly; never fast-math.
  std::vector<const char*> opts = {arch.c_str()};
  nvrtc_eager::appendIeeeCompileOptions(opts);
  nvRes = nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
  if (nvRes != NVRTC_SUCCESS) {
    // Get compilation log
    size_t logSize = 0;
    nvrtcGetProgramLogSize(prog, &logSize);
    if (logSize > 1) {
      std::string log(logSize, '\0');
      nvrtcGetProgramLog(prog, &log[0]);
      DSP_DIAG(COMPILE, "NvrtcGraphBackend: compilation failed for segment [%d-%d]:\n%s",
               seg.def.startSlot, seg.def.endSlot, log.c_str());
    }
    nvrtcDestroyProgram(&prog);
    return decline(std::string("NVRTC compilation for ") + computeArch + " failed: " +
                   nvrtcGetErrorString(nvRes));
  }

  // The lane's artifact is the sm_XX CUBIN (no driver PTX JIT, so no PTX
  // version mismatch). A missing CUBIN is a failed compile, not a PTX retry.
  size_t cubinSize = 0;
  nvRes = nvrtcGetCUBINSize(prog, &cubinSize);
  std::vector<char> cubin;
  if (nvRes == NVRTC_SUCCESS && cubinSize > 0) {
    cubin.resize(cubinSize);
    nvRes = nvrtcGetCUBIN(prog, cubin.data());
  }
  nvrtcDestroyProgram(&prog);
  if (nvRes != NVRTC_SUCCESS) {
    return decline(std::string("CUBIN retrieval failed: ") + nvrtcGetErrorString(nvRes));
  }
  if (cubin.empty()) {
    return decline("NVRTC produced no CUBIN for " + computeArch);
  }
  compiled.gpuModule = GpuKernelLauncher::loadPtxModule(cubin.data(), cubin.size());
  if (!compiled.gpuModule) {
    return decline("the driver rejected the " + computeArch + " CUBIN");
  }

  // Get kernel function
  compiled.kernelFunction = GpuKernelLauncher::getKernelFunc(compiled.gpuModule,
                                                              "nvrtc_fused_kernel");
  if (!compiled.kernelFunction) {
    DSP_DIAG(COMPILE, "NvrtcGraphBackend: kernel function not found in module");
    GpuKernelLauncher::unloadModule(compiled.gpuModule);
    compiled.gpuModule = nullptr;
    return false;
  }

  lastCompilationAudit_ = compiled.audit;

  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    cache_[key] = std::move(compiled);
  }

  DSP_DIAG(JIT, "NvrtcGraphBackend: compiled segment [%d-%d] (shape key %lld)",
            seg.def.startSlot, seg.def.endSlot, shapeKey);
  return true;
}

// ---- Execution (delegates to shared logic) ----

Status NvrtcGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs,
                                          NDArray** outputSlots, int totalOutputSlots,
                                          void* stream) {
  // The execution device is the currently active CUDA device managed by the
  // caller's LaunchContext.  Include it in the key so we look up the module
  // that was compiled for this device, not a stale entry from device 0.
  int currentDevice = -1;
  cudaGetDevice(&currentDevice);
  JitSegmentCacheKey key{seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey};
  key.deviceId = currentDevice;
  return jitExecuteSegment(key, cache_, cacheMtx_, "NvrtcGraphBackend",
                           slots, externalInputs, numExternalInputs,
                           outputSlots, totalOutputSlots, stream);
}

// ---- Cache invalidation (delegates to shared logic) ----

void NvrtcGraphBackend::invalidateCache() {
  jitInvalidateCache(cache_, cacheMtx_, lastCompilationAudit_);
}

// ---- Audit ----

std::vector<CompilationAuditEntry> NvrtcGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_;
}

}  // namespace graph
}  // namespace sd
