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

// The Triton TTIR -> target binary lowering (graph/gpu/TritonLowering.h, ADR-0191): the root of the "triton"
// lowering ABI. Driver access, target detection and the runtime configuration stay in TritonTargetDispatch.cpp;
// everything this file reads arrives in TritonLoweringOptions.

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonLowering.h>
#include <graph/DspDiagnosticsCore.h>
// TRITON_HAS_HIP: the AMD target links its object into an HSACO through amd_comgr below.
#include <graph/gpu/TritonHipDispatch.h>
#include <system/common.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <setjmp.h>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

// amd_comgr: ROCm's in-process code-object manager. Required on the AMD
// target to link the relocatable AMDGCN object emitted by LLVM codegen into
// an executable HSACO — hipModuleLoadData rejects raw objects and assembly.
// Ships with every ROCm install (native HIP and ZLUDA+AMD builds alike).
#if defined(TRITON_HAS_HIP) && __has_include(<amd_comgr/amd_comgr.h>)
#include <amd_comgr/amd_comgr.h>
#define TRITON_HAS_COMGR 1
#endif

#if defined(TRITON_HAS_COMGR)
// Link one relocatable AMDGCN ELF into an executable HSACO code object.
// gfxArch must be the full gcnArchName including feature suffixes
// (e.g. "gfx90a:xnack-"), which comgr encodes into the ISA name. Returns
// false on any comgr failure; the caller emits diagnostics.
static bool linkAmdgcnObjectToHsaco(const void* objData, size_t objSize,
                                    const std::string& gfxArch,
                                    std::string& hsacoOut) {
  amd_comgr_data_t reloc;
  if (amd_comgr_create_data(AMD_COMGR_DATA_KIND_RELOCATABLE, &reloc) !=
      AMD_COMGR_STATUS_SUCCESS)
    return false;

  amd_comgr_data_set_t inputs{};
  amd_comgr_data_set_t outputs{};
  amd_comgr_action_info_t action{};
  bool haveInputs = false, haveOutputs = false, haveAction = false;
  bool ok = false;

  do {
    if (amd_comgr_set_data(reloc, objSize, static_cast<const char*>(objData)) !=
        AMD_COMGR_STATUS_SUCCESS)
      break;
    if (amd_comgr_set_data_name(reloc, "triton_kernel.o") != AMD_COMGR_STATUS_SUCCESS)
      break;
    if (amd_comgr_create_data_set(&inputs) != AMD_COMGR_STATUS_SUCCESS) break;
    haveInputs = true;
    if (amd_comgr_data_set_add(inputs, reloc) != AMD_COMGR_STATUS_SUCCESS) break;
    if (amd_comgr_create_data_set(&outputs) != AMD_COMGR_STATUS_SUCCESS) break;
    haveOutputs = true;
    if (amd_comgr_create_action_info(&action) != AMD_COMGR_STATUS_SUCCESS) break;
    haveAction = true;
    const std::string isaName = "amdgcn-amd-amdhsa--" + gfxArch;
    if (amd_comgr_action_info_set_isa_name(action, isaName.c_str()) !=
        AMD_COMGR_STATUS_SUCCESS)
      break;
    if (amd_comgr_do_action(AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE,
                            action, inputs, outputs) != AMD_COMGR_STATUS_SUCCESS)
      break;

    size_t count = 0;
    if (amd_comgr_action_data_count(outputs, AMD_COMGR_DATA_KIND_EXECUTABLE,
                                    &count) != AMD_COMGR_STATUS_SUCCESS ||
        count == 0)
      break;
    amd_comgr_data_t exec;
    if (amd_comgr_action_data_get_data(outputs, AMD_COMGR_DATA_KIND_EXECUTABLE,
                                       0, &exec) != AMD_COMGR_STATUS_SUCCESS)
      break;
    size_t execSize = 0;
    if (amd_comgr_get_data(exec, &execSize, nullptr) == AMD_COMGR_STATUS_SUCCESS &&
        execSize > 0) {
      hsacoOut.resize(execSize);
      ok = amd_comgr_get_data(exec, &execSize, &hsacoOut[0]) ==
           AMD_COMGR_STATUS_SUCCESS;
    }
    amd_comgr_release_data(exec);
  } while (false);

  if (haveAction) amd_comgr_destroy_action_info(action);
  if (haveOutputs) amd_comgr_destroy_data_set(outputs);
  if (haveInputs) amd_comgr_destroy_data_set(inputs);
  amd_comgr_release_data(reloc);
  return ok;
}
#endif  // TRITON_HAS_COMGR

// MLIR core infrastructure
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Pass/PassManager.h>
#if __has_include(<mlir/Pass/PassInstrumentation.h>)
#include <mlir/Pass/PassInstrumentation.h>
#define SD_TRITON_HAS_PASS_INSTRUMENTATION 1
#endif
#include <mlir/Transforms/Passes.h>
#include <mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Dialect/All.h>
#include <mlir/Target/LLVMIR/Export.h>
#include <mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h>
#include <mlir/Conversion/IndexToLLVM/IndexToLLVM.h>
#include <mlir/Conversion/ArithToLLVM/ArithToLLVM.h>
#include <mlir/Conversion/MathToLLVM/MathToLLVM.h>
#include <mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h>
#include <mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h>
#include <mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h>
#include <mlir/Conversion/NVVMToLLVM/NVVMToLLVM.h>

// LLVM backend for PTX generation
#include <llvm/IR/Instruction.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/TargetParser/Triple.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/IPO/AlwaysInliner.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>


// Triton dialect passes — TTIR -> TTGIR -> LLVM
#include <triton/Conversion/TritonToTritonGPU/Passes.h>
#include <triton/Conversion/TritonGPUToLLVM/Passes.h>
#include <triton/Dialect/TritonGPU/Transforms/Passes.h>
#include <triton/Target/LLVMIR/Passes.h>
#include <triton/Analysis/AxisInfo.h>
#include <triton/Dialect/Triton/IR/Utility.h>
#include <triton/Dialect/TritonGPU/IR/Dialect.h>
#include <triton/Dialect/TritonGPU/Transforms/Utility.h>
#include <mlir/Pass/Pass.h>

// Triton NVIDIA GPU dialect transforms (tensor memory, proxy fence, etc.)
#if __has_include(<triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h>)
#include <triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h>
#define HAVE_TRITON_NVIDIA_GPU_DIALECT 1
#endif

// Gluon dialect (inliner pass, new in Triton 3.6.0)
#if __has_include(<triton/Dialect/Gluon/Transforms/Passes.h>)
#include <triton/Dialect/Gluon/Transforms/Passes.h>
#define HAVE_TRITON_GLUON 1
#endif

// NVIDIA backend passes (when building with NVIDIA codegen backend)
#if __has_include(<TritonNVIDIAGPUToLLVM/Passes.h>)
#include <TritonNVIDIAGPUToLLVM/Passes.h>
#define HAVE_TRITON_NVIDIA_PASSES 1
#endif

// NVGPU to LLVM pass
#if __has_include(<NVGPUToLLVM/Passes.h>)
#include <NVGPUToLLVM/Passes.h>
#endif

// AMD backend passes (when building with AMD codegen backend)
#if __has_include(<TritonAMDGPUToLLVM/Passes.h>)
#include <TritonAMDGPUToLLVM/Passes.h>
#define HAVE_TRITON_AMD_PASSES 1
#endif

// Intel backend passes: the intel-xpu-backend-for-triton fork the Level Zero chip's Triton build pins (ADR-0193).
// install_triton.cmake installs its headers under the fork's own include root "intel/include/..." and embeds the
// SYCL device library its math lowering calls into as nd4j_triton/intel_libdevice.inc.
#if __has_include(<intel/include/TritonIntelGPUToLLVM/Passes.h>)
#include <intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h>
#include <intel/include/Dialect/TritonIntelGPU/IR/Dialect.h>
#include <intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h>
#include <intel/include/Target/LLVMIR/Dialect/TritonGEN/TritonGENToLLVMIRTranslation.h>
#include <intel/include/Target/LLVMIR/PostProcess.h>
#include <intel/include/Target/SPIRV/SPIRVTranslation.h>
#include <intel/include/TritonAnnotateModule/Passes.h>
#include <intel/include/TritonGENToLLVM/Passes.h>
#include <intel/include/TritonIntelGPUToLLVM/Passes.h>
#include <mlir/Dialect/Arith/Transforms/Passes.h>
#include <triton/Dialect/Triton/Transforms/Passes.h>
#if !__has_include(<nd4j_triton/intel_libdevice.inc>)
#error "The Intel Triton backend is installed without its embedded SYCL device library (nd4j_triton/intel_libdevice.inc, install_triton.cmake): every __imf_* math call would be left unresolved at module load"
#endif
#define HAVE_TRITON_INTEL_PASSES 1
#endif

namespace sd {
namespace graph {

namespace {

// Triton's coalescing helpers differ between upstream 3.6.0 and the Intel XPU fork the Level Zero chip pins
// (ADR-0193). Each Triton's own CoalescePass is the reference: upstream orders axes with argSort and passes the
// per-CTA shape to getNumElementsPerThread; the fork orders them with getOrderFromContiguity and derives the
// per-CTA shape from the operand itself.
llvm::SmallVector<unsigned> coalesceAxisOrder(const llvm::SmallVector<int64_t>& contiguity) {
#if defined(HAVE_TRITON_INTEL_PASSES)
  auto order = mlir::getOrderFromContiguity(contiguity);
#else
  auto order = mlir::argSort(contiguity);
#endif
  return llvm::SmallVector<unsigned>(order.begin(), order.end());
}

unsigned coalesceElementsPerThread(mlir::Operation* op, const llvm::SmallVector<unsigned>& order,
                                   mlir::triton::ModuleAxisInfoAnalysis& axisInfo,
                                   llvm::SmallVector<int64_t>& shapePerCTA) {
#if defined(HAVE_TRITON_INTEL_PASSES)
  (void)shapePerCTA;
  return mlir::getNumElementsPerThread(op, order, axisInfo);
#else
  return mlir::getNumElementsPerThread(op, order, axisInfo, shapePerCTA);
#endif
}

// Coalesced register layouts for the loads TritonIRBuilder marks with
// "nd4j.coalesce_load" (SERIAL_FMA's per-lane word pairs). Triton's
// CoalescePass is skipped on large modules because for every memory op it
// takes the full forward/backward slice, quadratic in the long unrolled
// SERIAL_FMA chains; a marked load's layout needs only its own pointer's axis
// information. Without it the default layout splits a lane's contiguous
// elements across threads, so neither the load nor its asynchronous copy
// vectorizes. A thread keeps its lane's whole vector even when the tile has
// fewer elements than the warp has threads (narrow SERIAL_FMA blocks): Triton
// replicates the tile across the spare threads, and its asynchronous copies
// issue from one thread per element. A load also marked "nd4j.thread_row" (a
// one-lane block's chunk of words) puts its whole contiguous row in one thread,
// so the chunk copies as one group of 16-byte copies. The rewrite is Triton's
// own: operands converted to the new layout, the load recreated, its result
// converted back.
class MarkedLoadCoalescePass final
    : public mlir::PassWrapper<MarkedLoadCoalescePass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MarkedLoadCoalescePass)

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::triton::ModuleAxisInfoAnalysis axisInfo(module);
    const int threadsPerWarp = mlir::triton::gpu::TritonGPUDialect::getThreadsPerWarp(module);
    llvm::SmallVector<std::pair<mlir::Operation*, mlir::Attribute>> layouts;
    module.walk([&](mlir::triton::LoadOp load) {
      if (!load->hasAttr("nd4j.coalesce_load")) return;
      auto ptrType = mlir::dyn_cast<mlir::RankedTensorType>(load.getPtr().getType());
      if (!ptrType || !ptrType.getEncoding()) return;
      llvm::SmallVector<int64_t> shapePerCTA = mlir::triton::gpu::getShapePerCTA(ptrType);
      llvm::SmallVector<unsigned> order =
          coalesceAxisOrder(axisInfo.getAxisInfo(load.getPtr())->getContiguity());
      const int numWarps = mlir::triton::gpu::lookupNumWarps(load.getOperation());
      const unsigned perThread = load->hasAttr("nd4j.thread_row")
          ? static_cast<unsigned>(shapePerCTA[order[0]])
          : coalesceElementsPerThread(load.getOperation(), order, axisInfo, shapePerCTA);
      llvm::SmallVector<unsigned> sizePerThread(ptrType.getRank(), 1);
      sizePerThread[order[0]] = perThread;
      layouts.emplace_back(load.getOperation(), mlir::triton::gpu::BlockedEncodingAttr::get(
          &getContext(), ptrType.getShape(), sizePerThread, order, numWarps, threadsPerWarp,
          mlir::triton::gpu::getCTALayout(ptrType.getEncoding())));
    });
    for (auto& [op, layout] : layouts) mlir::convertDistributedOpEncoding(layout, op);
  }
};

size_t countLinkedLibraryCalls(llvm::Module& module,
                               const llvm::SmallPtrSetImpl<const llvm::Function*>& kernelFunctions) {
  size_t calls = 0;
  for (llvm::Function& fn : module) {
    for (llvm::BasicBlock& bb : fn) {
      for (llvm::Instruction& inst : bb) {
        auto* call = llvm::dyn_cast<llvm::CallBase>(&inst);
        if (call == nullptr) continue;
        const llvm::Function* callee = call->getCalledFunction();
        if (callee != nullptr && !callee->isDeclaration() && kernelFunctions.count(callee) == 0) ++calls;
      }
    }
  }
  return calls;
}

// Linked math-library bodies keep external linkage, and this pipeline runs no
// IR inliner, so NVPTX emitted each one as a .func and every __nv_* use became
// an ABI call that spills live registers to the local-memory stack: the
// nativeWarpTree rms_norm fold issued ~1280 calls per thread (4.5 KB stack) and
// took 170 us per 576-wide row. nvcc inlines libdevice; do the same. Inlined
// instructions keep their own fast-math flags, so library bodies stay
// uncontracted and rounding is unchanged. Returns the library calls left.
size_t inlineLinkedLibraryFunctions(llvm::Module& module,
                                    const llvm::SmallPtrSetImpl<const llvm::Function*>& kernelFunctions) {
  for (llvm::Function& fn : module) {
    if (fn.isDeclaration() || kernelFunctions.count(&fn) != 0) continue;
    fn.setLinkage(llvm::GlobalValue::InternalLinkage);
    fn.removeFnAttr(llvm::Attribute::NoInline);
    fn.addFnAttr(llvm::Attribute::AlwaysInline);
  }
  llvm::LoopAnalysisManager loopAnalyses;
  llvm::FunctionAnalysisManager functionAnalyses;
  llvm::CGSCCAnalysisManager cgsccAnalyses;
  llvm::ModuleAnalysisManager moduleAnalyses;
  llvm::PassBuilder passBuilder;
  passBuilder.registerModuleAnalyses(moduleAnalyses);
  passBuilder.registerCGSCCAnalyses(cgsccAnalyses);
  passBuilder.registerFunctionAnalyses(functionAnalyses);
  passBuilder.registerLoopAnalyses(loopAnalyses);
  passBuilder.crossRegisterProxies(loopAnalyses, functionAnalyses, cgsccAnalyses, moduleAnalyses);
  // A library body inlined into a kernel can expose calls to other library
  // functions the previous round already visited; repeat until none remain.
  size_t remaining = countLinkedLibraryCalls(module, kernelFunctions);
  for (int round = 0; round < 8 && remaining > 0; ++round) {
    llvm::ModulePassManager modulePasses;
    modulePasses.addPass(llvm::AlwaysInlinerPass(/*InsertLifetimeIntrinsics=*/false));
    modulePasses.addPass(llvm::GlobalDCEPass());
    modulePasses.run(module, moduleAnalyses);
    moduleAnalyses.clear();
    size_t next = countLinkedLibraryCalls(module, kernelFunctions);
    if (next >= remaining) {
      remaining = next;
      break;
    }
    remaining = next;
  }
  return remaining;
}


int getModuleGlobalScratchMemoryBytes(mlir::ModuleOp* moduleOp) {
  if (moduleOp == nullptr || !*moduleOp) return 0;
  auto scratchAttr =
      moduleOp->getOperation()->getAttrOfType<mlir::IntegerAttr>("ttg.global_scratch_memory_size");
  if (!scratchAttr) return 0;
  int64_t scratchBytes = scratchAttr.getInt();
  if (scratchBytes <= 0) return 0;
  return static_cast<int>(std::min(scratchBytes, static_cast<int64_t>(std::numeric_limits<int>::max())));
}

int getModuleGlobalScratchAlignment(mlir::ModuleOp* moduleOp) {
  if (moduleOp == nullptr || !*moduleOp) return 128;
  auto alignAttr =
      moduleOp->getOperation()->getAttrOfType<mlir::IntegerAttr>("ttg.global_scratch_memory_alignment");
  if (!alignAttr) return 128;
  int64_t align = alignAttr.getInt();
  return align > 0 ? static_cast<int>(align) : 128;
}

int getModuleSharedMemoryBytes(mlir::ModuleOp* moduleOp) {
  if (moduleOp == nullptr || !*moduleOp) return 0;

  // Triton 3.6.0 uses "ttg.shared", older versions used "triton_gpu.shared"
  auto sharedAttr =
      moduleOp->getOperation()->getAttrOfType<mlir::IntegerAttr>("ttg.shared");
  if (!sharedAttr) {
    sharedAttr = moduleOp->getOperation()->getAttrOfType<mlir::IntegerAttr>("triton_gpu.shared");
  }
  if (!sharedAttr) return 0;

  int64_t sharedBytes = sharedAttr.getInt();
  if (sharedBytes <= 0) return 0;
  if (sharedBytes > static_cast<int64_t>(std::numeric_limits<int>::max())) {
    return std::numeric_limits<int>::max();
  }
  return static_cast<int>(sharedBytes);
}

const char* tritonTargetName(TritonGpuTarget target) {
  switch (target) {
    case TritonGpuTarget::NVIDIA:
      return "NVIDIA";
    case TritonGpuTarget::AMD:
      return "AMD";
    case TritonGpuTarget::INTEL:
      return "INTEL";
    default:
      return "UNKNOWN";
  }
}

long long nextTritonCompileId() {
  static std::atomic<long long> nextId{0};
  return nextId.fetch_add(1) + 1;
}

long long elapsedMsSince(const std::chrono::steady_clock::time_point& start) {
  return static_cast<long long>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - start).count());
}

// RAII guard that emits DSP_DIAG START on construction and DONE (with elapsed time)
// on destruction. Consolidates the 4 compile-phase START/DONE pairs.
struct DspCompilePhaseGuard {
  long long compileId_;
  const char* phaseName_;
  std::chrono::steady_clock::time_point start_;
  uint32_t category_;

  DspCompilePhaseGuard(long long id, const char* phase, uint32_t cat)
      : compileId_(id), phaseName_(phase),
        start_(std::chrono::steady_clock::now()), category_(cat) {
    if (sd::graph::dspDiagEnabled(category_)) {
      sd::graph::dspDiagRecord(
          category_, -1, -1, -1, nullptr, 0,
          "TritonTargetDispatch::compile[%lld]: phase=%s START",
          compileId_, phaseName_);
    }
  }

  ~DspCompilePhaseGuard() {
    if (sd::graph::dspDiagEnabled(category_)) {
      sd::graph::dspDiagRecord(
          category_, -1, -1, -1, nullptr, 0,
          "TritonTargetDispatch::compile[%lld]: phase=%s DONE elapsedMs=%lld",
          compileId_, phaseName_, elapsedMsSince(start_));
    }
  }
};

#ifdef SD_TRITON_HAS_PASS_INSTRUMENTATION
class TritonPassProgressInstrumentation final : public mlir::PassInstrumentation {
 public:
  TritonPassProgressInstrumentation(long long compileId, const char* pipelineTag)
      : compileId_(compileId), pipelineTag_(pipelineTag) {
    heartbeatThread_ = std::thread([this]() {
      std::unique_lock<std::mutex> lock(heartbeatMutex_);
      while (!stopHeartbeat_) {
        heartbeatCv_.wait_for(lock, std::chrono::seconds(heartbeatIntervalSec_));
        if (stopHeartbeat_ || !passRunning_) continue;
        const long long passCounter = passCounter_;
        const std::string passName = currentPassName_;
        const auto passStart = currentPassStart_;
        lock.unlock();
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: %s pass#%lld HEARTBEAT %s elapsedMs=%lld",
                  compileId_, pipelineTag_, passCounter, passName.c_str(),
                  elapsedMsSince(passStart));
        lock.lock();
      }
    });
  }

  ~TritonPassProgressInstrumentation() override {
    {
      std::lock_guard<std::mutex> lock(heartbeatMutex_);
      stopHeartbeat_ = true;
    }
    heartbeatCv_.notify_all();
    if (heartbeatThread_.joinable()) {
      heartbeatThread_.join();
    }
  }

  void runBeforePass(mlir::Pass* pass, mlir::Operation*) override {
    if (pass == nullptr) return;
    long long passCounter = 0;
    std::string passName;
    {
      std::lock_guard<std::mutex> lock(heartbeatMutex_);
      passCounter_++;
      currentPassName_ = pass->getName().str();
      currentPassStart_ = std::chrono::steady_clock::now();
      passRunning_ = true;
      passCounter = passCounter_;
      passName = currentPassName_;
    }
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: %s pass#%lld START %s",
              compileId_, pipelineTag_, passCounter, passName.c_str());
  }

  void runAfterPass(mlir::Pass* pass, mlir::Operation*) override {
    if (pass == nullptr) return;
    long long passCounter = 0;
    std::string passName;
    std::chrono::steady_clock::time_point passStart;
    {
      std::lock_guard<std::mutex> lock(heartbeatMutex_);
      passCounter = passCounter_;
      passName = currentPassName_;
      passStart = currentPassStart_;
      passRunning_ = false;
    }
    heartbeatCv_.notify_all();
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: %s pass#%lld DONE %s elapsedMs=%lld",
              compileId_, pipelineTag_, passCounter, passName.c_str(),
              elapsedMsSince(passStart));
  }

  void runAfterPassFailed(mlir::Pass* pass, mlir::Operation*) override {
    if (pass == nullptr) return;
    long long passCounter = 0;
    std::string passName;
    std::chrono::steady_clock::time_point passStart;
    {
      std::lock_guard<std::mutex> lock(heartbeatMutex_);
      passCounter = passCounter_;
      passName = currentPassName_;
      passStart = currentPassStart_;
      passRunning_ = false;
    }
    heartbeatCv_.notify_all();
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: %s pass#%lld FAILED %s elapsedMs=%lld",
              compileId_, pipelineTag_, passCounter, passName.c_str(),
              elapsedMsSince(passStart));
  }

 private:
  long long compileId_;
  const char* pipelineTag_;
  static constexpr int heartbeatIntervalSec_ = 30;
  std::thread heartbeatThread_;
  std::mutex heartbeatMutex_;
  std::condition_variable heartbeatCv_;
  bool stopHeartbeat_ = false;
  bool passRunning_ = false;
  long long passCounter_ = 0;
  std::string currentPassName_;
  std::chrono::steady_clock::time_point currentPassStart_;
};
#endif

static thread_local jmp_buf tritonJmpBuf;
static thread_local bool tritonInProtectedRegion = false;

void tritonSigabrtHandler(int) {
  if (tritonInProtectedRegion) {
    longjmp(tritonJmpBuf, 1);
  }
}

std::mutex& tritonSigabrtMutex() {
  static std::mutex mtx;
  return mtx;
}

int& tritonSigabrtRefCount() {
  static int refCount = 0;
  return refCount;
}

#ifdef _WIN32
// Windows: use signal() instead of POSIX sigaction()
typedef void (*SignalHandlerFunc)(int);

SignalHandlerFunc& tritonSigabrtPreviousHandler() {
  static SignalHandlerFunc handler = SIG_DFL;
  return handler;
}

class TritonSigabrtInstallGuard {
 public:
  TritonSigabrtInstallGuard() {
    std::lock_guard<std::mutex> lock(tritonSigabrtMutex());
    int& refCount = tritonSigabrtRefCount();
    if (refCount == 0) {
      tritonSigabrtPreviousHandler() = signal(SIGABRT, tritonSigabrtHandler);
    }
    refCount++;
  }

  ~TritonSigabrtInstallGuard() {
    std::lock_guard<std::mutex> lock(tritonSigabrtMutex());
    int& refCount = tritonSigabrtRefCount();
    if (refCount <= 0) return;
    refCount--;
    if (refCount == 0) {
      signal(SIGABRT, tritonSigabrtPreviousHandler());
    }
  }

  TritonSigabrtInstallGuard(const TritonSigabrtInstallGuard&) = delete;
  TritonSigabrtInstallGuard& operator=(const TritonSigabrtInstallGuard&) = delete;
};
#else
struct sigaction& tritonSigabrtPreviousAction() {
  static struct sigaction action {};
  return action;
}

class TritonSigabrtInstallGuard {
 public:
  TritonSigabrtInstallGuard() {
    std::lock_guard<std::mutex> lock(tritonSigabrtMutex());
    int& refCount = tritonSigabrtRefCount();
    if (refCount == 0) {
      struct sigaction newSigabrt;
      std::memset(&newSigabrt, 0, sizeof(newSigabrt));
      newSigabrt.sa_handler = tritonSigabrtHandler;
      sigemptyset(&newSigabrt.sa_mask);
      newSigabrt.sa_flags = 0;
      sigaction(SIGABRT, &newSigabrt, &tritonSigabrtPreviousAction());
    }
    refCount++;
  }

  ~TritonSigabrtInstallGuard() {
    std::lock_guard<std::mutex> lock(tritonSigabrtMutex());
    int& refCount = tritonSigabrtRefCount();
    if (refCount <= 0) return;
    refCount--;
    if (refCount == 0) {
      sigaction(SIGABRT, &tritonSigabrtPreviousAction(), nullptr);
    }
  }

  TritonSigabrtInstallGuard(const TritonSigabrtInstallGuard&) = delete;
  TritonSigabrtInstallGuard& operator=(const TritonSigabrtInstallGuard&) = delete;
};
#endif

#if defined(HAVE_TRITON_INTEL_PASSES)
// The SPIR-V module identity the fork gives every Intel kernel before translation (triton_xpu.cc's
// set_spv_target_triple).
constexpr const char* kIntelSpirTriple = "spir64-unknown-unknown";
constexpr const char* kIntelSpirDataLayout =
    "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64";

// The SYCL device library the fork links into every Intel kernel (compiler.py's extern_libs "libdevice",
// third_party/intel/backend/lib/libsycl-spir64-unknown-unknown.bc): the __imf_* functions the math lowering
// (GPUToTritonGEN) calls are defined only here. Embedded at install time, so the library needs no file at run time.
const unsigned char kTritonIntelLibdevice[] = {
#include <nd4j_triton/intel_libdevice.inc>
};

// The fork's make_ttgir after the TTIR -> TTGIR conversion (third_party/intel/backend/compiler.py, v3.6.0), its
// knobs at their defaults: reduce_variable_liveness on, opt_reduction_locality off, no split barriers. The
// slice-heavy passes (coalesce, thread locality, data-duplication reduction) follow the large-module rule the
// NVIDIA pipeline applies, with MarkedLoadCoalescePass assigning the marked loads' layouts in either case.
void appendIntelTtgirPasses(mlir::PassManager& pm, int numStages, bool skipCoalesce) {
  namespace ttgi = mlir::triton::gpu::intel;
  if (!skipCoalesce) {
    pm.addPass(ttgi::createTritonIntelGPUCoalesce());
  }
  pm.addPass(std::make_unique<MarkedLoadCoalescePass>());
  pm.addPass(ttgi::createTritonIntelGPURemoveLayoutConversions());
  pm.addPass(ttgi::createTritonIntelGPUAccelerateMatmul());
  pm.addPass(ttgi::createTritonIntelGPUMaterializeBlockPointer());
  pm.addPass(ttgi::createTritonIntelGPURemoveLayoutConversions());
  pm.addPass(ttgi::createTritonIntelGPUOptimizeDotOperands());
  {
    ttgi::TritonIntelGPUPipelineOptions pipelineOptions;
    pipelineOptions.numStages = numStages;
    pipelineOptions.splitBarrierScope = ttgi::SplitBarrierScope::None;
    pm.addPass(ttgi::createTritonIntelGPUPipeline(pipelineOptions));
  }
  pm.addPass(ttgi::createTritonIntelGPUReduceVariableLiveness());
  pm.addPass(mlir::triton::gpu::createTritonGPUFuseNestedLoops());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::triton::createTritonLoopInvariantCodeMotion());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::triton::gpu::createTritonGPUCombineTensorSelectAndIf());
  if (!skipCoalesce) {
    pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeThreadLocality());
  }
  {
    mlir::triton::gpu::TritonGPUOptimizeDotOperandsOptions dotOptions;
    dotOptions.hoistLayoutConversion = true;
    pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeDotOperands(dotOptions));
  }
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::triton::gpu::createTritonGPUPrefetch());
  {
    mlir::triton::gpu::TritonGPUOptimizeDotOperandsOptions dotOptions;
    dotOptions.hoistLayoutConversion = true;
    pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeDotOperands(dotOptions));
  }
  pm.addPass(ttgi::createTritonIntelGPURemoveLayoutConversions());
  if (!skipCoalesce) {
    pm.addPass(ttgi::createTritonIntelGPUReduceDataDuplication());
  }
  pm.addPass(mlir::triton::gpu::createTritonGPUReorderInstructions());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());
  pm.addPass(mlir::createSCCPPass());
  pm.addPass(mlir::createCanonicalizerPass());
  {
    mlir::arith::ArithEmulateUnsupportedFloatsOptions emulateOptions;
    emulateOptions.sourceTypeStrs = llvm::SmallVector<std::string>{"bf16"};
    emulateOptions.targetTypeStr = "f32";
    pm.addPass(mlir::arith::createArithEmulateUnsupportedFloats(emulateOptions));
  }
}

// The fork's make_llir (compiler.py): TTGIR -> LLVM dialect.
void appendIntelLlvmPasses(mlir::PassManager& pm) {
  pm.addPass(mlir::createSCFToControlFlowPass());
#ifdef HAVE_TRITON_GLUON
  pm.addPass(mlir::triton::gluon::createGluonInline());
#else
  pm.addPass(mlir::createInlinerPass());
#endif
  pm.addPass(mlir::createConvertIndexToLLVMPass());
  pm.addPass(mlir::triton::gpu::intel::createIntelAllocateSharedMemory());
  pm.addPass(mlir::triton::gpu::createTritonGPUGlobalScratchAllocationPass());
  pm.addPass(mlir::triton::gpu::intel::createConvertTritonIntelGPUToLLVM());
  pm.addPass(mlir::triton::createConvertTritonGENToLLVM());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::triton::gpu::intel::createTritonIntelGPURewriteStackPtr());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createArithToLLVMConversionPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());
}

// How many functions of `module` are SPIR kernels (the fork's translate_to_spirv requires exactly one).
size_t countSpirKernels(const llvm::Module& module) {
  size_t kernels = 0;
  for (const llvm::Function& fn : module) {
    if (!fn.isDeclaration() && fn.getCallingConv() == llvm::CallingConv::SPIR_KERNEL) ++kernels;
  }
  return kernels;
}
#endif  // HAVE_TRITON_INTEL_PASSES

}  // namespace

std::string tritonCanonicalAmdArch(const std::string& arch) {
  if (arch.empty()) return arch;
  size_t suffixPos = arch.find(':');
  if (suffixPos == std::string::npos) return arch;
  return arch.substr(0, suffixPos);
}

std::string tritonEnsureDiagnosticDir(const std::string& dir) {
  std::string ensured = dir;
  if (ensured.empty()) return ensured;
  std::error_code mkdirError;
  std::filesystem::create_directories(ensured, mkdirError);
  if (mkdirError) {
    DSP_DIAG(COMPILE, "TritonTargetDispatch: cannot create diagnostic dir %s: %s", ensured.c_str(),
             mkdirError.message().c_str());
  }
  if (ensured.back() != '/' && ensured.back() != '\\') ensured += '/';
  return ensured;
}

// ─── Compilation ────────────────────────────────────────────────────────────

// TTIR -> PTX compilation pipeline.
//
// Thread safety: Each call uses its own stack-local state (LLVMContext,
// TargetMachine, PassManager) and operates on a per-sub-segment MLIRContext
// created in TritonIRBuilder::buildModule(). Shared global state is protected
// by targeted mutexes:
//   - LLVM target init:           std::once_flag (llvmInitFlag)
//   - MLIR dialect registry:      mlirRegistryMtx (phase 4)
//   - MLIR translation registry:  mlirTranslationMtx (phase 5)
//   - MLIR context creation:      getMlirContextMutex() (TritonIRBuilder)
//   - cuModuleLoadDataEx:         loadModuleMtx (loadModule())
//
// Multiple compile() calls can safely run in parallel from the worker
// thread pool in TritonGraphBackend_compile.cu.
TritonCompiledBinary tritonLowerToBinary(void* mlirModule, const TritonLoweringOptions& options) {
  int numWarps = options.numWarps;
  int numStages = options.numStages;
  // Global compile mutex: LLVM's code generation pipeline (TargetMachine creation,
  // PassManager, MCCodeEmitter) has thread-unsafe global state that causes heap
  // corruption ("malloc_consolidate(): invalid chunk size") under concurrent access.
  // Per-thread LLVMContext isolation is insufficient — LLVM's target registry,
  // pass registry, and MCInst pools have shared mutable state.
  // Serializing compile() is the correct fix. The outer loop in
  // NativeDynamicShapePlan_cuda.cu still runs 8 parallel threads for segment
  // dispatch, but actual LLVM codegen is serialized here.
  static std::mutex compileMtx;
  std::lock_guard<std::mutex> compileLock(compileMtx);

  TritonCompiledBinary result = {nullptr, 0, TritonGpuTarget::UNKNOWN, "", 0, 0, 0, 128};
  const bool tritonVerbose = options.verbose;
  const long long compileId = nextTritonCompileId();
  const auto compileStart = std::chrono::steady_clock::now();
  // The caller's sticky device-error reset (TritonLoweringOptions::clearStickyDeviceError).
  auto clearStickyDeviceError = [&options]() {
    if (options.clearStickyDeviceError != nullptr) options.clearStickyDeviceError();
  };

  auto target = options.target;
  if (target == TritonGpuTarget::UNKNOWN) {
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: no GPU target available", compileId);
    return result;
  }

  const std::string archOverride = options.archOverride;
  std::string targetArch = options.deviceArch;  // per-device arch, not the first device's
  if (!archOverride.empty()) {
    targetArch = archOverride;
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: using architecture override '%s'",
              targetArch.c_str());
  }
  if (target == TritonGpuTarget::AMD) {
    targetArch = tritonCanonicalAmdArch(targetArch);
  }

  int numCTAs = std::max(1, options.numCTAs);
  int maxNreg = std::max(0, options.maxNreg);

  DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: START target=%s arch=%s "
            "warps=%d stages=%d numCTAs=%d maxNreg=%d verbose=%d",
            compileId, tritonTargetName(target), targetArch.c_str(),
            numWarps, numStages, numCTAs, maxNreg, tritonVerbose ? 1 : 0);

  result.target = target;
  result.targetArch = targetArch;
  result.numWarps = numWarps;

  auto moduleOp = static_cast<mlir::ModuleOp*>(mlirModule);
  if (!moduleOp || !*moduleOp) {
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: null MLIR module");
    return result;
  }
  if (maxNreg > 0) {
    auto i32Type = mlir::IntegerType::get(moduleOp->getContext(), 32);
    moduleOp->getOperation()->setAttr("ttg.maxnreg",
                                      mlir::IntegerAttr::get(i32Type, maxNreg));
  }

  // ── Pass pipeline: TTIR -> TTGIR -> LLVM dialect -> LLVM IR -> target ISA ──
  //
  // Phase 1: TTIR optimizations (inliner, canonicalizer, CSE)
  // Phase 2: TTIR -> TTGIR conversion (adds GPU-specific tensor encoding)
  // Phase 3: TTGIR optimizations (coalesce)
  // Phase 4: TTGIR -> LLVM MLIR dialect (backend-specific lowering)
  // Phase 5: LLVM MLIR -> LLVM IR module

  // Phase 6: LLVM IR -> target ISA (PTX/AMDGCN/SPIR-V)

  // Determine target-specific parameters
  std::string targetStr;
  int computeCapability = 0;
  int ptxVersion = 0;  // PTX ISA version, derived from compute capability

  switch (target) {
    case TritonGpuTarget::NVIDIA: {
      std::string digits;
      for (char c : targetArch) {
        if (std::isdigit(static_cast<unsigned char>(c))) {
          digits.push_back(c);
        }
      }
      if (digits.empty()) {
        for (char c : options.detectedArch) {
          if (std::isdigit(static_cast<unsigned char>(c))) {
            digits.push_back(c);
          }
        }
      }
      if (!digits.empty()) {
        computeCapability = std::stoi(digits);
      }
      if (computeCapability <= 0) {
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: failed to derive NVIDIA compute capability "
                  "from targetArch='%s'",
                  targetArch.c_str());
        return result;
      }
      if (numCTAs > 1 && computeCapability < 90) {
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: numCTAs=%d requested on sm_%d; "
                  "clamping to 1 (multi-CTA requires SM90+)",
                  numCTAs, computeCapability);
        numCTAs = 1;
      }
      // Derive PTX ISA version from compute capability.
      // This must match the minimum PTX version that supports the target SM.
      if (computeCapability >= 100) ptxVersion = 86;
      else if (computeCapability >= 90) ptxVersion = 80;
      else if (computeCapability >= 89) ptxVersion = 78;
      else if (computeCapability >= 86) ptxVersion = 71;
      else if (computeCapability >= 80) ptxVersion = 70;
      else if (computeCapability >= 75) ptxVersion = 63;
      else if (computeCapability >= 70) ptxVersion = 60;
      else ptxVersion = 50;  // fallback for older GPUs
      targetStr = "cuda:" + std::to_string(computeCapability);
      break;
    }
    case TritonGpuTarget::AMD: {
      targetStr = "hip:" + targetArch;
      break;
    }
    case TritonGpuTarget::INTEL: {
      // The fork's conversion target is "xpu" alone (compiler.py make_ttgir): the device reaches the Intel
      // lowering through annotate_module's facts below, not through the target string.
      targetStr = "xpu";
      break;
    }
    default:
      return result;
  }

  // ── SIGABRT protection for ALL compilation phases ──
  // Triton/LLVM passes can call abort() on assertion failures (e.g., unsupported ops,
  // invalid tensor encodings). Install a process-level handler while compiles are active
  // so multiple compile workers can run in parallel without restoring handlers out of order.
  TritonSigabrtInstallGuard sigabrtGuard;

  // Capture TTIR module text before any passes (for diagnostics on compilation failure)
  std::string preDump;
  {
    llvm::raw_string_ostream os(preDump);
    moduleOp->print(os);
  }

  tritonInProtectedRegion = true;
  if (setjmp(tritonJmpBuf) != 0) {
    // longjmp from SIGABRT handler — assertion failed in some compilation phase
    tritonInProtectedRegion = false;
    // Clear any sticky CUDA errors that may have been set during the failed compilation.
    // Without this, ALL subsequent CUDA runtime calls fail (e.g., cudaMemGetInfo returns total=0).
    clearStickyDeviceError();
    DSP_DIAG(FALLBACK, "TritonTargetDispatch::compile[%lld]: compilation hit assertion failure "
              "(recovered via SIGABRT handler). TTIR before passes:\n%.2000s",
              compileId, preDump.c_str());
    return result;
  }

  // Pre-pass SplatOp type validation (diagnostic for 'tt.splat' type mismatch errors)
  {
    bool splatTypeError = false;
    moduleOp->walk([&](mlir::triton::SplatOp op) {
      auto scalarType = op.getSrc().getType();
      auto resultTensorType = mlir::dyn_cast<mlir::RankedTensorType>(op.getResult().getType());
      if (resultTensorType) {
        auto elemType = resultTensorType.getElementType();
        if (scalarType != elemType) {
          std::string scalarStr, elemStr, opStr;
          llvm::raw_string_ostream scalarOS(scalarStr), elemOS(elemStr), opOS(opStr);
          scalarType.print(scalarOS);
          elemType.print(elemOS);
          op->print(opOS);
          DSP_DIAG(COMPILE, "SPLAT TYPE MISMATCH: scalar=%s, tensor_elem=%s  op: %s",
                    scalarStr.c_str(), elemStr.c_str(), opStr.c_str());
          // Also dump to file for full diagnostics
          {
            std::string diagFile = tritonEnsureDiagnosticDir(options.diagnosticDir) + "triton_splat_mismatch.txt";
            FILE* f = fopen(diagFile.c_str(), "a");
            if (f) {
              fprintf(f, "MISMATCH: scalar=%s tensor_elem=%s\n  %s\n",
                      scalarStr.c_str(), elemStr.c_str(), opStr.c_str());
              fclose(f);
            }
          }
          splatTypeError = true;
        }
      }
    });
    if (splatTypeError) {
      // Dump full TTIR for diagnosis
      std::string splatErrPath = tritonEnsureDiagnosticDir(options.diagnosticDir) + "triton_ttir_splat_error.txt";
      FILE* diagFile = fopen(splatErrPath.c_str(), "w");
      if (diagFile) {
        fprintf(diagFile, "%s", preDump.c_str());
        fclose(diagFile);
      }
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: SplatOp type mismatch detected! "
                "Full TTIR dumped to %s", compileId, splatErrPath.c_str());
    }
  }

  // Invalid TTIR from an emitter fails here, with the verifier's diagnostic
  // delivered to the caller's handler (it becomes the compile failure reason),
  // instead of reaching a lowering pass that asserts on it.
  if (mlir::failed(mlir::verify(*moduleOp))) {
    tritonInProtectedRegion = false;
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: TTIR verification FAILED before the pass pipeline",
             compileId);
    return result;
  }

  // Intel: the fork's annotate_module, run on the TTIR in its own pipeline ahead of the conversion (compiler.py
  // make_ttgir). It records the device facts on the module and settles the subgroup size (ttg.threads-per-warp)
  // the conversion and every later pass read; that size and the warp count are then checked against what the
  // device offers, as the fork's validate_options does. A device without measured facts lowers nothing.
  int intelThreadsPerWarp = 0;
  if (target == TritonGpuTarget::INTEL) {
#if defined(HAVE_TRITON_INTEL_PASSES)
    const TritonIntelDeviceFacts& facts = options.intelFacts;
    if (!facts.measured()) {
      tritonInProtectedRegion = false;
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: Intel target without measured device facts "
               "(subgroup sizes and subgroup ceiling); the module cannot be annotated", compileId);
      return result;
    }
    mlir::MLIRContext* intelContext = moduleOp->getContext();
    intelContext->getOrLoadDialect<mlir::triton::TritonGEN::TritonGENDialect>();
    intelContext->getOrLoadDialect<mlir::triton::gpu::intel::TritonIntelGPUDialect>();
    mlir::PassManager annotatePm(intelContext, mlir::ModuleOp::getOperationName());
    mlir::triton::gpu::intel::TritonAnnotateModuleOptions annotateOptions;
    annotateOptions.minSGSize = static_cast<unsigned>(facts.minSubgroupSize());
    annotateOptions.supportSG2DBlock = facts.subgroup2DBlockIO;
    annotateOptions.supportDPAS = facts.subgroupMatrixMultiplyAccumulate;
    annotateOptions.supportBF16Conversion = facts.bfloat16Conversions;
    annotateOptions.support16BitAtomics = facts.atomics16Bit;
    annotateOptions.threadsPerWarp = static_cast<unsigned>(facts.threadsPerWarp);
    annotateOptions.targetArch = "spir64";
    annotatePm.addPass(mlir::triton::gpu::intel::createTritonAnnotateModule(annotateOptions));
    {
      std::string annotateDiags;
      auto annotateHandler = mlir::ScopedDiagnosticHandler(
          intelContext, [&annotateDiags](mlir::Diagnostic& diag) -> mlir::LogicalResult {
            llvm::raw_string_ostream os(annotateDiags);
            diag.print(os);
            os << '\n';
            return mlir::success();  // consume (prevent duplicate stderr)
          });
      if (mlir::failed(annotatePm.run(*moduleOp))) {
        tritonInProtectedRegion = false;
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: Intel annotate_module FAILED. MLIR diagnostics:\n%.4000s",
                 compileId, annotateDiags.empty() ? "(none)" : annotateDiags.c_str());
        return result;
      }
    }
    intelThreadsPerWarp = mlir::triton::gpu::TritonGPUDialect::getThreadsPerWarp(*moduleOp);
    if (!facts.offersSubgroupSize(intelThreadsPerWarp)) {
      tritonInProtectedRegion = false;
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: annotate_module settled on subgroup size %d, which the "
               "device does not offer (%s)", compileId, intelThreadsPerWarp, facts.cacheKey().c_str());
      return result;
    }
    if (numWarps > facts.maxSubgroupsPerGroup) {
      tritonInProtectedRegion = false;
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: numWarps=%d exceeds the device's %d subgroups per "
               "work-group", compileId, numWarps, facts.maxSubgroupsPerGroup);
      return result;
    }
#else
    tritonInProtectedRegion = false;
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: Intel target, but this build has no Intel Triton backend "
             "(the intel-xpu-backend-for-triton fork's headers were not found)", compileId);
    return result;
#endif
  }

  // Phase 1-2: TTIR -> TTGIR
  { // DspCompilePhaseGuard scope: emits TTIR_TO_TTGIR START/DONE automatically
    DspCompilePhaseGuard phase12Guard(compileId, "TTIR_TO_TTGIR", sd::graph::DSP_DIAG_COMPILE);
    {
    // TypeID diagnostic: check IsolatedFromAbove trait resolution
    {
      auto queryTypeId = mlir::TypeID::get<mlir::OpTrait::IsIsolatedFromAbove>();
      auto* op = moduleOp->getOperation();
      bool isRegistered = op->getName().isRegistered();
      bool hasTrait = op->hasTrait<mlir::OpTrait::IsIsolatedFromAbove>();
      bool mightHave = op->getName().mightHaveTrait<mlir::OpTrait::IsIsolatedFromAbove>();
      // Check the op's registered TypeID
      auto registeredTypeId = op->getName().getTypeID();
      auto expectedTypeId = mlir::TypeID::get<mlir::ModuleOp>();
      bool typeIdMatch = (registeredTypeId == expectedTypeId);
      // Check via RegisteredOperationName
      auto regInfo = op->getName().getRegisteredInfo();
      bool hasRegInfo = regInfo.has_value();
      // Direct hasTrait via OperationName (goes through getImpl()->hasTrait)
      bool nameHasTrait = op->getName().hasTrait<mlir::OpTrait::IsIsolatedFromAbove>();
      bool nameHasOneRegion = op->getName().hasTrait<mlir::OpTrait::OneRegion>();
      // Bypass vtable: call op_definition_impl::hasTrait directly with ModuleOp's traits
      auto oneRegionId = mlir::TypeID::get<mlir::OpTrait::OneRegion>();
      bool directHasTrait = mlir::op_definition_impl::hasTrait<
          mlir::OpTrait::OneRegion, mlir::OpTrait::ZeroResults,
          mlir::OpTrait::ZeroSuccessors, mlir::OpTrait::ZeroOperands,
          mlir::OpTrait::NoRegionArguments, mlir::OpTrait::NoTerminator,
          mlir::OpTrait::SingleBlock, mlir::OpTrait::OpInvariants,
          mlir::BytecodeOpInterface::Trait, mlir::OpTrait::AffineScope,
          mlir::OpTrait::IsIsolatedFromAbove, mlir::OpTrait::SymbolTable,
          mlir::SymbolOpInterface::Trait, mlir::OpAsmOpInterface::Trait,
          mlir::RegionKindInterface::Trait, mlir::OpTrait::HasOnlyGraphRegion
      >(queryTypeId);
      bool directHasOneRegion = mlir::op_definition_impl::hasTrait<
          mlir::OpTrait::OneRegion, mlir::OpTrait::ZeroResults,
          mlir::OpTrait::ZeroSuccessors, mlir::OpTrait::ZeroOperands,
          mlir::OpTrait::NoRegionArguments, mlir::OpTrait::NoTerminator,
          mlir::OpTrait::SingleBlock, mlir::OpTrait::OpInvariants,
          mlir::BytecodeOpInterface::Trait, mlir::OpTrait::AffineScope,
          mlir::OpTrait::IsIsolatedFromAbove, mlir::OpTrait::SymbolTable,
          mlir::SymbolOpInterface::Trait, mlir::OpAsmOpInterface::Trait,
          mlir::RegionKindInterface::Trait, mlir::OpTrait::HasOnlyGraphRegion
      >(oneRegionId);
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: TypeID diag2: "
               "isoQueryId=%p isRegistered=%d hasTrait=%d mightHave=%d opName=%s "
               "registeredTypeId=%p expectedTypeId=%p typeIdMatch=%d "
               "hasRegInfo=%d nameHasTrait=%d nameHasOneRegion=%d "
               "directHasTrait=%d directHasOneRegion=%d",
               compileId,
               queryTypeId.getAsOpaquePointer(),
               (int)isRegistered, (int)hasTrait, (int)mightHave,
               op->getName().getStringRef().str().c_str(),
               registeredTypeId.getAsOpaquePointer(),
               expectedTypeId.getAsOpaquePointer(),
               (int)typeIdMatch,
               (int)hasRegInfo, (int)nameHasTrait, (int)nameHasOneRegion,
               (int)directHasTrait, (int)directHasOneRegion);
    }
    // Use the module op's name explicitly ("builtin.module") rather than the default
    // "any" anchor. The "any" anchor requires a runtime IsolatedFromAbove trait check
    // via the vtable path. Due to TypeID pointer mismatches across translation units
    // (TU-local TypeID singletons in shared libraries), the vtable-based hasTrait
    // returns false even though the trait IS present — causing pm.run() to fail with
    // "trying to schedule a pass on an operation not marked as IsolatedFromAbove".
    // Using the concrete op name bypasses this check: the PassManager matches by
    // operation name string instead of requiring the trait to pass at runtime.
    mlir::PassManager pm(moduleOp->getContext(), mlir::ModuleOp::getOperationName());
    if (tritonVerbose) {
#ifdef SD_TRITON_HAS_PASS_INSTRUMENTATION
      pm.addInstrumentation(
          std::make_unique<TritonPassProgressInstrumentation>(compileId, "TTIR_TO_TTGIR"));
#endif
    }

    // Phase 1: TTIR optimizations
    pm.addPass(mlir::createInlinerPass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());

    // Phase 2: TTIR -> TTGIR
    {
      mlir::triton::ConvertTritonToTritonGPUOptions ttirOpts;
      ttirOpts.target = targetStr;
      ttirOpts.numWarps = numWarps;
      // Wavefront width: NVIDIA and AMD RDNA (gfx10/11/12) execute 32-wide;
      // AMD CDNA/GCN (gfx9xx and older) are 64-wide. Triton's AMD lowering
      // requires the TTGIR threads-per-warp attribute to match the hardware
      // wavefront or the generated indexing is wrong.
      int threadsPerWarp = 32;
      if (target == TritonGpuTarget::AMD &&
          !(targetArch.rfind("gfx10", 0) == 0 || targetArch.rfind("gfx11", 0) == 0 ||
            targetArch.rfind("gfx12", 0) == 0)) {
        threadsPerWarp = 64;
      }
      // Intel: the size annotate_module settled above.
      if (target == TritonGpuTarget::INTEL) threadsPerWarp = intelThreadsPerWarp;
      ttirOpts.threadsPerWarp = threadsPerWarp;
      ttirOpts.numCTAs = numCTAs;
      pm.addPass(mlir::triton::createConvertTritonToTritonGPU(ttirOpts));
    }

    // Count operations in the module to decide whether to include passes that
    // use MLIR's getBackwardSliceImpl/getForwardSliceImpl. Those functions
    // recurse to the full depth of the SSA def-use chain. For large fused
    // modules (hundreds of ops forming a linear chain), the recursion hangs
    // the compilation indefinitely. CoalescePass is the primary offender.
    // Threshold: 128 ops. Below this, the slice computation is fast.
    // Above this, skip CoalescePass and related layout passes that trigger
    // the same pathology. The kernel still compiles correctly — just with
    // potentially suboptimal memory access patterns.
    int moduleOpCount = 0;
    moduleOp->walk([&](mlir::Operation*) { moduleOpCount++; });
    // Subtract 1 for the module op itself
    if (moduleOpCount > 0) moduleOpCount--;
    const int coalesceThreshold = 128;
    const bool skipCoalesce = (moduleOpCount > coalesceThreshold);
    if (skipCoalesce) {
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: module has %d ops (threshold=%d), "
                "SKIPPING CoalescePass and slice-heavy passes to avoid recursive hang",
                compileId, moduleOpCount, coalesceThreshold);
    }

    if (target == TritonGpuTarget::INTEL) {
#if defined(HAVE_TRITON_INTEL_PASSES)
      // Phase 3 (Intel): the fork's TTGIR pipeline.
      appendIntelTtgirPasses(pm, numStages, skipCoalesce);
#endif
    } else {
      // Phase 3: Full TTGIR optimization pipeline (Triton NVIDIA backend)
      // CoalescePass: optimizes memory access coalescing but uses recursive
      // getBackwardSliceImpl that hangs on large modules.
      if (!skipCoalesce) {
        pm.addPass(mlir::triton::gpu::createTritonGPUCoalesce());
      }
      pm.addPass(std::make_unique<MarkedLoadCoalescePass>());
      pm.addPass(mlir::triton::gpu::createTritonGPUF32DotTC());
      pm.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversions());
      if (!skipCoalesce) {
        pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeThreadLocality());
      }
      pm.addPass(mlir::triton::gpu::createTritonGPUAccelerateMatmul());
      pm.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversions());
      {
        mlir::triton::gpu::TritonGPUOptimizeDotOperandsOptions dotOpts;
        dotOpts.hoistLayoutConversion = true;
        pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeDotOperands(dotOpts));
      }
      pm.addPass(mlir::createCSEPass());
      pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeAccumulatorInit());
      {
        // The software pipeliner lowers only loops that carry a schedule, and the
        // schedule needs op latencies. The module default stays at 1 (from
        // stageModule.numStages) so no loop is pipelined implicitly; a loop that
        // requests stages through its own tt.num_stages attribute (SERIAL_FMA's K
        // loop) or an explicit env.tritonNumStages() override (numStages > 1) gets
        // multi-buffered async loads.
        mlir::triton::gpu::TritonGPUAssignLatenciesOptions latencyOpts;
        latencyOpts.numStages = numStages;
        pm.addPass(mlir::triton::gpu::createTritonGPUAssignLatencies(latencyOpts));
        pm.addPass(mlir::triton::gpu::createTritonGPUScheduleLoops());
      }
      {
        mlir::triton::gpu::TritonGPUPipelineOptions pipeOpts;
        pipeOpts.numStages = numStages;
        pm.addPass(mlir::triton::gpu::createTritonGPUPipeline(pipeOpts));
      }
      pm.addPass(mlir::triton::gpu::createTritonGPUPrefetch());
      {
        mlir::triton::gpu::TritonGPUOptimizeDotOperandsOptions dotOpts2;
        dotOpts2.hoistLayoutConversion = true;
        pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeDotOperands(dotOpts2));
      }
      pm.addPass(mlir::triton::gpu::createTritonGPURemoveLayoutConversions());
      if (!skipCoalesce) {
        pm.addPass(mlir::triton::gpu::createTritonGPUReduceDataDuplication());
      }
      pm.addPass(mlir::triton::gpu::createTritonGPUReorderInstructions());
      pm.addPass(mlir::createCSEPass());
      pm.addPass(mlir::createSymbolDCEPass());
      pm.addPass(mlir::createCanonicalizerPass());
    }

    // Capture MLIR diagnostics so pass-pipeline errors are visible instead of
    // silently swallowed.  Redirect stderr spam through DSP_DIAG(COMPILE).
    {
      std::string capturedDiags;
      auto diagHandler = mlir::ScopedDiagnosticHandler(
          moduleOp->getContext(),
          [&capturedDiags](mlir::Diagnostic& diag) -> mlir::LogicalResult {
            std::string msg;
            llvm::raw_string_ostream os(msg);
            diag.print(os);
            if (!capturedDiags.empty()) capturedDiags += "\n";
            capturedDiags += msg;
            return mlir::success();  // consume (prevent duplicate stderr)
          });
      if (mlir::failed(pm.run(*moduleOp))) {
        tritonInProtectedRegion = false;
        clearStickyDeviceError();  // Clear sticky CUDA errors from failed pass pipeline
        // Dump full TTIR to file for diagnosis
        std::string ttirDumpPath = tritonEnsureDiagnosticDir(options.diagnosticDir) + "triton_ttir_dump.txt";
        FILE* diagFile = fopen(ttirDumpPath.c_str(), "w");
        if (diagFile) {
          fprintf(diagFile, "%s", preDump.c_str());
          fclose(diagFile);
        }
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: TTIR->TTGIR pass pipeline FAILED. "
                  "TTIR dumped to %s (%d bytes). MLIR diagnostics:\n%.4000s",
                  compileId, ttirDumpPath.c_str(), static_cast<int>(preDump.size()),
                  capturedDiags.empty() ? "(none)" : capturedDiags.c_str());
        return result;
      }
    }
    // With ND4J_TRITON_DUMP_DIR set, keep the optimized TTGIR: it shows the
    // layouts, shared-memory allocations and software-pipelined loops that the
    // PTX alone does not attribute to a pass.
    const std::string& ttgirDumpDir = options.dumpDir;
    if (!ttgirDumpDir.empty()) {
      std::string ttgir;
      llvm::raw_string_ostream ttgirStream(ttgir);
      moduleOp->print(ttgirStream);
      const std::string path = ttgirDumpDir + (ttgirDumpDir.back() == '/' ? "" : "/") + "ttgir_" +
                               std::to_string(compileId) + ".mlir";
      if (FILE* ttgirFile = fopen(path.c_str(), "w")) {
        fprintf(ttgirFile, "%s", ttgir.c_str());
        fclose(ttgirFile);
      }
    }

    }
  } // phase12Guard destructor fires here, emitting TTIR_TO_TTGIR DONE

  // Phase 4: TTGIR -> LLVM MLIR dialect
  // Pass order matches Triton 3.6.0 NVIDIA backend (compiler.py make_llir)
  { // DspCompilePhaseGuard scope: emits TTGIR_TO_LLVM_DIALECT START/DONE automatically
    DspCompilePhaseGuard phase4Guard(compileId, "TTGIR_TO_LLVM_DIALECT", sd::graph::DSP_DIAG_COMPILE);
    {
    // The llvm inliner interface the GluonInline pass (3.6.0) queries, and every
    // *-to-LLVM conversion interface, are registered once at context creation
    // (TritonIRBuilder::createMlirContext over graph/MlirContextSetup.h).
    // Same fix as Phase 1-2: use the concrete op name to bypass the broken
    // vtable-based IsolatedFromAbove trait check. See the comment above.
    mlir::PassManager pm(moduleOp->getContext(), mlir::ModuleOp::getOperationName());
    if (tritonVerbose) {
#ifdef SD_TRITON_HAS_PASS_INSTRUMENTATION
      pm.addInstrumentation(
          std::make_unique<TritonPassProgressInstrumentation>(compileId, "TTGIR_TO_LLVM_DIALECT"));
#endif
    }

    bool hasBackendLowering = false;
    switch (target) {
      case TritonGpuTarget::NVIDIA: {
#ifdef HAVE_TRITON_NVIDIA_PASSES
        // Triton 3.6.0 NVIDIA backend pass pipeline (matches compiler.py make_llir)
        // 1. Combine tensor select and if
        pm.addPass(mlir::triton::gpu::createTritonGPUCombineTensorSelectAndIf());
        // 2. Allocate warp groups (new in 3.6.0)
        pm.addPass(mlir::triton::gpu::createTritonGPUAllocateWarpGroups());
        // 3. SCF -> CF (must come BEFORE AllocateSharedMemory — membar needs cf dialect)
        pm.addPass(mlir::createSCFToControlFlowPass());
        // 4. Gluon inliner (new in 3.6.0)
#ifdef HAVE_TRITON_GLUON
        pm.addPass(mlir::triton::gluon::createGluonInline());
#else
        pm.addPass(mlir::createInlinerPass());
#endif
        // 5. Allocate shared memory NV (renamed in 3.6.0, takes capability + PTX version)
        pm.addPass(mlir::triton::createAllocateSharedMemoryNvPass(computeCapability, ptxVersion));
        // 6. Allocate tensor memory (new in 3.6.0)
#ifdef HAVE_TRITON_NVIDIA_GPU_DIALECT
        pm.addPass(mlir::triton::nvidia_gpu::createTritonTensorMemoryAllocationPass());
#endif
        // 7. Allocate global scratch memory (new in 3.6.0)
        pm.addPass(mlir::triton::gpu::createTritonGPUGlobalScratchAllocationPass());
        // 8. Proxy fence insertion (new in 3.6.0)
#ifdef HAVE_TRITON_NVIDIA_GPU_DIALECT
        {
          mlir::triton::nvidia_gpu::TritonGPUProxyFenceInsertionOptions fenceOpts;
          fenceOpts.computeCapability = computeCapability;
          pm.addPass(mlir::triton::nvidia_gpu::createTritonGPUProxyFenceInsertion(fenceOpts));
        }
#endif
        // 9. TritonGPU -> LLVM
        pm.addPass(mlir::triton::createConvertTritonGPUToLLVMPass(computeCapability, ptxVersion));
        // 10. Canonicalize + CSE
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createCSEPass());
        // 11. NVGPU -> LLVM
        pm.addPass(mlir::triton::createConvertNVGPUToLLVM());
        // 12. Warp specialize to LLVM (new in 3.6.0)
        pm.addPass(mlir::triton::createConvertWarpSpecializeToLLVM());
        // 13. Final cleanup
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createCSEPass());
        pm.addPass(mlir::createSymbolDCEPass());
        // 14. NVVM -> LLVM (replaces arith+math+cf to LLVM in 3.6.0)
        pm.addPass(mlir::createConvertNVVMToLLVMPass());
        hasBackendLowering = true;
#else
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: NVIDIA backend passes not available "
                  "(TritonNVIDIAGPUToLLVM not found at build time)");
#endif
        break;
      }
      case TritonGpuTarget::AMD: {
#ifdef HAVE_TRITON_AMD_PASSES
        // Triton 3.6.0 AMD backend pass pipeline (third_party/amd/backend/compiler.py
        // make_llir). 3.6.0 has no DecomposeUnsupportedConversions pass (the AMD
        // TritonGPU->LLVM conversion lowers every layout conversion itself), and shared
        // memory is sized by the AMD allocation pass, not the target-neutral one.
        // make_llir's first pass, update_async_wait_count, is declared in
        // TritonAMDGPUTransforms/Passes.h, whose TritonAMDGPU dialect include the Triton
        // install does not ship, so it is not reachable from this translation unit.
        const bool hipFtz = true;
        pm.addPass(mlir::triton::AMD::createOptimizeLDSUsagePass(targetArch, 0));
        pm.addPass(mlir::createSCFToControlFlowPass());
#ifdef HAVE_TRITON_GLUON
        pm.addPass(mlir::triton::gluon::createGluonInline());
#else
        pm.addPass(mlir::createInlinerPass());
#endif
        pm.addPass(mlir::createConvertIndexToLLVMPass());
        pm.addPass(mlir::triton::createAllocateAMDGPUSharedMemory());
        pm.addPass(mlir::triton::createConvertTritonAMDGPUToLLVMPass(targetArch, hipFtz));
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createCSEPass());
        pm.addPass(mlir::createConvertControlFlowToLLVMPass());
        pm.addPass(mlir::createArithToLLVMConversionPass());
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createCSEPass());
        pm.addPass(mlir::createSymbolDCEPass());
        pm.addPass(mlir::triton::createConvertBuiltinFuncToLLVMPass(hipFtz));
        pm.addPass(mlir::createConvertFuncToLLVMPass());
        pm.addPass(mlir::createReconcileUnrealizedCastsPass());
        hasBackendLowering = true;
#else
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: AMD backend TTGIR->LLVM lowering "
                  "not available (TritonAMDGPUToLLVM headers not found)");
#endif
        break;
      }
      case TritonGpuTarget::INTEL: {
#if defined(HAVE_TRITON_INTEL_PASSES)
        appendIntelLlvmPasses(pm);
        hasBackendLowering = true;
#else
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: Intel backend TTGIR->LLVM lowering not available "
                  "(the intel-xpu-backend-for-triton fork's TritonIntelGPUToLLVM headers were not found)");
#endif
        break;
      }
      default:
        break;
    }

    if (!hasBackendLowering) {
      tritonInProtectedRegion = false;
      clearStickyDeviceError();
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: no backend lowering passes available for target");
      return result;
    }

    // Capture MLIR diagnostics for TTGIR->LLVM lowering errors.
    {
      std::string capturedDiags;
      auto diagHandler = mlir::ScopedDiagnosticHandler(
          moduleOp->getContext(),
          [&capturedDiags](mlir::Diagnostic& diag) -> mlir::LogicalResult {
            std::string msg;
            llvm::raw_string_ostream os(msg);
            diag.print(os);
            if (!capturedDiags.empty()) capturedDiags += "\n";
            capturedDiags += msg;
            return mlir::success();  // consume (prevent duplicate stderr)
          });
      if (mlir::failed(pm.run(*moduleOp))) {
        tritonInProtectedRegion = false;
        clearStickyDeviceError();  // Clear sticky CUDA errors from failed TTGIR->LLVM lowering
        std::string mlirDump;
        llvm::raw_string_ostream mlirOS(mlirDump);
        moduleOp->print(mlirOS);
        std::string mlirDumpPath = tritonEnsureDiagnosticDir(options.diagnosticDir) + "triton_mlir_dump.txt";
        FILE* diagFile = fopen(mlirDumpPath.c_str(), "a");
        if (diagFile) {
          fprintf(diagFile, "=== PHASE 4 FAILED ===\n%s\n=== END ===\n", mlirDump.c_str());
          fclose(diagFile);
        }
        DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: TTGIR->LLVM pass pipeline FAILED. "
                "Module dumped to %s. MLIR diagnostics:\n%.4000s",
                compileId, mlirDumpPath.c_str(),
                capturedDiags.empty() ? "(none)" : capturedDiags.c_str());
        return result;
      }
    } // closes ScopedDiagnosticHandler scope
    } // closes inner brace from line 982
  } // phase4Guard destructor fires here, emitting TTGIR_TO_LLVM_DIALECT DONE

  // Triton's AllocateSharedMemory pass stores kernel shared memory usage
  // in the module attribute "triton_gpu.shared".
  result.sharedMemBytes = getModuleSharedMemoryBytes(moduleOp);
  result.globalScratchBytes = getModuleGlobalScratchMemoryBytes(moduleOp);
  result.globalScratchAlignment = getModuleGlobalScratchAlignment(moduleOp);
  // The subgroup width the kernel was lowered for: the launch's work-group is numWarps * threadsPerWarp wide.
  result.threadsPerWarp = mlir::triton::gpu::TritonGPUDialect::getThreadsPerWarp(*moduleOp);

  // Phase 5: MLIR LLVM dialect -> LLVM IR module
  // Verify the MLIR module before attempting LLVM translation.
  // Capture MLIR verifier diagnostics so verification errors are visible.
  {
    bool verifyFailed = false;
    std::string capturedDiags;
    auto diagHandler = mlir::ScopedDiagnosticHandler(
        moduleOp->getContext(),
        [&capturedDiags](mlir::Diagnostic& diag) -> mlir::LogicalResult {
          std::string msg;
          llvm::raw_string_ostream os(msg);
          diag.print(os);
          if (!capturedDiags.empty()) capturedDiags += "\n";
          capturedDiags += msg;
          return mlir::success();  // consume (prevent duplicate stderr)
        });
    verifyFailed = mlir::failed(mlir::verify(*moduleOp));
    if (verifyFailed) {
      tritonInProtectedRegion = false;
      clearStickyDeviceError();
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: MLIR module verification FAILED "
                "after lowering. Verifier diagnostics:\n%.4000s",
                compileId, capturedDiags.empty() ? "(none)" : capturedDiags.c_str());
      return result;
    }
  }

  // Register ALL dialect translation interfaces — builtin.module, NVVM, GPU, etc.
  // Thread-safety: registerAllToLLVMIRTranslations and appendDialectRegistry
  // modify global MLIR state. Must be serialized across concurrent threads.
  {
    static std::mutex mlirTranslationMtx;
    std::lock_guard<std::mutex> lock(mlirTranslationMtx);
    mlir::DialectRegistry registry;
    mlir::registerAllToLLVMIRTranslations(registry);
#if defined(HAVE_TRITON_INTEL_PASSES)
    // TritonGEN ops survive into the LLVM dialect and translate through the fork's own interface.
    if (target == TritonGpuTarget::INTEL) mlir::registerTritonGENDialectTranslation(registry);
#endif
    moduleOp->getContext()->appendDialectRegistry(registry);
  }
  llvm::LLVMContext llvmCtx;

  std::unique_ptr<llvm::Module> llvmModule;

  { // DspCompilePhaseGuard scope: emits MLIR_TO_LLVM_IR START/DONE automatically
    DspCompilePhaseGuard phase5Guard(compileId, "MLIR_TO_LLVM_IR", sd::graph::DSP_DIAG_COMPILE);
    llvmModule = mlir::translateModuleToLLVMIR(*moduleOp, llvmCtx);
    tritonInProtectedRegion = false;
    if (!llvmModule) {
      clearStickyDeviceError();  // Clear sticky CUDA errors from failed translation
      std::string postLowerDump;
      llvm::raw_string_ostream postOS(postLowerDump);
      moduleOp->print(postOS);
      // Write to file since sd_printf may be swallowed by surefire
      std::string mlirTransDumpPath = tritonEnsureDiagnosticDir(options.diagnosticDir) + "triton_mlir_dump.txt";
      FILE* diagFile = fopen(mlirTransDumpPath.c_str(), "a");
      if (diagFile) {
        fprintf(diagFile, "=== TRANSLATION FAILED ===\n%s\n=== END ===\n", postLowerDump.c_str());
        fclose(diagFile);
      }
      fprintf(stderr, "TritonTargetDispatch::compile: MLIR -> LLVM IR translation failed. "
              "Post-lowering module dumped to %s\n", mlirTransDumpPath.c_str());
      return result;
    }
  } // phase5Guard destructor fires here, emitting MLIR_TO_LLVM_IR DONE

  // FP contraction is per instruction, and only where the Triton lane's
  // registered FMA policy contracts (contractsKernelFloatArithmetic). Under
  // SEPARATE nothing is flagged and the TargetMachine below is Strict, so every
  // kernel product and sum rounds on its own, as the native kernels (nvcc
  // --fmad=false) do. Where a policy does contract: before any math library is
  // linked the module holds only kernel code, so only its fmul/fadd/fsub are
  // flagged, and FPOpFusion::Standard fuses flagged instructions only. Library
  // bodies (libdevice) stay uncontracted: a global Fast setting fuses inside
  // __nv_powf and rounds its result 1 ulp away from the native kernel.
  const bool contractKernelArithmetic = options.contractFloatArithmetic;
  if (contractKernelArithmetic) {
    for (llvm::Function& fn : *llvmModule) {
      if (fn.isDeclaration()) continue;
      for (llvm::BasicBlock& bb : fn) {
        for (llvm::Instruction& inst : bb) {
          switch (inst.getOpcode()) {
            case llvm::Instruction::FMul:
            case llvm::Instruction::FAdd:
            case llvm::Instruction::FSub:
              inst.setHasAllowContract(true);
              break;
            default:
              break;
          }
        }
      }
    }
  }

#if defined(HAVE_TRITON_INTEL_PASSES)
  // Phase 5b (Intel): the SPIR-V module identity, then the embedded SYCL device library, linked and inlined like
  // libdevice below (only what the kernel calls; library bodies keep their own rounding), then the fork's
  // post-processing (compiler.py make_llir: set_spv_target_triple, link_extern_libs, post_process_llir). The fork's
  // O3 module pipeline is not run: DISABLE_LLVM_OPT is a supported fork mode, and IGC optimizes the SPIR-V.
  if (target == TritonGpuTarget::INTEL) {
    llvmModule->setTargetTriple(llvm::Triple(kIntelSpirTriple));
    llvmModule->setDataLayout(kIntelSpirDataLayout);
    llvm::SmallPtrSet<const llvm::Function*, 4> kernelFunctions;
    for (const llvm::Function& fn : *llvmModule) {
      if (!fn.isDeclaration()) kernelFunctions.insert(&fn);
    }
    std::unique_ptr<llvm::MemoryBuffer> libdeviceBuffer = llvm::MemoryBuffer::getMemBuffer(
        llvm::StringRef(reinterpret_cast<const char*>(kTritonIntelLibdevice), sizeof(kTritonIntelLibdevice)),
        "libsycl-spir64-unknown-unknown.bc", /*RequiresNullTerminator=*/false);
    auto libdeviceModOrErr = llvm::parseBitcodeFile(libdeviceBuffer->getMemBufferRef(), llvmCtx);
    if (!libdeviceModOrErr) {
      std::string parseError = llvm::toString(libdeviceModOrErr.takeError());
      DSP_DIAG(JIT, "TritonTargetDispatch::compile[%lld]: the embedded SYCL device library does not parse: %s",
               compileId, parseError.c_str());
      return result;
    }
    (*libdeviceModOrErr)->setTargetTriple(llvmModule->getTargetTriple());
    (*libdeviceModOrErr)->setDataLayout(llvmModule->getDataLayout());
    if (llvm::Linker::linkModules(*llvmModule, std::move(*libdeviceModOrErr),
                                  llvm::Linker::Flags::LinkOnlyNeeded)) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile[%lld]: linking the SYCL device library FAILED", compileId);
      return result;
    }
    size_t residualCalls = inlineLinkedLibraryFunctions(*llvmModule, kernelFunctions);
    if (residualCalls > 0) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile[%lld]: %zu SYCL device library calls could not be inlined",
               compileId, residualCalls);
    }
    mlir::triton::intel::postProcessLLVMIR(*llvmModule);
  }
#endif

  // Phase 5b: Link libdevice for NVIDIA math intrinsics (__nv_sqrtf, __nv_expf, etc.)
  // The math-to-LLVM pass lowers math.sqrt/exp/log/etc. to calls to __nv_* functions
  // which are defined in NVIDIA's libdevice bitcode library.
  if (target == TritonGpuTarget::NVIDIA) {
    // Search for libdevice.10.bc in common locations
    std::vector<std::string> libdevicePaths = {
      "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
      "/usr/local/cuda-13.1/nvvm/libdevice/libdevice.10.bc",
      "/usr/local/cuda-12.9/nvvm/libdevice/libdevice.10.bc",
      "/usr/local/cuda-12.6/nvvm/libdevice/libdevice.10.bc",
      "/usr/local/cuda-12.4/nvvm/libdevice/libdevice.10.bc",
      "/usr/local/cuda-12.2/nvvm/libdevice/libdevice.10.bc",
      "/usr/local/cuda-12.0/nvvm/libdevice/libdevice.10.bc",
      "/usr/local/cuda-11.8/nvvm/libdevice/libdevice.10.bc",
    };

    // Also check CUDA toolkit path from Environment.
    const std::string& cudaPath = options.cudaToolkitPath;
    if (!cudaPath.empty()) {
      libdevicePaths.insert(libdevicePaths.begin(),
          cudaPath + "/nvvm/libdevice/libdevice.10.bc");
    }

    // Every body the link adds is a library function.
    llvm::SmallPtrSet<const llvm::Function*, 4> kernelFunctions;
    for (const llvm::Function& fn : *llvmModule) {
      if (!fn.isDeclaration()) kernelFunctions.insert(&fn);
    }

    bool linked = false;
    for (const auto& path : libdevicePaths) {
      auto bufOrErr = llvm::MemoryBuffer::getFile(path);
      if (!bufOrErr) continue;

      auto libdeviceModOrErr = llvm::parseBitcodeFile(
          bufOrErr.get()->getMemBufferRef(), llvmCtx);
      if (!libdeviceModOrErr) {
        llvm::consumeError(libdeviceModOrErr.takeError());
        continue;
      }

      // Set target triple to match the main module
      (*libdeviceModOrErr)->setTargetTriple(llvmModule->getTargetTriple());
      (*libdeviceModOrErr)->setDataLayout(llvmModule->getDataLayout());

      if (llvm::Linker::linkModules(*llvmModule, std::move(*libdeviceModOrErr),
                                     llvm::Linker::Flags::LinkOnlyNeeded)) {
        DSP_DIAG(JIT, "TritonTargetDispatch::compile: failed to link libdevice from %s", path.c_str());
        continue;
      }

      DSP_DIAG(JIT, "TritonTargetDispatch::compile: linked libdevice from %s", path.c_str());
      linked = true;
      break;
    }

    if (!linked) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile: WARNING — libdevice.10.bc not found, "
                "math intrinsics (__nv_sqrtf etc.) will be unresolved");
    } else {
      size_t residualCalls = inlineLinkedLibraryFunctions(*llvmModule, kernelFunctions);
      if (residualCalls > 0) {
        DSP_DIAG(JIT, "TritonTargetDispatch::compile[%lld]: %zu libdevice calls could not be inlined",
                  compileId, residualCalls);
      }
    }
  }

  // Verify the LLVM module
  std::string verifyErr;
  llvm::raw_string_ostream verifyOS(verifyErr);
  if (llvm::verifyModule(*llvmModule, &verifyOS)) {
    DSP_DIAG(JIT, "TritonTargetDispatch::compile: LLVM module verification failed: %s", verifyErr.c_str());
    return result;
  }

#if defined(HAVE_TRITON_INTEL_PASSES)
  // Phase 6 (Intel): LLVM IR -> SPIR-V through the fork's SPIRV-LLVM-Translator entry point (compiler.py make_spv),
  // which needs no LLVM target machine. The translator verifies the module (an assertion is recovered through the
  // protected region) and returns nothing when it cannot translate.
  if (target == TritonGpuTarget::INTEL) {
    DspCompilePhaseGuard phase6Guard(compileId, "LLVM_IR_TO_SPIRV", sd::graph::DSP_DIAG_JIT);
    const size_t spirKernels = countSpirKernels(*llvmModule);
    if (spirKernels != 1) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile[%lld]: the module holds %zu SPIR kernels; SPIR-V translation "
               "takes exactly one", compileId, spirKernels);
      return result;
    }
    tritonInProtectedRegion = true;
    std::string spirv = ::triton::translateLLVMIRToSPIRV(*llvmModule);
    tritonInProtectedRegion = false;
    if (spirv.empty()) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile[%lld]: SPIR-V translation FAILED (the translator's reason is on "
               "stderr)", compileId);
      return result;
    }
    result.size = spirv.size();
    result.data = new char[result.size + 1];
    std::memcpy(result.data, spirv.data(), result.size);
    static_cast<char*>(result.data)[result.size] = '\0';
    DSP_DIAG(JIT, "TritonTargetDispatch::compile: generated %zu bytes for %s (%s)", result.size,
             result.targetArch.c_str(), kIntelSpirTriple);
    DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: DONE totalElapsedMs=%lld", compileId,
             elapsedMsSince(compileStart));
    return result;
  }
#endif

  // Phase 6: LLVM IR -> target ISA
  // Initialize LLVM targets
  // Thread-safety: LLVM target initialization modifies global state
  // (TargetRegistry linked list). Must only be called once across all threads.
  static std::once_flag llvmInitFlag;
  std::call_once(llvmInitFlag, []() {
    llvm::InitializeAllTargets();
    llvm::InitializeAllTargetMCs();
    llvm::InitializeAllAsmPrinters();
  });

  // Declare outside guard scope so triple is accessible after the phase for the
  // post-phase DSP_DIAG "generated N bytes" log line.
  std::string triple;
  std::string proc;
  std::string features;

  { // DspCompilePhaseGuard scope: emits LLVM_IR_TO_ASM START/DONE automatically
    DspCompilePhaseGuard phase6Guard(compileId, "LLVM_IR_TO_ASM", sd::graph::DSP_DIAG_JIT);

    switch (target) {
      case TritonGpuTarget::NVIDIA:
        triple = "nvptx64-nvidia-cuda";
        proc = (computeCapability == 90) ? "sm_90a" : ("sm_" + std::to_string(computeCapability));
        break;
      case TritonGpuTarget::AMD:
        triple = "amdgcn-amd-amdhsa";
        // gcnArchName may carry feature suffixes ("gfx90a:xnack-"). LLVM's
        // TargetMachine wants the bare processor; the full featured string
        // goes to comgr as the ISA name during HSACO linking below.
        proc = result.targetArch.substr(0, result.targetArch.find(':'));
        break;
      default:
        // INTEL emits SPIR-V above, without a target machine.
        return result;
    }

    llvmModule->setTargetTriple(llvm::Triple(triple));

    std::string lookupError;
    auto* llvmTarget = llvm::TargetRegistry::lookupTarget(triple, lookupError);
    if (!llvmTarget) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile: LLVM target lookup failed for '%s': %s",
                triple.c_str(), lookupError.c_str());
      return result;
    }

    // Standard, not Fast: only the kernel instructions flagged contractable
    // above may fuse; Strict when the lane's policy contracts nothing. See the
    // contraction note before Phase 5b.
    llvm::TargetOptions targetOptions;
    targetOptions.AllowFPOpFusion =
        contractKernelArithmetic ? llvm::FPOpFusion::Standard : llvm::FPOpFusion::Strict;
    auto targetMachine = std::unique_ptr<llvm::TargetMachine>(
        llvmTarget->createTargetMachine(triple, proc, features,
                                         targetOptions, llvm::Reloc::PIC_));
    if (!targetMachine) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile: failed to create TargetMachine for %s/%s",
                triple.c_str(), proc.c_str());
      return result;
    }

    llvmModule->setDataLayout(targetMachine->createDataLayout());

    // Emit target code. NVIDIA: PTX assembly text, which cuModuleLoadDataEx
    // JIT-compiles directly. AMD: a relocatable AMDGCN object, which must
    // then be linked into an executable HSACO — hipModuleLoadData rejects
    // both raw objects and assembly text.
    llvm::SmallString<0> asmBuffer;
    llvm::raw_svector_ostream asmStream(asmBuffer);
    llvm::legacy::PassManager codegenPM;

    const llvm::CodeGenFileType emitFileType =
        (target == TritonGpuTarget::AMD) ? llvm::CodeGenFileType::ObjectFile
                                         : llvm::CodeGenFileType::AssemblyFile;
    if (targetMachine->addPassesToEmitFile(codegenPM, asmStream, nullptr,
                                            emitFileType)) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile: TargetMachine can't emit code for %s",
                triple.c_str());
      return result;
    }

    codegenPM.run(*llvmModule);
    std::string asmOutput(asmBuffer.begin(), asmBuffer.end());

    if (asmOutput.empty()) {
      DSP_DIAG(JIT, "TritonTargetDispatch::compile: empty output for %s", result.targetArch.c_str());
      return result;
    }

    if (target == TritonGpuTarget::AMD) {
#if defined(TRITON_HAS_COMGR)
      std::string hsaco;
      if (!linkAmdgcnObjectToHsaco(asmOutput.data(), asmOutput.size(),
                                   result.targetArch, hsaco)) {
        DSP_DIAG(JIT, "TritonTargetDispatch::compile: comgr link of AMDGCN object "
                  "to HSACO failed for %s (objectBytes=%zu)",
                  result.targetArch.c_str(), asmOutput.size());
        return result;
      }
      asmOutput.swap(hsaco);
#else
      DSP_DIAG(JIT, "TritonTargetDispatch::compile: AMD target requires amd_comgr to "
                "link AMDGCN objects into HSACO, but <amd_comgr/amd_comgr.h> was not "
                "found at build time. Install ROCm's comgr and rebuild.");
      return result;
#endif
    }

    result.size = asmOutput.size();
    result.data = new char[result.size + 1];
    std::memcpy(result.data, asmOutput.data(), result.size);
    static_cast<char*>(result.data)[result.size] = '\0';
  } // phase6Guard destructor fires here, emitting LLVM_IR_TO_ASM DONE

  DSP_DIAG(JIT, "TritonTargetDispatch::compile: generated %zu bytes for %s (%s)",
            result.size, result.targetArch.c_str(), triple.c_str());
  DSP_DIAG(COMPILE, "TritonTargetDispatch::compile[%lld]: DONE totalElapsedMs=%lld",
            compileId, elapsedMsSince(compileStart));

  return result;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
