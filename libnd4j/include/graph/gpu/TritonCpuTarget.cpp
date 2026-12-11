/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// Pass pipeline provenance
// ------------------------
// Every pass below, and its order, is lifted directly from the pinned
// triton-cpu commit (TRITON_CPU_COMMIT, libnd4j/cmake/Dependencies.cmake):
//
//   c4ccb98970bfe0fa17548b5b32def8d0de2bdc53
//   third_party/cpu/backend/compiler.py  (make_ttir/make_ttcir/make_tttcir/make_llir)
//   third_party/cpu/triton_cpu.cc        (pybind11 bindings -> exact C++ create* signatures)
//   third_party/cpu/backend/driver.py    (make_launcher -> host kernel ABI)
//
// This is a deliberate "do not guess it; extract it" requirement (see
// DSP_CPU_CODEGEN_DESIGN.md section 10). Three of compiler.py's own pass
// headers are not copied by install_triton.cmake's existing Steps 1-5 (core/
// NVIDIA/AMD/Intel) nor by its new Step 6 (CPU headers): TritonToTritonCPU/
// Passes.h, TritonCPUTransforms/Passes.h and TritonCPUToLLVM/Passes.h ship
// only as TableGen *.td inputs plus the already-built static archive
// (triton_cpu_install/lib/libtriton.a); their generated C++ headers are not
// installed anywhere in this tree. Per-commit header regeneration would
// require bumping the triton-cpu dependency's managed revision suffix in
// Dependencies.cmake and forcing a reinstall -- a full triton-cpu/LLVM
// rebuild (30-45 minutes), not a 30-second incremental one. The cheaper,
// coordinator-sanctioned alternative taken here: forward-declare the exact
// `mlir::triton::cpu::create*` factory signatures confirmed by
// `nm -C --defined-only` against the real, already-built libtriton.a (every
// symbol below was verified present) and cross-checked against triton_cpu.cc's
// pybind11 call sites for argument order/defaults. No stubs: every declared
// function is a real, linkable symbol in libtriton.a.
//
// P0 scope: this pipeline omits the optional ukernel lowering
// (createUkernelOpsToOneDNNLLVMPass / createUkernelOpsToXSMMLLVMPass),
// AMX dot lowering, and vector-math-library substitution
// (createMathToVecLibPass) that compiler.py gates behind
// cpu_backend_opt.{ukernels,amx_int8,...,vec_lib}. Those are the pinned
// commit's own *optional* fast paths, not requirements of the baseline
// correctness pipeline (compiler.py always has an "else" branch to the
// generic lowering used here: createConvertDotToFMA + libm elementwise
// math). They are the natural WS-L follow-up once this lane produces
// correct output.

#include <config.h>

#if HAVE_TRITON && HAVE_TRITON_CPU

#include <graph/gpu/TritonCpuTarget.h>
#include <graph/gpu/JitArtifactDiskCache.h>
#include <triton_lowering_abi.h>
#include <graph/DspDiagnostics.h>
#include <system/Environment.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

// ─── Triton core + TritonCPU dialect (installed headers; see
//     install_triton.cmake's CPU-header Step 6 and the core Steps 1-2) ──────
#include <triton/Dialect/Triton/IR/Dialect.h>
#include <triton/Dialect/Triton/Transforms/Passes.h>
#include <triton/Dialect/TritonCPU/IR/Dialect.h>
#include <ScalarizePass/ScalarizeInterfaceImpl.h>
#include <graph/MlirContextSetup.h>

// ─── MLIR core / standard conversion + transform passes. These headers are
//     all present in triton-cpu's own vendored LLVM/MLIR install
//     (triton_cpu_llvm_install) -- confirmed by direct Glob/grep against
//     that tree, not assumed from the generic HAVE_MLIR pipeline's
//     (possibly different) LLVM version. See TritonTargetDispatch.cpp for
//     the GPU-side sibling that already relies on this same unconditional
//     (non-version-gated) include style within the Triton-vendored LLVM. ──
#include <mlir/Bytecode/BytecodeWriter.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Transforms/Passes.h>
#include <mlir/Conversion/Passes.h>
#include <mlir/Conversion/VectorToSCF/VectorToSCF.h>
#include <mlir/Dialect/MemRef/Transforms/Passes.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>
#include <mlir/passes/BFloat16Storage.h>
#include <mlir/Target/LLVMIR/Dialect/All.h>
#include <mlir/Target/LLVMIR/Export.h>
#include <mlir/ExecutionEngine/ExecutionEngine.h>

#include <llvm/Support/FileSystem.h>
#include <llvm/Support/raw_ostream.h>

#include <optional>
// Host triple/features: the same authority compiler.py's
// llvm.get_cpu_tripple()/get_cpu_features() bindings read (python/src/llvm.cc).
#ifdef SD_MLIR_HAS_HOST_TARGETPARSER
#include <llvm/TargetParser/Host.h>
#elif defined(SD_MLIR_HAS_HOST_SUPPORT)
#include <llvm/Support/Host.h>
#else
#error "Triton CPU requires LLVM host detection (SD_MLIR_HAS_HOST_TARGETPARSER or SD_MLIR_HAS_HOST_SUPPORT from FindMLIR.cmake)"
#endif

// ─── mlir/runtime/MLIREngine.h: the shared, already-exported JIT-engine
//     builder (Strict FP-fusion pinned, host runtime symbols registered).
//     See its file comment -- it was exported specifically for this caller.
#include <mlir/runtime/MLIREngine.h>

// ─── Forward declarations: real, linkable `mlir::triton::cpu::create*`
//     factories whose generated headers are not installed in this tree
//     (see the file comment above). Signatures verified against
//     `nm -C --defined-only libtriton.a` and third_party/cpu/triton_cpu.cc
//     at the pinned commit. Every one returns `std::unique_ptr<mlir::Pass>`,
//     the standard MLIR pass-factory convention (also used by every
//     already-installed mlir::create*Pass() this file calls below).
//
//     These MUST be declared inside the real `mlir::triton::cpu` namespace
//     (matching libtriton.a's actual mangled symbols exactly), not a local
//     alias namespace -- a declaration in any other namespace compiles
//     cleanly but produces an unresolved-symbol link failure against
//     libtriton.a, since the mangled name encodes the namespace. ─────────
namespace mlir {
namespace triton {
namespace cpu {

// TritonToTritonCPU/Passes.h
std::unique_ptr<::mlir::Pass> createScalarizeUsingForOpPass(bool skipGatherScatter);
std::unique_ptr<::mlir::Pass> createConvertMemoryOps(bool useGatherScatter);
std::unique_ptr<::mlir::Pass> createConvertPtrOps();
std::unique_ptr<::mlir::Pass> createConvertElementwiseOps();
std::unique_ptr<::mlir::Pass> createConvertElemManipOps();
std::unique_ptr<::mlir::Pass> createConvertDotOp();
std::unique_ptr<::mlir::Pass> createConvertHistogramOp();
std::unique_ptr<::mlir::Pass> createConvertReductionOp(bool useReduction, bool useMultiDim);
std::unique_ptr<::mlir::Pass> createConvertScanOp();
std::unique_ptr<::mlir::Pass> createConvertControlFlowOps();
std::unique_ptr<::mlir::Pass> createConvertAtomicOps();
std::unique_ptr<::mlir::Pass> createConvertDebugOps();

// TritonCPUTransforms/Passes.h
std::unique_ptr<::mlir::Pass> createCanonicalize();
std::unique_ptr<::mlir::Pass> createOptimizeMasks();
std::unique_ptr<::mlir::Pass> createConvertDotToFMA();
std::unique_ptr<::mlir::Pass> createConvertDotGeneric();
std::unique_ptr<::mlir::Pass> createConvertUnsupportedOps(bool promoteBf16ToFp32,
                                                           bool convertMixedPrecisionMatmul,
                                                           bool promoteLibMathToFp32);
std::unique_ptr<::mlir::Pass> createDecomposeFpConversions(bool decomposeBf16Conv,
                                                            bool decomposeFp8Conv);
std::unique_ptr<::mlir::Pass> createLowerMultiReductionPass();

// TritonCPUToLLVM/Passes.h
std::unique_ptr<::mlir::Pass> createFuncOpToLLVMPass();
std::unique_ptr<::mlir::Pass> createGetProgramIdOpToLLVMPass();
std::unique_ptr<::mlir::Pass> createMemoryOpToLLVMPass();
std::unique_ptr<::mlir::Pass> createAtomicOpsToLLVMPass();
std::unique_ptr<::mlir::Pass> createDebugOpsToLLVMPass();

}  // namespace cpu
}  // namespace triton
}  // namespace mlir

namespace sd {
namespace graph {

namespace {

std::once_flag dialectRegistrationFlag;
std::atomic<bool> dialectRegistrationOk{false};

// Loading the TritonCPU dialect (and its Triton-core dependency) is the one
// precondition every pass below needs, exactly as triton_cpu.cc's own
// load_dialects() does for the Python-driven compiler. Doing it against a
// throwaway context at process start -- rather than against every caller's
// real module -- means a broken install (mismatched libtriton.a /
// TritonCPU headers) fails isReady() cheaply instead of failing deep inside
// a real compile().
// The ONE shared libnd4j dialect-extension set (graph/MlirContextSetup.h) plus
// the external models only Triton-CPU's own passes query: the ScalarizeInterface
// models createScalarizeUsingForOpPass needs on the Triton ops, registered by
// triton_cpu.cc's load_dialects() for the Python-driven compiler as well.
// compile() runs the TTIR inliner and the *-to-LLVM conversions in ONE
// PassManager, and PassManager::run loads every pass's dependent dialects
// (llvm among them) before the inliner runs. Without the shared llvm inliner
// interface the inliner's interface collection aborted the process.
void registerTritonCpuExtensions(mlir::DialectRegistry& registry) {
  sd::graph::registerSharedMlirExtensions(registry);
  mlir::triton::cpu::registerTritonOpScalarizeExternalModels(registry);
}

void registerDialectsOnce() {
  std::call_once(dialectRegistrationFlag, [] {
    mlir::DialectRegistry registry;
    registerTritonCpuExtensions(registry);
    mlir::MLIRContext probe(registry);
    probe.getOrLoadDialect<mlir::triton::cpu::TritonCPUDialect>();
    probe.getOrLoadDialect<mlir::triton::TritonDialect>();
    probe.getOrLoadDialect<mlir::vector::VectorDialect>();
    probe.getOrLoadDialect<mlir::arith::ArithDialect>();
    probe.getOrLoadDialect<mlir::math::MathDialect>();
    dialectRegistrationOk =
        probe.getLoadedDialect<mlir::triton::cpu::TritonCPUDialect>() != nullptr;
  });
}

// ── Phase 1: TTIR cleanup (compiler.py make_ttir). Mirrors
//    TritonTargetDispatch::compile()'s own "Phase 1 TTIR optimizations" for
//    the GPU targets -- same ops, same order, run again here because this
//    is a separate PassManager over the CPU path. ───────────────────────
void addTtirPasses(mlir::PassManager& pm) {
  pm.addPass(mlir::createInlinerPass());
  pm.addPass(mlir::triton::createTritonCombineOps());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::triton::createTritonReorderBroadcast());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createLoopInvariantCodeMotionPass());
  pm.addPass(mlir::createSymbolDCEPass());
}

// ── Phase 2: TTIR -> TTCIR (TritonCPU dialect), compiler.py make_ttcir. ──
void addTtcirPasses(mlir::PassManager& pm) {
  pm.addPass(mlir::triton::cpu::createScalarizeUsingForOpPass(/*skipGatherScatter=*/true));
  pm.addPass(mlir::triton::cpu::createConvertMemoryOps(/*useGatherScatter=*/true));
  pm.addPass(mlir::triton::cpu::createConvertPtrOps());
  pm.addPass(mlir::triton::cpu::createConvertElementwiseOps());
  pm.addPass(mlir::triton::cpu::createConvertElemManipOps());
  pm.addPass(mlir::triton::cpu::createConvertDotOp());
  pm.addPass(mlir::triton::cpu::createConvertHistogramOp());
  pm.addPass(mlir::triton::cpu::createConvertReductionOp(/*useReduction=*/true, /*useMultiDim=*/false));
  pm.addPass(mlir::triton::cpu::createConvertScanOp());
  pm.addPass(mlir::triton::cpu::createConvertControlFlowOps());
  pm.addPass(mlir::triton::cpu::createConvertAtomicOps());
  pm.addPass(mlir::triton::cpu::createConvertDebugOps());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());
  pm.addPass(mlir::createCanonicalizerPass());
}

// The Triton CPU kernels' bit-moving ops for the shared bf16 storage lowering
// (mlir/passes/BFloat16Storage.h): every vector-dialect op except the ones
// that compute on their elements (contraction, reductions, fma, outer
// product, scan), plus ub.poison (a bf16 transfer padding). A computing
// vector op still on bf16 is rejected by the pass, never run on raw bits.
bool tritonCpuBFloat16BitMover(mlir::Operation* op) {
  if (llvm::isa<mlir::ub::PoisonOp>(op)) return true;
  mlir::Dialect* dialect = op->getDialect();
  if (dialect == nullptr || !llvm::isa<mlir::vector::VectorDialect>(dialect)) return false;
  return !llvm::isa<mlir::vector::ContractionOp, mlir::vector::ReductionOp, mlir::vector::MultiDimReductionOp,
                    mlir::vector::FMAOp, mlir::vector::OuterProductOp, mlir::vector::ScanOp>(op);
}

// The CPU target's host math call. The shared emitter names a C math function
// for every target the same way (emitLibdeviceMath: the target's extern-math
// prefix plus the libm name, empty prefix on CPU), so on this target a
// triton_cpu.extern_elementwise carries a scalar host symbol such as tanhf.
// triton-cpu's own lowering (MathToVecLib) only maps vector library names
// (libsleef/libmvec), whose results differ from native's per-element libm call.
// This applies the symbol once per element in a loop over the flattened
// vector -- native's own semantics, and IR whose size does not grow with the
// program's position count -- resolved by the JIT's host symbol lookup.
struct HostMathCallLowering : public mlir::OpRewritePattern<mlir::triton::cpu::ExternElementwiseOp> {
  using mlir::OpRewritePattern<mlir::triton::cpu::ExternElementwiseOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::triton::cpu::ExternElementwiseOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    const mlir::Location loc = op.getLoc();
    auto vector = llvm::dyn_cast<mlir::VectorType>(op.getType());
    const mlir::Type element = vector ? vector.getElementType() : op.getType();
    llvm::SmallVector<mlir::Type> scalarOperands;
    for (mlir::Value src : op.getSrcs()) {
      auto srcVector = llvm::dyn_cast<mlir::VectorType>(src.getType());
      scalarOperands.push_back(srcVector ? srcVector.getElementType() : src.getType());
    }
    const mlir::func::FuncOp callee = hostMathDeclaration(op, rewriter, scalarOperands, element);
    if (!vector) {
      rewriter.replaceOpWithNewOp<mlir::func::CallOp>(op, callee, op.getSrcs());
      return mlir::success();
    }
    const int64_t count = vector.getNumElements();
    llvm::SmallVector<mlir::Value> flatSrcs;
    for (mlir::Value src : op.getSrcs()) {
      const mlir::Type srcElement = llvm::cast<mlir::VectorType>(src.getType()).getElementType();
      flatSrcs.push_back(rewriter.create<mlir::vector::ShapeCastOp>(loc, mlir::VectorType::get({count}, srcElement), src));
    }
    const auto flatType = mlir::VectorType::get({count}, element);
    const mlir::Value init = rewriter.create<mlir::arith::ConstantOp>(loc, flatType, rewriter.getZeroAttr(flatType));
    const mlir::Value lower = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
    const mlir::Value upper = rewriter.create<mlir::arith::ConstantIndexOp>(loc, count);
    const mlir::Value step = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
    auto loop = rewriter.create<mlir::scf::ForOp>(
        loc, lower, upper, step, mlir::ValueRange{init},
        [&](mlir::OpBuilder& b, mlir::Location l, mlir::Value index, mlir::ValueRange carried) {
          llvm::SmallVector<mlir::Value> args;
          for (mlir::Value src : flatSrcs) args.push_back(b.create<mlir::vector::ExtractOp>(l, src, mlir::OpFoldResult(index)));
          const mlir::Value value = b.create<mlir::func::CallOp>(l, callee, args).getResult(0);
          b.create<mlir::scf::YieldOp>(l, b.create<mlir::vector::InsertOp>(l, value, carried[0], mlir::OpFoldResult(index))
                                              .getResult());
        });
    mlir::Value result = loop.getResult(0);
    if (vector.getRank() != 1) result = rewriter.create<mlir::vector::ShapeCastOp>(loc, vector, result);
    rewriter.replaceOp(op, result);
    return mlir::success();
  }

  // The module's one private declaration of the op's symbol, created on first use.
  static mlir::func::FuncOp hostMathDeclaration(mlir::triton::cpu::ExternElementwiseOp op,
                                                mlir::PatternRewriter& rewriter,
                                                llvm::ArrayRef<mlir::Type> operands, mlir::Type result) {
    auto module = op->getParentOfType<mlir::ModuleOp>();
    const llvm::StringRef symbol = op.getSymbol();
    if (auto existing = module.lookupSymbol<mlir::func::FuncOp>(symbol)) return existing;
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    auto declaration = rewriter.create<mlir::func::FuncOp>(rewriter.getUnknownLoc(), symbol,
                                                           rewriter.getFunctionType(operands, result));
    declaration.setPrivate();
    return declaration;
  }
};

struct HostMathCallLoweringPass
    : public mlir::PassWrapper<HostMathCallLoweringPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HostMathCallLoweringPass)

  llvm::StringRef getArgument() const override { return "sd-triton-cpu-host-math-calls"; }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::func::FuncDialect, mlir::scf::SCFDialect, mlir::arith::ArithDialect,
                    mlir::vector::VectorDialect>();
  }

  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<HostMathCallLowering>(&getContext());
    if (mlir::failed(mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) signalPassFailure();
  }
};

// A scalar tt.load / tt.store stays a tt op through TTCIR (ConvertMemoryOps
// lowers only tensor accesses; the LLVM lowering emits llvm.load/llvm.store of
// the value type). For bf16 that would hand a bfloat value to LLVM, which the
// shared bf16 storage lowering forbids (every bf16 carrier moves raw 16-bit
// bits). So a scalar bf16 access moves its bits through an i16 view of the
// same pointer -- tt.bitcast between scalar pointers is a no-op in the LLVM
// lowering -- with an arith.bitcast at the value boundary, which the storage
// lowering's own patterns fold.
mlir::Value bfloat16BitsPointer(mlir::PatternRewriter& rewriter, mlir::Location loc, mlir::Value pointer) {
  auto type = llvm::cast<mlir::triton::PointerType>(pointer.getType());
  const auto bits = mlir::triton::PointerType::get(rewriter.getI16Type(), type.getAddressSpace());
  return rewriter.create<mlir::triton::BitcastOp>(loc, bits, pointer);
}

struct ScalarBFloat16LoadAsBits : public mlir::OpRewritePattern<mlir::triton::LoadOp> {
  using mlir::OpRewritePattern<mlir::triton::LoadOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::triton::LoadOp op, mlir::PatternRewriter& rewriter) const override {
    if (!llvm::isa<mlir::BFloat16Type>(op.getType()) || !llvm::isa<mlir::triton::PointerType>(op.getPtr().getType()))
      return mlir::failure();
    const mlir::Location loc = op.getLoc();
    const mlir::Value pointer = bfloat16BitsPointer(rewriter, loc, op.getPtr());
    mlir::Value other = op.getOther();
    if (other) other = rewriter.create<mlir::arith::BitcastOp>(loc, rewriter.getI16Type(), other);
    auto bits = rewriter.create<mlir::triton::LoadOp>(loc, pointer, op.getMask(), other, op.getCache(), op.getEvict(),
                                                      op.getIsVolatile());
    rewriter.replaceOpWithNewOp<mlir::arith::BitcastOp>(op, op.getType(), bits.getResult());
    return mlir::success();
  }
};

struct ScalarBFloat16StoreAsBits : public mlir::OpRewritePattern<mlir::triton::StoreOp> {
  using mlir::OpRewritePattern<mlir::triton::StoreOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::triton::StoreOp op, mlir::PatternRewriter& rewriter) const override {
    if (!llvm::isa<mlir::BFloat16Type>(op.getValue().getType()) ||
        !llvm::isa<mlir::triton::PointerType>(op.getPtr().getType()))
      return mlir::failure();
    const mlir::Location loc = op.getLoc();
    const mlir::Value pointer = bfloat16BitsPointer(rewriter, loc, op.getPtr());
    const mlir::Value bits = rewriter.create<mlir::arith::BitcastOp>(loc, rewriter.getI16Type(), op.getValue());
    rewriter.replaceOpWithNewOp<mlir::triton::StoreOp>(op, pointer, bits, op.getMask(), op.getCache(), op.getEvict());
    return mlir::success();
  }
};

struct ScalarBFloat16AccessAsBitsPass
    : public mlir::PassWrapper<ScalarBFloat16AccessAsBitsPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScalarBFloat16AccessAsBitsPass)

  llvm::StringRef getArgument() const override { return "sd-triton-cpu-scalar-bf16-access-as-bits"; }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::triton::TritonDialect>();
  }

  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<ScalarBFloat16LoadAsBits, ScalarBFloat16StoreAsBits>(&getContext());
    if (mlir::failed(mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) signalPassFailure();
  }
};

// ── Phase 3: TTCIR -> TTTCIR (optimized TritonCPU), compiler.py
//    make_tttcir. P0 scope omits the ukernel/AMX/aarch64-dot-product
//    optional branches (see file comment). The host-feature gates compiler.py
//    applies to the branches kept here are applied the same way
//    (TritonCpuTarget::pipelineFeatures): ConvertDotToFMA only with avx512f,
//    ConvertDotGeneric always; bf16 promotion only on x86_64 without
//    avx512bf16. bf16 conversions take the shared bf16 software lowering on
//    every host instead of compiler.py's decomposition (see below). ─────────
void addTttcirPasses(mlir::PassManager& pm) {
  const TritonCpuTarget::PipelineFeatures& features = TritonCpuTarget::pipelineFeatures();
  pm.addPass(mlir::triton::cpu::createCanonicalize());
  pm.addPass(mlir::triton::cpu::createOptimizeMasks());
  pm.addPass(mlir::createCanonicalizerPass());
  if (features.convertDotToFma) pm.addPass(mlir::triton::cpu::createConvertDotToFMA());
  pm.addPass(mlir::triton::cpu::createConvertDotGeneric());
  // convert_mixed_precision_matmul and promote_lib_math_to_fp32 are
  // unconditionally True in compiler.py (no mixed-precision matmul lowering,
  // no FP8/FP16/BF16 math library).
  pm.addPass(mlir::triton::cpu::createConvertUnsupportedOps(features.promoteBf16ToFp32,
                                                          /*convertMixedPrecisionMatmul=*/true,
                                                          /*promoteLibMathToFp32=*/true));
  // Every library math call is f32 or f64 now; apply its host symbol per element.
  pm.addPass(std::make_unique<HostMathCallLoweringPass>());
  // bf16 <-> f32 conversions are NOT decomposed by triton-cpu's own pattern:
  // its f32 -> bf16 rewrite truncates (round toward zero), while native
  // bfloat16::operator=(float) rounds to nearest even with the 0x7FC0 quiet
  // NaN. The shared bf16 software lowering below (the one MLIR CPU and Vulkan
  // run) expands them with native's rounding and stores every bf16 value --
  // scalar or vector -- as raw 16-bit bits, so no bfloat value reaches LLVM.
  // Without that, a bf16 vector that only moves (a broadcast, a select, a
  // bitcast pair split by a vector op) is still promoted to f32 by a code
  // generator with no bf16 instructions, and the bitcast back becomes one
  // __truncsfbf2 libcall per lane: minutes of register coalescing over a
  // 1024-lane kernel, then an unresolvable symbol. Same on every host, as for
  // MLIR CPU (an AArch64 host without FEAT_BF16 legalizes the same way).
  pm.addPass(mlir::triton::cpu::createDecomposeFpConversions(/*decomposeBf16Conv=*/false,
                                                           /*decomposeFp8Conv=*/true));
  // Scalar bf16 tt.load/tt.store move raw bits, like every other bf16 carrier.
  pm.addPass(std::make_unique<ScalarBFloat16AccessAsBitsPass>());
  sd::mlirpasses::addBFloat16SoftwareLowering(pm, "Triton CPU", &tritonCpuBFloat16BitMover);
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());
  pm.addPass(mlir::createCanonicalizerPass());
}

// ── Phase 4: TTTCIR -> LLIR (the `llvm` MLIR dialect), compiler.py
//    make_llir. P0 scope omits vec_lib math-library substitution (plain
//    libm is used instead, via createConvertMathToLibmPass) and the debug
//    DIScope pass (no source-level debug info is attached in this
//    pipeline yet). Pass anchoring, nesting and options follow triton_cpu.cc's
//    add_* bindings exactly: every pass here is ModuleOp-anchored or
//    op-agnostic EXCEPT LowerMultiReduction, which TritonCPUToLLVM/Passes.td
//    anchors on mlir::triton::FuncOp (tt.func). Adding it to the module-level
//    PassManager failed every compile ("trying to schedule pass
//    'LowerMultiReduction' on an unsupported operation"), so the self-check
//    failed and "Triton CPU" never became an available graph backend. ────
void addDirectCpuLlirPasses(mlir::PassManager& pm) {
  pm.addPass(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::createConvertIndexToLLVMPass());
  pm.addPass(mlir::createConvertMathToLLVMPass());
  {
    mlir::ConvertVectorToLLVMPassOptions opts;
    opts.reassociateFPReductions = false;
    opts.x86 = true;
    opts.vectorContractLowering = mlir::vector::VectorContractLowering::OuterProduct;
    pm.addPass(mlir::createConvertVectorToLLVMPass(opts));
  }
  pm.addPass(mlir::createArithToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass());
  pm.addPass(mlir::createConvertControlFlowToLLVMPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());
}

void addLlirPasses(mlir::PassManager& pm) {
  // add_lower_vector_multi_dim: nested on tt.func (kernels are still tt.func
  // until createFuncOpToLLVMPass below).
  pm.addNestedPass<mlir::triton::FuncOp>(mlir::triton::cpu::createLowerMultiReductionPass());
  pm.addPass(mlir::memref::createExpandStridedMetadataPass());
  {
    // add_vector_to_scf(pm, full_unroll=True, target_rank=1, lower_tensors=False).
    mlir::VectorTransferToSCFOptions opts;
    opts.setTargetRank(1);
    opts.enableFullUnroll(true);
    opts.enableLowerTensors(false);
    pm.addPass(mlir::createConvertVectorToSCFPass(opts));
  }
  pm.addPass(mlir::createLowerAffinePass());
  // This LLVM install (triton_cpu_llvm_install) names the SCF->CF pass
  // createSCFToControlFlowPass (confirmed directly against its installed
  // mlir/Conversion/Passes.h.inc) rather than the createConvertSCFToCFPass
  // name used by older MLIR releases -- see MLIREngine.cpp's
  // SD_MLIR_CREATE_SCF_TO_CF_PASS() macro for the same split against the
  // separate HAVE_MLIR-pipeline LLVM install, which may be pinned to a
  // different version than this Triton-vendored one.
  pm.addPass(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::createConvertIndexToLLVMPass());
  pm.addPass(mlir::triton::cpu::createFuncOpToLLVMPass());
  pm.addPass(mlir::triton::cpu::createGetProgramIdOpToLLVMPass());
  pm.addPass(mlir::triton::cpu::createMemoryOpToLLVMPass());
  pm.addPass(mlir::triton::cpu::createAtomicOpsToLLVMPass());
  pm.addPass(mlir::triton::cpu::createDebugOpsToLLVMPass());
  pm.addPass(mlir::createConvertMathToLLVMPass());
  pm.addPass(mlir::createConvertMathToLibmPass());
  {
    // add_vector_to_llvmir(pm, reassoc_fp_reduction=enable_fast_math=False):
    // the binding also enables the x86 vector dialect lowering and lowers
    // vector.contract through outer products (the Dot default takes too long
    // to compile on arm, per the binding's own comment).
    mlir::ConvertVectorToLLVMPassOptions opts;
    opts.reassociateFPReductions = false;
    opts.x86 = true;
    opts.vectorContractLowering = mlir::vector::VectorContractLowering::OuterProduct;
    pm.addPass(mlir::createConvertVectorToLLVMPass(opts));
  }
  pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  pm.addPass(mlir::createArithToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass());
  pm.addPass(mlir::createUBToLLVMConversionPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());
}

// The GPU targets' dump convention (TritonTargetDispatch.cpp's ttgir dump):
// with nd4j.triton.dumpDir / ND4J_TRITON_DUMP_DIR set, write `module` as
// <dir>/tritoncpu_<entryPoint>_<stage>.mlir. Off (no I/O at all) by default.
void dumpTritonCpuModule(mlir::ModuleOp module, const std::string& entryPoint, const char* stage) {
  const std::string dir = sd::Environment::getInstance().tritonDumpDir();
  if (dir.empty()) return;
  const std::string path = dir + (dir.back() == '/' ? "" : "/") + "tritoncpu_" + entryPoint + "_" + stage + ".mlir";
  // The dump directory is created on demand: a missing one must not silently drop every dump.
  std::error_code error = llvm::sys::fs::create_directories(dir);
  if (error) {
    DSP_DIAG(COMPILE, "TritonCpuTarget: cannot create %s: %s", dir.c_str(), error.message().c_str());
    return;
  }
  llvm::raw_fd_ostream out(path, error, llvm::sys::fs::OF_Text);
  if (error) {
    DSP_DIAG(COMPILE, "TritonCpuTarget: cannot write %s: %s", path.c_str(), error.message().c_str());
    return;
  }
  module->print(out);
  DSP_DIAG(COMPILE, "TritonCpuTarget: wrote %s", path.c_str());
}

}  // namespace

bool TritonCpuTarget::isReady() {
  registerDialectsOnce();
  return dialectRegistrationOk.load();
}

const TritonCpuTarget::PipelineFeatures& TritonCpuTarget::pipelineFeatures() {
  static const PipelineFeatures features = [] {
    PipelineFeatures result;
    // compiler.py: cpu_arch = llvm.get_cpu_tripple().split("-")[0].
    const std::string triple = llvm::sys::getProcessTriple();
    result.arch = triple.substr(0, triple.find('-'));
    // compiler.py: cpu_features = llvm.get_cpu_features(), the enabled
    // entries of getHostCPUFeatures().
    bool avx512f = false;
    bool avx512bf16 = false;
    for (const auto& feature : llvm::sys::getHostCPUFeatures()) {
      if (!feature.second) continue;
      if (feature.first() == "avx512f") avx512f = true;
      if (feature.first() == "avx512bf16") avx512bf16 = true;
    }
    const bool x86_64 = result.arch == "x86_64";
    result.convertDotToFma = avx512f;
    result.promoteBf16ToFp32 = x86_64 && !avx512bf16;
    // No ';' or '=': this text sits inside DeviceProfile::profileKey()'s
    // "device=" member (';'-separated key=value capability ABI). "bf16rne":
    // every kernel's bf16 conversions come from the shared bf16 software
    // lowering (round to nearest even, addTttcirPasses), never triton-cpu's
    // truncating decomposition -- so no artifact built under that pipeline is
    // reused.
    result.identity = result.arch + "+dotfma" + (result.convertDotToFma ? "1" : "0") +
                      "+bf16promote" + (result.promoteBf16ToFp32 ? "1" : "0") + "+bf16rne";
    return result;
  }();
  return features;
}

namespace {

// Match TritonGraphBackend_compile.cu's 64 MiB worker stack: JVM threads run
// with a 1 MiB default stack (-Xss), which overflows inside MLIR/LLVM lowering,
// bytecode serialization, and execution of large unrolled kernels (e.g.
// bounded-unroll dense recurrences with ~4096 terms).
constexpr size_t kTritonCpuCompileStackSize = 64 * 1024 * 1024;
constexpr size_t kTritonCpuLargeStackObjThreshold = 65536;

std::atomic<bool> g_hasLargeStackKernel{false};
std::mutex g_largeStackKernelMtx;

std::unordered_set<const void*>& largeStackKernelSet() {
  static auto* set = new std::unordered_set<const void*>();
  return *set;
}

}  // namespace

void markTritonCpuLargeStackKernel(const void* fn) {
  if (fn == nullptr) return;
  std::lock_guard<std::mutex> lock(g_largeStackKernelMtx);
  largeStackKernelSet().insert(fn);
  g_hasLargeStackKernel.store(true, std::memory_order_release);
}

bool isTritonCpuLargeStackKernel(const void* fn) {
  if (fn == nullptr || !g_hasLargeStackKernel.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> lock(g_largeStackKernelMtx);
  return largeStackKernelSet().count(fn) != 0;
}

void runOnTritonCpuCompileStack(const std::function<void()>& body) {
  struct WorkerArg {
    const std::function<void()>* body;
    std::exception_ptr error;
  };
  WorkerArg arg{&body, nullptr};
#ifdef _WIN32
  HANDLE handle = CreateThread(
      nullptr, kTritonCpuCompileStackSize,
      [](LPVOID raw) -> DWORD {
        auto* a = static_cast<WorkerArg*>(raw);
        try {
          (*a->body)();
        } catch (...) {
          a->error = std::current_exception();
        }
        return 0;
      },
      &arg, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
  if (handle != nullptr) {
    WaitForSingleObject(handle, INFINITE);
    CloseHandle(handle);
    if (arg.error) std::rethrow_exception(arg.error);
    return;
  }
  DSP_DIAG(COMPILE, "TritonCpuTarget: CreateThread failed for 64MiB compile stack (err=%lu), running inline",
           GetLastError());
#else
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setstacksize(&attributes, kTritonCpuCompileStackSize);
  pthread_t thread;
  const int rc = pthread_create(
      &thread, &attributes,
      [](void* raw) -> void* {
        auto* a = static_cast<WorkerArg*>(raw);
        try {
          (*a->body)();
        } catch (...) {
          a->error = std::current_exception();
        }
        return nullptr;
      },
      &arg);
  pthread_attr_destroy(&attributes);
  if (rc == 0) {
    pthread_join(thread, nullptr);
    if (arg.error) std::rethrow_exception(arg.error);
    return;
  }
  DSP_DIAG(COMPILE, "TritonCpuTarget: pthread_create failed for 64MiB compile stack (rc=%d), running inline", rc);
#endif
  body();
}

static TritonCpuKernel compileTritonCpuKernelWithObjOnStack(mlir::ModuleOp module, const std::string& entryPoint,
                                                            std::vector<char>* outObjBytes) {
  if (outObjBytes != nullptr) outObjBytes->clear();
  auto& env = sd::Environment::getInstance();
  const bool verbose = env.tritonVerbose();

  if (!TritonCpuTarget::isReady()) {
    DSP_DIAG(COMPILE, "TritonCpuTarget::compile: TritonCPU dialect failed to load "
              "(install mismatch between libtriton.a and installed TritonCPU headers)");
    return TritonCpuKernel();
  }
  if (!module) {
    DSP_DIAG(COMPILE, "TritonCpuTarget::compile: null TTIR module");
    return TritonCpuKernel();
  }

  // LLVM's TargetMachine/pass-registry global state is not thread-safe
  // (TritonTargetDispatch::compile's own compileMtx comment explains the
  // exact crash signature: "malloc_consolidate(): invalid chunk size"
  // under concurrent codegen). Serialize for the same reason here.
  static std::mutex compileMtx;
  std::lock_guard<std::mutex> compileLock(compileMtx);

  // Deduplicate identical TTIR kernels across repeated layers/slots (e.g. 24-layer
  // transformers emit byte-identical TTIR differing only in the slot-scoped entryPoint
  // symbol name). Checking the canonicalized TTIR string BEFORE loading TritonCPU/Linalg
  // dialects or running LLVM ORC JIT turns ~2,800 redundant JIT compiles into ~50.
  // Immortal heap cache (matching MLIREngine::getInstance): destroying cached
  // mlir::ExecutionEngine instances during __cxa_finalize tears down LLJIT
  // after libLLVM static registries have already been destroyed.
  struct CachedTritonCpuKernel {
    TritonCpuKernel kernel;
    std::shared_ptr<const std::vector<char>> objBytes;
  };
  static auto* kernelCachePtr = new std::unordered_map<std::string, CachedTritonCpuKernel>();
  auto& kernelCache = *kernelCachePtr;
  constexpr size_t kMaxCachedKernels = 4096;
  const bool bypassCache =
      !env.tritonDumpDir().empty() ||
      (DSP_DIAG_ENABLED(JIT) &&
       sd::graph::DspDiagnostics::getInstance().getLevel() == sd::graph::DSP_LEVEL_FULL);
  std::string cacheKey;
  constexpr const char* kCanonicalEntry = "__triton_cpu_cached_entry__";
  const bool directLlir = module->hasAttr("sd.triton_cpu_direct");
  mlir::MLIRContext* ctx = module.getContext();
  bool renamedToCanonical = false;
  JitArtifactRequest diskReq;
  if (!bypassCache && !entryPoint.empty()) {
    // Rename the public kernel entry point to kCanonicalEntry BEFORE hashing/serializing so
    // identical layers/slots share one cached ELF object without scanning/mutating a printed
    // ASCII IR string.
    for (mlir::Operation& op : module.getBody()->getOperations()) {
      auto symAttr = op.getAttrOfType<mlir::StringAttr>(mlir::SymbolTable::getSymbolAttrName());
      if (symAttr && symAttr.getValue() == entryPoint) {
        op.setAttr(mlir::SymbolTable::getSymbolAttrName(), mlir::StringAttr::get(ctx, kCanonicalEntry));
        renamedToCanonical = true;
        break;
      }
    }
    bool usedBytecode = false;
    {
      llvm::raw_string_ostream irOs(cacheKey);
      if (renamedToCanonical &&
          mlir::succeeded(mlir::writeBytecodeToFile(module.getOperation(), irOs,
                                                    mlir::BytecodeWriterConfig("triton-cpu")))) {
        irOs.flush();
        usedBytecode = true;
      } else {
        cacheKey.clear();
        module.print(irOs);
        irOs.flush();
        if (!renamedToCanonical) {
          const std::string symNeedle = "@" + entryPoint;
          const std::string symPlaceholder = std::string("@") + kCanonicalEntry;
          size_t pos = 0;
          while ((pos = cacheKey.find(symNeedle, pos)) != std::string::npos) {
            cacheKey.replace(pos, symNeedle.size(), symPlaceholder);
            pos += symPlaceholder.size();
          }
        }
      }
    }
    auto it = kernelCache.find(cacheKey);
    if (it != kernelCache.end() && it->second.kernel.isValid()) {
      if (outObjBytes != nullptr && it->second.objBytes != nullptr) {
        *outObjBytes = *it->second.objBytes;
      }
      DSP_DIAG(COMPILE, "TritonCpuTarget::compile: TTIR cache HIT for '%s' (cacheSize=%zu)",
               entryPoint.c_str(), kernelCache.size());
      return it->second.kernel;
    }

    // Check centralized JitArtifactDiskCache (KernelArtifactStore, ADR-0191) BEFORE running
    // any Triton-CPU lowering passes or LLVM codegen.
    static const std::string kDiskCompilerVersion =
        sd::mlir_runtime::strictFusionCompilerVersion() + ":" + LIBND4J_TRITON_LOWERING_ABI;
    static const std::string kDiskTargetArch = sd::mlir_runtime::hostStrictFusionArchKey();
    diskReq.engine = "triton-cpu";
    diskReq.compilerVersion = kDiskCompilerVersion;
    diskReq.targetArch = kDiskTargetArch;
    diskReq.options = {
        std::string("direct=") + (directLlir ? "1" : "0"),
        "opt=2",
        std::string("bc=") + (usedBytecode ? "1" : "0"),
    };
    diskReq.source = &cacheKey;
    std::vector<char> cachedObj;
    const auto loadStart = std::chrono::steady_clock::now();
    if (JitArtifactDiskCache::load(diskReq, cachedObj)) {
      std::shared_ptr<void> owner;
      void* fn = nullptr;
      if (sd::mlir_runtime::loadCpuObjectIntoJit(cachedObj, kCanonicalEntry, owner, fn)) {
        if (cachedObj.size() >= kTritonCpuLargeStackObjThreshold) markTritonCpuLargeStackKernel(fn);
        DSP_DIAG(TIMING, "TritonCpuTarget::compile: disk cache HIT '%s' (load=%lldus, bytes=%zu)",
                 entryPoint.c_str(),
                 static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - loadStart).count()),
                 cachedObj.size());
        TritonCpuKernel result(std::move(owner), reinterpret_cast<TritonCpuKernel::FnPtr>(fn));
        if (outObjBytes != nullptr) *outObjBytes = cachedObj;
        auto objPtr = std::make_shared<std::vector<char>>(std::move(cachedObj));
        if (kernelCache.size() < kMaxCachedKernels) {
          kernelCache.emplace(std::move(cacheKey), CachedTritonCpuKernel{result, std::move(objPtr)});
        }
        return result;
      }
      JitArtifactDiskCache::evict(diskReq);
    }
  }
  const std::string compileSymbol = renamedToCanonical ? std::string(kCanonicalEntry) : entryPoint;
  // The module may come from any TTIR producer; attach the Triton-CPU
  // extension set to its context before any pipeline dialect loads. A context
  // created by TritonIRBuilder::createMlirContext already carries the shared
  // part; re-registering an interface is a no-op in MLIR.
  {
    mlir::DialectRegistry registry;
    registerTritonCpuExtensions(registry);
    ctx->appendDialectRegistry(registry);
  }
  ctx->getOrLoadDialect<mlir::triton::cpu::TritonCPUDialect>();
  ctx->getOrLoadDialect<mlir::vector::VectorDialect>();

  mlir::PassManager pm(ctx);
  pm.enableVerifier(true);
  if (module->hasAttr("sd.triton_cpu_direct")) {
    addDirectCpuLlirPasses(pm);
  } else {
    addTtirPasses(pm);
    addTtcirPasses(pm);
    addTttcirPasses(pm);
    addLlirPasses(pm);
  }

  if (verbose) {
    DSP_DIAG(COMPILE, "TritonCpuTarget::compile: running ttir->ttcir->tttcir->llir pipeline "
              "for '%s'", entryPoint.c_str());
  }

  dumpTritonCpuModule(module, entryPoint, "ttir");
  // Under the same dump directory, the IR right after whichever pass fails,
  // headed by that pass's name, goes to <dir>/tritoncpu_<entryPoint>_failure.mlir:
  // a pipeline failure is then localized to one pass from the dump alone. The
  // file is removed again when the pipeline succeeds.
  const std::string dumpDir = env.tritonDumpDir();
  std::string failurePath;
  std::optional<llvm::raw_fd_ostream> failureDump;
  if (!dumpDir.empty()) {
    failurePath = dumpDir + (dumpDir.back() == '/' ? "" : "/") + "tritoncpu_" + entryPoint + "_failure.mlir";
    std::error_code error = llvm::sys::fs::create_directories(dumpDir);
    if (!error) failureDump.emplace(failurePath, error, llvm::sys::fs::OF_Text);
    if (error) {
      DSP_DIAG(COMPILE, "TritonCpuTarget: cannot write %s: %s", failurePath.c_str(), error.message().c_str());
      failureDump.reset();
    } else {
      pm.enableIRPrinting([](mlir::Pass*, mlir::Operation*) { return false; },
                          [](mlir::Pass*, mlir::Operation*) { return true; },
                          /*printModuleScope=*/false, /*printAfterOnlyOnChange=*/false,
                          /*printAfterOnlyOnFailure=*/true, *failureDump);
    }
  }
  if (mlir::failed(pm.run(module))) {
    llvm::errs() << "TritonCpuTarget::compile: pass pipeline failed for '" << entryPoint << "'\n";
    DSP_DIAG(COMPILE, "TritonCpuTarget::compile: pass pipeline failed for '%s'", entryPoint.c_str());
    if (failureDump) DSP_DIAG(COMPILE, "TritonCpuTarget: wrote %s", failurePath.c_str());
    return TritonCpuKernel();
  }
  if (failureDump) {
    failureDump.reset();
    llvm::sys::fs::remove(failurePath);
  }
  if (mlir::failed(mlir::verify(module))) {
    llvm::errs() << "TritonCpuTarget::compile: module failed verification after lowering ('"
                 << entryPoint << "')\n";
    return TritonCpuKernel();
  }
  dumpTritonCpuModule(module, entryPoint, "llir");

  // The module is now in the `llvm` MLIR dialect. Hand it to the shared
  // Strict-fusion JIT builder exactly as MLIREngine's own CPU/ARM pipeline
  // does for non-Triton kernels (see MLIREngine.h's file comment on
  // createStrictFusionEngine for why this is exposed as a free function).
  // The same DSP_DIAG(JIT)/FULL-gated MLIR / LLVM IR / assembly dump MLIREngine::compileModule
  // writes, at the optLevel this engine is built with, so a TRITON-CPU kernel's lowered
  // arithmetic (e.g. integer pow) is inspectable rather than inferred. A no-op when disabled.
  sd::mlir_runtime::dumpCpuMlirArtifacts(module, /*optLevel=*/2, entryPoint);

  // On a disk-cache-eligible miss, emit the ELF object in memory using the same Strict FP-fusion
  // target machine, store it into the centralized JitArtifactDiskCache, and load it directly into
  // Orc LLJIT so both miss and hit paths execute the exact same ELF bytes.
  if (!bypassCache && renamedToCanonical && diskReq.source != nullptr) {
    const auto emitStart = std::chrono::steady_clock::now();
    std::vector<char> objBytes;
    if (sd::mlir_runtime::emitStrictFusionObject(module, /*optLevel=*/2, objBytes) && !objBytes.empty()) {
      JitArtifactDiskCache::store(diskReq, objBytes);
      std::shared_ptr<void> owner;
      void* fn = nullptr;
      if (sd::mlir_runtime::loadCpuObjectIntoJit(objBytes, compileSymbol, owner, fn)) {
        if (objBytes.size() >= kTritonCpuLargeStackObjThreshold) markTritonCpuLargeStackKernel(fn);
        DSP_DIAG(TIMING, "TritonCpuTarget::compile: materialize '%s' (emit+store+load)=%lldus bytes=%zu",
                 entryPoint.c_str(),
                 static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - emitStart).count()),
                 objBytes.size());
        TritonCpuKernel result(std::move(owner), reinterpret_cast<TritonCpuKernel::FnPtr>(fn));
        if (outObjBytes != nullptr) *outObjBytes = objBytes;
        auto objPtr = std::make_shared<std::vector<char>>(std::move(objBytes));
        if (!cacheKey.empty() && kernelCache.size() < kMaxCachedKernels) {
          kernelCache.emplace(std::move(cacheKey), CachedTritonCpuKernel{result, std::move(objPtr)});
        }
        DSP_DIAG(COMPILE, "TritonCpuTarget::compile: JIT'd+cached '%s' successfully (cacheSize=%zu)",
                 entryPoint.c_str(), kernelCache.size());
        return result;
      }
    }
  }

  std::unique_ptr<mlir::ExecutionEngine> engine =
      sd::mlir_runtime::createStrictFusionEngine(module, /*optLevel=*/2);
  if (!engine) {
    DSP_DIAG(COMPILE, "TritonCpuTarget::compile: JIT engine creation failed for '%s'",
              entryPoint.c_str());
    return TritonCpuKernel();
  }

  // Raw function lookup (not lookupPacked): triton-cpu's own ABI is real
  // typed arguments plus six trailing uint32_t grid words (see
  // TritonCpuTarget.h's file comment and CpuKernelLauncher.cpp), not
  // MLIR's generic "args packed into a void**" convention that
  // lookupPacked/CompiledKernel::execute assume for the unrelated
  // CpuIRBuilder ABI.
  const auto lookupStart = std::chrono::steady_clock::now();
  auto maybeFn = engine->lookup(compileSymbol);
  DSP_DIAG(TIMING, "TritonCpuTarget::compile: materialize '%s' (lookup)=%lldus", entryPoint.c_str(),
           static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now() - lookupStart).count()));
  if (!maybeFn) {
    llvm::errs() << "TritonCpuTarget::compile: cannot resolve entry point '" << entryPoint
                 << "': " << llvm::toString(maybeFn.takeError()) << "\n";
    return TritonCpuKernel();
  }

  std::shared_ptr<mlir::ExecutionEngine> sharedEngine(std::move(engine));
  auto fn = reinterpret_cast<TritonCpuKernel::FnPtr>(*maybeFn);
  if (bypassCache || cacheKey.size() >= kTritonCpuLargeStackObjThreshold) {
    markTritonCpuLargeStackKernel(reinterpret_cast<const void*>(fn));
  }
  TritonCpuKernel result(sharedEngine, fn);
  if (!cacheKey.empty() && kernelCache.size() < kMaxCachedKernels) {
    kernelCache.emplace(std::move(cacheKey), CachedTritonCpuKernel{result, nullptr});
  }
  DSP_DIAG(COMPILE, "TritonCpuTarget::compile: JIT'd '%s' successfully (cacheSize=%zu)",
           entryPoint.c_str(), kernelCache.size());
  return result;
}

TritonCpuKernel compileTritonCpuKernelWithObj(mlir::ModuleOp module, const std::string& entryPoint,
                                              std::vector<char>* outObjBytes) {
  TritonCpuKernel result;
  runOnTritonCpuCompileStack([&]() { result = compileTritonCpuKernelWithObjOnStack(module, entryPoint, outObjBytes); });
  return result;
}

TritonCpuKernel TritonCpuTarget::compile(mlir::ModuleOp module, const std::string& entryPoint) {
  return compileTritonCpuKernelWithObj(module, entryPoint, nullptr);
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON && HAVE_TRITON_CPU
