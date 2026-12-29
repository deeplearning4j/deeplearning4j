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
#include <system/common.h>

#include <graph/webgpu/WebGpuSpirvLowering.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN && defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/SpirvModuleCompiler.h>
#include <graph/kernelspec/SpirvPassPipeline.h>
#include <graph/kernelspec/SpirvTargetProfile.h>
#include <graph/vulkan/VulkanOpLowerings.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Dialect/SPIRV/IR/TargetAndABI.h>
#include <mlir/Dialect/SPIRV/Transforms/Passes.h>
#include <mlir/Dialect/SPIRV/Transforms/SPIRVWebGPUTransforms.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Matchers.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Pass/PassInstrumentation.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>
#include <mlir/Transforms/Passes.h>

#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Support/Casting.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace {

constexpr llvm::StringLiteral kWebGpuPushConstantArgAttr = "nd4j.push_constant";

struct WebGpuPipelineTrace {
  std::string failedPass;
  std::unordered_map<const mlir::Pass*, std::string> stageLabels;
};

class WebGpuFailedPassRecorder final : public mlir::PassInstrumentation {
 public:
  explicit WebGpuFailedPassRecorder(WebGpuPipelineTrace& trace) : trace_(trace) {}

  void runAfterPassFailed(mlir::Pass* pass, mlir::Operation*) override {
    if (trace_.failedPass.empty() && pass != nullptr) {
      auto it = trace_.stageLabels.find(pass);
      if (it != trace_.stageLabels.end()) {
        trace_.failedPass = it->second;
      } else {
        trace_.failedPass = pass->getName().str();
      }
    }
  }

 private:
  WebGpuPipelineTrace& trace_;
};

bool addWebGpuBoundedCanonicalizer(mlir::OpPassManager& pm, WebGpuPipelineTrace& trace, const char* stage) {
  auto canonicalizer = mlir::createCanonicalizerPass();
  if (mlir::failed(canonicalizer->initializeOptions(
          "max-iterations=10 max-num-rewrites=4000", [](const llvm::Twine&) { return mlir::failure(); }))) {
    return false;
  }
  trace.stageLabels.emplace(canonicalizer.get(), std::string("Canonicalizer (") + stage + ")");
  pm.addPass(std::move(canonicalizer));
  return true;
}

// WebGPU EntryPointABI + InterfaceVarABI pass:
// Identical descriptor-set-0 binding numbering to SpirvShaderEntryPointAbiPass, except:
//   - WebGPU has NO PushConstant storage class: any `nd4j.push_constant` scalar argument
//     is mapped to StorageClass::Uniform at its descriptor binding (set=0, binding=argIndex).
//   - Every non-memref scalar argument is likewise mapped to Uniform (or StorageBuffer if
//     already wrapped as a memref).
//   - Compile-time constant workgroup LocalSize is required by WebGPU (`@workgroup_size`).
class WebGpuEntryPointAbiPass final
    : public mlir::PassWrapper<WebGpuEntryPointAbiPass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WebGpuEntryPointAbiPass)

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    mlir::ModuleOp module = getOperation();
    llvm::StringRef entryPointAttrName = mlir::spirv::getEntryPointABIAttrName();
    llvm::StringRef interfaceAttrName = mlir::spirv::getInterfaceVarABIAttrName();
    bool valid = true;

    module.walk([&](mlir::gpu::LaunchFuncOp launch) {
      mlir::Operation* kernelOperation = module.lookupSymbol(launch.getKernelAttr());
      auto gpuFunc = llvm::dyn_cast_or_null<mlir::gpu::GPUFuncOp>(kernelOperation);
      auto parentFunc = launch->getParentOfType<mlir::func::FuncOp>();
      mlir::OperandRange kernelOperands = launch.getKernelOperands();
      if (!gpuFunc || !parentFunc || !mlir::gpu::GPUDialect::isKernel(gpuFunc) ||
          gpuFunc.getNumArguments() != kernelOperands.size()) {
        launch.emitOpError("WebGPU: cannot derive SPIR-V descriptor ABI from outlined kernel");
        valid = false;
        return;
      }

      llvm::SmallVector<unsigned, 8> descriptorBindings;
      descriptorBindings.reserve(kernelOperands.size());
      for (auto item : llvm::enumerate(kernelOperands)) {
        auto functionArgument = llvm::dyn_cast<mlir::BlockArgument>(item.value());
        if (!functionArgument || functionArgument.getOwner() != &parentFunc.getBody().front()) {
          launch.emitOpError("WebGPU: outlined kernel operand is not an entry-block function argument");
          valid = false;
          return;
        }
        unsigned binding = functionArgument.getArgNumber();
        if (std::find(descriptorBindings.begin(), descriptorBindings.end(), binding) !=
            descriptorBindings.end()) {
          launch.emitOpError("WebGPU: outlined kernel aliases one function argument twice");
          valid = false;
          return;
        }
        descriptorBindings.push_back(binding);

        std::optional<mlir::spirv::StorageClass> storageClass;
        mlir::Type argumentType = gpuFunc.getArgument(item.index()).getType();
        if (parentFunc.getArgAttr(binding, kWebGpuPushConstantArgAttr)) {
          // WebGPU forbids PushConstant storage class; lower scalar parameter blocks as Uniform.
          storageClass = mlir::spirv::StorageClass::Uniform;
        } else if (argumentType.isIntOrIndexOrFloat()) {
          storageClass = mlir::spirv::StorageClass::Uniform;
        }
        gpuFunc.setArgAttr(item.index(), interfaceAttrName,
                           mlir::spirv::getInterfaceVarABIAttr(/*descriptorSet=*/0, binding,
                                                               storageClass, context));
      }

      llvm::SmallVector<int32_t, 3> workgroupSize{1, 1, 1};
      if (std::optional<llvm::ArrayRef<int32_t>> known = gpuFunc.getKnownBlockSize()) {
        workgroupSize.assign(known->begin(), known->end());
      } else {
        for (mlir::Value blockDim :
             {launch.getBlockSizeX(), launch.getBlockSizeY(), launch.getBlockSizeZ()}) {
          if (!mlir::matchPattern(blockDim, mlir::m_One())) {
            launch.emitOpError("WebGPU: kernel block size must be a compile-time constant");
            valid = false;
            return;
          }
        }
      }
      gpuFunc->setAttr(entryPointAttrName, mlir::spirv::getEntryPointABIAttr(context, workgroupSize));
    });

    module.walk([&](mlir::gpu::GPUFuncOp gpuFunc) {
      if (!mlir::gpu::GPUDialect::isKernel(gpuFunc)) return;
      if (!gpuFunc->getAttr(entryPointAttrName)) {
        gpuFunc.emitOpError("WebGPU: kernel has no launch-derived EntryPointABI");
        valid = false;
        return;
      }
      for (unsigned index = 0; index < gpuFunc.getNumArguments(); ++index) {
        if (!gpuFunc.getArgAttr(index, interfaceAttrName)) {
          gpuFunc.emitOpError() << "WebGPU: kernel has no descriptor binding for argument " << index;
          valid = false;
        }
      }
    });

    if (!valid) signalPassFailure();
  }
};

// Helper: convert signless integer (or vector of signless integers) to the matching signed
// integer type (`i32` -> `si32`, `vector<4xi32>` -> `vector<4xsi32>`). Returns null Type
// if already signed or non-integer.
mlir::Type toSignedIntTypeIfSignless(mlir::Type ty) {
  if (auto intTy = llvm::dyn_cast<mlir::IntegerType>(ty)) {
    if (intTy.isSignless()) {
      return mlir::IntegerType::get(ty.getContext(), intTy.getWidth(), mlir::IntegerType::Signed);
    }
    return {};
  }
  if (auto vecTy = llvm::dyn_cast<mlir::VectorType>(ty)) {
    if (auto elemInt = llvm::dyn_cast<mlir::IntegerType>(vecTy.getElementType())) {
      if (elemInt.isSignless()) {
        auto signedElem =
            mlir::IntegerType::get(ty.getContext(), elemInt.getWidth(), mlir::IntegerType::Signed);
        return mlir::VectorType::get(vecTy.getShape(), signedElem);
      }
    }
  }
  return {};
}

// MLIR lowers signless `i32` to SPIR-V `OpTypeInt 32 0`, which Naga/WGSL treats as `u32`.
// WGSL forbids unary negate (`-x`) on `u32`, so rewrite signless `spirv.SNegate %x` to
// `spirv.ISub 0, %x` (exact two's-complement negation, valid on both `u32` and `i32`).
struct RewriteSignlessSNegate final : public mlir::OpRewritePattern<mlir::spirv::SNegateOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::spirv::SNegateOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    mlir::Type ty = op.getType();
    if (!toSignedIntTypeIfSignless(ty)) return mlir::failure();
    mlir::Attribute zeroAttr = rewriter.getZeroAttr(ty);
    if (!zeroAttr) return mlir::failure();
    mlir::Value zero = rewriter.create<mlir::spirv::ConstantOp>(op.getLoc(), ty, zeroAttr);
    rewriter.replaceOpWithNewOp<mlir::spirv::ISubOp>(op, ty, zero, op.getOperand());
    return mlir::success();
  }
};

// Naga's SPIR-V frontend treats `OpTypeInt 32 0` (MLIR signless `i32`) as `u32` and uses
// the result/operand signedness for `OpSDiv`, `OpSRem`, `OpSMod`, `OpShiftRightArithmetic`,
// and GLSL `SAbs`/`SMin`/`SMax`/`SClamp`. Wrapping signless operands/results with
// `spirv.Bitcast` to `si32` (`OpTypeInt 32 1`) guarantees exact signed semantics in WGSL.
template <typename SignedOpT>
struct WrapSignlessSignedOp final : public mlir::OpRewritePattern<SignedOpT> {
  using mlir::OpRewritePattern<SignedOpT>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(SignedOpT op,
                                      mlir::PatternRewriter& rewriter) const override {
    mlir::Type origTy = op.getType();
    mlir::Type signedTy = toSignedIntTypeIfSignless(origTy);
    if (!signedTy) return mlir::failure();

    llvm::SmallVector<mlir::Value, 3> signedOperands;
    signedOperands.reserve(op->getNumOperands());
    for (mlir::Value v : op->getOperands()) {
      if (v.getType() == origTy) {
        signedOperands.push_back(rewriter.create<mlir::spirv::BitcastOp>(op.getLoc(), signedTy, v));
      } else {
        signedOperands.push_back(v);
      }
    }
    mlir::OperationState state(op.getLoc(), op->getName());
    state.addOperands(signedOperands);
    state.addTypes(signedTy);
    state.addAttributes(op->getAttrs());
    mlir::Operation* signedOp = rewriter.create(state);
    mlir::Value castBack =
        rewriter.create<mlir::spirv::BitcastOp>(op.getLoc(), origTy, signedOp->getResult(0));
    rewriter.replaceOp(op, castBack);
    return mlir::success();
  }
};

// Special case for ShiftRightArithmetic: cast only the shifted value (operand 0) and result
// to `si32`, leaving the shift count (operand 1) unsigned (`i32` / `u32`) as WGSL requires.
struct WrapSignlessShiftRightArithmetic final
    : public mlir::OpRewritePattern<mlir::spirv::ShiftRightArithmeticOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::spirv::ShiftRightArithmeticOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    mlir::Type origTy = op.getType();
    mlir::Type signedTy = toSignedIntTypeIfSignless(origTy);
    if (!signedTy) return mlir::failure();
    mlir::Value lhs = rewriter.create<mlir::spirv::BitcastOp>(op.getLoc(), signedTy, op.getOperand1());
    mlir::Value shifted = rewriter.create<mlir::spirv::ShiftRightArithmeticOp>(
        op.getLoc(), signedTy, lhs, op.getOperand2());
    mlir::Value castBack = rewriter.create<mlir::spirv::BitcastOp>(op.getLoc(), origTy, shifted);
    rewriter.replaceOp(op, castBack);
    return mlir::success();
  }
};

// Naga translates `OpConvertSToF` on an `OpTypeInt 32 0` (MLIR signless `i32` -> WGSL `u32`)
// operand as `f32(u32_expr)`, which converts negative two's-complement ints like `-1` into
// `+4294967295.0f`. Bitcasting the operand to `si32` (`OpTypeInt 32 1`) makes Naga emit
// `f32(bitcast<i32>(...))` with exact signed conversion semantics.
struct WrapSignlessConvertSToF final : public mlir::OpRewritePattern<mlir::spirv::ConvertSToFOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::spirv::ConvertSToFOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    mlir::Value src = op.getOperand();
    mlir::Type signedTy = toSignedIntTypeIfSignless(src.getType());
    if (!signedTy) return mlir::failure();
    mlir::Value signedSrc = rewriter.create<mlir::spirv::BitcastOp>(op.getLoc(), signedTy, src);
    rewriter.replaceOpWithNewOp<mlir::spirv::ConvertSToFOp>(op, op.getType(), signedSrc);
    return mlir::success();
  }
};

// Symmetric fix for `OpConvertFToS`: convert float -> `si32` (`i32` in WGSL) then bitcast
// back to signless `i32` (`u32`) so negative floats are never clamped to 0u by `u32(f)`.
struct WrapSignlessConvertFToS final : public mlir::OpRewritePattern<mlir::spirv::ConvertFToSOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::spirv::ConvertFToSOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    mlir::Type origTy = op.getType();
    mlir::Type signedTy = toSignedIntTypeIfSignless(origTy);
    if (!signedTy) return mlir::failure();
    mlir::Value signedRes =
        rewriter.create<mlir::spirv::ConvertFToSOp>(op.getLoc(), signedTy, op.getOperand());
    mlir::Value castBack = rewriter.create<mlir::spirv::BitcastOp>(op.getLoc(), origTy, signedRes);
    rewriter.replaceOp(op, castBack);
    return mlir::success();
  }
};

// WGSL forbids non-finite float literals (`-inf`, `+inf`, `NaN`) in constant expressions.
// Rewrite non-finite `spirv.Constant` floats/vectors into integer bit-pattern constants
// followed by `spirv.Bitcast` (`bitcast<f32>(0xff800000u)`), preserving exact IEEE-754 bits.
struct RewriteNonFiniteFloatConstant final : public mlir::OpRewritePattern<mlir::spirv::ConstantOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::spirv::ConstantOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    mlir::Type ty = op.getType();
    if (auto floatTy = llvm::dyn_cast<mlir::FloatType>(ty)) {
      auto floatAttr = llvm::dyn_cast<mlir::FloatAttr>(op.getValue());
      if (!floatAttr) return mlir::failure();
      const llvm::APFloat val = floatAttr.getValue();
      if (!val.isInfinity() && !val.isNaN()) return mlir::failure();
      const unsigned bits = floatTy.getWidth();
      if (bits != 16 && bits != 32) return mlir::failure();
      mlir::Type intTy = rewriter.getIntegerType(bits);
      mlir::Value intConst = rewriter.create<mlir::spirv::ConstantOp>(
          op.getLoc(), intTy, rewriter.getIntegerAttr(intTy, val.bitcastToAPInt()));
      rewriter.replaceOpWithNewOp<mlir::spirv::BitcastOp>(op, floatTy, intConst);
      return mlir::success();
    }
    if (auto vecTy = llvm::dyn_cast<mlir::VectorType>(ty)) {
      auto elemFloat = llvm::dyn_cast<mlir::FloatType>(vecTy.getElementType());
      auto denseAttr = llvm::dyn_cast<mlir::DenseElementsAttr>(op.getValue());
      if (!elemFloat || !denseAttr) return mlir::failure();
      bool hasNonFinite = false;
      for (const llvm::APFloat& v : denseAttr.getValues<llvm::APFloat>()) {
        if (v.isInfinity() || v.isNaN()) {
          hasNonFinite = true;
          break;
        }
      }
      if (!hasNonFinite) return mlir::failure();
      const unsigned bits = elemFloat.getWidth();
      if (bits != 16 && bits != 32) return mlir::failure();
      mlir::Type intElem = rewriter.getIntegerType(bits);
      auto intVecTy = mlir::VectorType::get(vecTy.getShape(), intElem);
      llvm::SmallVector<llvm::APInt, 4> intVals;
      for (const llvm::APFloat& v : denseAttr.getValues<llvm::APFloat>()) {
        intVals.push_back(v.bitcastToAPInt());
      }
      mlir::Value intConst = rewriter.create<mlir::spirv::ConstantOp>(
          op.getLoc(), intVecTy, mlir::DenseElementsAttr::get(intVecTy, intVals));
      rewriter.replaceOpWithNewOp<mlir::spirv::BitcastOp>(op, vecTy, intConst);
      return mlir::success();
    }
    return mlir::failure();
  }
};

// WGSL has no SPIR-V `NoContraction` decoration, so downstream GPU shader compilers
// (NVIDIA Vulkan / Chrome Dawn / Metal / DXC) will algebraically cancel magic-number
// rounding `(x + 1.5*2^23) - 1.5*2^23` back into `x` (destroying range reduction in
// `exp`/`softmax`/`tanh`/`sin`/`cos`). Rewrite `spirv.FSub(spirv.FAdd(x, C), C)` where
// `C` is the IEEE-754 f32/f16 magic-rounding constant (`1.5 * 2^23` = `12582912.0f`,
// `2^23` = `8388608.0f`, or `1.5 * 2^10` = `1536.0h`) directly into `spirv.GL.RoundEven(x)`
// (WGSL `round(x)`), which is single-instruction, ties-to-even bit-exact, and immune to
// fast-math reassociation across every WebGPU driver.
struct RewriteMagicRoundingFSub final : public mlir::OpRewritePattern<mlir::spirv::FSubOp> {
  using OpRewritePattern::OpRewritePattern;

  static bool isMagicRoundConst(mlir::Value v, mlir::FloatAttr& outAttr) {
    auto cOp = v.getDefiningOp<mlir::spirv::ConstantOp>();
    if (!cOp) return false;
    auto fAttr = llvm::dyn_cast<mlir::FloatAttr>(cOp.getValue());
    if (!fAttr) return false;
    const double d = fAttr.getValueAsDouble();
    if (d == 12582912.0 || d == 8388608.0 || d == 1536.0) {
      outAttr = fAttr;
      return true;
    }
    return false;
  }

  mlir::LogicalResult matchAndRewrite(mlir::spirv::FSubOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    mlir::FloatAttr subConst;
    if (!isMagicRoundConst(op.getOperand2(), subConst)) return mlir::failure();
    auto addOp = op.getOperand1().getDefiningOp<mlir::spirv::FAddOp>();
    if (!addOp) return mlir::failure();
    mlir::FloatAttr addConst;
    mlir::Value x;
    if (isMagicRoundConst(addOp.getOperand2(), addConst) && addConst == subConst) {
      x = addOp.getOperand1();
    } else if (isMagicRoundConst(addOp.getOperand1(), addConst) && addConst == subConst) {
      x = addOp.getOperand2();
    } else {
      return mlir::failure();
    }
    rewriter.replaceOpWithNewOp<mlir::spirv::GLRoundEvenOp>(op, op.getType(), x);
    return mlir::success();
  }
};

// WebGPU SPIR-V legalization pass run on each spirv.module after LowerABIAttributes and before UpdateVCE.
// Expands SPIR-V extended multiplication/addition ops that WGSL does not support
// (SMulExtended, UMulExtended, IAddCarry, ISubBorrow) and ensures signedness legality for
// MLIR's signless integers in WGSL/Naga. Deliberately omits
// populateSPIRVExpandNonFiniteArithmeticPatterns because upstream assumes finite floats
// and would break NaN/Inf parity.
class WebGpuSpirvPreparePass final
    : public mlir::PassWrapper<WebGpuSpirvPreparePass, mlir::OperationPass<mlir::spirv::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WebGpuSpirvPreparePass)

  void runOnOperation() override {
    mlir::spirv::ModuleOp spvModule = getOperation();
    mlir::RewritePatternSet patterns(&getContext());
    mlir::spirv::populateSPIRVExpandExtendedMultiplicationPatterns(patterns);
    patterns.add<RewriteSignlessSNegate,
                 RewriteNonFiniteFloatConstant,
                 RewriteMagicRoundingFSub,
                 WrapSignlessSignedOp<mlir::spirv::SDivOp>,
                 WrapSignlessSignedOp<mlir::spirv::SRemOp>,
                 WrapSignlessSignedOp<mlir::spirv::SModOp>,
                 WrapSignlessSignedOp<mlir::spirv::GLSAbsOp>,
                 WrapSignlessSignedOp<mlir::spirv::GLSMinOp>,
                 WrapSignlessSignedOp<mlir::spirv::GLSMaxOp>,
                 WrapSignlessSignedOp<mlir::spirv::GLSClampOp>,
                 WrapSignlessShiftRightArithmetic,
                 WrapSignlessConvertSToF,
                 WrapSignlessConvertFToS>(&getContext());
    if (mlir::failed(mlir::applyPatternsGreedily(spvModule, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

// Ensure every spirv.GlobalVariable in the module is listed on its spirv.EntryPoint
// (SPIR-V 1.4+ requires all global variables; Naga/Tint require clean interface lists).
class WebGpuPopulateEntryPointInterfacePass final
    : public mlir::PassWrapper<WebGpuPopulateEntryPointInterfacePass,
                               mlir::OperationPass<mlir::spirv::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WebGpuPopulateEntryPointInterfacePass)

  void runOnOperation() override {
    mlir::spirv::ModuleOp module = getOperation();
    llvm::SmallVector<mlir::Attribute, 8> allGlobals;
    mlir::OpBuilder builder(module.getContext());
    module.walk([&](mlir::spirv::GlobalVariableOp global) {
      allGlobals.push_back(mlir::SymbolRefAttr::get(builder.getContext(), global.getSymName()));
    });
    module.walk([&](mlir::spirv::EntryPointOp entry) {
      llvm::SmallVector<mlir::Attribute, 8> interfaces;
      if (auto old = entry->getAttrOfType<mlir::ArrayAttr>("interface")) {
        for (mlir::Attribute attr : old) interfaces.push_back(attr);
      }
      for (mlir::Attribute candidate : allGlobals) {
        if (std::find(interfaces.begin(), interfaces.end(), candidate) == interfaces.end()) {
          interfaces.push_back(candidate);
        }
      }
      entry->setAttr("interface", builder.getArrayAttr(interfaces));
    });
  }
};

}  // namespace

WebGpuSpirvModule webGpuLowerMlirToSpirv(const std::string& mlirModuleStr,
                                         const WebGpuDeviceCaps& caps) {
  WebGpuSpirvModule result;

  kernelspec::SpirvModuleCompiler compiler(mlirModuleStr);
  if (!compiler.valid()) {
    result.pipelineFailed = true;
    result.failedPass = "MLIRParser";
    result.failureReason = "MLIR parse failed: " + compiler.diagnostics();
    return result;
  }

  mlir::MLIRContext& ctx = compiler.context();
  mlir::OwningOpRef<mlir::ModuleOp>& moduleOp = compiler.module();

  if ((*moduleOp)->hasAttr("nd4j.buffer_device_address")) {
    result.pipelineFailed = true;
    result.failedPass = "WebGpuPrecheck";
    result.failureReason = "WebGPU does not support PhysicalStorageBufferAddresses (nd4j.buffer_device_address)";
    return result;
  }

  // Configure SpirvTargetProfile for WebGPU's exact capability envelope:
  //   - SPIR-V 1.3 (Shader execution model, Logical addressing, StorageBuffer + Uniform)
  //   - No fp64, no int64, no int8, no int16, no BDA, no float-controls execution modes
  //   - Optional shader-f16 and subgroups
  kernelspec::SpirvTargetProfile spirvProfile;
  spirvProfile.flavor = kernelspec::SpirvFlavor::SHADER;
  spirvProfile.version = mlir::spirv::Version::V_1_3;
  spirvProfile.fp16 = caps.shaderF16;
  spirvProfile.storage16 = caps.shaderF16;
  spirvProfile.fp64 = false;
  spirvProfile.int8 = false;
  spirvProfile.int16 = false;
  spirvProfile.int64 = false;
  spirvProfile.subgroupShuffle = caps.subgroups && caps.subgroupSize > 0;
  spirvProfile.subgroupSize = caps.subgroups ? caps.subgroupSize : 0;
  spirvProfile.denormPreserveMask = 0;
  spirvProfile.hardwareDenormPreserveMask = 0;
  spirvProfile.hardwareDenormPreserveOps = 0;
  spirvProfile.signedZeroInfNanPreserveMask = 0;
  spirvProfile.physicalStorageBufferAddresses = false;

  if (!compiler.setTargetProfile(spirvProfile)) {
    result.pipelineFailed = true;
    result.failedPass = "SetTargetProfile";
    result.failureReason = "Failed to attach WebGPU SPIR-V target environment";
    return result;
  }

  kernelspec::EmissionOracleTape oracleTape;
  kernelspec::EmissionOracleScope bindOracleTape(&oracleTape);

  WebGpuPipelineTrace trace;
  mlir::PassManager pm(&ctx);
  pm.enableVerifier(false);
  pm.addInstrumentation(std::make_unique<WebGpuFailedPassRecorder>(trace));

  // Stage 1: KernelSpec RowDispatch carrier lowering -> GPU/SCF/Arith/MemRef
  pm.addPass(sd::graph::createVulkanOpLoweringPass());

  // Stage 1b: Shared SPIR-V type/precision legalizations for WebGPU's capability profile:
  //   - f64 -> exact soft binary64 (FP64_SOFT_EXACT)
  //   - i64 -> exact (lo, hi) 32-bit word pairs (INT64_WORD_PAIR)
  //   - bf16 -> 16-bit codes + f32 compute
  //   - f16 -> software codes + f32 compute unless caps.shaderF16 is true
  //   - i8/i16 -> promoted 32-bit compute + packed 32-bit word storage
  //   - subnormal-safe arithmetic (denormPreserveMask == 0)
  SpirvLegalizationStage legalization;
  legalization.producer = "WebGPU";
  legalization.cleanup = [&trace](mlir::OpPassManager& stagePm, const char* stage) {
    if (!addWebGpuBoundedCanonicalizer(stagePm, trace, stage)) return false;
    stagePm.addPass(mlir::createCSEPass());
    return true;
  };
  if (!addSpirvLegalizationPasses(pm, *moduleOp, spirvProfile, legalization)) {
    result.pipelineFailed = true;
    result.failedPass = "AddSpirvLegalizationPasses";
    result.failureReason = "Failed to construct WebGPU SPIR-V legalization passes";
    return result;
  }

  // Stage 2: Rank-0 view offset fix, GPU kernel outlining, WebGPU ABI (Uniform instead of PushConstant)
  pm.addPass(kernelspec::createSpirvRankZeroViewOffsetPass());
  kernelspec::SpirvModuleCompiler::addGpuOutliningPasses(pm);
  pm.addPass(std::make_unique<WebGpuEntryPointAbiPass>());

  std::string indexOptFailure;
  if (!kernelspec::SpirvModuleCompiler::addGpuToSpirvPasses(
          pm, /*use64BitIndex=*/false,
          [&](const std::string& msg) { indexOptFailure = msg; })) {
    result.pipelineFailed = true;
    result.failedPass = "AddGpuToSpirvPasses";
    result.failureReason = indexOptFailure.empty() ? "Failed to configure GPUToSPIRV passes" : indexOptFailure;
    return result;
  }

  // Stage 3: SPIR-V ABI lowering, cleanup, then WebGPU final legalization + interface closure + UpdateVCE
  // (run WebGpuSpirvPreparePass AFTER canonicalization so canonicalizer cannot refold `0 - x` -> `SNegate`).
  kernelspec::SpirvModuleCompiler::addSpirvLowerAbiPass(pm);

  if (!addWebGpuBoundedCanonicalizer(pm, trace, "final cleanup")) {
    result.pipelineFailed = true;
    result.failedPass = "FinalCanonicalizer";
    result.failureReason = "Failed to configure final canonicalizer";
    return result;
  }
  pm.addPass(mlir::createCSEPass());

  pm.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<WebGpuSpirvPreparePass>());
  pm.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<WebGpuPopulateEntryPointInterfacePass>());
  kernelspec::SpirvModuleCompiler::addSpirvUpdateVcePass(pm);

  if (mlir::failed(pm.run(*moduleOp))) {
    result.pipelineFailed = true;
    result.failedPass = trace.failedPass.empty() ? "PassManager" : trace.failedPass;
    result.failureReason = compiler.diagnostics().empty() ? "WebGPU SPIR-V pass pipeline failed"
                                                          : compiler.diagnostics();
    return result;
  }

  result.emissionOracles = oracleTape.encode();

  bool foundModule = false;
  bool interfaceValid = true;
  uint32_t storageBufferCount = 0;

  (*moduleOp).walk([&](mlir::spirv::ModuleOp spvModule) {
    if (foundModule) {
      interfaceValid = false;
      result.failureReason = "WebGPU lowering expected exactly one spirv.module";
      return;
    }
    foundModule = true;

    kernelspec::rewriteSpirvLogicalEquality(spvModule);
    kernelspec::decorateSpirvNoContraction(spvModule);

    // Extract entry point name and compile-time LocalSize.
    spvModule.walk([&](mlir::spirv::EntryPointOp entry) {
      result.entryPoint = entry.getFn().str();
    });
    spvModule.walk([&](mlir::spirv::ExecutionModeOp execMode) {
      if (execMode.getExecutionMode() == mlir::spirv::ExecutionMode::LocalSize) {
        auto values = execMode.getValues();
        if (values.size() >= 3) {
          result.workgroupSize[0] = static_cast<uint32_t>(mlir::cast<mlir::IntegerAttr>(values[0]).getInt());
          result.workgroupSize[1] = static_cast<uint32_t>(mlir::cast<mlir::IntegerAttr>(values[1]).getInt());
          result.workgroupSize[2] = static_cast<uint32_t>(mlir::cast<mlir::IntegerAttr>(values[2]).getInt());
        }
      }
    });

    // Reflect and validate set-0 bindings against WebGPU limits (no PushConstants allowed).
    spvModule.walk([&](mlir::spirv::GlobalVariableOp global) {
      if (global.storageClass() == mlir::spirv::StorageClass::PushConstant) {
        result.failureReason = "WebGPU shader illegally contains PushConstant storage class";
        interfaceValid = false;
        return;
      }
      auto bindingAttr = global->getAttrOfType<mlir::IntegerAttr>("binding");
      auto setAttr = global->getAttrOfType<mlir::IntegerAttr>("descriptor_set");
      if (!bindingAttr && !setAttr) return;

      if (!bindingAttr || !setAttr || setAttr.getInt() != 0 || bindingAttr.getInt() < 0 ||
          static_cast<uint64_t>(bindingAttr.getInt()) > std::numeric_limits<uint32_t>::max()) {
        result.failureReason = "WebGPU shader has invalid descriptor set/binding";
        interfaceValid = false;
        return;
      }

      WebGpuShaderBinding sb;
      sb.binding = static_cast<uint32_t>(bindingAttr.getInt());
      if (global.storageClass() == mlir::spirv::StorageClass::StorageBuffer) {
        sb.kind = WebGpuBindingKind::STORAGE_READ_WRITE;
        ++storageBufferCount;
      } else if (global.storageClass() == mlir::spirv::StorageClass::Uniform) {
        sb.kind = WebGpuBindingKind::UNIFORM;
      } else {
        result.failureReason = "WebGPU shader uses unsupported descriptor storage class";
        interfaceValid = false;
        return;
      }
      result.bindings.push_back(sb);
    });

    std::sort(result.bindings.begin(), result.bindings.end(),
              [](const WebGpuShaderBinding& a, const WebGpuShaderBinding& b) {
                return a.binding < b.binding;
              });
    for (size_t i = 1; i < result.bindings.size(); ++i) {
      if (result.bindings[i].binding == result.bindings[i - 1].binding) {
        result.failureReason = "WebGPU shader has duplicate binding index";
        interfaceValid = false;
        return;
      }
    }

    if (caps.maxStorageBuffersPerShaderStage > 0 &&
        storageBufferCount > caps.maxStorageBuffersPerShaderStage) {
      result.failureReason = "WebGPU shader storage buffer count (" + std::to_string(storageBufferCount) +
                             ") exceeds device limit (" +
                             std::to_string(caps.maxStorageBuffersPerShaderStage) + ")";
      interfaceValid = false;
      return;
    }

    // Deliberately skip addSpirvFloatControlsExecutionModes: WGSL has no DenormPreserve execution mode.
    if (!compiler.serialize(spvModule, result.bytecode)) {
      result.failureReason = "WebGPU SPIR-V serialization failed: " + compiler.diagnostics();
      interfaceValid = false;
      return;
    }
  });

  if (!foundModule || !interfaceValid || result.empty()) {
    result.pipelineFailed = true;
    if (result.failedPass.empty()) result.failedPass = "WebGpuFinalize";
    if (result.failureReason.empty()) result.failureReason = "WebGPU SPIR-V lowering produced no module";
    result.bytecode.clear();
  }

  return result;
}

}  // namespace graph
}  // namespace sd

#else  // !(HAVE_VULKAN && HAVE_MLIR)

namespace sd {
namespace graph {

WebGpuSpirvModule webGpuLowerMlirToSpirv(const std::string&, const WebGpuDeviceCaps&) {
  WebGpuSpirvModule result;
  result.pipelineFailed = true;
  result.failedPass = "Unavailable";
  result.failureReason = "WebGPU SPIR-V lowering requires a build with HAVE_VULKAN and HAVE_MLIR";
  return result;
}

}  // namespace graph
}  // namespace sd

#endif
