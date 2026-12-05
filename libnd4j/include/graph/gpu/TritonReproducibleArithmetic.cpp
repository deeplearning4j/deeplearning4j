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

#include <graph/gpu/TritonReproducibleArithmetic.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/TritonTargetTraits.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RowDispatch.h>
#include <system/Environment.h>
#include <system/common.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/IR/BuiltinTypes.h>
#include <triton/Dialect/Triton/IR/Dialect.h>

#include <string>

namespace sd {
namespace graph {

namespace {

// `v`'s float element type: its own type when `v` is a bare scalar
// FloatType, or its RankedTensorType's element type -- every caller already
// splats a scalar-origin operand to its tensor's shape before it reaches
// rnAdd/rnSub/rnMul/rnFma (TritonRecurrentScanProgram.cpp's rnExternBinary,
// TritonKernelExprLane.cpp's externCall, and TritonUpdaterProgram.inc's
// addMaterialized all made this same assumption on their own TU-private
// copy).
mlir::Type elementTypeOf(mlir::Value v) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(v.getType())) return tensorTy.getElementType();
  return v.getType();
}

bool isF64Value(mlir::Value v) { return elementTypeOf(v).isF64(); }

// THROW_EXCEPTION does not carry [[noreturn]] (it degrades to a no-op when
// exceptions are compiled out, exceptions/impl/throw_exception.cpp), so every
// call site still needs its own dummy return -- the same idiom
// TritonIRBuilder_internal.h's emitLibdeviceMath/tritonSaturatingFloatToInt
// already use for the identical reason.
mlir::Value declineUnsupportedTarget(const char* primitive) {
  const std::string message = std::string("TritonReproducibleArithmetic::") + primitive +
      ": the current Triton target has no proven separately-rounded (non-contracting) primitive -- every "
      "call site must consult TritonTargetDispatch::supportsSeparatelyRoundedArithmetic() at admission, "
      "before reaching this build-time emitter (ADR-0141: admission == build)";
  THROW_EXCEPTION(message.c_str());
  return mlir::Value();
}

// One externally-linked, opaque library call per target -- opaque so the
// backend's own FMA-formation/instruction-combining pass can never see a
// bare fmul+fadd pair to fuse, regardless of the module's own fast-math/
// contraction settings (TritonTargetDispatch::contractsKernelFloatArithmetic()
// flags EVERY plain FMul/FAdd/FSub in the compiled module as contractable
// whenever the Triton lane's registered FMA policy contracts and the env
// toggle permits it -- a plain arith.addf/arith.mulf pair would then be just as
// fusible as any other elementwise row's; only an opaque call keeps a
// separately-rounded primitive independent of that module-wide decision, on
// every target that has one).
mlir::Value externBinary(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lhs, mlir::Value rhs,
                         const char* f32Symbol, const char* f64Symbol) {
  const char* symbol = isF64Value(lhs) ? f64Symbol : f32Symbol;
  return b.create<mlir::triton::ExternElementwiseOp>(loc, lhs.getType(), mlir::ValueRange{lhs, rhs},
                                                     /*libname=*/"", /*libpath=*/"", symbol,
                                                     /*pure=*/true)
      .getResult();
}

mlir::Value externTernary(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lhs, mlir::Value rhs,
                          mlir::Value addend, const char* f32Symbol, const char* f64Symbol) {
  const char* symbol = isF64Value(lhs) ? f64Symbol : f32Symbol;
  return b.create<mlir::triton::ExternElementwiseOp>(loc, lhs.getType(), mlir::ValueRange{lhs, rhs, addend},
                                                     /*libname=*/"", /*libpath=*/"", symbol,
                                                     /*pure=*/true)
      .getResult();
}

}  // namespace

// Defined here, not in TritonTargetDispatch.cpp: that file is the GPU
// compile/load/launch path and is not built for the CPU Triton artifact
// (MainBuildFlow.cmake's _triton_cpu_neutral_names), while
// TritonGraphBackend_cache.cpp -- which is -- keys its disk-cache hash on this
// answer. It reads no driver API: only the Triton lane's registered FMA policy
// and the fp-fusion environment toggle.
bool TritonTargetDispatch::contractsKernelFloatArithmetic() {
  kernelspec::RegisteredLaneTables entry;
  if (!kernelspec::findLaneTables(kernelspec::kEngineTriton, entry) || entry.traits == nullptr) {
    // TritonKernelExprLane.cpp registers the lane in every HAVE_TRITON build;
    // compiling a Triton module without it means this artifact's rounding is
    // undeclared, which no compile may guess.
    THROW_EXCEPTION("TritonTargetDispatch::contractsKernelFloatArithmetic: the Triton lane has no "
                    "registered traits, so its native FMA policy is undeclared");
    return false;
  }
  const bool policyContracts =
      entry.traits(entry.accessor).fmaPolicy != kernelspec::NativeFmaPolicy::SEPARATE;
  return policyContracts && sd::Environment::getInstance().tritonEnableFpFusion();
}

mlir::Value TritonReproducibleArithmetic::rnAdd(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lhs,
                                                mlir::Value rhs) {
  switch (TritonTargetTraits::currentTarget()) {
    // NVIDIA libdevice's __nv_fadd_rn/__nv_dadd_rn, bit-identical to native's
    // own CUDA __fadd_rn/__dadd_rn use (math/MaterializedArithmetic.h's
    // sd_add_materialized). ptxas performs its own mul+add -> fma fusion on
    // the emitted PTX text, independent of any LLVM-level fast-math setting,
    // so only an opaque external call -- never a plain arith.addf -- defeats
    // it.
    case TritonGpuTarget::NVIDIA: return externBinary(b, loc, lhs, rhs, "__nv_fadd_rn", "__nv_dadd_rn");
    // CPU: the JIT target machine the CPU Triton target shares
    // (MLIREngine.cpp's createStrictFusionEngine/createStrictFusionJitTargetMachine)
    // pins AllowFPOpFusion::Strict, so a plain arith.addf is already the
    // separately-rounded primitive -- no opaque call needed (see
    // TritonTargetDispatch::supportsSeparatelyRoundedArithmetic's CPU note).
    case TritonGpuTarget::CPU: return b.create<mlir::arith::AddFOp>(loc, lhs, rhs).getResult();
    default: return declineUnsupportedTarget("rnAdd");
  }
}

mlir::Value TritonReproducibleArithmetic::rnMul(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lhs,
                                                mlir::Value rhs) {
  switch (TritonTargetTraits::currentTarget()) {
    case TritonGpuTarget::NVIDIA: return externBinary(b, loc, lhs, rhs, "__nv_fmul_rn", "__nv_dmul_rn");
    case TritonGpuTarget::CPU: return b.create<mlir::arith::MulFOp>(loc, lhs, rhs).getResult();
    default: return declineUnsupportedTarget("rnMul");
  }
}

mlir::Value TritonReproducibleArithmetic::rnFma(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lhs,
                                                mlir::Value rhs, mlir::Value addend) {
  switch (TritonTargetTraits::currentTarget()) {
    case TritonGpuTarget::NVIDIA: return externTernary(b, loc, lhs, rhs, addend, "__nv_fmaf_rn", "__nv_fma_rn");
    // CPU: an explicit math.fma, exactly the idiom CpuIRBuilder.cpp already
    // emits wherever native itself contracts (see MLIREngine.cpp's Strict
    // FP-fusion note) -- the Strict target machine never forms an implicit
    // one, so this stays the ONLY fused multiply-add in the lowered module.
    case TritonGpuTarget::CPU: return b.create<mlir::math::FmaOp>(loc, lhs, rhs, addend).getResult();
    default: return declineUnsupportedTarget("rnFma");
  }
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
