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

#ifndef LIBND4J_GRAPH_GPU_TRITONREPRODUCIBLEARITHMETIC_H
#define LIBND4J_GRAPH_GPU_TRITONREPRODUCIBLEARITHMETIC_H

#include <config.h>

#if HAVE_TRITON

#include <mlir/IR/Builders.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/Value.h>

namespace sd {
namespace graph {

// ADR-0141 (One Meta Emitter): the ONE Triton implementation of the
// separately-rounded (non-contracting) add/sub/mul/fma primitive every
// "materializedSum"/noContraction/FmaSumContraction-declined consumer needs
// to reproduce native's round-to-nearest, non-fused arithmetic bit-for-bit.
//
// Before this module existed, four independent copies of this primitive were
// hard-wired to NVIDIA libdevice symbols:
//   1. TritonKernelExprLane.cpp's externCall(..., "__nv_fadd_rn"/"__nv_dadd_rn"/
//      "__nv_fmul_rn"/"__nv_dmul_rn"/"__nv_fmaf_rn"/"__nv_fma_rn", ...) in
//      kexprSum/kexprProduct.
//   2. TritonRecurrentScanProgram.cpp's rnExternBinary/rnAdd/rnSub/rnMul.
//   3. TritonIRBuilder_emitters.cpp's emitNativeCudaMulRn/emitNativeCudaFmaRn.
//   4. TritonUpdaterProgram.inc's TritonUpdaterIRLane::addMaterialized.
// All four now forward into this module, which is the ONE place a new target
// gains (or is proven to lack) the capability.
//
// Capability: TritonTargetDispatch::supportsSeparatelyRoundedArithmetic(target)
// is the ONE predicate both this module's emitters below AND every admission
// site that would build one of these primitives must consult: the lane's
// admitSum/admitProduct (TritonKernelExprLane.cpp:602/611) read
// lane.separatelyRounded, which TritonKernelExprLane.cpp:1659 sets from it,
// and every central stage that emits such a sum (KernelExpr noContraction /
// materializedSum nodes, RECURRENT_SCAN, optimizer updaters, a SERIAL_K
// CONTRACT EXPANDed from MUL/ADD) reaches it through those table entries, so
// admission can never admit a slot this module then has no primitive to
// build (ADR-0141: admission == build). See TritonTargetDispatch.h's
// supportsSeparatelyRoundedArithmetic doc comment for the per-target proof.
//
// `lhs`/`rhs`/`addend` must already share one scalar FloatType or one
// RankedTensorType of f32/f64 -- every existing caller already splats a
// scalar to its tensor's shape before reaching this primitive (the same
// convention the four replaced copies used); the result carries exactly
// `lhs`'s own type.
struct TritonReproducibleArithmetic {
  // x + y, one IEEE round-to-nearest-even rounding, immune to the target
  // backend's own FMA-formation/instruction-combining pass (the opaque
  // library call this routes through is never a visible fmul+fadd pair a
  // combiner could fuse).
  static mlir::Value rnAdd(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lhs, mlir::Value rhs);

  // x * y, one IEEE round-to-nearest-even rounding, with the same
  // fusion-immunity as rnAdd.
  static mlir::Value rnMul(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lhs, mlir::Value rhs);

  // fma(x, y, addend): one fused rounding, for an explicit ExprOp::FMA (native
  // is built --fmad=false, so no product-fed sum is contracted into it; this is
  // only reached where a lane's policy admits the pairing), expressed as a
  // single primitive so the lane never hands the
  // backend a bare mul+add pair it could otherwise fuse (or decline to fuse)
  // on its own, undefined-relative-to-native terms.
  static mlir::Value rnFma(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lhs, mlir::Value rhs,
                           mlir::Value addend);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_GRAPH_GPU_TRITONREPRODUCIBLEARITHMETIC_H
