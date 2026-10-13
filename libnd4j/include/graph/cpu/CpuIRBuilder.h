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

#ifndef LIBND4J_CPU_IR_BUILDER_H
#define LIBND4J_CPU_IR_BUILDER_H

#if HAVE_MLIR

#include <array/NDArray.h>
#include <graph/GraphAnalysisUtils.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/SegmentAnalysisTypes.h>
#include <mlir/runtime/MLIREngine.h>
#include <system/common.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Full MLIR type definitions required for OwningOpRef<ModuleOp> in buildModule() signature
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/BuiltinOps.h"

// Forward declarations for MLIR types not requiring full definition here
namespace mlir {
class MLIRContext;
class OpBuilder;
class Value;
class Location;
class Type;
}  // namespace mlir

namespace sd {
namespace graph {

/**
 * CPU MLIR IR builder for fused kernel compilation.
 *
 * Emits memref/scf/arith/math/linalg MLIR from NativeSlots, targeting the
 * MLIREngine's existing CPU lowering pipeline (linalg→affine→vector→LLVM JIT).
 *
 * Unlike TritonIRBuilder (which emits tt.load/tt.store + GPU grid ops),
 * this builder emits:
 *   - func.func @kernel(memref<?xf32>, ...) for each unique buffer arg
 *   - scf.for loops for element-wise, reduction and data movement
 *   - memref.load/store for data access
 *   - arith/math ops for fused computation chains
 *
 * Compiles only what it reproduces exactly as the eager kernels compute it. Every buffer is bound
 * as a flat memref<?xf32> (FLOAT32, dense C-order, logical element i at offset i); admission
 * (analyzeSegment) and lowering (buildModule) both decline everything else, with a named reason,
 * so the segment runs natively.
 *
 * Compiled:
 *   - BINARY_ELEMENTWISE: add, subtract, multiply, divide/realdiv, minimum, maximum (select-based),
 *     floormod, reversedivide, reversesubtract, squaredsubtract; with the math dialect also pow,
 *     floordiv, swish_mul.
 *   - UNARY_ELEMENTWISE: relu, relu6, leakyrelu, hardtanh, neg, square, reciprocal, sign, the
 *     *_scalar ops (operand in tArg 0) and both clipbyvalue forms; with the math dialect also abs,
 *     sqrt, rsqrt, ceil, floor, round, sin, cos, exp/log (sd_exp [-88, 88] clamp, sd_log
 *     0 -> SD_EPSILON), log1p (sd_log1p: libm log1pf call, x == -1 -> logf(SD_EPSILON)), sigmoid,
 *     silu/swish, softplus (sd_log1p of the clamped sd_exp), softsign, elu (alpha * sd_expm1: the
 *     clamped argument through a libm expm1f call).
 *   - Legacy TRANSFORM_STRICT activations, admitted only when the slot name AND the legacy strict
 *     op number name the same ops.h functor: hard_sigmoid (36), erf (45, libm erff call), erfc
 *     (50, libm erfcf call); with the math dialect tanh (29, the sd_tanh<float> copysign/powf
 *     form), selu (42), gelu (53, sigmoid form), precise_gelu (55), mish (57).
 *   - IDENTITY, CAST (f32 -> f32).
 *   - REDUCTION: declarable reduce_* and legacy stats var/std; iArg axes, f32 accumulation (f64
 *     two-pass for variance/stdev with bias correction).
 *   - DATA_MOVEMENT: concat (axis from iArg 0) and tile, with logical-coordinate indexing.
 *   - SHAPE_MANIPULATION: reshape, expand_dims, squeeze (flat copy); flatten 'c' (flat copies at
 *     running offsets) and 'f' (dimension 0 fastest per input); permute / transpose (permutation
 *     from iArgs, or the reversed axes when there is none; an order-preserving one is a flat copy).
 *
 * Declined, with the reason admission reports:
 *   - Declarable tanh / selu / hardsigmoid: they dispatch to platform helpers (oneDNN, MLIR, ACL,
 *     Accelerate) whose results are not the ops.h formulas.
 *   - A strict activation name on a slot without the matching legacy number, or a strict number
 *     under another name; math-dialect activations in a build without the math dialect.
 *   - COMPARISON, LOGICAL, TERNARY: BOOL outputs/operands cannot be carried by the f32-only ABI.
 *   - Shape ops taking their shape, permutation or axis from an input tensor: the f32-only ABI
 *     rejects that operand and the values are not in the kernel cache key.
 *   - reshape changing the element count (the length-1 broadcast fill), a reshape order marker
 *     other than -1/-99/-102, a flatten order other than 'c'/'f', flatten_2d, any permutation
 *     eager would reject; a shape output sharing its input's DataBuffer at another address
 *     (eager writes nothing there) or overlapping it for anything but an element-for-element copy.
 *   - Views the plan hands over as strided or F-ordered descriptors (in-plan permute/transpose
 *     outputs, reshape 'f' views): not dense C-order.
 *   - Every other DATA_MOVEMENT op (gather, scatter_nd*, top_k, split, stack, ...), MATMUL,
 *     NORMALIZATION, CONVOLUTION, POOLING, CONSTANT_GENERATION, FUSED_*, ROPE and attention: no
 *     lowering reproduces the eager kernels.
 */
class CpuIRBuilder {
 public:
  CpuIRBuilder() = default;
  ~CpuIRBuilder() = default;

  // ─── Static analysis methods (no MLIR allocation) ──────────────────────

  /**
   * Name-level pre-filter for segment formation: the op has a CPU MLIR category (the shared
   * OpCategoryTable, plus the legacy summary-stats names var/std and the legacy strict activation
   * names, precise_gelu included). Whether a concrete slot is
   * actually lowered -- exact op, arguments, legacy type, shapes -- is decided per slot by
   * analyzeSegment, which rejects anything buildModule cannot reproduce exactly.
   */
  static bool isMlirMappable(const std::string& opName);

  /**
   * Pass 1: Profile a segment — build dataflow graph, count categories.
   * Delegates to GraphAnalysisUtils::profileSegment() (shared with TritonIRBuilder).
   */
  static SegmentProfile profileSegment(NativeSlot* slots, int startSlot, int endSlot,
                                       NDArray** outputSlots, int totalOutputSlots);

  /**
   * Combined analysis: profile → pattern matching → classify.
   * canCompile is true only when every slot passes the exact-lowering admission
   * (op allowlist, arguments, legacy type, arity, FLOAT32 dense operands, shapes).
   */
  static SegmentAnalysis analyzeSegment(NativeSlot* slots, int startSlot, int endSlot,
                                        int totalSlots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots);

  // ─── IR emission ──────────────────────────────────────────────────────

  /**
   * Build an MLIR module for a fused kernel covering the full segment.
   *
   * The module contains a single func.func @fused_kernel covering the admitted
   * categories (see the class comment). Admission is re-checked first; any slot
   * without an exact lowering makes this return a null module, never a module
   * that computes something different from the eager op.
   *
   * Each op is emitted sequentially in slot order. Element-wise ops are
   * fused into a single outer loop. Non-element-wise ops (reduction, data
   * movement, shape manipulation) break out of the element-wise loop and emit
   * their own loop nests.
   */
  mlir::OwningOpRef<mlir::ModuleOp> buildModule(
      mlir::MLIRContext* context,
      NativeSlot* slots, int startSlot, int endSlot,
      int totalSlots,
      NDArray** externalInputs, int numExternalInputs,
      NDArray** outputSlots, int totalOutputSlots);

  /**
   * Compute the set of output slots that are externally visible.
   * Public so MlirCpuGraphBackend can reconstruct the arg mapping.
   * Delegates to GraphAnalysisUtils::computeExternallyVisibleOutputs().
   */
  static std::unordered_set<int> computeExternallyVisibleOutputs(
      NativeSlot* slots, int startSlot, int endSlot, int totalSlots);

  /**
   * True when an array can be bound to the kernel ABI as-is. MLIREngine binds every
   * argument as a flat memref<?xf32> (base = buffer(), offset 0, stride 1), so only
   * non-empty FLOAT32 arrays whose logical C-order element i lives at buffer offset i
   * qualify. analyzeSegment rejects segments touching anything else, and
   * MlirCpuGraphBackend re-checks the live arrays before every execution because the
   * compiled kernel is cached by shape only.
   */
  static bool isFlatF32MemrefCompatible(NDArray* array);

 private:
  // ─── Emit helpers (scalar operations inside loop bodies) ──────────────

  /**
   * Binary element-wise op with the native ops.h formula reproduced exactly (f32). Returns a
   * null Value for any op without an exact lowering; the caller must then discard the module.
   */
  static mlir::Value emitBinaryElementwise(mlir::OpBuilder& builder, mlir::Location loc,
                                           const std::string& opName,
                                           mlir::Value lhs, mlir::Value rhs,
                                           mlir::Type resultType);

  /**
   * Unary element-wise op (including the tArg-parameterized scalar ops) with the native
   * formula reproduced exactly (sd_exp clamp, sd_log epsilon, select-based min/max). Returns a
   * null Value for any op or argument list without an exact lowering.
   */
  static mlir::Value emitUnaryElementwise(mlir::OpBuilder& builder, mlir::Location loc,
                                          const std::string& opName,
                                          mlir::Value input, mlir::Type resultType,
                                          const double* tArgs, int numTArgs);

  // ─── Full-array emit helpers (emit their own loop nests) ──────────────

  /**
   * Emit an axis-aware reduction (reduce_sum, reduce_variance, ...) over a dense C-order
   * input of shape inputShape, reducing reductionAxes (sorted, unique, in range; empty only
   * for a rank-0 input). One output element is produced per combination of the non-reduced
   * dimensions, in C order -- the same flat layout with or without keepDims, so keepDims
   * only affects the output shape the caller validated. Accumulation follows the native
   * InterType contract: f32 for the float reductions, f64 two-pass (mean, then
   * sum((x - mean)^2)) for variance/stdev, which divide by n or n - 1 per biasCorrected and
   * yield 0 for n <= 1 like SummaryStatsData. Results are cast to elemType only at the store.
   * Returns false (module must be discarded) for a reduction it cannot lower.
   */
  static bool emitReductionOp(mlir::OpBuilder& builder, mlir::Location loc,
                               const std::string& opName,
                               mlir::Value inputMemref, mlir::Value outputMemref,
                               NDArray* inputArray, NDArray* outputArray,
                               const std::vector<int>& reductionAxes,
                               bool biasCorrected, mlir::Type elemType);

  /**
   * Emit concat along `axis` with logical-coordinate indexing: element j of input k along the
   * axis lands at (offset_k + j) of the output axis, every other coordinate unchanged. All
   * arrays are dense C-order; every input has the output's rank and extents except on `axis`
   * (validated by admission).
   */
  static void emitConcatOp(mlir::OpBuilder& builder, mlir::Location loc,
                            const std::vector<mlir::Value>& inputMemrefs,
                            mlir::Value outputMemref,
                            const std::vector<NDArray*>& inputArrays,
                            NDArray* outputArray,
                            int axis, mlir::Type elemType);

  /**
   * Emit tile with logical-coordinate indexing: out[c] = in[c mod inputShape] per dimension,
   * which is native tile for any repeats (outputShape[d] = inputShape[d] * reps[d], validated
   * by admission).
   */
  static void emitTileOp(mlir::OpBuilder& builder, mlir::Location loc,
                          mlir::Value inputMemref, mlir::Value outputMemref,
                          NDArray* inputArray, NDArray* outputArray, mlir::Type elemType);

  /**
   * out[outputOffset + i] = in[i] for i in [0, nElements): the logical C-order assign over dense
   * C-order buffers (reshape, expand_dims, squeeze, an order-preserving permute, each input of a
   * 'c' flatten).
   */
  static void emitFlatCopy(mlir::OpBuilder& builder, mlir::Location loc,
                           mlir::Value inputMemref, mlir::Value outputMemref,
                           NDArray* inputArray, NDArray* outputArray,
                           int64_t nElements, int64_t outputOffset);

  /**
   * permute / transpose: output dimension d walks input dimension permutation[d]
   * (NDArray::permute), so out[c] = in[sum_d c_d * inStride[permutation[d]]] over a dense C-order
   * input of shape inputShape. permutation is the resolved one (reversed axes when the op has none).
   */
  static void emitPermuteCopy(mlir::OpBuilder& builder, mlir::Location loc,
                              mlir::Value inputMemref, mlir::Value outputMemref,
                              NDArray* inputArray, NDArray* outputArray,
                              const std::vector<int>& permutation);

  /**
   * One input of an 'f' flatten (helpers/cpu/flatten.cpp): output element outputOffset + i reads
   * the input coordinates of i decomposed with dimension 0 fastest.
   */
  static void emitFortranOrderFlattenCopy(mlir::OpBuilder& builder, mlir::Location loc,
                                          mlir::Value inputMemref, mlir::Value outputMemref,
                                          NDArray* inputArray, NDArray* outputArray,
                                          int64_t outputOffset);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
#endif  // LIBND4J_CPU_IR_BUILDER_H
