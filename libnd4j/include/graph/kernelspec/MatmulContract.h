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

#ifndef LIBND4J_KERNELSPEC_MATMULCONTRACT_H
#define LIBND4J_KERNELSPEC_MATMULCONTRACT_H

#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// What a MATMUL slot contracts, decoded once for every lane from the op's
// inputs and args the way the native op reads them (ADR-0141 M4), the matmul
// counterpart of NormContract: the row's MatmulProgram, which input plays
// which role in it, the program's scalars and the type native's
// K-contraction accumulates in. A lane presents the operands in role order
// (operandsOf) and runs admitContract/emitContract; a non-empty reason puts
// the slot outside the token, and it runs natively.

namespace sd {
namespace kernelspec {

struct MatmulContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  MatmulProgram program;
  // Operand-list epilogue: INPUT(0)=pair's GEMM, INPUT(1)=previous
  // destination; SCALAR(0/1)=that pair's alpha/beta (empty defaults 1/0).
  ExprGraph listEpilogue;
  MatmulArgSpec arguments;
  int biasInput = -1, alphaInput = -1, betaInput = -1;
  // The input presenting output 0's CURRENT content (an eager caller's
  // supplied output: graph::SlotFlags::priorOutputInputs), which a GEMM's
  // nonzero beta reads as the epilogue's one parameter, z = alpha*(A@B) +
  // beta*z, exactly as generic/blas/matmul.cpp reads its output. -1 for a
  // framework-allocated, pre-zeroed output (DSP, ADR-0131), where the beta
  // term is the constant beta*+0 matmulGemmScalars folds.
  int priorOutputInput = -1;
  std::vector<LongType> leftAxes, rightAxes;
  bool reverseLeftAxes = false, reverseRightAxes = false, reverseOutputAxes = false;
  std::vector<int> leftInputs, rightInputs;
  // Operand roles in role order: the left operand, then the leftPrologue's
  // numParams parameters (rms_norm_linear's gamma), then the 1 +
  // program.extraAccumulators right operands -- the primary GEMM's weight,
  // then each extra accumulator's (fused_gemm_swiglu's W_gate, then W_up).
  int numParams = 0;
  int numRights = 1;
  // The op input each role reads, in role order. The identity, except under
  // matmul's transZ: generic/blas/matmul.cpp contracts input 1 against
  // input 0, each transpose flag the other operand's flag negated, since
  // (A B)^T = B^T A^T.
  std::vector<int> operandInputs;
  // Whether the left / right operand is presented transposed, over its own
  // last two axes; false for every expansion row, whose op takes none.
  bool transposeA = false, transposeB = false;
  // Which K-accumulation-order domain this contract's primary GEMM runs:
  // SERIAL_FMA when the slot sets matmul's own SERIAL_FMA iArg (iArg 3) --
  // native's strictly K-ordered fused-multiply-add chain
  // (matmulSerialElement, matmul.h), which the row would otherwise never
  // reach this struct for (matmulArgumentsReason declines it first unless
  // the caller declared MatmulLaneCapabilities::SERIAL_K) -- or TILED_DOT
  // for every ordinary GEMM/RMS_NORM_LINEAR/FUSED_GEMM_SWIGLU contract,
  // whose K order a ordinary vendor contraction primitive (dot/dot_general/
  // tt.dot) is free to choose. This is ONLY which accumulation order a lane
  // must reproduce -- NOT a different epilogue: `program`/`scalars` are
  // always the ordinary alpha/beta ExprGraph epilogue below, identical in
  // shape for both kinds (see matmulSlotProgram).
  MatmulProgramKind kind = MatmulProgramKind::TILED_DOT;
  // The type native's K-contraction accumulates in, which every operand
  // converts to before it: FLOAT32 for a FLOAT32 left operand, or for a HALF /
  // BFLOAT16 one contracted against its own type (AggregateType), DOUBLE for
  // DOUBLE operands; rms_norm_linear computes in
  // AggregateType<promote_type3<T, G, W>> for every operand type.
  DataType accumulatorType = DataType::UNKNOWN;
  DataType outputType = DataType::UNKNOWN;
  // Raw GEMM arguments for structural IR carriers; arithmetic still comes
  // exclusively from program/scalars, with the cast to AccT before beta*0.
  double alpha = 1.0, beta = 0.0;
  // Values of the program's scalar params: rms_norm_linear's epsilon,
  // matmul's alpha and AccT-folded beta*+0. Every lane evaluates program.epilogue (and this scalar
  // list) with each node separately rounded, never contracted with its
  // neighbor -- see the no-contraction note on MatmulProgram::epilogue in
  // ContractTemplates.h, which mirrors native's own separately-rounded
  // matmulMultiply/matmulFma epilogue steps (matmul.h).
  std::vector<double> scalars;
  bool supported() const { return reason.empty(); }

  // `inputs`, held in the op's input order, rearranged into role order.
  template <typename T>
  std::vector<T> operandsOf(const std::vector<T>& inputs) const {
    std::vector<T> operands;
    operands.reserve(operandInputs.size());
    for (int input : operandInputs) operands.push_back(inputs[static_cast<size_t>(input)]);
    return operands;
  }

  // An operand-list contract (MatmulArgSpec::operandLists): pair p contracts
  // leftInputs[p] with rightInputs[p] into output p, scaled by its own alpha
  // and beta (read from bound arrays by matmulListAlpha / matmulListBeta,
  // MatmulContractSlot.h).
  int listPairs() const { return static_cast<int>(leftInputs.size()); }
};

// The number of [A, B] -> C pairs an operand-list row (MatmulArgSpec::
// operandLists: [alpha, beta, A_0..A_{p-1}, B_0..B_{p-1}], one output per
// pair) wires for `numInputs` inputs; 0 when that count is no such list. An
// eager caller sizes its output list with it before describing the contract,
// which declines a slot wiring any other output count.
int matmulOperandListPairs(int numInputs);

// The transpose ABI of a bias contraction (generic/nn/xw_plus_b.cpp), decoded
// once for the forward bias row (describeMatmulContract) and for its
// gradient xw_plus_b_bp, which has no MATMUL row of its own: iArg 0
// transposes x, iArg 1 the weights, iArg 2 the forward output; only the value
// 1 transposes, and an absent iArg does not. The gradient reads only
// transposeA/transposeB, as native's xw_plus_b_bp does.
struct MatmulBiasTransposes {
  bool transposeA = false, transposeB = false, reverseOutputAxes = false;
};
MatmulBiasTransposes matmulBiasTransposes(const std::vector<LongType>& iArgs);

// The shared layout decomposition of counted tensor-contraction axes:
// PERMUTE(left), RESHAPE(M,K), PERMUTE(right), RESHAPE(K,N), GEMM,
// RESHAPE(free-left ++ free-right), optional reverse-axis output view.
struct MatmulContractionLayout {
  std::string reason;
  std::vector<int> leftPermutation, rightPermutation, outputPermutation;
  std::vector<LongType> leftMatrixShape, rightMatrixShape, contractionShape, outputShape;
  bool supported() const { return reason.empty(); }
};
MatmulContractionLayout describeMatmulContractionLayout(const MatmulContract& contract,
                                                       const std::vector<LongType>& leftShape,
                                                       const std::vector<LongType>& rightShape);

// One operand presented as a matrix without a copy: its row (column) index
// unravels C-order over `rows` (`cols`), a group of the operand's own
// dimensions, in that order -- the native op's permute + C-order reshape.
// Together the groups name every dimension once.
struct MatmulMatrixView {
  std::vector<int> rows, cols;
};

// The single [M, K] x [K, N] -> [M, N] product of a contract that is not a
// batched matmul: a counted-axis contraction (tensormmul: the
// describeMatmulContractionLayout permutations), a bias contraction
// (xw_plus_b: x and z flattened to [prod(leading), last], then the
// transposeA/transposeB/reverseOutputAxes flags; a MatmulArgSpec::leftRowDims
// row, fused_attention_projection: x's first leftRowDims dims the rows and the
// rest K, the output those rows by N), or a composite expansion
// row (rms_norm_linear, fused_gemm_swiglu: x[.., K] flattened, every right
// operand [K, P], the output x's leading dims by P). left is [M, K]; every
// right operand is [K, N]; output is [M, N]. A leftPrologue parameter is [K]
// and is read at k; an epilogue parameter (MatmulProgram::epilogueParams,
// xw_plus_b's bias row vector) holds N elements read C-order at n. Shapes are
// in role order (MatmulContract::operandsOf). An empty operand or output is
// rejected: native xw_plus_b returns without writing, and an empty
// contraction runs natively exactly as describeMatmulLayout declines one.
struct MatmulMatrixLayout {
  std::string reason;
  MatmulMatrixView left, right, output;
  LongType m = 0, k = 0, n = 0;
  bool supported() const { return reason.empty(); }
};
MatmulMatrixLayout describeMatmulMatrixLayout(const MatmulContract& contract,
                                              const std::vector<std::vector<LongType>>& operandShapes,
                                              const std::vector<LongType>& outputShape);

// Why the batched presentation -- the left operand [.., M, K] (transposeA:
// its last two axes swapped), each right operand a [K, N] matrix
// (transposeB: swapped), the output [.., M, N] over the left operand's
// leading dims -- does not compute a counted-axis or bias contract's
// describeMatmulMatrixLayout product; empty when it does, and for every other
// contract, whose batched layout is describeMatmulLayout's or its expansion's.
// It does not for a multi-axis or permuted tensormmul contraction, an
// xw_plus_b transposeA of a rank > 2 x (native transposes the flattened
// matrix), reverseOutputAxes (native stores the product transposed), or an
// output that is not x's leading dims by N. Shapes are role-ordered.
std::string matmulBatchedPresentationReason(const MatmulContract& contract,
                                            const std::vector<std::vector<LongType>>& operandShapes,
                                            const std::vector<LongType>& outputShape);

// Lane capabilities matmulArgumentsReason consults before declining an
// argument combination it would otherwise decline for every lane. Additive
// and bitwise-OR'd; NONE (0) is every call site's default and reproduces the
// original, capability-blind behaviour unchanged.
enum class MatmulLaneCapabilities : unsigned {
  NONE = 0u,
  // The lane reproduces matmul's SERIAL_FMA arithmetic (the serial K order
  // no vendor contraction keeps, matmulSerialElement/matmul.h) with its own
  // exact K-tile (a strictly-ordered fused-multiply-add chain in AccT) --
  // matmulArgumentsReason admits a SERIAL_FMA slot only for a lane
  // declaring this bit; a lane that does not declare it never sees one
  // through this contract and keeps declining exactly as before this bit
  // existed. This is purely a statement about which accumulation-order
  // domain (MatmulContract::kind) the lane lowers -- it is NOT a license
  // for a lane-owned epilogue: alpha/beta are always the ordinary
  // ExprGraph epilogue (program/scalars) regardless of this bit, and admission
  // still separately requires EVALUATES_EPILOGUE
  // whenever beta != 0, exactly as for any other GEMM contract.
  SERIAL_K = 1u << 1,
  // The lane walks a MatmulProgram's epilogue ExprGraph and scalars
  // generically (admitContractProgram/emitContract against the lane's own
  // sealed exprs table), rather than hardcoding a fixed epilogue shape.
  // Because DSP pre-zeroes any matmul slot's output whenever beta != 0
  // (dsp::matmulReadsOutputBuffer clears OP_TRAIT_FULLY_WRITING for it,
  // exactly matching eager, where a framework-allocated output is zeroed
  // per ADR-0131), matmul's beta term is exactly the constant beta*0.0
  // computed in AccT. Until AccT is bound the graph keeps the cast/multiply;
  // once bound the shared constructor folds with native's own primitive.
  // Pre-folding in double loses FLOAT32 overflow-to-NaN semantics.
  // Every primitive rounds separately before its consumer. A lane that instead
  // hardcodes a fixed epilogue shape (reads only scalar 0 as alpha, say)
  // MUST NOT declare this bit: it would silently drop the beta constant.
  EVALUATES_EPILOGUE = 1u << 2,
};

constexpr MatmulLaneCapabilities operator|(MatmulLaneCapabilities a, MatmulLaneCapabilities b) {
  return static_cast<MatmulLaneCapabilities>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}

constexpr bool hasMatmulLaneCapability(MatmulLaneCapabilities capabilities, MatmulLaneCapabilities bit) {
  return (static_cast<unsigned>(capabilities) & static_cast<unsigned>(bit)) != 0u;
}

// The type native's GEMM (MmulHelper) accumulates `a` x `b` -> `z` in: the
// operand type for a uniform integer product, otherwise helpers/matmul.h
// mixedGemmComputeType -- DOUBLE when any operand or the output is DOUBLE
// (MmulHelper's mixed-storage paths cast every operand to it and assign the
// result into z, narrowing or widening once), FLOAT32 for any other floating
// boundary (HALF / BFLOAT16 included), INT64 for mixed integers. Every contraction that
// lowers to that GEMM states its accumulator through this one rule: matmul, and
// the im2col / col2im convolutions (ConvolutionContract.cpp).
DataType matmulGemmAccumulator(DataType a, DataType b, DataType z);

// Named accumulator-widening policies for contracts outside the GEMM family.
// Each enumerator is one widening rule several contracts duplicated inline
// before floatAccumulatorOf existed; routing a site through the matching
// policy is a no-behaviour-change edit.
enum class FloatAccumulatorPolicy {
  // HALF/BFLOAT16 widen to FLOAT32; every other storage (float or not)
  // passes through unchanged. Used by EinsumTemplates.h's
  // einsumAccumulatorType, ConvolutionContract.cpp's im2col/col2im column
  // program accumulator, RecurrentScanContract.cpp's
  // recurrentScanComputeType, and ReduceContract.cpp's non-moments,
  // non-DOUBLE-signature reduction accumulator (including index reductions'
  // search-value accumulator -- distinct from an index reduction's own
  // per-result output dtype, which ReduceContract.cpp validates separately
  // via declaredIndexOutputType and this policy never touches).
  WIDEN_HALF_BF16,
  // DOUBLE stays DOUBLE; every other storage (float or not) becomes
  // FLOAT32. Used by OptimizerUpdaterContract.h's optimizerUpdaterComputeType,
  // NormContract.cpp's normalization-family accumulator, AttentionContract.cpp
  // and AttentionBpStageHooks.h's attention forward/backward accumulator,
  // TokenSamplerContract.cpp's sampler/filter accType, RowDispatchSelect.cpp's
  // optimizer-updater lane bind, and RowDispatch.cpp's DTYPE_LIMIT /
  // ARITHMETIC_SEQUENCE floating-output sub-decision.
  DOUBLE_OR_FLOAT32,
  // The narrower native float that holds the storage exactly: DOUBLE for
  // DOUBLE and for INT32/UINT32/INT64/UINT64 (wider than FLOAT32's 24-bit
  // significand), FLOAT32 for every other storage. For computations that
  // convert integer operand values (positions, indices) into float
  // arithmetic. Used by RotationContract.h's sectioned (fused_mrope)
  // computation type and helpers/{cpu,cuda}/fused_mrope's MRopeAccT
  // (AccumulatorPolicyTypes.h's exactDoubleOrFloat32Accumulator /
  // ExactDoubleOrFloat32AccT).
  EXACT_DOUBLE_OR_FLOAT32,
  // DOUBLE stays DOUBLE; FLOAT32/HALF/BFLOAT16 and the two FP8 formats become
  // FLOAT32; INT32/UINT32/INT64/UINT64 stay themselves; every other storage
  // (BOOL, narrower integers) promotes to INT32 (C++ integral promotion). Used by
  // ScatterUpdateTemplates.h's scatterUpdateComputeType.
  INTEGER_PROMOTING,
  // ops/op_types.h simdOps::AggregateType<T>::type: HALF/BFLOAT16 become
  // FLOAT32, INT8/INT16 become INT32, UINT8/UINT16 become UINT32, and every
  // other storage stays itself. Used by MatmulContract.cpp's gemmAccumulator
  // for a uniform-dtype integer product (usualGemm<T, T, T>'s AccT).
  NATIVE_AGGREGATE,
};

// The accumulator/compute type `storage` folds in under `policy`. Each
// policy reproduces, bit-for-bit, one rule duplicated inline across several
// contracts -- see FloatAccumulatorPolicy's doc comments for the exact call
// sites each enumerator replaces.
DataType floatAccumulatorOf(DataType storage, FloatAccumulatorPolicy policy);

// The contract of the MATMUL op in `slot`, whose inputs hold `inputTypes` and
// whose output holds `outputType`. A reason when the slot has no MATMUL row,
// the row has no program, the wiring is not the program's, or the op's args
// take a form the program does not express for a lane with `capabilities`
// (matmulArgumentsReason). `capabilities` defaults to NONE, so every caller
// compiled against the prior, capability-less signature is unchanged.
MatmulContract describeMatmulContract(const SlotDescriptor& slot, const std::vector<DataType>& inputTypes,
                                      DataType outputType,
                                      MatmulLaneCapabilities capabilities = MatmulLaneCapabilities::NONE);

// The program `row` runs for `slot`: matmulProgramOf(row), except that a GEMM
// whose alpha (tArg 0) is not 1 scales the accumulator by a scalarParam in its
// epilogue, as MmulHelper scales it in the accumulator type before its one
// store, and/or whose beta (tArg 1) is not 0 contributes a raw scalarParam
// multiplied by +0 AFTER conversion to AccT. No double constant folding or
// algebraic signed-zero elision is permitted. Scalars are pushed in
// the same order describeMatmulContract fills `c.scalars`: alpha first when
// active, then raw beta when active, so scalarParam(0)/scalarParam(1)
// line up for every lane that evaluates this program generically. A bias row
// whose optional bias is not wired runs the bare product. Admission checks
// this program, so it never takes a slot emission rejects.
MatmulProgram matmulSlotProgram(const KernelSpec& row, const SlotDescriptor& slot);

// matmulProgramOf(row) for an op wired with numInputs inputs: a bias row whose
// optional bias (MatmulArgSpec::optionalBias) is not wired runs the bare
// product. For a lowering that holds the op's operands but no NativeSlot.
MatmulProgram matmulProgramOf(const KernelSpec& row, int numInputs);

// The shared GEMM primitive also used by structural/composite carriers. Raw
// alpha/beta values are bound in accumulator precision, never pre-folded in
// double. A known FLOAT32/DOUBLE computeType folds beta*+0 with the native
// primitive, preserving its signed zero and cast-overflow/NaN classification.
// UNKNOWN keeps the explicit MUL. This is not a backend-local op definition.
MatmulProgram matmulGemmProgram(double alpha = 1.0, double beta = 0.0,
                                 DataType computeType = DataType::UNKNOWN);
std::vector<double> matmulGemmScalars(double alpha, double beta,
                                      DataType computeType = DataType::UNKNOWN);

// Whether `slot`'s op reads its output's current content as an operand: a
// GEMM row whose beta (tArg 1) is nonzero, NaN/Inf included
// (generic/blas/matmul.cpp: z = alpha*(A@B) + beta*z; no output read when
// beta == 0). Identity from the row's MatmulExpansion, never the op name. An
// eager executor that binds a caller-supplied output to such a slot presents
// it as a trailing input (graph::SlotFlags::priorOutputInputs); a plan
// pre-zeroes it instead (dsp::matmulReadsOutputBuffer). The live-slot form
// reads the same row and arguments (matmulGemmFlags' one decode); it is in
// MatmulContractSlot.h.
bool matmulReadsPriorOutput(const SlotDescriptor& slot);

// The GEMM program over a prior output: epilogue INPUT(0) the accumulator,
// INPUT(1) the output's current element (the program's one epilogue
// parameter, read at the output's own coordinates), y = [alpha*]acc +
// beta*z, every node separately rounded in AccT. Scalars: alpha when active,
// then beta (matmulGemmPriorOutputScalars); beta is a bound scalar, never
// folded into the graph.
MatmulProgram matmulGemmPriorOutputProgram(double alpha, DataType computeType);
std::vector<double> matmulGemmPriorOutputScalars(double alpha, double beta);

// matmul_bp's backward composition (ADR-0141 M4): two independent forward
// GEMMs, not one MatmulContract's program -- so this stays outside
// describeMatmulContract/matmulProgramOf's single-program model entirely.
// KernelSpec::matmulExpansion is untouched (matmul_bp's row keeps NONE) and
// KernelTemplates.h's generic MATMUL consumer (matmulProgramOf(*row)) keeps
// declining this row exactly as before this existed -- it must never be
// made to believe a 3-input/2-output row is one emittable GEMM.
// Gated on row->matmulBackwardPair (set only on matmul_bp's own row in
// KernelSpecOpTable.cpp), never on the op's name or arity: a lane must only
// read matmul_bp's iArgs/tArgs ABI through describeMatmulBackwardProgram for
// a row that sets this flag. It decodes the op's own transX/transY/transZ/
// alpha and binds the two synthetic forward-GEMM slots (borrowed "matmul" row
// identity, exactly as describeMatmulContract/matmulSlotProgram decode a real
// matmul invocation) that generic/blas/matmul.cpp's matmul_bp runs, chosen by
// the operands' ranks exactly as native chooses them:
//   general:   dLdx = matmul(eps, y, transZ, !transY, transX)
//              dLdy = matmul(x, eps, !transX, transZ, transY)
//   rank-1 y:  dLdx = matmul(eps as [M,1], y as [K,1], false, true, transX)
//   rank-1 x:  dLdy = matmul(x as [1,K], eps as [1,N], true, false, transY)
// A rank-1 operand native reshapes is contracted in its stage's presented
// shape (MatmulBackwardProgram::presentOperand): the same elements at the same
// offset, read as a column or a row. Two rank-1 operands would otherwise
// take matmul's dot-product case, never the outer product the gradient is.
// Every lane composing matmul_bp from its own single-GEMM consumer describes
// the program once, then runs ITS OWN describeMatmulContract/
// describeMatmulLayout admission against each stage's contraction and
// presented operands -- (eps, y) for dLdx and (x, eps) for dLdy -- exactly as
// for any other matmul slot. The program never decides layout/dtype support
// itself, so each lane's GEMM admission stays the single source of truth for
// whether a shape/dtype builds (ADR-0141: admission == build).
//
// Native's eps-scalar case (a rank-0 gradOut, matmul.cpp:295), its
// batchSummedGradient case (exactly one of x, y at rank 2 against the other
// above rank 2, matmul.cpp:389,416, folding the batch into rows before one
// flat^T*flat product) and a rank-1 operand against anything but a matrix
// are not a CONTRACT pair: the program declines them with that reason and
// the slot runs natively.
enum class MatmulOperandPresentation : uint8_t { AS_IS, COLUMN, ROW };

// The backward program owns both its CONTRACT invocations and their operand
// routing. A lane binds the stage's operands and supplies its ordinary GEMM
// primitive; it must not reconstruct the dA/dB recipe or transpose flags.
struct MatmulBackwardProgram {
  // Each stage's forward "matmul" call (rowCallSlot): the matmul row's
  // identity and the stage's transposes and alpha. No operands: the stage's
  // operands are the parent's, routed by `bindings`.
  SlotDescriptor contractions[2];
  struct Binding { int left, right, output; };
  const Binding bindings[2] = {{2, 1, 0}, {0, 2, 1}};
  // How each stage contracts its (left, right) operand: AS_IS, or a rank-1
  // operand presented as a [L,1] column or a [1,L] row.
  MatmulOperandPresentation presentations[2][2] = {
      {MatmulOperandPresentation::AS_IS, MatmulOperandPresentation::AS_IS},
      {MatmulOperandPresentation::AS_IS, MatmulOperandPresentation::AS_IS}};
  std::string reason;
  bool supported() const { return reason.empty(); }

  // Stage `part`'s operand `operand` (0 = left, 1 = right) as the stage
  // contracts it: unchanged for AS_IS, else the rank-1 operand's elements and
  // stride as a rank-2 'c' column or row (generic/blas/matmul.cpp reshapes the
  // vector over the same elements, so its one stride carries over). Throws
  // when a presented operand is not rank 1 -- the ranks the program was
  // described with are then not the operands' ranks.
  void presentOperand(int part, int operand, SlotOperand& op) const;
};

// Describes matmul_bp's program for its x, y and gradOut operands (inputs 0,
// 1, 2 of `slot`; their ranks choose the gradient). False with
// program.reason set when the slot is not a backward-pair row, its arguments
// are not a CONTRACT program, or its ranks take one of native's non-CONTRACT
// cases above.
bool describeMatmulBackwardProgram(const SlotDescriptor& slot, MatmulBackwardProgram& program);

// xw_plus_b_bp's three-part program (KernelSpec::matmulComposedReducePair):
// two independent forward GEMMs (dLdx, dLdw) plus one REDUCE_SUM (dLdb). A
// lane binds each part's operands and supplies its ordinary GEMM / reduce
// primitive; it must not reconstruct xw_plus_b_bp's own transpose/axis
// recipe. dLdbReduce's axes/keepDims are fixed (axis 0, keepDims=true --
// xw_plus_b_bp's bias gradient is always rank 1 on a rank-2 gradOut), so,
// unlike MatmulBackwardProgram, there is no per-call presentation case to
// carry.
struct MatmulComposedReduceProgram {
  // Each part's forward call (rowCallSlot): identity and arguments, no
  // operands -- the parts read the parent's operands.
  SlotDescriptor dLdxGemm;
  SlotDescriptor dLdwGemm;
  SlotDescriptor dLdbReduce;
  std::string reason;
  bool supported() const { return reason.empty(); }
};

// Describes xw_plus_b_bp's backward program for its x, weights and gradOut
// operands (inputs 0, 1 and 3 of `slot`). False with program.reason set when
// the slot is not a matmulComposedReducePair row, or x/w/gradOut is not
// rank 2 (xw_plus_b_bp's own REQUIRE_TRUE narrows every other case away
// before this runs -- there is no batched/vector branch to decline here,
// unlike describeMatmulBackwardProgram).
bool describeMatmulComposedReduceProgram(const SlotDescriptor& slot, MatmulComposedReduceProgram& program);

// The "reduce_sum" call over one axis with keepDims (rowCallSlot): the one
// way a consumer dispatches a REDUCE_SUM member part through the ordinary
// forward "reduce_sum" row -- xw_plus_b_bp's dLdb part (axis 0, keepDims) and
// a staged PEFT row's own REDUCE member part (RowDispatchSelect.cpp's
// stagedReducePart, dora_matmul_bp's rowsum(wEffSquared)/rowsum(G*direction)
// reductions). False with `reason` set only when the "reduce_sum" row is not
// registered (never reached once libnd4j starts).
bool reduceSumAxisKeepDimsSyntheticSlot(int axis, bool keepDims, SlotDescriptor& reduceCall, std::string& reason);

// The "matmul" call with the given transA/transB/transOut/alpha (rowCallSlot):
// the one way a consumer dispatches a GEMM part through the ordinary forward
// "matmul" row. False with `reason` set only when the "matmul" row is not
// registered (never reached once libnd4j starts).
bool matmulBackwardSyntheticSlot(bool transA, bool transB, bool transOut, double alpha, SlotDescriptor& gemm,
                                 std::string& reason);

// ADR-0156 composite-row-program, v3: a call of ANY registered KernelSpec row
// by name -- a RowGraph node (RowGraph.h) names its row by string and binds
// that row's own iArgs/tArgs/bArgs; this is the call's identity and
// arguments as a descriptor: the row's declarable op (descriptorHash, op
// name, op traits, structural iArg count) or legacy tuple, the row's sample
// string arguments, and exactly the given iArgs/tArgs/bArgs. No operands: the
// caller supplies them. False with `reason` set when `rowName` is not a
// registered row, or names a fused-chain member row (a NATIVE_FUSED row has no
// identity of its own; its call is a fused_elementwise_chain whose iArgs are
// the member code, never a node's own arguments).
bool rowCallSlot(const std::string& rowName, const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                 const std::vector<bool>& bArgs, SlotDescriptor& call, std::string& reason);

// xw_plus_b_bp's SINGLE SOURCE for which side of each of its two GEMM parts
// is transposed, over logical (already-oriented) x/w/dLdx/dLdw. Read from
// xw_plus_b_bp's own iArg(0)/iArg(1) ("x transposed" / "weights transposed");
// describeMatmulComposedReduceProgram (MatmulContract.cpp, the lowering
// lanes' synthetic-GEMM-slot path, ADR-0139) calls this instead of
// re-deriving the formulas dLdx(logical) = gradOut . w(logical)^T and
// dLdw(logical) = x(logical)^T . gradOut by hand.
// transLeft/transRight are the GEMM's own transA/transB; transOut is true
// when that part's OUTPUT (dLdx or dLdw) is itself stored transposed (the
// lowering path folds this into the synthetic slot's transOut arg).
struct XwPlusBBackwardRecipe {
  bool dLdxTransLeft = false, dLdxTransRight = false, dLdxTransOut = false;
  bool dLdwTransLeft = false, dLdwTransRight = false, dLdwTransOut = false;
};
XwPlusBBackwardRecipe xwPlusBBackwardRecipe(bool xTransposed, bool wTransposed);

// The part of describeMatmulContract's reason read from args alone, so a lane
// can decide at admission, before any operand type is known. Two independent
// gates, either of which makes this non-empty: (1) the slot is a GEMM row
// whose arithmetic is SERIAL_FMA (the serial K order, which an ordinary
// vendor contraction does not reproduce) and the lane's `capabilities` lack
// SERIAL_K; (2) beta is not 0 and the lane does not evaluate the shared
// typed epilogue. The gates are independent: a SERIAL_K lane still needs
// EVALUATES_EPILOGUE to receive nonzero beta,
// exactly like any other GEMM contract. `capabilities` defaults to NONE, so
// every caller compiled against the prior, capability-less signature keeps
// declining both unchanged.
std::string matmulArgumentsReason(const SlotDescriptor& slot,
                                  MatmulLaneCapabilities capabilities = MatmulLaneCapabilities::NONE);

// Layout of the role-ordered primary contraction. Strides are relative to
// bufferAsT/specialBuffer's already shifted view base. Vector operands omit
// their M/N output axis (stride zero); rank-2 operands broadcast over batches.
// No execution-lane index width/contiguity restriction belongs in this contract.
struct MatmulLayout {
  std::string reason;
  LongType m = 1, n = 1, k = 0;
  bool leftVector = false, rightVector = false;
  std::vector<LongType> batchShape;
  std::vector<LongType> leftBatchStrides, rightBatchStrides, outputBatchStrides;
  LongType leftMStride = 0, leftKStride = 0;
  LongType rightKStride = 0, rightNStride = 0;
  LongType outputMStride = 0, outputNStride = 0;
  bool supported() const { return reason.empty(); }
};

// The slot's operands are in op input order, NOT role order; transZ was
// already resolved by describeMatmulContract. Each operand's own shape and
// strides give the layout; missing/empty/inconsistent metadata is rejected
// before segmentation.
MatmulLayout describeMatmulLayout(const MatmulContract& contract, const std::vector<SlotOperand>& inputs,
                                 const std::vector<SlotOperand>& outputs);

// Promotes a rank-1 matmul operand ("vector") to the rank-2 matrix view a
// rank-2-only GEMM primitive contracts (1xK for a left vector, Kx1 for a
// right vector), and reports which axis of the *result* that promotion
// added so the caller can squeeze it back out after contracting -- mirrors
// native's own vector-matmul convention above (MatmulLayout.leftVector /
// rightVector, and ShapeUtils::evalShapeForMatmul's {} / {y1Dim} / {x0Dim}
// output shapes): native's vector output simply omits the matrix axis a
// vector operand would otherwise contribute, so a promoted contraction's
// result always needs exactly that axis reinserted before, squeezed after.
//
// Lanes whose native GEMM primitive is rank-2-only (ACL's NEGEMM, and any
// other lane with the same restriction) call this once per contraction to
// learn the shapes to reshape operands *to* before contracting and the
// axis/axes to reshape the result *out of* afterward. The actual reshape
// stays lane-local (aclReshapeTo, or another lane's equivalent Value-level
// primitive) -- this function only decides the shapes, exactly once, so
// every lane that needs vector promotion shares one convention instead of
// each inventing its own.
//
// leftShape/rightShape must each be rank 1 or rank 2 (callers reject
// rank>2 before calling this, since no lane needing this helper has a
// batched-GEMM primitive); outputShape is the contraction's true, final
// (un-promoted) result shape. Callers must also reject the rank-1/rank-1
// "dot" case themselves before calling this: a dot contracts to a scalar,
// not a promoted-then-squeezed matrix result, and is out of scope here.
struct MatmulVectorPromotion {
  std::vector<LongType> leftShape;    // left operand shape, promoted to rank 2 if it was rank 1
  std::vector<LongType> rightShape;   // right operand shape, promoted to rank 2 if it was rank 1
  std::vector<LongType> outputShape;  // outputShape with the promoted axis/axes reinserted
  bool squeezeLeftAxis = false;       // true: the promoted result's leading (M) axis must be squeezed
  bool squeezeRightAxis = false;      // true: the promoted result's trailing (N) axis must be squeezed
};

MatmulVectorPromotion promoteMatmulVectorOperands(const std::vector<LongType>& leftShape,
                                                  const std::vector<LongType>& rightShape,
                                                  const std::vector<LongType>& outputShape);

// The two argument checks over a call's raw (iArgs, tArgs) arrays, which every
// form of matmulArgumentsReason forwards to. The args-only form over a plan's
// graph::SlotArgs is in graph/dispatch/MatmulContractSlot.h.
std::string matmulArgumentsReason(const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                  MatmulLaneCapabilities capabilities);

// Fixed SERIAL_FMA tiled-schedule geometry: a kMatmulSerialTileN-wide x
// kMatmulSerialTileRows-tall output tile per workgroup/block, each
// kMatmulSerialTileK-wide K-slab of A/B staged into shared/workgroup memory
// before every lane's single persistent accumulator folds it with a
// strictly K-ordered fused-multiply-add chain (matmulSerialElement's own
// association, ops/declarable/helpers/matmul.h) -- not algorithm tuning
// knobs. Every backend's SERIAL_FMA tiled lowering (native CUDA's
// launchSerialGemmTiled/serialGemmTiledKernel, and Vulkan's workgroup-shared
// tiled kernel) must use these exact constants, so there is one source of
// truth for the shared-memory footprint (kMatmulSerialTileSharedElements *
// sizeof(accumulator)) every caller's own device-limit check compares
// against. kMatmulSerialTileK also doubles as the required warp/subgroup
// width (native's serialGemmTiledKernel assumes blockDim.x ==
// kMatmulSerialTileK via warpSize); a caller must check its own device's
// warp/subgroup size against this before selecting the tiled schedule.
constexpr LongType kMatmulSerialTileK = 32;
constexpr LongType kMatmulSerialTileN = 128;
constexpr LongType kMatmulSerialTileRows = 4;
constexpr LongType kMatmulSerialTileSharedElements =
    kMatmulSerialTileN * (kMatmulSerialTileK + 1) + kMatmulSerialTileRows * kMatmulSerialTileK;

// Decoded M/N/K and the three strides the tiled schedule itself needs: A's
// effective-row stride (aRow), and C's row/column strides (cRow/cCol) --
// enough to prove A has contiguous K per row and C has one contiguous
// output axis, in matmulSerialTileLayout (MatmulContractSlot.h, over bound
// arrays).
struct MatmulSerialTileLayout {
  LongType m = 0, n = 0, k = 0, aRow = 0, cRow = 0, cCol = 0;
};


}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MATMULCONTRACT_H
