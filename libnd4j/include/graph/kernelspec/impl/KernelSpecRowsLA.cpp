/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch LA: linear algebra ops (LinalgOpKind). eig and sqrtm are NOT
// part of ADR-0169 -- each needs an every-lane emitter and its own design task.
// See KernelSpecBatchRows.h.
//
// diag and diag_part (generic/linalg/diag.cpp, diagPart.cpp; helpers/cpu/diag.cpp) move elements and compute
// nothing, so each is a SHAPE_MAPPED_ELEMENTWISE row whose body is the native read and nothing else (bit-exact),
// in the form matrix_diag_part's row takes (KernelSpecOpTable.cpp): the input is GATHERED_FLAT and read as its
// logical C-order stream (native reads e<T>(i) / e(i), logical indices), the destination is its flat C-order
// position (POSITION_WORD's two halves joined at INT64), and every coordinate is INT64-scoped -- never rounded
// through the float compute and never narrowed to an integral storage type. One body serves the float signature and
// the integer/bool (INTEGRAL) one. DECLARE_TYPES of both: ANY, setSameMode(true); the helpers instantiate
// SD_COMMON_TYPES (diag) or read generically (diag_part), so the rows carry KDT_COMMON_TYPES as matrix_diag_part
// does.
//
// Body-less rows (the KernelSpecRowsQT.cpp / KernelSpecRowsMO.cpp precedent). eig and sqrtm cannot yet be stated
// EXACTLY, and a row whose lanes compute something other than native is worse than no row, so each registers a row
// WITHOUT a body, composite or program: every lane declines it with RouteCause::NO_PROGRAM and native runs it exactly
// as before. The row states the native contract the catalog checks -- the op's identity, its arity, a sample call
// native executes (values chosen so the factorizations are defined), traits that are a subset of the op-local
// descriptor's, admission through native DECLARE_TYPES (effectiveKernelSpecDtypes, so the hand mask narrows nothing)
// -- and its notes name the exact primitive whose landing upgrades it to a program:
//   eig, sqrtm       an iterative every-lane eigen / Schur emitter, their own design task (above).
// The LINALG rows of this file state a carried program (LinalgTemplates.h):
//   logdet           LinalgOpKind::LOGDET_CHOLESKY: sum(log(diag(L)^2)) of the Cholesky factor
//                    (helpers/cpu/lup.cpp logdetFunctor).
//   lstsq, solve_ls  LinalgOpKind::LSTSQ: bArg 0 fast (default true) solves the normal equations through Cholesky
//                    with tArg 0 the L2 term, else QR (helpers/cpu/lstsq.cpp:70-135). Its products are native's GEMM
//                    wherever a native kernel exists, so the program runs on a descriptor artifact only
//                    (carried::linalgReason).
// batched_gemm_bp (ADR-0204 (f)) has a program: four RowGraphs (transA x transB) whose GEMM nodes read the TENSOR alpha
// at run time, fused into each GEMM's epilogue as native fuses it into each bgemm call (batched_gemm.cpp:264-272); it
// is a MATMUL composite row, the tensormmul_bp precedent.
// segment_gemm is FUSED_LLM, not MATMUL, though its descriptor states OP_TRAIT_MATMUL: a
// MATMUL row without its expansion would read as a fusable contraction member (KernelSpecRowsQT.cpp's reason for the
// modelopt linears). The five dense linear-algebra ops are LINEAR_SOLVE rows, as triangular_solve's bare row is
// (KernelSpecOpTable.cpp); kernelCategoryTrait is 0 for both categories, so no descriptor edit is required.

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// The float signature and the integer/bool (INTEGRAL) one of a same-type one-input move.
KernelTypeSignature floatMoveSignature() {
  KernelTypeSignature floating;
  floating.inputs.assign(1, KDT_FLOAT_TYPES);
  floating.output = KDT_FLOAT_TYPES;
  floating.bodyDescribes = true;
  return floating;
}

KernelTypeSignature integralMoveSignature() {
  KernelTypeSignature integral;
  integral.inputs.assign(1, KDT_INTEGER_TYPES | KDT_BOOL);
  integral.output = KDT_INTEGER_TYPES | KDT_BOOL;
  integral.sameInputTypes = true;
  integral.compute = KernelComputeType::INTEGRAL;
  integral.bodyDescribes = true;
  return integral;
}

LongType productOf(const std::vector<LongType>& shape) {
  LongType product = 1;
  for (LongType extent : shape) product *= extent;
  return product;
}

// The destination's flat C-order position: both 32-bit halves of POSITION_WORD joined at INT64.
Expr flatPosition(ExprGraph& g) {
  const auto index = [&g](Expr node) {
    g.setNodePolicy(node, DataType::INT64, false);
    return node;
  };
  const Expr low = index(g.positionWord(0));
  const Expr high = index(g.positionWord(1));
  return index(g.binary(ExprOp::BIT_OR, low, index(g.binary(ExprOp::SHL, high, index(g.c(32.0))))));
}

// A {2, 3, 3} batch of symmetric positive-definite matrices, row-major, batch 0 first: every leading minor is
// positive (4, 11, 18 and 2, 3, 4), so a Cholesky factor, a real principal square root and real eigenvalues exist.
// A generic sample (an arithmetic ramp) is singular, which none of these is defined on.
const std::vector<double> kSpdBatchSample = {4, 1, 0, 1, 3, 1, 0, 1, 2,
                                             2, 1, 0, 1, 2, 1, 0, 1, 2};
// Batch 0 of kSpdBatchSample alone, a [3, 3] matrix.
const std::vector<double> kSpdMatrixSample = {4, 1, 0, 1, 3, 1, 0, 1, 2};
// A full-column-rank tall [4, 3] matrix (its leading 3 x 3 block has determinant 19), so A^T A is positive definite
// and both lstsq paths (Cholesky normal equations, QR) are defined.
const std::vector<double> kFullRankTallSample = {2, 0, 1, 0, 3, 1, 1, 1, 4, 1, 0, 0};

}  // namespace

bool registerLARows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;
#if NOT_EXCLUDED(OP_diag)
  // diag (diag.cpp:33-62): input of rank <= 3 (a REQUIRE, :38), output zero-filled (:41) and then, with N the input's
  // length, output element i * (N + 1) set to input element i (helpers/cpu/diag.cpp:34-38, both logical indices).
  // The shape function (ShapeUtils::evalDiagShapeInfo) gives [N, N] for a scalar or vector input and the input's
  // shape twice otherwise: in every case N^2 elements, the output's flat position q = r * N + c, so the output is
  // input element r where r == c and the +0 fill elsewhere. N is the input's element count (INPUT_EXTENT's numel
  // selector), restated per call; r < N always, so the gather never leaves the input.
  require(KernelSpecBuilder("diag")
              .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
              .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .signature(floatMoveSignature())
              .signature(integralMoveSignature())
              .alignments({KernelOperandAlignment::GATHERED_FLAT})
              .operandReads({KernelOperandRead{KernelOperandReadMode::LOGICAL_STREAM}})
              // diag.cpp:38: rank <= 3; evalDiagShapeInfo: N^2 output elements.
              .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                if (call.inputShapes.empty()) return "diag: the input (input 0) is not wired";
                const std::vector<LongType>& x = call.inputShapes[0];
                if (x.size() > 3) return "diag: the input must have rank <= 3, got " + std::to_string(x.size());
                const LongType n = productOf(x);
                if (productOf(call.outputShape) != n * n)
                  return "diag: the output does not hold the square of the input's length";
                return "";
              })
              .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 3}})
              // ADR-0194: a vector input, evalDiagShapeInfo's [N, N] branch.
              .alternativeSampleInputShapes(std::vector<std::vector<int64_t>>{{4}})
              .notes("diag: output flat position q = r * N + c (N the input's length) holds input element r when "
                     "r == c and +0 elsewhere")
              .body([](ExprGraph& g) {
                const auto index = [&g](Expr node) {
                  g.setNodePolicy(node, DataType::INT64, false);
                  return node;
                };
                const Expr q = flatPosition(g);
                const Expr n = index(g.inputNumel(0));
                const Expr r = index(g.binary(ExprOp::DIV, q, n));
                const Expr c = index(g.binary(ExprOp::SUB, q, index(g.binary(ExprOp::MUL, r, n))));
                const Expr onDiag = index(g.binary(ExprOp::CMP_EQ, r, c));
                return select(onDiag, g.inputGather(0, {r}), g.c(0.0));
              })
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_diag_part)
  // diag_part (diagPart.cpp:32-90): input of rank 2, 4 or 6 with every extent equal (REQUIREs, :39-46 and :67-74),
  // output the input's leading half (:78-83). helpers/cpu/diag.cpp:48-58 copies input element j * (N + 1) to output
  // element j, N the output's length (both logical indices). Every extent being one d, N = d^(rank / 2), chosen from
  // the input's rank (INPUT_EXTENT's rank selector) among the three ranks native admits; the extent rule declines any
  // other call, which native rejects as well.
  require(KernelSpecBuilder("diag_part")
              .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
              .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .signature(floatMoveSignature())
              .signature(integralMoveSignature())
              .alignments({KernelOperandAlignment::GATHERED_FLAT})
              .operandReads({KernelOperandRead{KernelOperandReadMode::LOGICAL_STREAM}})
              .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                if (call.inputShapes.empty()) return "diag_part: the input (input 0) is not wired";
                const std::vector<LongType>& x = call.inputShapes[0];
                if (x.size() != 2 && x.size() != 4 && x.size() != 6)
                  return "diag_part: the input must have rank 2, 4 or 6, got " + std::to_string(x.size());
                for (size_t axis = 1; axis < x.size(); ++axis)
                  if (x[axis] != x[0]) return "diag_part: every extent of the input must be equal";
                const std::vector<LongType> expected(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(x.size() / 2));
                if (call.outputShape != expected) return "diag_part: the output's shape is not the input's leading half";
                return "";
              })
              .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 3}})
              // ADR-0194: the rank-4 form, N = d^2.
              .alternativeSampleInputShapes(std::vector<std::vector<int64_t>>{{2, 2, 2, 2}})
              .notes("diag_part: output element j is input element j * (N + 1), N = d^(rank / 2) the output's length")
              .body([](ExprGraph& g) {
                const auto index = [&g](Expr node) {
                  g.setNodePolicy(node, DataType::INT64, false);
                  return node;
                };
                const Expr j = flatPosition(g);
                const Expr d = index(g.inputExtent(0, -1));
                const Expr rank = index(g.inputRank(0));
                const Expr d2 = index(g.binary(ExprOp::MUL, d, d));
                const Expr d3 = index(g.binary(ExprOp::MUL, d2, d));
                const Expr isRank2 = index(g.binary(ExprOp::CMP_EQ, rank, index(g.c(2.0))));
                const Expr isRank4 = index(g.binary(ExprOp::CMP_EQ, rank, index(g.c(4.0))));
                const Expr n = index(select(isRank2, d, index(select(isRank4, d2, d3))));
                const Expr stride = index(g.binary(ExprOp::ADD, n, index(g.c(1.0))));
                return g.inputGather(0, {index(g.binary(ExprOp::MUL, j, stride))});
              })
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_tensormmul)
  // tensormmul_bp (generic/blas/tensormmul.cpp:293-445, guarded by OP_tensormmul): [A, B, C, dC] -> [dA, dB], each
  // gradient shaped and typed like its input. DECLARE_TYPES: FLOAT32 / DOUBLE / HALF / BFLOAT16 (KDT_FLOAT_TYPES); the
  // descriptor states OP_TRAIT_MATMUL, so the row is a MATMUL-category row whose program is its graph,
  // kTensormmulBpGraph (impl/RowGraph.cpp): native's own transpose folds and two GEMMs for the canonical call
  // (A's axis 1 with B's axis 0, no transposes, a full dC); every other call is declined by the graph's extent rule
  // and runs as native. The iArgs [numAxesA, axesA..., numAxesB, axesB...] are required by native (:330), so the
  // row's defaults state the canonical contraction.
  {
    extern const RowGraph kTensormmulBpGraph;
    extern const RowGraph kTensormmulBpScalarDcGraph;
    require(KernelSpecBuilder("tensormmul_bp")
                .category(KernelCategory::MATMUL)
                .traits(kernelCategoryTrait(KernelCategory::MATMUL))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(4)
                .iArgDefault("axe0_size", 0, 1)
                .iArgDefault("axis0_0", 1, 1)
                .iArgDefault("axe1_size", 2, 1)
                .iArgDefault("axis1_0", 3, 0)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 4}, {4, 5}, {3, 5}, {3, 5}})
                .composite(&kTensormmulBpGraph)
                .compositeAlternatives({&kTensormmulBpScalarDcGraph})
                .notes("tensormmul_bp: dA = dC x B^T and dB = A^T x dC through native's transpose folds "
                       "(kTensormmulBpGraph); full or broadcastable scalar dC")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_batched_gemm)
  // batched_gemm_bp (batched_gemm.cpp:212-331): inputs alpha, beta and three equally long lists of A, B and dLdC
  // (:221-224); iArgs transA, transB (both required, 0/1, :214-217); outputs dLdAlpha, dLdBeta and the A / B
  // gradients, each shaped like its input (:313-324). DECLARE_TYPES: ALL_FLOATS in and out (:326-331). Sample one
  // batch entry, A [3, 4], B [4, 5], dLdC [3, 5], alpha 1.5 (so the fused scale is observable) and beta 0; the
  // alternative call transposes both, A [4, 3] and B [5, 4] (M 3, K 4, N 5).
  {
    extern const RowGraph kBatchedGemmBpGraph;
    extern const RowGraph kBatchedGemmBpTransAGraph;
    extern const RowGraph kBatchedGemmBpTransBGraph;
    extern const RowGraph kBatchedGemmBpTransABGraph;
    extern const RowGraph kBatchedGemmBpB2ScalarGraph;
    extern const RowGraph kBatchedGemmBpB2ScalarTransAGraph;
    extern const RowGraph kBatchedGemmBpB2ScalarTransBGraph;
    extern const RowGraph kBatchedGemmBpB2ScalarTransABGraph;
    extern const RowGraph kBatchedGemmBpB2VecGraph;
    extern const RowGraph kBatchedGemmBpB2VecTransAGraph;
    extern const RowGraph kBatchedGemmBpB2VecTransBGraph;
    extern const RowGraph kBatchedGemmBpB2VecTransABGraph;
    require(KernelSpecBuilder("batched_gemm_bp")
                .category(KernelCategory::MATMUL)
                .traits(kernelCategoryTrait(KernelCategory::MATMUL))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(5)
                .iArgDefault("transA", 0, 0)
                .iArgDefault("transB", 1, 0)
                .sampleInputShapes({{}, {}, {3, 4}, {4, 5}, {3, 5}})
                .sampleInputValues({{1.5}, {0.0}, {}, {}, {}})
                .alternativeSampleCall({{}, {}, {4, 3}, {5, 4}, {3, 5}}, {1, 1})
                .composite(&kBatchedGemmBpGraph)
                .compositeAlternatives(
                    {&kBatchedGemmBpTransAGraph, &kBatchedGemmBpTransBGraph, &kBatchedGemmBpTransABGraph,
                     &kBatchedGemmBpB2ScalarGraph, &kBatchedGemmBpB2ScalarTransAGraph,
                     &kBatchedGemmBpB2ScalarTransBGraph, &kBatchedGemmBpB2ScalarTransABGraph,
                     &kBatchedGemmBpB2VecGraph, &kBatchedGemmBpB2VecTransAGraph, &kBatchedGemmBpB2VecTransBGraph,
                     &kBatchedGemmBpB2VecTransABGraph})
                .notes("batched_gemm_bp: dLdA / dLdB are GEMMs fused with the run-time alpha (ADR-0204 (f)), dLdAlpha = "
                       "sum(op(A) op(B) * dLdC) in native's order, dLdBeta = 0; one batch entry, rank-0 alpha / beta")
                .registerSpec(&rowErr));
  }
#endif

  // Body-less rows (see the note at the top): no program, so native runs each.

#if NOT_EXCLUDED(OP_segment_gemm)
  // segment_gemm (segment_gemm_ops.cpp:33-133): input [T, inDim], weights [E, inDim, outDim], segmentOffsets and
  // segmentSizes [E] of INT64 / INT32 (:130-131); output [T, outDim], ALL_FLOATS. Sample five tokens of inDim 3 over
  // two experts of outDim 4, segments [0, 2) and [2, 5): every token covered once.
  {
    extern const RowGraph kSegmentGemmGraph;
    require(KernelSpecBuilder("segment_gemm")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(4)
                .sampleInputShapes({{5, 3}, {2, 3, 4}})
                .literalIntInput(2, {0, 2}, DataType::INT64, {2})
                .literalIntInput(3, {2, 3}, DataType::INT64, {2})
                .composite(&kSegmentGemmGraph)
                .notes("segment_gemm: LOOP RowGraph over numExperts with overflow-safe first-expert-wins segment "
                       "ownership and AccT compute")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_eig)
  // eig (eig.cpp:30-57): a square rank-2 input, ALL_FLOATS same mode; outputs eigenvalues [n, 2] and eigenvectors
  // [n, n, 2] as (real, imaginary) pairs. Sample the symmetric positive-definite [3, 3] (real, distinct eigenvalues).
  require(KernelSpecBuilder("eig")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(1)
              .sampleInputShapes({{3, 3}})
              .sampleInputValues({kSpdMatrixSample})
              .linalgProgram(LinalgOpKind::EIG)
              .notes("general real eigendecomposition into (re, im) pairs via real Schur form (Hessenberg + Francis QR)")
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_logdet)
  // logdet (matrix_determinant.cpp:129-175): input rank >= 2 with square last two axes; input ANY (value input 0),
  // output ALL_FLOATS (pickOutputDataType). Sample the {2, 3, 3} positive-definite batch (Cholesky is defined).
  require(KernelSpecBuilder("logdet")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .sampleInputShapes({{2, 3, 3}})
              .sampleInputValues({kSpdBatchSample})
              .linalgProgram(LinalgOpKind::LOGDET_CHOLESKY)
              .notes("sum(log(diag(L)^2)) of each matrix's Cholesky factor L: the LINALG program over the shared "
                     "Cholesky factorization")
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_lstsq)
  // lstsq and solve_ls (lstsq.cpp:34-144, both under OP_lstsq): a [.., m, n] and b [.., m, k], rank >= 2, a's and
  // b's row counts equal; output [.., n, k]; ALL_FLOATS in and out. bArg 0 fast (default true) and tArg 0 l2
  // (default 0) are optional. Sample a full-column-rank tall a [4, 3] and b [4, 2].
  require(KernelSpecBuilder("lstsq")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(2)
              .sampleInputShapes({{4, 3}, {4, 2}})
              .sampleInputValues({kFullRankTallSample, {}})
              .linalgProgram(LinalgOpKind::LSTSQ)
              .notes("least squares through Cholesky of A^T A + l2 I (fast, default) or QR: the LINALG program over "
                     "the shared Cholesky / QR factorizations and the triangular solve's accumulator")
              .registerSpec(&rowErr));
  require(KernelSpecBuilder("solve_ls")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(2)
              .sampleInputShapes({{4, 3}, {4, 2}})
              .sampleInputValues({kFullRankTallSample, {}})
              .linalgProgram(LinalgOpKind::LSTSQ)
              .notes("lstsq's equation and program (solve_ls keeps an empty output non-empty-shaped)")
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_sqrtm)
  // sqrtm (sqrtm.cpp:31-55): input rank > 1 with square last two axes; input ANY (value input 0), output ALL_FLOATS.
  // Sample the {2, 3, 3} positive-definite batch (a real principal square root exists).
  require(KernelSpecBuilder("sqrtm")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .sampleInputShapes({{2, 3, 3}})
              .sampleInputValues({kSpdBatchSample})
              .linalgProgram(LinalgOpKind::SQRTM)
              .notes("principal real matrix square root via real Schur form and Bjorck-Hammarling recurrence")
              .registerSpec(&rowErr));
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
