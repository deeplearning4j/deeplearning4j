/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_LINALG_TEMPLATES_H
#define LIBND4J_KERNELSPEC_LINALG_TEMPLATES_H
#include <graph/kernelspec/LinalgContract.h>
#include <graph/kernelspec/LinearSolveTemplates.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

// The dense factorization ops' central programs, written once over a carried Region (CarriedStageHooks.h's
// CarriedRegion; the Region concept is documented in ScanTemplates.h and LinearSolveTemplates.h). The ops are
// cholesky, qr, lu, solve, matrix_determinant and log_matrix_determinant; their native algorithms are
// helpers/cpu/lup.cpp (lup_ 145-221, argmaxCol 229-251, processColumns 253-275, luNN_ 313-361, determinant_ 399-456,
// logAbsDeterminant_ 462-498, cholesky_ 702-757), helpers/cpu/qr.cpp (qrSingle 33-105) and helpers/cpu/solve.cpp
// (solveFunctor_ 74-141).
//
// One invocation owns one matrix of the batch: the matrices are independent, the steps of one factorization are not.
// The working matrix lives in the invocation's slice of plan scratch, in the compute type, and is read and written at
// addresses the program computes (the row a pivot search chose): the store at a computed index of ADR-0184
// ("Building blocks"), stated by a streamed lane through its indexed scratch (LaneComputedScratch.h) and the exact
// Value-to-Index bridge. A whole-tensor lane holds no per-invocation scratch; the program-primitive table declines
// the WHOLE presentation of the kind.
//
// Arithmetic. Native lu / qr / the determinants / solve compute in T: every T operation rounds to T, and the build
// forbids contraction (-ffp-contract=off), so a multiply and the add or subtract that consumes it are two roundings. A
// program node of those kinds is therefore `storageRound(op)` per T operation, every node noContraction. HALF /
// BFLOAT16 compute in FLOAT32 (the contract's work type) and round to the storage type after each operation exactly as
// float16 / bfloat16's operators do (a float operation, then one conversion); FLOAT32 and DOUBLE are their own work
// type, where storageRound is the identity. The sums that native accumulates in AggregateType<T>
// (log_matrix_determinant's logAbsDet, the two triangular solves of solve) stay unrounded in the work type.
// cholesky factorizes wholly in the work type (helpers/cpu/lup.cpp cholesky_'s W = AggregateType<T>, the policy
// helpers/cuda/lup.cu cholesky_ applies through potrf in FLOAT32; ADR-0154): no step rounds, the store narrows once.
//
// Pivot search (lup.cpp:167-175, argmaxCol 240-248). A column's pivot is the first row, scanning downward from the
// diagonal, whose magnitude is STRICTLY larger than every earlier one's, starting from zero: a tie keeps the lowest
// row, a NaN never wins (`abs(x) > best` is false for it) and a column of zeros and NaNs has no pivot. The search
// carries (best magnitude, best row, the scanned row as a number) through a LOOP; the best row is a compute-type value
// (exact for orders below 2^24 on FLOAT32, 2^53 on DOUBLE; linalgReason declines a larger order) that becomes an
// Index once per column (CarriedRegion::indexOfValue). A pivot is USED when its magnitude exceeds the gate: the
// determinants test `> DataTypeUtils::min<T>()` (lup_ 177, determinant_ 427), lu and solve any non-zero magnitude
// (luNN_ 336). An unusable column swaps nothing and eliminates nothing (its row choice is the diagonal row and the
// update selects the value it read), the LAPACK getrf rule the contract names SINGULAR_CONTINUES.
//
// Row swaps exchange whole rows, every column (swapRows, lup.cpp:35-65); elimination scales the column below the
// pivot by 1 / pivot and subtracts the rank-one update from the trailing block (processColumns 253-275, lup_
// 182-187). Both are loops with static trip counts: the column loop is unrolled when the program is emitted and its
// row and column loops are LOOPs, so the emitted size is linear in n.
//
// Scratch layout per invocation (elements of the work type, LinalgGeometry::sliceElements):
//   cholesky / determinants    L or W              [n * n]
//   lu                         W, permutation      [n * n + n]
//   solve                      W, permutation, forward and backward column staging  [n * n + 3 * n]
//   qr                         work, Q             [m * n + m * k]
//   logdet                     L                   [n * n]
//   lstsq (fast)               A^T A then L in place, one A^T b column, forward and backward column staging
//                                                  [n * n + 3 * n]
//   lstsq (QR)                 work, Q, R, one Q^T b column, backward column staging  [m * n + m * k + n * n + 2 * n]
//   matrix_inverse             W, permutation, inv(U), inv(L), inv(U) * inv(L)        [4 * n * n + n]
// The permutation is held as row numbers in the work type and narrowed to the output's index type at the store.
//
// logdet (helpers/cpu/lup.cpp logdetFunctor_) is cholesky_ followed by the sum, in the work type, of sd_log(d * d)
// over the factor's diagonal as the T values cholesky_ stored. lstsq (helpers/cpu/lstsq.cpp
// leastSquaresSolveFunctor_) is a composition of T arrays: A^T A and A^T b (or Q^T b) are products whose every
// element is the zero-seeded ascending K fold in T, the L2 term is added to the diagonal as a T, cholesky_ factors in
// place, and the two triangular solves (one against the adjoint) are the triangular solve's accumulator. Its products
// are native's GEMM wherever a native kernel exists, so carried::linalgReason admits the program on a descriptor
// artifact only (ArtifactKind.h), where the program is the op.
//
// matrix_inverse (helpers/cpu/lup.cpp inverse_) is lup_ (the determinants' pivot gate, the permutation as a matrix),
// the singularity rule (LinalgContract.h linalgFactorsSingular: a matrix with a pivot of magnitude at most
// DataTypeUtils::min_positive<T>() is all NaN), the two triangular inverses (_invertUpperMatrix of U,
// invertLowerMatrix_ of the unit-diagonal L: every T operation rounds to T, and a triangle NDArray::isIdentityMatrix
// accepts -- every element within 1e-5f of the identity's, a NaN included -- inverts to the exact identity), and the
// products inv(U) * inv(L) and that times P. The products are native's GEMM wherever a native kernel exists, so, as
// for lstsq, the program is admitted on a descriptor artifact only; each product element is the zero-seeded ascending
// K fold in T, P's zero terms included.
namespace sd { namespace kernelspec {

// ── geometry ────────────────────────────────────────────────────────────────

// The static geometry of one LINALG dispatch, from the contract and the operand shapes.
struct LinalgGeometry {
  LinalgOpKind op = LinalgOpKind::NONE;
  DataType storage = DataType::UNKNOWN;  // the operands' element type
  std::vector<LongType> batchShape;      // the matrix operand's leading axes
  LongType m = 0, n = 0, k = 0;          // rows, columns and min(rows, columns) of one matrix
  LongType nrhs = 0;                     // solve / lstsq: the right-hand side's columns
  bool adjoint = false;                  // solve: the factored matrix is A^T
  bool fast = true;                      // lstsq: the normal equations through Cholesky, else QR
  double l2 = 0.0;                       // lstsq: the term added to the normal matrix's diagonal
  bool computeUV = true;                 // svd: compute U and V outputs
  bool fullMatrices = false;             // svd: compute square m x m U and n x n V
  LongType uCols = 0, vCols = 0;         // svd: output U and V column counts

  LongType batches() const {
    LongType count = 1;
    for (LongType extent : batchShape) count *= extent;
    return count;
  }
  // One invocation per matrix of the batch.
  LongType invocations() const { return batches(); }

  LongType svdLongCols() const {
    const LongType r = m >= n ? m : n;
    const LongType c = m < n ? m : n;
    if (m < n) return vCols > 0 ? vCols : (fullMatrices ? n : c);
    return uCols > 0 ? uCols : (fullMatrices ? m : c);
  }
  bool svdParallelQApply() const {
    const LongType r = m >= n ? m : n;
    const LongType c = m < n ? m : n;
    return op == LinalgOpKind::SVD && computeUV && r > c;
  }

  // The elements of one invocation's scratch slice, in the work type.
  LongType sliceElements() const {
    switch (op) {
      case LinalgOpKind::CHOLESKY:
      case LinalgOpKind::LOGDET_CHOLESKY:
      case LinalgOpKind::DETERMINANT:
      case LinalgOpKind::LOG_ABS_DETERMINANT:
        return n * n;
      case LinalgOpKind::LU:
        return n * n + n;
      case LinalgOpKind::SOLVE:
        return n * n + 3 * n;
      case LinalgOpKind::QR:
        return m * n + m * k;
      case LinalgOpKind::LSTSQ:
        return fast ? n * n + 3 * n : m * n + m * k + n * n + 2 * n;
      case LinalgOpKind::INVERSE:
        return 4 * n * n + n;
      case LinalgOpKind::SVD: {
        const LongType r = m >= n ? m : n;
        const LongType c = m < n ? m : n;
        if (r > c) {
          const LongType cols = computeUV ? svdLongCols() : 1;
          return c * r + 2 * c * c + 2 * c + cols * r + 1;
        }
        return 2 * c * c + 2 * c + 1;
      }
      case LinalgOpKind::EIG:
        return 2 * n * n + 3 * n;
      case LinalgOpKind::SQRTM:
        return 3 * n * n + n + 20;
      default:
        return 0;
    }
  }
  LongType scratchElements() const { return invocations() * sliceElements(); }
};

// Whether a step of the kind's factorization rounds to T. cholesky_ factors wholly in the work type (see "Arithmetic"
// above), and so do the two programs that run it: logdet, and lstsq's fast path. lstsq's QR path is qr's arithmetic.
inline bool linalgStepsRoundToStorage(const LinalgGeometry& s) {
  if (s.op == LinalgOpKind::CHOLESKY || s.op == LinalgOpKind::LOGDET_CHOLESKY || s.op == LinalgOpKind::SVD ||
      s.op == LinalgOpKind::EIG || s.op == LinalgOpKind::SQRTM)
    return false;
  if (s.op == LinalgOpKind::LSTSQ) return !s.fast;
  return true;
}

// The magnitude a pivot must exceed to be used. The determinants gate on DataTypeUtils::min<T>() (the smallest
// positive normal value of T: DataTypeUtils.h holds FLT_MIN, 6.1035e-05 in HALF which is 2^-14, bfloat16's bit pattern
// 0x0080 which is 2^-126, and 2.2250738585072014e-308), and so does matrix_inverse, which factorizes through the
// same lup_; lu and solve use any magnitude above zero.
inline double linalgPivotGate(LinalgOpKind op, DataType storage) {
  if (op != LinalgOpKind::DETERMINANT && op != LinalgOpKind::LOG_ABS_DETERMINANT && op != LinalgOpKind::INVERSE)
    return 0.0;
  switch (storage) {
    case DataType::DOUBLE:
      return std::numeric_limits<double>::min();
    case DataType::HALF:
      return std::ldexp(1.0, -14);
    default:
      return static_cast<double>(std::numeric_limits<float>::min());
  }
}

// The magnitude at or below which a pivot makes matrix_inverse's matrix singular (LinalgContract.h
// linalgPivotSingular): DataTypeUtils::min_positive<T>() -- FLT_MIN, 2^-14 in HALF, bfloat16's smallest subnormal
// (bit pattern 0x0001, 2^-133) and 2.2250738585072014e-308.
inline double linalgSingularBound(DataType storage) {
  switch (storage) {
    case DataType::DOUBLE:
      return std::numeric_limits<double>::min();
    case DataType::HALF:
      return std::ldexp(1.0, -14);
    case DataType::BFLOAT16:
      return std::ldexp(1.0, -133);
    default:
      return static_cast<double>(std::numeric_limits<float>::min());
  }
}

// NDArray::isIdentityMatrix's tolerance (NDArray.hXX: `const double eps = 1e-5f`), exact in FLOAT32 and DOUBLE.
inline double linalgIdentityTolerance() { return static_cast<double>(1e-5f); }

// ── expression graphs ───────────────────────────────────────────────────────

// `graph` with every node a separately materialized boundary (no multiply-add contraction), the native build's
// arithmetic (-ffp-contract=off).
inline ExprGraph linalgUnfused(ExprGraph graph) {
  for (size_t i = 0; i < graph.nodes().size(); ++i)
    graph.setNodePolicy(Expr(&graph, static_cast<int32_t>(i)), DataType::UNKNOWN, true);
  return graph;
}

// Every graph the programs apply. A flag is a work-type value, 1 or 0; a graph that tests one reads `flag > 0`.
// INPUT counts are in the comments.
struct LinalgGraphs {
  ExprGraph mac;                // 3: acc, a, b            -> acc + a * b, each operation rounded as the kind's steps
  ExprGraph maskedMac;          // 5: acc, a, b, k, bound  -> the same where k < bound, else acc
  ExprGraph subDiv;             // 3: a, s, d              -> (a - s) / d, rounded as the kind's steps
  ExprGraph sub;                // 2: a, b                 -> a - b, rounded as the kind's steps
  ExprGraph sqrtRound;          // 1: a                    -> sqrt(a), rounded as the kind's steps
  ExprGraph mulRound;           // 2: a, b                 -> a * b, rounded to T
  ExprGraph flagAllPositive;    // 2: flag, v              -> flag while v > 0, else 0
  ExprGraph nanUnlessPositive;  // 2: flag, v              -> v while flag, else a quiet NaN
  ExprGraph pivotBest;          // 2: v, best              -> the larger magnitude (strictly larger wins)
  ExprGraph pivotRow;           // 4: v, best, row, pivot  -> row where |v| > best, else pivot
  ExprGraph counterNext;        // 1: c                    -> c + 1
  ExprGraph pivotFlag;          // 1: best                 -> 1 where best exceeds the pivot gate
  ExprGraph effectiveRow;       // 3: flag, pivot, own     -> pivot while flag, else the diagonal row
  ExprGraph signFlip;           // 3: sign, pivot, own     -> -sign where the rows differ
  ExprGraph scale;              // 3: flag, w, pivot       -> w / pivot while flag, else w
  ExprGraph update;             // 4: flag, w, l, p        -> w - l * p while flag, else w
  ExprGraph signApply;          // 2: v, sign              -> v * sign
  ExprGraph logTerm;            // 3: acc, stopped, u      -> acc + log|u|; -inf at u == 0; frozen once stopped
  ExprGraph logStop;            // 2: stopped, u           -> 1 once a zero pivot was seen
  ExprGraph smallFlag;          // 1: norm                 -> 1 where norm < T(1e-10)
  ExprGraph qColumn;            // 3: small, w, norm       -> w / norm, 0 for a dependent column
  ExprGraph zeroIfSmall;        // 2: small, v             -> 0 for a dependent column, else v
  ExprGraph qrUpdate;           // 4: small, w, dot, q     -> w - dot * q, w for a dependent column
  ExprGraph permTerm;           // 4: acc, perm, k, b      -> acc + P(row, k) * b, P the permutation matrix
  ExprGraph step;               // 3: sum, a, x            -> sum - a * x (a triangular solve's step)
  ExprGraph divide;             // 2: sum, d               -> sum / d, rounded to T
  ExprGraph roundStore;         // 1: v                    -> v rounded to T (a T array's store)
  ExprGraph logSquareTerm;      // 2: acc, d               -> acc + sd_log(d * d), unrounded in the work type
  ExprGraph macRound;           // 3: acc, a, b            -> acc + a * b, each operation rounded to T
  ExprGraph regularize;         // 1: v                    -> v + T(l2), rounded to T
  ExprGraph singularNext;       // 2: flag, u              -> 1 where |u| is at most the singular bound, else flag
  ExprGraph identityNext;       // 3: flag, v, e           -> 0 where |v - e| exceeds isIdentityMatrix's tolerance, else flag
  ExprGraph identityEntry;      // 4: flag, c, r, v        -> the identity's entry (1 where c == r, else 0) while flag, else v
  ExprGraph triangleStep;       // 6: w, a, b, d, lo, hi   -> w - a * b / d where lo <= hi, else w; each operation rounded to T
  ExprGraph permEntry;          // 2: perm, column         -> P's entry: 1 where the row's permutation number is the column
  ExprGraph nanIfSingular;      // 2: flag, v              -> a quiet NaN while flag, else v
  // Universal work-type scalar arithmetic graphs for iterative factorizations (SVD, EIG, SQRTM).
  ExprGraph addRaw;             // 2: a, b                 -> a + b
  ExprGraph subRaw;             // 2: a, b                 -> a - b
  ExprGraph mulRaw;             // 2: a, b                 -> a * b
  ExprGraph divRaw;             // 2: a, b                 -> a / b
  ExprGraph negVal;             // 1: a                    -> -a
  ExprGraph absVal;             // 1: a                    -> |a|
  ExprGraph sqrtVal;            // 1: a                    -> sqrt(a)
  ExprGraph selVal;             // 3: flag, a, b           -> a where flag > 0, else b
  ExprGraph ltFlag;             // 2: a, b                 -> 1 where a < b, else 0
  ExprGraph leFlag;             // 2: a, b                 -> 1 where a <= b, else 0
  ExprGraph eqFlag;             // 2: a, b                 -> 1 where a == b, else 0
  ExprGraph neFlag;             // 2: a, b                 -> 1 where a != b, else 0
  ExprGraph maxVal;             // 2: a, b                 -> max(a, b)
  ExprGraph flagToBool;         // 1: flag                 -> BOOL (flag > 0) for PER_LANE WHEN
};

inline LinalgGraphs linalgGraphsOf(const LinalgGeometry& s) {
  LinalgGraphs graphs;
  const double gate = linalgPivotGate(s.op, s.storage);
  const double infinity = std::numeric_limits<double>::infinity();
  // A step of the kind's arithmetic: rounded to T where native computes in T, left in the work type where native
  // computes in AggregateType<T> (cholesky; see "Arithmetic" above). A graph set serves one kind, so the graphs
  // cholesky shares with qr (mac, sqrtRound) round for qr and not for cholesky.
  const bool stepsRoundToStorage = linalgStepsRoundToStorage(s);
  const auto step = [stepsRoundToStorage](Expr value) { return stepsRoundToStorage ? storageRound(value) : value; };
  graphs.mac = linalgUnfused(exprGraphOf([step](ExprGraph& g) {
    return step(g.input(0) + step(g.input(1) * g.input(2)));
  }));
  graphs.maskedMac = linalgUnfused(exprGraphOf([step](ExprGraph& g) {
    return select(g.input(3) < g.input(4), step(g.input(0) + step(g.input(1) * g.input(2))), g.input(0));
  }));
  graphs.subDiv = linalgUnfused(exprGraphOf([step](ExprGraph& g) {
    return step(step(g.input(0) - g.input(1)) / g.input(2));
  }));
  graphs.sub = linalgUnfused(exprGraphOf([step](ExprGraph& g) { return step(g.input(0) - g.input(1)); }));
  graphs.sqrtRound = linalgUnfused(exprGraphOf([step](ExprGraph& g) { return step(sqrt(g.input(0))); }));
  graphs.mulRound = linalgUnfused(exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0) * g.input(1)); }));
  graphs.flagAllPositive = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(1) > 0.0, g.input(0), g.c(0.0));
  }));
  graphs.nanUnlessPositive = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, g.input(1), abs(g.c(0.0) / g.c(0.0)));
  }));
  graphs.pivotBest = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(abs(g.input(0)) > g.input(1), abs(g.input(0)), g.input(1));
  }));
  graphs.pivotRow = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(abs(g.input(0)) > g.input(1), g.input(2), g.input(3));
  }));
  graphs.counterNext = linalgUnfused(exprGraphOf([](ExprGraph& g) { return g.input(0) + 1.0; }));
  graphs.pivotFlag = linalgUnfused(exprGraphOf([gate](ExprGraph& g) {
    return select(g.input(0) > gate, g.c(1.0), g.c(0.0));
  }));
  graphs.effectiveRow = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, g.input(1), g.input(2));
  }));
  graphs.signFlip = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(ne(g.input(1), g.input(2)), -g.input(0), g.input(0));
  }));
  graphs.scale = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, storageRound(g.input(1) / g.input(2)), g.input(1));
  }));
  graphs.update = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, storageRound(g.input(1) - storageRound(g.input(2) * g.input(3))), g.input(1));
  }));
  graphs.signApply = linalgUnfused(exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1); }));
  graphs.logTerm = linalgUnfused(exprGraphOf([infinity](ExprGraph& g) {
    return select(g.input(1) > 0.0, g.input(0),
                  select(eq(g.input(2), g.c(0.0)), g.c(-infinity), g.input(0) + log(abs(g.input(2)))));
  }));
  graphs.logStop = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(eq(g.input(1), g.c(0.0)), g.c(1.0), g.input(0));
  }));
  graphs.smallFlag = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) < storageRound(g.c(1e-10)), g.c(1.0), g.c(0.0));
  }));
  graphs.qColumn = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, g.c(0.0), storageRound(g.input(1) / g.input(2)));
  }));
  graphs.zeroIfSmall = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, g.c(0.0), g.input(1));
  }));
  graphs.qrUpdate = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, g.input(1),
                  storageRound(g.input(1) - storageRound(g.input(2) * g.input(3))));
  }));
  graphs.permTerm = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return g.input(0) + select(eq(g.input(1), g.input(2)), g.c(1.0), g.c(0.0)) * g.input(3);
  }));
  graphs.step = triangularSolveStepGraph();
  graphs.divide = triangularSolveDivideGraph();
  graphs.roundStore = linalgUnfused(exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0)); }));
  // sd_log<AccT, AccT>: p_log substitutes SD_EPSILON, as the work type's value, for a zero argument.
  graphs.logSquareTerm = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    const Expr square = g.input(1) * g.input(1);
    return g.input(0) + log(select(eq(square, g.c(0.0)), g.c(static_cast<double>(SD_EPSILON)), square));
  }));
  graphs.macRound = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return storageRound(g.input(0) + storageRound(g.input(1) * g.input(2)));
  }));
  const double l2 = s.l2;
  graphs.regularize = linalgUnfused(exprGraphOf([l2](ExprGraph& g) {
    return storageRound(g.input(0) + storageRound(g.c(l2)));
  }));
  // matrix_inverse. A NaN pivot is not singular (`abs(x) <= bound` is false for it) and a NaN element does not break an
  // identity (`abs(x - e) > eps` is false for it), as in native's comparisons.
  const double singularBound = linalgSingularBound(s.storage);
  graphs.singularNext = linalgUnfused(exprGraphOf([singularBound](ExprGraph& g) {
    return select(abs(g.input(1)) <= singularBound, g.c(1.0), g.input(0));
  }));
  const double tolerance = linalgIdentityTolerance();
  graphs.identityNext = linalgUnfused(exprGraphOf([tolerance](ExprGraph& g) {
    return select(abs(g.input(1) - g.input(2)) > tolerance, g.c(0.0), g.input(0));
  }));
  graphs.identityEntry = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, select(eq(g.input(1), g.input(2)), g.c(1.0), g.c(0.0)), g.input(3));
  }));
  graphs.triangleStep = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    const Expr term = storageRound(storageRound(g.input(1) * g.input(2)) / g.input(3));
    return select(g.input(4) <= g.input(5), storageRound(g.input(0) - term), g.input(0));
  }));
  graphs.permEntry = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(eq(g.input(0), g.input(1)), g.c(1.0), g.c(0.0));
  }));
  graphs.nanIfSingular = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, abs(g.c(0.0) / g.c(0.0)), g.input(1));
  }));
  graphs.addRaw = linalgUnfused(exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); }));
  graphs.subRaw = linalgUnfused(exprGraphOf([](ExprGraph& g) { return g.input(0) - g.input(1); }));
  graphs.mulRaw = linalgUnfused(exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1); }));
  graphs.divRaw = linalgUnfused(exprGraphOf([](ExprGraph& g) { return g.input(0) / g.input(1); }));
  graphs.negVal = linalgUnfused(exprGraphOf([](ExprGraph& g) { return -g.input(0); }));
  graphs.absVal = linalgUnfused(exprGraphOf([](ExprGraph& g) { return abs(g.input(0)); }));
  graphs.sqrtVal = linalgUnfused(exprGraphOf([](ExprGraph& g) { return sqrt(g.input(0)); }));
  graphs.selVal = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > 0.0, g.input(1), g.input(2));
  }));
  graphs.ltFlag = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) < g.input(1), g.c(1.0), g.c(0.0));
  }));
  graphs.leFlag = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) <= g.input(1), g.c(1.0), g.c(0.0));
  }));
  graphs.eqFlag = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(eq(g.input(0), g.input(1)), g.c(1.0), g.c(0.0));
  }));
  graphs.neFlag = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(ne(g.input(0), g.input(1)), g.c(1.0), g.c(0.0));
  }));
  graphs.maxVal = linalgUnfused(exprGraphOf([](ExprGraph& g) {
    return select(g.input(0) > g.input(1), g.input(0), g.input(1));
  }));
  graphs.flagToBool = linalgUnfused(exprGraphOf([](ExprGraph& g) { return g.input(0) > 0.0; }));
  return graphs;
}

// One graph evaluation a program makes, with its INPUT count; admission asks the lane for each of them in the stage's
// types before any is emitted.
struct LinalgGraphUse {
  ExprGraph graph;
  int inputs = 0;
  const char* what = "";
  bool predicate = false;
};

// The graphs the program of `s.op` applies (the emitters below and this list are one statement: a graph an emitter
// applies is listed here, and the other way round).
inline std::vector<LinalgGraphUse> linalgGraphUses(const LinalgGeometry& s, const LinalgGraphs& graphs) {
  std::vector<LinalgGraphUse> uses;
  const auto add = [&](const ExprGraph& graph, int inputs, const char* what, bool predicate = false) {
    uses.push_back(LinalgGraphUse{graph, inputs, what, predicate});
  };
  const auto pivoting = [&]() {
    add(graphs.pivotBest, 2, "pivot magnitude");
    add(graphs.pivotRow, 4, "pivot row");
    add(graphs.counterNext, 1, "row counter");
    add(graphs.pivotFlag, 1, "pivot gate");
    add(graphs.effectiveRow, 3, "pivot row choice");
    add(graphs.scale, 3, "elimination multiplier");
    add(graphs.update, 4, "elimination update");
  };
  const auto choleskyFactorization = [&]() {
    add(graphs.maskedMac, 5, "cholesky row sum");
    add(graphs.mac, 3, "cholesky diagonal sum");
    add(graphs.counterNext, 1, "row counter");
    add(graphs.subDiv, 3, "cholesky entry");
    add(graphs.sub, 2, "cholesky radicand");
    add(graphs.flagAllPositive, 2, "cholesky definiteness");
    add(graphs.sqrtRound, 1, "cholesky diagonal");
    add(graphs.nanUnlessPositive, 2, "cholesky outcome");
  };
  const auto gramSchmidt = [&]() {
    add(graphs.mac, 3, "qr dot product");
    add(graphs.sqrtRound, 1, "qr norm");
    add(graphs.smallFlag, 1, "qr dependent column");
    add(graphs.qColumn, 3, "qr Q column");
    add(graphs.zeroIfSmall, 2, "qr R entry");
    add(graphs.qrUpdate, 4, "qr orthogonalization");
  };
  switch (s.op) {
    case LinalgOpKind::CHOLESKY:
      choleskyFactorization();
      break;
    case LinalgOpKind::LOGDET_CHOLESKY:
      choleskyFactorization();
      add(graphs.roundStore, 1, "logdet factor diagonal");
      add(graphs.logSquareTerm, 2, "logdet term");
      break;
    case LinalgOpKind::QR:
      gramSchmidt();
      break;
    case LinalgOpKind::LSTSQ:
      add(graphs.macRound, 3, "lstsq product");
      if (s.fast) {
        if (s.l2 != 0.0) add(graphs.regularize, 1, "lstsq L2 term");
        choleskyFactorization();
        add(graphs.roundStore, 1, "lstsq factor store");
      } else {
        gramSchmidt();
      }
      add(graphs.step, 3, "substitution step");
      add(graphs.divide, 2, "substitution divide");
      break;
    case LinalgOpKind::DETERMINANT:
      pivoting();
      add(graphs.signFlip, 3, "row exchange parity");
      add(graphs.mulRound, 2, "determinant product");
      add(graphs.signApply, 2, "determinant sign");
      break;
    case LinalgOpKind::LOG_ABS_DETERMINANT:
      pivoting();
      add(graphs.logTerm, 3, "log determinant term");
      add(graphs.logStop, 2, "log determinant zero pivot");
      break;
    case LinalgOpKind::LU:
      pivoting();
      break;
    case LinalgOpKind::INVERSE:
      pivoting();
      add(graphs.singularNext, 2, "inverse singular pivot");
      add(graphs.identityNext, 3, "inverse identity triangle");
      add(graphs.divide, 2, "inverse triangle diagonal");
      add(graphs.triangleStep, 6, "inverse triangle step");
      add(graphs.identityEntry, 4, "inverse identity entry");
      add(graphs.macRound, 3, "inverse product");
      add(graphs.permEntry, 2, "inverse permutation entry");
      add(graphs.nanIfSingular, 2, "inverse singular outcome");
      break;
    case LinalgOpKind::SOLVE:
      pivoting();
      add(graphs.permTerm, 4, "permuted right-hand side");
      add(graphs.step, 3, "substitution step");
      add(graphs.divide, 2, "substitution divide");
      break;
    case LinalgOpKind::SVD:
    case LinalgOpKind::EIG:
    case LinalgOpKind::SQRTM:
      add(graphs.counterNext, 1, "index counter");
      add(graphs.addRaw, 2, "scalar add");
      add(graphs.subRaw, 2, "scalar subtract");
      add(graphs.mulRaw, 2, "scalar multiply");
      add(graphs.divRaw, 2, "scalar divide");
      add(graphs.negVal, 1, "scalar negate");
      add(graphs.absVal, 1, "scalar abs");
      add(graphs.sqrtVal, 1, "scalar sqrt");
      add(graphs.selVal, 3, "scalar select");
      add(graphs.ltFlag, 2, "scalar less-than");
      add(graphs.leFlag, 2, "scalar less-or-equal");
      add(graphs.eqFlag, 2, "scalar equals");
      add(graphs.neFlag, 2, "scalar not-equals");
      add(graphs.maxVal, 2, "scalar max");
      add(graphs.flagToBool, 1, "branch predicate", true);
      break;
    default:
      break;
  }
  return uses;
}

// ── programs ────────────────────────────────────────────────────────────────

template <typename Region>
class LinalgEmitter {
 public:
  using Value = typename Region::Value;
  using Index = typename Region::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;

  // `invocation` = the batch matrix's flat position.
  LinalgEmitter(Region& region, const LinalgGeometry& geometry, const LinalgGraphs& graphSet, const Index& invocation)
      : g(region), s(geometry), graphs(graphSet), batchCoords(geometry.batchShape.size()) {
    Index batch = invocation;
    for (size_t d = s.batchShape.size(); d-- > 0;) {
      batchCoords[d] = g.rem(batch, g.index(s.batchShape[d]));
      batch = g.div(batch, g.index(s.batchShape[d]));
    }
    base = g.mul(invocation, g.index(s.sliceElements()));
  }

  // helpers/cpu/lup.cpp cholesky_: A's lower triangle and diagonal are read; the factor is the lower triangle, the
  // strict upper triangle is zero, and a matrix that is not positive definite (a radicand that is not above zero) gives
  // a NaN lower triangle and a zero strict upper triangle.
  void cholesky() {
    const LongType n = s.n;
    const Value positive =
        choleskyFactor([&](const Index& row, const Index& col) { return g.load(0, at(row, col)); });
    const Value zero = g.constant(0.0);
    for (LongType row = 0; row < n; ++row) {
      const Index rowIndex = g.index(row);
      g.loop(row + 1, Values{}, [&](const Index& c, const Values&) -> Values {
        g.store(0, at(rowIndex, c),
                g.apply(graphs.nanUnlessPositive, Values{positive, g.scratchLoad(cell(0, rowIndex, n, c))}));
        return Values{};
      });
      if (row + 1 < n) {
        g.loop(n - 1 - row, Values{}, [&](const Index& c, const Values&) -> Values {
          g.store(0, at(rowIndex, g.add(c, g.index(row + 1))), zero);
          return Values{};
        });
      }
    }
  }

  // helpers/cpu/qr.cpp qrSingle: modified Gram-Schmidt on the columns. A column whose norm is below T(1e-10) is
  // dependent: its Q column and its R row from the diagonal on are zero and it orthogonalizes nothing. R is upper
  // triangular; the entries below the diagonal are zero.
  void qr() {
    qrFactor([&](const Index& row, const Index& col, const Value& value) { g.store(0, at(row, col), value); },
             [&](const Index& row, const Index& col, const Value& value) { g.store(1, at(row, col), value); });
  }

  // helpers/cpu/lup.cpp logdetFunctor_: cholesky_ of the matrix, then the sum over the diagonal of sd_log(d * d) in
  // the work type, d the diagonal as cholesky_ stored it (a T; NaN where the matrix is not positive definite). One
  // narrowing, at the store.
  void logdetCholesky() {
    const LongType n = s.n;
    const Value positive =
        choleskyFactor([&](const Index& row, const Index& col) { return g.load(0, at(row, col)); });
    const Value sum = g.loop(n, Values{g.constant(0.0)}, [&](const Index& e, const Values& carried) -> Values {
      const Value diagonal = g.apply(
          graphs.roundStore,
          Values{g.apply(graphs.nanUnlessPositive, Values{positive, g.scratchLoad(cell(0, e, n, e))})});
      return Values{g.apply(graphs.logSquareTerm, Values{carried[0], diagonal})};
    })[0];
    g.store(0, batchCoords, sum);
  }

  // helpers/cpu/lstsq.cpp leastSquaresSolveFunctor_: the normal equations through Cholesky (fast), else QR and one
  // back solve.
  void lstsq() {
    if (s.fast) {
      lstsqNormalEquations();
    } else {
      lstsqQr();
    }
  }

  // helpers/cpu/lup.cpp lu_ / luNN_: P A = L U with partial row pivoting, the packed L \ U written over a copy of A
  // and the permutation (row i of P A is row perm[i] of A) as the second output.
  void lu() {
    const LongType n = s.n;
    copyIn(0, n, n, 0, false);
    identityPermutation(n * n);
    factorize(0, n * n, false);
    g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        g.store(0, at(r, c), g.scratchLoad(cell(0, r, n, c)));
        return Values{};
      });
      g.store(1, atRow(r), g.scratchLoad(g.add(base, g.add(g.index(n * n), r))));
      return Values{};
    });
  }

  // helpers/cpu/lup.cpp inverse_: lup_ of the matrix, then inv(U) * inv(L) * P, every element NaN where a pivot is
  // singular. Each product element is the zero-seeded ascending K fold in T; P's row k holds its one at column
  // perm(k), and its zero terms are folded too (a non-finite element reaches its whole row, as in native's product).
  void inverse() {
    const LongType n = s.n;
    const LongType permutation = n * n, upperInverse = permutation + n, lowerInverse = upperInverse + n * n,
                   product = lowerInverse + n * n;
    copyIn(0, n, n, 0, false);
    identityPermutation(permutation);
    factorize(0, permutation, false);
    const Value singular = g.loop(n, Values{g.constant(0.0)}, [&](const Index& e, const Values& carried) -> Values {
      return Values{g.apply(graphs.singularNext, Values{carried[0], g.scratchLoad(cell(0, e, n, e))})};
    })[0];
    invertTriangle(true, upperInverse);
    invertTriangle(false, lowerInverse);
    g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        const Value sum = g.loop(n, Values{g.constant(0.0)}, [&](const Index& k, const Values& carried) -> Values {
          return Values{g.apply(graphs.macRound, Values{carried[0], g.scratchLoad(cell(upperInverse, r, n, k)),
                                                        g.scratchLoad(cell(lowerInverse, k, n, c))})};
        })[0];
        g.scratchStore(cell(product, r, n, c), sum);
        return Values{};
      });
      return Values{};
    });
    g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(n, Values{g.constant(0.0)}, [&](const Index& c, const Values& column) -> Values {
        const Value sum = g.loop(n, Values{g.constant(0.0)}, [&](const Index& k, const Values& carried) -> Values {
          const Value entry = g.apply(
              graphs.permEntry, Values{g.scratchLoad(g.add(base, g.add(g.index(permutation), k))), column[0]});
          return Values{g.apply(graphs.macRound, Values{carried[0], g.scratchLoad(cell(product, r, n, k)), entry})};
        })[0];
        g.store(0, at(r, c), g.apply(graphs.nanIfSingular, Values{singular, sum}));
        return Values{g.apply(graphs.counterNext, Values{column[0]})};
      });
      return Values{};
    });
  }

  // helpers/cpu/solve.cpp solveFunctor_: LU with the permutation of lu, P * b, then the forward substitution against
  // the unit lower triangle and the backward substitution against the upper triangle, each with the triangular solve's
  // accumulator (a running sum in the work type, one rounding at the divide). With `adjoint` the matrix factored is A^T.
  // P * b is the dense product native evaluates, a sum over k of P(row, k) * b(k, column) in k order from zero: a
  // non-finite entry of b reaches every row of its column through its zero terms (0 * NaN), exactly as native's.
  void solve() {
    const LongType n = s.n;
    const LongType permutation = n * n;
    const LongType forward = permutation + n;
    const LongType backward = forward + n;
    copyIn(0, n, n, 0, s.adjoint);
    identityPermutation(permutation);
    factorize(0, permutation, false);
    g.loop(s.nrhs, Values{}, [&](const Index& column, const Values&) -> Values {
      for (LongType r = 0; r < n; ++r) {
        const Index rowIndex = g.index(r);
        const Value source = g.scratchLoad(g.add(base, g.index(permutation + r)));
        Value sum = g.loop(n, Values{g.constant(0.0), g.constant(0.0)},
                           [&](const Index& k, const Values& carried) -> Values {
          return Values{g.apply(graphs.permTerm, Values{carried[0], source, carried[1], g.load(1, at(k, column))}),
                        g.apply(graphs.counterNext, Values{carried[1]})};
        })[0];
        if (r > 0) {
          sum = g.loop(r, Values{sum}, [&](const Index& c, const Values& carried) -> Values {
            const Value entry = g.scratchLoad(cell(0, rowIndex, n, c));
            const Value solved = g.scratchLoad(g.add(base, g.add(g.index(forward), c)));
            return Values{g.apply(graphs.step, Values{carried[0], entry, solved})};
          })[0];
        }
        g.scratchStore(g.add(base, g.index(forward + r)), g.apply(graphs.divide, Values{sum, g.constant(1.0)}));
      }
      for (LongType r = n; r-- > 0;) {
        const Index rowIndex = g.index(r);
        Value sum = g.scratchLoad(g.add(base, g.index(forward + r)));
        if (r + 1 < n) {
          sum = g.loop(n - 1 - r, Values{sum}, [&](const Index& offset, const Values& carried) -> Values {
            const Index c = g.add(offset, g.index(r + 1));
            const Value entry = g.scratchLoad(cell(0, rowIndex, n, c));
            const Value solved = g.scratchLoad(g.add(base, g.add(g.index(backward), c)));
            return Values{g.apply(graphs.step, Values{carried[0], entry, solved})};
          })[0];
        }
        const Value x = g.apply(graphs.divide, Values{sum, g.scratchLoad(cell(0, rowIndex, n, rowIndex))});
        g.scratchStore(g.add(base, g.index(backward + r)), x);
        g.store(0, at(rowIndex, column), x);
      }
      return Values{};
    });
  }

  // helpers/cpu/lup.cpp determinant_: the product of the factor's diagonal in order, negated for an odd number of row
  // exchanges.
  void determinant() {
    const LongType n = s.n;
    copyIn(0, n, n, 0, false);
    const Value sign = factorize(0, -1, true);
    const Value product = g.loop(n, Values{g.constant(1.0)}, [&](const Index& e, const Values& carried) -> Values {
      return Values{g.apply(graphs.mulRound, Values{carried[0], g.scratchLoad(cell(0, e, n, e))})};
    })[0];
    g.store(0, batchCoords, g.apply(graphs.signApply, Values{product, sign}));
  }

  // helpers/cpu/lup.cpp logAbsDeterminant_: the sum of log |U_kk| in the work type, -infinity from the first zero
  // pivot on.
  void logDeterminant() {
    const LongType n = s.n;
    copyIn(0, n, n, 0, false);
    factorize(0, -1, false);
    const Values folded = g.loop(n, Values{g.constant(0.0), g.constant(0.0)},
                                 [&](const Index& e, const Values& carried) -> Values {
      const Value u = g.scratchLoad(cell(0, e, n, e));
      return Values{g.apply(graphs.logTerm, Values{carried[0], carried[1], u}),
                    g.apply(graphs.logStop, Values{carried[1], u})};
    });
    g.store(0, batchCoords, folded[0]);
  }

 private:
  Region& g;
  const LinalgGeometry& s;
  const LinalgGraphs& graphs;
  Indices batchCoords;
  Index base;  // this invocation's scratch slice

  // An operand element's coordinates: the batch, then the element's own axes.
  Indices at(const Index& row, const Index& col) const {
    Indices coords = batchCoords;
    coords.push_back(row);
    coords.push_back(col);
    return coords;
  }
  Indices atRow(const Index& row) const {
    Indices coords = batchCoords;
    coords.push_back(row);
    return coords;
  }
  // The scratch address of element (row, col) of the `columns`-wide matrix that starts `offset` into the slice.
  Index cell(LongType offset, const Index& row, LongType columns, const Index& col) {
    return g.add(base, g.add(g.index(offset), g.add(g.mul(row, g.index(columns)), col)));
  }

  // cholesky_'s factorization of the n x n matrix whose lower triangle and diagonal `element(row, col)` reads: the
  // factor's lower triangle, unrounded in the work type, in the scratch matrix at offset 0. Each element is read before
  // the entry at its own position is stored, so `element` may read that same scratch matrix (a factorization in place).
  // Returns the definiteness flag: 1 while every radicand was above zero.
  template <typename Element>
  Value choleskyFactor(const Element& element) {
    const LongType n = s.n;
    Value positive = g.constant(1.0);
    for (LongType col = 0; col < n; ++col) {
      const Index colIndex = g.index(col);
      if (col > 0) {
        // entry (col, row) for row < col: (A(col, row) - sum_{k < row} L(col, k) * L(row, k)) / L(row, row). The sum
        // runs k = 0 .. col - 1 with the terms at k >= row skipped, so one static trip count serves every row.
        g.loop(col, Values{g.constant(0.0)}, [&](const Index& row, const Values& rowCarried) -> Values {
          const Value rowNumber = rowCarried[0];
          const Value rowSum = g.loop(col, Values{g.constant(0.0), g.constant(0.0)},
                                      [&](const Index& k, const Values& carried) -> Values {
            const Value left = g.scratchLoad(cell(0, colIndex, n, k));
            const Value right = g.scratchLoad(cell(0, row, n, k));
            return Values{g.apply(graphs.maskedMac, Values{carried[0], left, right, carried[1], rowNumber}),
                          g.apply(graphs.counterNext, Values{carried[1]})};
          })[0];
          const Value entry = g.apply(
              graphs.subDiv, Values{element(colIndex, row), rowSum, g.scratchLoad(cell(0, row, n, row))});
          g.scratchStore(cell(0, colIndex, n, row), entry);
          return Values{g.apply(graphs.counterNext, Values{rowNumber})};
        });
      }
      Value diagonalSum = g.constant(0.0);
      if (col > 0) {
        diagonalSum = g.loop(col, Values{diagonalSum}, [&](const Index& k, const Values& carried) -> Values {
          const Value entry = g.scratchLoad(cell(0, colIndex, n, k));
          return Values{g.apply(graphs.mac, Values{carried[0], entry, entry})};
        })[0];
      }
      const Value radicand = g.apply(graphs.sub, Values{element(colIndex, colIndex), diagonalSum});
      positive = g.apply(graphs.flagAllPositive, Values{positive, radicand});
      g.scratchStore(cell(0, colIndex, n, colIndex), g.apply(graphs.sqrtRound, Values{radicand}));
    }
    return positive;
  }

  // helpers/cpu/qr.cpp qrSingle over input 0: the working copy at scratch offset 0 and Q's first k columns at
  // m * n, with every Q element also handed to `storeQ(row, col, value)` and every R element of the first k rows to
  // `storeR(row, col, value)`.
  template <typename StoreQ, typename StoreR>
  void qrFactor(const StoreQ& storeQ, const StoreR& storeR) {
    const LongType m = s.m, n = s.n, k = s.k;
    const LongType work = 0, q = m * n;
    copyIn(0, m, n, work, false);
    const Value zero = g.constant(0.0);
    for (LongType j = 0; j < k; ++j) {
      const Index jIndex = g.index(j);
      const Value normSum = g.loop(m, Values{g.constant(0.0)}, [&](const Index& i, const Values& carried) -> Values {
        const Value w = g.scratchLoad(cell(work, i, n, jIndex));
        return Values{g.apply(graphs.mac, Values{carried[0], w, w})};
      })[0];
      const Value norm = g.apply(graphs.sqrtRound, Values{normSum});
      const Value small = g.apply(graphs.smallFlag, Values{norm});
      g.loop(m, Values{}, [&](const Index& i, const Values&) -> Values {
        const Value column =
            g.apply(graphs.qColumn, Values{small, g.scratchLoad(cell(work, i, n, jIndex)), norm});
        g.scratchStore(cell(q, i, k, jIndex), column);
        storeQ(i, jIndex, column);
        return Values{};
      });
      storeR(jIndex, jIndex, g.apply(graphs.zeroIfSmall, Values{small, norm}));
      if (j > 0) {
        g.loop(j, Values{}, [&](const Index& c, const Values&) -> Values {
          storeR(jIndex, c, zero);
          return Values{};
        });
      }
      if (j + 1 < n) {
        g.loop(n - 1 - j, Values{}, [&](const Index& offset, const Values&) -> Values {
          const Index c = g.add(offset, g.index(j + 1));
          const Value dot = g.loop(m, Values{g.constant(0.0)}, [&](const Index& i, const Values& carried) -> Values {
            return Values{g.apply(
                graphs.mac, Values{carried[0], g.scratchLoad(cell(q, i, k, jIndex)), g.scratchLoad(cell(work, i, n, c))})};
          })[0];
          storeR(jIndex, c, g.apply(graphs.zeroIfSmall, Values{small, dot}));
          g.loop(m, Values{}, [&](const Index& i, const Values&) -> Values {
            const Index address = cell(work, i, n, c);
            g.scratchStore(address, g.apply(graphs.qrUpdate, Values{small, g.scratchLoad(address), dot,
                                                                     g.scratchLoad(cell(q, i, k, jIndex))}));
            return Values{};
          });
          return Values{};
        });
      }
    }
  }

  // The back substitution of one right-hand side column against an upper triangle (the triangular solve's
  // accumulator: a running sum in the work type, one rounding at the divide): x(r) = (y(r) - sum_{c > r} U(r, c) *
  // x(c)) / U(r, r), r descending and c ascending. `upper(row, col)` reads U, y is the n values at scratch offset
  // `rhsOffset`, and x goes to the n values at `solvedOffset` and to output 0's `column`.
  template <typename Upper>
  void backSubstitute(const Upper& upper, LongType rhsOffset, LongType solvedOffset, const Index& column) {
    const LongType n = s.n;
    for (LongType r = n; r-- > 0;) {
      const Index rowIndex = g.index(r);
      Value sum = g.scratchLoad(g.add(base, g.index(rhsOffset + r)));
      if (r + 1 < n) {
        sum = g.loop(n - 1 - r, Values{sum}, [&](const Index& offset, const Values& carried) -> Values {
          const Index c = g.add(offset, g.index(r + 1));
          const Value solved = g.scratchLoad(g.add(base, g.add(g.index(solvedOffset), c)));
          return Values{g.apply(graphs.step, Values{carried[0], upper(rowIndex, c), solved})};
        })[0];
      }
      const Value x = g.apply(graphs.divide, Values{sum, upper(rowIndex, rowIndex)});
      g.scratchStore(g.add(base, g.index(solvedOffset + r)), x);
      g.store(0, at(rowIndex, column), x);
    }
  }

  // lstsq's fast path (helpers/cpu/lstsq.cpp:74-108). A^T A's lower triangle and diagonal (the triangle cholesky_
  // reads) with the L2 term on the diagonal, factored in place; then, per right-hand side column, A^T b, the forward
  // solve against L and the backward solve against L's adjoint. Every array native holds between the steps is a T
  // array: the products round each operation to T, and the factor is narrowed to T (NaN where the normal matrix is not
  // positive definite) before the solves read it.
  void lstsqNormalEquations() {
    const LongType m = s.m, n = s.n;
    const LongType rhs = n * n, forward = rhs + n, backward = forward + n;
    for (LongType i = 0; i < n; ++i) {
      const Index iIndex = g.index(i);
      g.loop(i + 1, Values{}, [&](const Index& j, const Values&) -> Values {
        const Value entry = g.loop(m, Values{g.constant(0.0)}, [&](const Index& k, const Values& carried) -> Values {
          return Values{g.apply(graphs.macRound, Values{carried[0], g.load(0, at(k, iIndex)), g.load(0, at(k, j))})};
        })[0];
        g.scratchStore(cell(0, iIndex, n, j), entry);
        return Values{};
      });
      if (s.l2 != 0.0) {
        const Index diagonal = cell(0, iIndex, n, iIndex);
        g.scratchStore(diagonal, g.apply(graphs.regularize, Values{g.scratchLoad(diagonal)}));
      }
    }
    const Value positive =
        choleskyFactor([&](const Index& row, const Index& col) { return g.scratchLoad(cell(0, row, n, col)); });
    for (LongType r = 0; r < n; ++r) {
      const Index rowIndex = g.index(r);
      g.loop(r + 1, Values{}, [&](const Index& c, const Values&) -> Values {
        const Index address = cell(0, rowIndex, n, c);
        g.scratchStore(address, g.apply(graphs.roundStore, Values{g.apply(graphs.nanUnlessPositive,
                                                                          Values{positive, g.scratchLoad(address)})}));
        return Values{};
      });
    }
    g.loop(s.nrhs, Values{}, [&](const Index& column, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& i, const Values&) -> Values {
        const Value entry = g.loop(m, Values{g.constant(0.0)}, [&](const Index& k, const Values& carried) -> Values {
          return Values{g.apply(graphs.macRound, Values{carried[0], g.load(0, at(k, i)), g.load(1, at(k, column))})};
        })[0];
        g.scratchStore(g.add(base, g.add(g.index(rhs), i)), entry);
        return Values{};
      });
      // L y = A^T b (triangular_solve, lower): r ascending, c ascending.
      for (LongType r = 0; r < n; ++r) {
        const Index rowIndex = g.index(r);
        Value sum = g.scratchLoad(g.add(base, g.index(rhs + r)));
        if (r > 0) {
          sum = g.loop(r, Values{sum}, [&](const Index& c, const Values& carried) -> Values {
            const Value solved = g.scratchLoad(g.add(base, g.add(g.index(forward), c)));
            return Values{g.apply(graphs.step, Values{carried[0], g.scratchLoad(cell(0, rowIndex, n, c)), solved})};
          })[0];
        }
        g.scratchStore(g.add(base, g.index(forward + r)),
                       g.apply(graphs.divide, Values{sum, g.scratchLoad(cell(0, rowIndex, n, rowIndex))}));
      }
      // L^T x = y: native transposes L (adjointMatrix) and solves the upper triangle, U(r, c) = L(c, r).
      backSubstitute([&](const Index& row, const Index& col) { return g.scratchLoad(cell(0, col, n, row)); }, forward,
                     backward, column);
      return Values{};
    });
  }

  // lstsq's QR path (helpers/cpu/lstsq.cpp:109-131) for m >= n (the contract declines a wide system). qr with
  // fullMatrices writes the same first n columns of Q and first n rows of R as the reduced factorization (qrSingle);
  // the back solve reads R's upper n x n triangle and the first n rows of Q^T b, a T array whose every element is the
  // zero-seeded K fold in T.
  void lstsqQr() {
    const LongType m = s.m, n = s.n, k = s.k;
    const LongType q = m * n, upper = q + m * k, rhs = upper + n * n, solved = rhs + n;
    qrFactor([](const Index&, const Index&, const Value&) {},
             [&](const Index& row, const Index& col, const Value& value) {
               g.scratchStore(cell(upper, row, n, col), value);
             });
    g.loop(s.nrhs, Values{}, [&](const Index& column, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& i, const Values&) -> Values {
        const Value entry = g.loop(m, Values{g.constant(0.0)}, [&](const Index& row, const Values& carried) -> Values {
          return Values{g.apply(graphs.macRound,
                                Values{carried[0], g.scratchLoad(cell(q, row, k, i)), g.load(1, at(row, column))})};
        })[0];
        g.scratchStore(g.add(base, g.add(g.index(rhs), i)), entry);
        return Values{};
      });
      backSubstitute([&](const Index& row, const Index& col) { return g.scratchLoad(cell(upper, row, n, col)); }, rhs,
                     solved, column);
      return Values{};
    });
  }

  // The scratch matrix at `offset` <- input `input`'s matrix (its transpose when `transposed`).
  void copyIn(int input, LongType rows, LongType columns, LongType offset, bool transposed) {
    g.loop(rows, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(columns, Values{}, [&](const Index& c, const Values&) -> Values {
        g.scratchStore(cell(offset, r, columns, c), g.load(input, transposed ? at(c, r) : at(r, c)));
        return Values{};
      });
      return Values{};
    });
  }

  // The permutation at `offset` <- 0, 1, .. n - 1 (native's linspace).
  void identityPermutation(LongType offset) {
    g.loop(s.n, Values{g.constant(0.0)}, [&](const Index& r, const Values& carried) -> Values {
      g.scratchStore(g.add(base, g.add(g.index(offset), r)), carried[0]);
      return Values{g.apply(graphs.counterNext, Values{carried[0]})};
    });
  }

  // In-place LU of the n x n matrix at `matrixOffset` with the pivot rule above; the row exchanges also permute the
  // numbers at `permutationOffset` when it is not negative. Returns the product of the exchange signs (+1 or -1) when
  // `tracksSign`.
  Value factorize(LongType matrixOffset, LongType permutationOffset, bool tracksSign) {
    const LongType n = s.n;
    Value sign = g.constant(1.0);
    for (LongType i = 0; i < n - 1; ++i) {
      const Index iIndex = g.index(i);
      const Value own = g.constant(static_cast<double>(i));
      const Values found = g.loop(
          n - i, Values{g.constant(0.0), own, own}, [&](const Index& round, const Values& carried) -> Values {
            const Index row = g.add(round, iIndex);
            const Value v = g.scratchLoad(cell(matrixOffset, row, n, iIndex));
            return Values{g.apply(graphs.pivotBest, Values{v, carried[0]}),
                          g.apply(graphs.pivotRow, Values{v, carried[0], carried[2], carried[1]}),
                          g.apply(graphs.counterNext, Values{carried[2]})};
          });
      const Value flag = g.apply(graphs.pivotFlag, Values{found[0]});
      const Value chosen = g.apply(graphs.effectiveRow, Values{flag, found[1], own});
      const Index pivot = g.indexOfValue(chosen);
      if (tracksSign) sign = g.apply(graphs.signFlip, Values{sign, chosen, own});
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        const Index upper = cell(matrixOffset, iIndex, n, c);
        const Index lower = cell(matrixOffset, pivot, n, c);
        const Value a = g.scratchLoad(upper);
        const Value b = g.scratchLoad(lower);
        g.scratchStore(upper, b);
        g.scratchStore(lower, a);
        return Values{};
      });
      if (permutationOffset >= 0) {
        const Index upper = g.add(base, g.index(permutationOffset + i));
        const Index lower = g.add(base, g.add(g.index(permutationOffset), pivot));
        const Value a = g.scratchLoad(upper);
        const Value b = g.scratchLoad(lower);
        g.scratchStore(upper, b);
        g.scratchStore(lower, a);
      }
      const Value pivotValue = g.scratchLoad(cell(matrixOffset, iIndex, n, iIndex));
      g.loop(n - 1 - i, Values{}, [&](const Index& below, const Values&) -> Values {
        const Index j = g.add(below, g.index(i + 1));
        const Index multiplierAddress = cell(matrixOffset, j, n, iIndex);
        const Value l = g.apply(graphs.scale, Values{flag, g.scratchLoad(multiplierAddress), pivotValue});
        g.scratchStore(multiplierAddress, l);
        g.loop(n - 1 - i, Values{}, [&](const Index& right, const Values&) -> Values {
          const Index c = g.add(right, g.index(i + 1));
          const Index address = cell(matrixOffset, j, n, c);
          const Value p = g.scratchLoad(cell(matrixOffset, iIndex, n, c));
          g.scratchStore(address, g.apply(graphs.update, Values{flag, g.scratchLoad(address), l, p}));
          return Values{};
        });
        return Values{};
      });
    }
    return sign;
  }

  // helpers/cpu/lup.cpp _invertUpperMatrix (`upper`) / invertLowerMatrix_ of a triangle of the factor at scratch
  // offset 0 -- U, the upper triangle with its diagonal, or L, the strict lower triangle under a unit diagonal -- into
  // the n x n matrix at `out`. From the identity: the diagonal divided by the triangle's, the diagonal next to it
  //   inv(i, j) -= in(i, j) * inv(j, j) / in(i, i),   j = i + 1 (upper) or i - 1,
  // then the remaining entries, rows in native's order (upper: i descending, j = i + 2 .., k = i + 1 .. j; lower: i
  // ascending, j = 0 .. i - 2, k = j .. i - 1), each entry the running
  //   inv(i, j) -= inv(k, j) * in(i, k) / in(i, i)
  // with every operation rounded to T. The k LOOP has one trip count per row and skips the terms outside the entry's
  // own range. A triangle NDArray::isIdentityMatrix accepts leaves the identity untouched.
  void invertTriangle(bool upper, LongType out) {
    const LongType n = s.n;
    const Value zero = g.constant(0.0), one = g.constant(1.0);
    const auto diagonal = [&](const Index& i) { return upper ? g.scratchLoad(cell(0, i, n, i)) : one; };
    Value identity = one;
    for (LongType r = 0; r < n; ++r) {
      const Index rowIndex = g.index(r);
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        g.scratchStore(cell(out, rowIndex, n, c), zero);
        return Values{};
      });
      g.scratchStore(cell(out, rowIndex, n, rowIndex), one);
      if (upper) identity = g.apply(graphs.identityNext, Values{identity, diagonal(rowIndex), one});
      const LongType first = upper ? r + 1 : 0, count = upper ? n - 1 - r : r;
      if (count > 0) {
        identity = g.loop(count, Values{identity}, [&](const Index& offset, const Values& carried) -> Values {
          const Index c = g.add(offset, g.index(first));
          return Values{g.apply(graphs.identityNext, Values{carried[0], g.scratchLoad(cell(0, rowIndex, n, c)), zero})};
        })[0];
      }
    }
    g.loop(n, Values{}, [&](const Index& i, const Values&) -> Values {
      g.scratchStore(cell(out, i, n, i), g.apply(graphs.divide, Values{one, diagonal(i)}));
      return Values{};
    });
    if (n > 1) {
      g.loop(n - 1, Values{}, [&](const Index& round, const Values&) -> Values {
        const Index next = g.add(round, g.index(1));
        const Index i = upper ? round : next;
        const Index j = upper ? next : round;
        const Index address = cell(out, i, n, j);
        g.scratchStore(address, g.apply(graphs.triangleStep,
                                        Values{g.scratchLoad(address), g.scratchLoad(cell(0, i, n, j)),
                                               g.scratchLoad(cell(out, j, n, j)), diagonal(i), zero, zero}));
        return Values{};
      });
    }
    for (LongType step = 0; step + 1 < n; ++step) {
      const LongType i = upper ? n - 2 - step : step + 1;
      const LongType firstJ = upper ? i + 2 : 0;
      const LongType countJ = upper ? n - firstJ : i - 1;
      if (countJ <= 0) continue;
      const LongType firstK = upper ? i + 1 : 0;
      const LongType countK = upper ? n - firstK : i;
      const Index iIndex = g.index(i);
      const Value triangleDiagonal = diagonal(iIndex);
      g.loop(countJ, Values{g.constant(static_cast<double>(firstJ))},
             [&](const Index& round, const Values& outer) -> Values {
        const Index j = g.add(round, g.index(firstJ));
        const Value jNumber = outer[0];
        const Index address = cell(out, iIndex, n, j);
        const Value entry = g.loop(countK, Values{g.scratchLoad(address), g.constant(static_cast<double>(firstK))},
                                   [&](const Index& inner, const Values& carried) -> Values {
          const Index k = g.add(inner, g.index(firstK));
          const Value kNumber = carried[1];
          return Values{g.apply(graphs.triangleStep,
                                Values{carried[0], g.scratchLoad(cell(out, k, n, j)),
                                       g.scratchLoad(cell(0, iIndex, n, k)), triangleDiagonal,
                                       upper ? kNumber : jNumber, upper ? jNumber : kNumber}),
                        g.apply(graphs.counterNext, Values{kNumber})};
        })[0];
        g.scratchStore(address, entry);
        return Values{g.apply(graphs.counterNext, Values{jNumber})};
      });
    }
    for (LongType r = 0; r < n; ++r) {
      const Index rowIndex = g.index(r);
      const Value rowNumber = g.constant(static_cast<double>(r));
      g.loop(n, Values{zero}, [&](const Index& c, const Values& carried) -> Values {
        const Index address = cell(out, rowIndex, n, c);
        g.scratchStore(address,
                       g.apply(graphs.identityEntry, Values{identity, carried[0], rowNumber, g.scratchLoad(address)}));
        return Values{g.apply(graphs.counterNext, Values{carried[0]})};
      });
    }
  }

  // ── scalar & index helpers for iterative factorizations (SVD, EIG, SQRTM) ─
  Value fAdd(const Value& a, const Value& b) { return g.apply(graphs.addRaw, Values{a, b}); }
  Value fSub(const Value& a, const Value& b) { return g.apply(graphs.subRaw, Values{a, b}); }
  Value fMul(const Value& a, const Value& b) { return g.apply(graphs.mulRaw, Values{a, b}); }
  Value fDiv(const Value& a, const Value& b) { return g.apply(graphs.divRaw, Values{a, b}); }
  Value fNeg(const Value& a) { return g.apply(graphs.negVal, Values{a}); }
  Value fAbs(const Value& a) { return g.apply(graphs.absVal, Values{a}); }
  Value fSqrt(const Value& a) { return g.apply(graphs.sqrtVal, Values{a}); }
  Value fSel(const Value& c, const Value& t, const Value& f) { return g.apply(graphs.selVal, Values{c, t, f}); }
  Value fLt(const Value& a, const Value& b) { return g.apply(graphs.ltFlag, Values{a, b}); }
  Value fLe(const Value& a, const Value& b) { return g.apply(graphs.leFlag, Values{a, b}); }
  Value fGt(const Value& a, const Value& b) { return fLt(b, a); }
  Value fGe(const Value& a, const Value& b) { return fLe(b, a); }
  Value fEq(const Value& a, const Value& b) { return g.apply(graphs.eqFlag, Values{a, b}); }
  Value fNe(const Value& a, const Value& b) { return g.apply(graphs.neFlag, Values{a, b}); }
  Value fMax(const Value& a, const Value& b) { return g.apply(graphs.maxVal, Values{a, b}); }
  Value fMin(const Value& a, const Value& b) { return fSel(fLt(a, b), a, b); }
  Value fAnd(const Value& a, const Value& b) { return fMul(a, b); }
  Value fOr(const Value& a, const Value& b) { return fMax(a, b); }
  Value fNot(const Value& a) { return fSub(g.constant(1.0), a); }
  Value fSafeDiv(const Value& a, const Value& b) {
    const Value zero = g.constant(0.0);
    return fDiv(a, fSel(fNe(b, zero), b, g.constant(1.0)));
  }
  Value fSafeSqrt(const Value& a) { return fSqrt(fMax(a, g.constant(0.0))); }
  Index clampIdx(const Value& v, LongType hi) {
    const Value zero = g.constant(0.0);
    const Value bound = g.constant(static_cast<double>(hi > 0 ? hi : 0));
    return g.indexOfValue(fMin(fMax(v, zero), bound));
  }
  Index vecCell(LongType offset, const Index& i) { return g.add(base, g.add(g.index(offset), i)); }
  Indices at3(const Index& row, const Index& col, const Index& c) const {
    Indices coords = batchCoords;
    coords.push_back(row);
    coords.push_back(col);
    coords.push_back(c);
    return coords;
  }
  void condStore(const Index& address, const Value& active, const Value& value) {
    g.scratchStore(address, fSel(active, value, g.scratchLoad(address)));
  }
  Value fToBool(const Value& flag) { return g.apply(graphs.flagToBool, Values{flag}); }
  void ifFlag(const Value& flag, const std::function<void()>& body) {
    g.when(fToBool(flag), body, PredicateScope::PER_LANE);
  }
  double workEps() const {
    return s.storage == DataType::DOUBLE ? 2.2204460492503131e-16 : 1.1920928955078125e-7;
  }
  double workMinPos() const {
    return s.storage == DataType::DOUBLE ? 2.2250738585072014e-308 : 1.1754943508222875e-38;
  }
  void complexDiv(const Value& ar, const Value& ai, const Value& br, const Value& bi, Value& outR, Value& outI) {
    const Value absBr = fAbs(br);
    const Value absBi = fAbs(bi);
    const Value geBranch = fGe(absBr, absBi);
    const Value r1 = fSafeDiv(bi, br);
    const Value d1 = fAdd(br, fMul(bi, r1));
    const Value re1 = fSafeDiv(fAdd(ar, fMul(ai, r1)), d1);
    const Value im1 = fSafeDiv(fSub(ai, fMul(ar, r1)), d1);
    const Value r2 = fSafeDiv(br, bi);
    const Value d2 = fAdd(bi, fMul(br, r2));
    const Value re2 = fSafeDiv(fAdd(fMul(ar, r2), ai), d2);
    const Value im2 = fSafeDiv(fSub(fMul(ai, r2), ar), d2);
    outR = fSel(geBranch, re1, re2);
    outI = fSel(geBranch, im1, im2);
  }

 public:
  // Householder-QR + one-sided Hestenes Jacobi SVD on B = A (when m >= n) or A^T (when m < n), so rows R >= cols C.
  // When R > C: in-place Householder QR reduces B [R x C] to upper-triangular U [C x C], Jacobi runs on the small L1-resident
  // C x C matrix U with early sweep exit, and Q_R * [U_small, 0; 0, I_{R-C}] streams one R-vector column at a time to output.
  void svd() {
    const LongType m = s.m;
    const LongType n = s.n;
    const bool transposed = m < n;
    const LongType R = transposed ? n : m;
    const LongType C = transposed ? m : n;
    const bool useQR = R > C;
    const LongType hOff = 0;
    const LongType uOff = useQR ? C * R : 0;
    const LongType wOff = uOff + C * C;
    const LongType sOff = wOff + C * C;
    const LongType tauOff = useQR ? sOff + C : sOff;
    const LongType colOff = useQR ? tauOff + C : sOff + C;
    const LongType colScratchCount = useQR ? (s.computeUV ? s.svdLongCols() : 1) : 1;
    const LongType flagOff = colOff + colScratchCount * R;
    auto hCell = [&](const Index& col, const Index& row) { return cell(hOff, col, R, row); };
    auto uCell = [&](const Index& col, const Index& row) { return cell(uOff, col, C, row); };
    auto wCell = [&](const Index& col, const Index& row) { return cell(wOff, col, C, row); };
    const Value zero = g.constant(0.0);
    const Value one = g.constant(1.0);
    const Value two = g.constant(2.0);
    const double epsVal = 2.0 * workEps();
    const Value eps2 = g.constant(epsVal * epsVal);
    const Value minPos = g.constant(workMinPos());
    const Value cLimit = g.constant(static_cast<double>(C));

    // Scale by max |A| to avoid overflow/underflow during inner products.
    const Value maxAbs = g.loop(m, Values{zero}, [&](const Index& r, const Values& outer) -> Values {
      return g.loop(n, outer, [&](const Index& c, const Values& inner) -> Values {
        return Values{fMax(inner[0], fAbs(g.load(0, at(r, c))))};
      });
    })[0];
    const Value scale = fSel(fGt(maxAbs, zero), maxAbs, one);

    // Load scaled B [R, C] column-major into H (if useQR) or directly into U [C, C].
    g.loop(C, Values{}, [&](const Index& c, const Values&) -> Values {
      g.loop(R, Values{}, [&](const Index& r, const Values&) -> Values {
        const Value val = transposed ? g.load(0, at(c, r)) : g.load(0, at(r, c));
        g.scratchStore(useQR ? hCell(c, r) : uCell(c, r), fSafeDiv(val, scale));
        return Values{};
      });
      return Values{};
    });

    // When R > C, reduce B = Q_R * [R_small; 0] via in-place Householder QR on H [C * R] and copy R_small -> U [C * C].
    if (useQR) {
      g.loop(C, Values{zero}, [&](const Index& k, const Values& kv) -> Values {
        const Value kNum = kv[0];
        const Value x0 = g.scratchLoad(hCell(k, k));
        const Value sigma2 = g.loop(R, Values{zero, zero}, [&](const Index& r, const Values& st) -> Values {
          const Value rNum = st[1];
          const Value v = g.scratchLoad(hCell(k, r));
          return Values{fAdd(st[0], fSel(fGt(rNum, kNum), fMul(v, v), zero)), g.apply(graphs.counterNext, Values{rNum})};
        })[0];
        const Value norm = fSafeSqrt(fAdd(fMul(x0, x0), sigma2));
        const Value alpha = fSel(fGe(x0, zero), fNeg(norm), norm);
        const Value v0 = fSub(x0, alpha);
        const Value validHouse = fAnd(fGt(sigma2, zero), fGt(fAbs(alpha), zero));
        const Value tauK = fSel(validHouse, fNeg(fSafeDiv(v0, alpha)), zero);
        g.scratchStore(vecCell(tauOff, k), tauK);
        ifFlag(validHouse, [&]() {
          g.scratchStore(hCell(k, k), alpha);
          g.loop(R, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
            const Value rNum = rv[0];
            ifFlag(fGt(rNum, kNum), [&]() {
              const Index addr = hCell(k, r);
              g.scratchStore(addr, fSafeDiv(g.scratchLoad(addr), v0));
            });
            return Values{g.apply(graphs.counterNext, Values{rNum})};
          });
          g.loop(C, Values{zero}, [&](const Index& j, const Values& jv) -> Values {
            const Value jNum = jv[0];
            ifFlag(fGt(jNum, kNum), [&]() {
              const Value hjk = g.scratchLoad(hCell(j, k));
              const Value dot = g.loop(R, Values{hjk, zero}, [&](const Index& r, const Values& st) -> Values {
                const Value rNum = st[1];
                const Value term = fSel(fGt(rNum, kNum), fMul(g.scratchLoad(hCell(k, r)), g.scratchLoad(hCell(j, r))), zero);
                return Values{fAdd(st[0], term), g.apply(graphs.counterNext, Values{rNum})};
              })[0];
              const Value w = fMul(tauK, dot);
              g.scratchStore(hCell(j, k), fSub(hjk, w));
              g.loop(R, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
                const Value rNum = rv[0];
                ifFlag(fGt(rNum, kNum), [&]() {
                  const Index addr = hCell(j, r);
                  g.scratchStore(addr, fSub(g.scratchLoad(addr), fMul(w, g.scratchLoad(hCell(k, r)))));
                });
                return Values{g.apply(graphs.counterNext, Values{rNum})};
              });
            });
            return Values{g.apply(graphs.counterNext, Values{jNum})};
          });
        });
        return Values{g.apply(graphs.counterNext, Values{kNum})};
      });
      g.loop(C, Values{zero}, [&](const Index& c, const Values& cv) -> Values {
        const Value cNum = cv[0];
        g.loop(C, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
          const Value rNum = rv[0];
          g.scratchStore(uCell(c, r), fSel(fLe(rNum, cNum), g.scratchLoad(hCell(c, r)), zero));
          return Values{g.apply(graphs.counterNext, Values{rNum})};
        });
        return Values{g.apply(graphs.counterNext, Values{cNum})};
      });
    }

    // Initialize W = I_C.
    if (s.computeUV) {
      g.loop(C, Values{zero}, [&](const Index& c, const Values& cv) -> Values {
        g.loop(C, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
          g.scratchStore(wCell(c, r), fSel(fEq(rv[0], cv[0]), one, zero));
          return Values{g.apply(graphs.counterNext, Values{rv[0]})};
        });
        return Values{g.apply(graphs.counterNext, Values{cv[0]})};
      });
    }

    // One-sided Hestenes Jacobi sweeps over upper-triangular pairs (p, q) on the square C x C matrix U.
    if (C > 1) {
      const LongType kSweeps = s.storage == DataType::DOUBLE ? 14 : 10;
      const LongType numPairs = C * (C - 1) / 2;
      const Index flagIdx = vecCell(flagOff, g.index(0));
      g.scratchStore(flagIdx, one);
      g.loop(kSweeps, Values{}, [&](const Index&, const Values&) -> Values {
        const Value prevAny = g.scratchLoad(flagIdx);
        ifFlag(prevAny, [&]() {
          g.scratchStore(flagIdx, zero);
          g.loop(numPairs, Values{zero, one}, [&](const Index&, const Values& pv) -> Values {
            const Value pNum = pv[0];
            const Value qNum = pv[1];
            const Index p = clampIdx(pNum, C - 1);
            const Index q = clampIdx(qNum, C - 1);
            const Values dots = g.loop(C, Values{zero, zero, zero}, [&](const Index& r, const Values& acc) -> Values {
              const Value bp = g.scratchLoad(uCell(p, r));
              const Value bq = g.scratchLoad(uCell(q, r));
              return Values{fAdd(acc[0], fMul(bp, bp)), fAdd(acc[1], fMul(bq, bq)), fAdd(acc[2], fMul(bp, bq))};
            });
            const Value alpha = dots[0], beta = dots[1], gamma = dots[2];
            const Value doRot =
                fAnd(fGt(fAbs(gamma), minPos), fGt(fMul(gamma, gamma), fMul(eps2, fMul(alpha, beta))));
            ifFlag(doRot, [&]() {
              g.scratchStore(flagIdx, one);
              const Value zeta = fSafeDiv(fSub(beta, alpha), fMul(two, gamma));
              const Value absZ = fAbs(zeta);
              const Value den = fAdd(absZ, fSafeSqrt(fAdd(one, fMul(zeta, zeta))));
              const Value t = fSel(fGe(zeta, zero), fSafeDiv(one, den), fNeg(fSafeDiv(one, den)));
              const Value cs = fSafeDiv(one, fSafeSqrt(fAdd(one, fMul(t, t))));
              const Value sn = fMul(cs, t);
              g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
                const Index ap = uCell(p, r);
                const Index aq = uCell(q, r);
                const Value bp = g.scratchLoad(ap);
                const Value bq = g.scratchLoad(aq);
                g.scratchStore(ap, fSub(fMul(cs, bp), fMul(sn, bq)));
                g.scratchStore(aq, fAdd(fMul(sn, bp), fMul(cs, bq)));
                return Values{};
              });
              if (s.computeUV) {
                g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
                  const Index ap = wCell(p, r);
                  const Index aq = wCell(q, r);
                  const Value wp = g.scratchLoad(ap);
                  const Value wq = g.scratchLoad(aq);
                  g.scratchStore(ap, fSub(fMul(cs, wp), fMul(sn, wq)));
                  g.scratchStore(aq, fAdd(fMul(sn, wp), fMul(cs, wq)));
                  return Values{};
                });
              }
            });
            const Value qNext = g.apply(graphs.counterNext, Values{qNum});
            const Value wrap = fGe(qNext, cLimit);
            const Value pInc = g.apply(graphs.counterNext, Values{pNum});
            return Values{fSel(wrap, pInc, pNum), fSel(wrap, g.apply(graphs.counterNext, Values{pInc}), qNext)};
          });
        });
        return Values{};
      });
    }

    // Column norms = singular values (scaled); normalize non-zero columns of U [C, C].
    g.loop(C, Values{}, [&](const Index& j, const Values&) -> Values {
      const Value norm2 = g.loop(C, Values{zero}, [&](const Index& r, const Values& acc) -> Values {
        const Value v = g.scratchLoad(uCell(j, r));
        return Values{fAdd(acc[0], fMul(v, v))};
      })[0];
      const Value sigma = fSafeSqrt(norm2);
      g.scratchStore(vecCell(sOff, j), sigma);
      if (s.computeUV) {
        const Value pos = fGt(sigma, zero);
        g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
          const Index addr = uCell(j, r);
          const Value v = g.scratchLoad(addr);
          g.scratchStore(addr, fSel(pos, fSafeDiv(v, sigma), zero));
          return Values{};
        });
      }
      return Values{};
    });

    // Selection sort singular values descending (with corresponding U [C, C] and W [C, C] columns).
    if (C > 1) {
      g.loop(C, Values{zero}, [&](const Index& i, const Values& iv) -> Values {
        const Value iNum = iv[0];
        const Value initVal = g.scratchLoad(vecCell(sOff, i));
        const Values best = g.loop(C, Values{initVal, iNum, zero}, [&](const Index& j, const Values& st) -> Values {
          const Value jNum = st[2];
          const Value sj = g.scratchLoad(vecCell(sOff, j));
          const Value take = fAnd(fGt(jNum, iNum), fGt(sj, st[0]));
          return Values{fSel(take, sj, st[0]), fSel(take, jNum, st[1]), g.apply(graphs.counterNext, Values{jNum})};
        });
        const Index bestIdx = clampIdx(best[1], C - 1);
        const Value doSwap = fNe(best[1], iNum);
        ifFlag(doSwap, [&]() {
          const Index siAddr = vecCell(sOff, i);
          const Index sbAddr = vecCell(sOff, bestIdx);
          const Value si = g.scratchLoad(siAddr);
          const Value sb = g.scratchLoad(sbAddr);
          g.scratchStore(siAddr, sb);
          g.scratchStore(sbAddr, si);
          if (s.computeUV) {
            g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
              const Index ai = uCell(i, r);
              const Index ab = uCell(bestIdx, r);
              const Value vi = g.scratchLoad(ai);
              const Value vb = g.scratchLoad(ab);
              g.scratchStore(ai, vb);
              g.scratchStore(ab, vi);
              const Index wi = wCell(i, r);
              const Index wb = wCell(bestIdx, r);
              const Value wvi = g.scratchLoad(wi);
              const Value wvb = g.scratchLoad(wb);
              g.scratchStore(wi, wvb);
              g.scratchStore(wb, wvi);
              return Values{};
            });
          }
        });
        return Values{g.apply(graphs.counterNext, Values{iNum})};
      });
    }

    // Complete any zero-singular-value columns of U [C, C] via Gram-Schmidt (skipped entirely for full-rank matrices).
    if (s.computeUV) {
      g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
        const Value sum2 = g.loop(C, Values{zero}, [&](const Index& t, const Values& tv) -> Values {
          const Value st = g.scratchLoad(vecCell(sOff, t));
          const Value ut = g.scratchLoad(uCell(t, r));
          return Values{fAdd(tv[0], fSel(fGt(st, zero), fMul(ut, ut), zero))};
        })[0];
        g.scratchStore(vecCell(colOff, r), sum2);
        return Values{};
      });
      g.loop(C, Values{zero}, [&](const Index& j, const Values& jv) -> Values {
        const Value jNum = jv[0];
        const Value sj = g.scratchLoad(vecCell(sOff, j));
        ifFlag(fLe(sj, zero), [&]() {
          const Values bestB = g.loop(C, Values{g.constant(-1.0), zero, zero}, [&](const Index& b, const Values& st) -> Values {
            const Value bNum = st[2];
            const Value res2 = fSub(one, g.scratchLoad(vecCell(colOff, b)));
            const Value better = fGt(res2, st[0]);
            return Values{fSel(better, res2, st[0]), fSel(better, bNum, st[1]), g.apply(graphs.counterNext, Values{bNum})};
          });
          const Value bestBNum = bestB[1];
          const Index bestBIdx = clampIdx(bestBNum, C - 1);
          g.loop(C, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
            g.scratchStore(uCell(j, r), fSel(fEq(rv[0], bestBNum), one, zero));
            return Values{g.apply(graphs.counterNext, Values{rv[0]})};
          });
          g.loop(C, Values{zero}, [&](const Index& t, const Values& tv) -> Values {
            const Value tNum = tv[0];
            ifFlag(fLt(tNum, jNum), [&]() {
              const Value coeff = g.scratchLoad(uCell(t, bestBIdx));
              g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
                const Index addr = uCell(j, r);
                g.scratchStore(addr, fSub(g.scratchLoad(addr), fMul(coeff, g.scratchLoad(uCell(t, r)))));
                return Values{};
              });
            });
            return Values{g.apply(graphs.counterNext, Values{tNum})};
          });
          const Value cNorm = fSafeSqrt(g.loop(C, Values{zero}, [&](const Index& r, const Values& acc) -> Values {
            const Value v = g.scratchLoad(uCell(j, r));
            return Values{fAdd(acc[0], fMul(v, v))};
          })[0]);
          ifFlag(fGt(cNorm, zero), [&]() {
            g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
              const Index addr = uCell(j, r);
              const Value normalized = fSafeDiv(g.scratchLoad(addr), cNorm);
              g.scratchStore(addr, normalized);
              const Index rnAddr = vecCell(colOff, r);
              g.scratchStore(rnAddr, fAdd(g.scratchLoad(rnAddr), fMul(normalized, normalized)));
              return Values{};
            });
          });
        });
        return Values{g.apply(graphs.counterNext, Values{jNum})};
      });
    }

    // Store singular values S [..., k].
    g.loop(C, Values{}, [&](const Index& j, const Values&) -> Values {
      g.store(0, atRow(j), fMul(g.scratchLoad(vecCell(sOff, j)), scale));
      return Values{};
    });
    if (s.computeUV) {
      const LongType uCols = s.uCols > 0 ? s.uCols : (s.fullMatrices ? m : C);
      const LongType vCols = s.vCols > 0 ? s.vCols : (s.fullMatrices ? n : C);
      const int shortOut = transposed ? 1 : 2;
      const int longOut = transposed ? 2 : 1;
      const LongType longCols = transposed ? vCols : uCols;
      // Store W [C, C] to the short-side orthogonal factor.
      g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
        g.loop(C, Values{}, [&](const Index& c, const Values&) -> Values {
          g.store(shortOut, at(r, c), g.scratchLoad(wCell(c, r)));
          return Values{};
        });
        return Values{};
      });
      if (!useQR) {
        // Square case (R == C): store U [C, C] directly.
        g.loop(C, Values{}, [&](const Index& r, const Values&) -> Values {
          g.loop(longCols, Values{}, [&](const Index& c, const Values&) -> Values {
            g.store(longOut, at(r, c), g.scratchLoad(uCell(c, r)));
            return Values{};
          });
          return Values{};
        });
      }
      // Rectangular case (R > C): Stage 1 (svdApplyQColumn) runs one GPU thread per column j in [0, longCols).
    }
  }

  // Stage 1 of rectangular SVD (R > C, computeUV): one invocation per (batch, column j in [0, longCols)).
  // Computes column j of Q_R * [U_small, 0; 0, I_{R-C}] in its own scratch slice colBuf_j [R] and writes longOut[:, j].
  void svdApplyQColumn(const Index& j) {
    const LongType m = s.m;
    const LongType n = s.n;
    const bool transposed = m < n;
    const LongType R = transposed ? n : m;
    const LongType C = transposed ? m : n;
    const LongType hOff = 0;
    const LongType uOff = C * R;
    const LongType wOff = uOff + C * C;
    const LongType sOff = wOff + C * C;
    const LongType tauOff = sOff + C;
    const LongType colOff = tauOff + C;
    const int longOut = transposed ? 2 : 1;
    auto hCell = [&](const Index& col, const Index& row) { return cell(hOff, col, R, row); };
    auto uCell = [&](const Index& col, const Index& row) { return cell(uOff, col, C, row); };
    auto colCell = [&](const Index& row) { return cell(colOff, j, R, row); };
    const Value zero = g.constant(0.0);
    const Value one = g.constant(1.0);
    const Value cLimit = g.constant(static_cast<double>(C));
    const Value jNum = g.valueOfIndex(j);
    const Value isExtra = fGe(jNum, cLimit);
    const Index jClamped = clampIdx(jNum, C - 1);

    g.loop(R, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
      const Value rNum = rv[0];
      const Index rClamped = clampIdx(rNum, C - 1);
      const Value fromU = fSel(fLt(rNum, cLimit), g.scratchLoad(uCell(jClamped, rClamped)), zero);
      const Value fromE = fSel(fEq(rNum, jNum), one, zero);
      g.scratchStore(colCell(r), fSel(isExtra, fromE, fromU));
      return Values{g.apply(graphs.counterNext, Values{rNum})};
    });
    g.loop(C, Values{g.constant(static_cast<double>(C - 1))}, [&](const Index&, const Values& kv) -> Values {
      const Value kNum = kv[0];
      const Index kIdx = clampIdx(kNum, C - 1);
      const Value tauK = g.scratchLoad(vecCell(tauOff, kIdx));
      ifFlag(fNe(tauK, zero), [&]() {
        const Value ck = g.scratchLoad(colCell(kIdx));
        const Value dot = g.loop(R, Values{ck, zero}, [&](const Index& r, const Values& st) -> Values {
          const Value rNum = st[1];
          const Value term =
              fSel(fGt(rNum, kNum), fMul(g.scratchLoad(hCell(kIdx, r)), g.scratchLoad(colCell(r))), zero);
          return Values{fAdd(st[0], term), g.apply(graphs.counterNext, Values{rNum})};
        })[0];
        const Value w = fMul(tauK, dot);
        g.scratchStore(colCell(kIdx), fSub(ck, w));
        g.loop(R, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
          const Value rNum = rv[0];
          ifFlag(fGt(rNum, kNum), [&]() {
            const Index addr = colCell(r);
            g.scratchStore(addr, fSub(g.scratchLoad(addr), fMul(w, g.scratchLoad(hCell(kIdx, r)))));
          });
          return Values{g.apply(graphs.counterNext, Values{rNum})};
        });
      });
      return Values{fSub(kNum, one)};
    });
    g.loop(R, Values{}, [&](const Index& r, const Values&) -> Values {
      g.store(longOut, at(r, j), g.scratchLoad(colCell(r)));
      return Values{};
    });
  }

  // Real Schur decomposition A = Q * T * Q^T in place: A is already loaded at `tOff` (n x n).
  // Writes quasi-upper-triangular T into `tOff` and orthogonal Q into `qOff` using scratch vector `vecOff` (length n).
  void realSchur(LongType tOff, LongType qOff, LongType vecOff) {
    const LongType n = s.n;
    const Value zero = g.constant(0.0);
    const Value one = g.constant(1.0);
    const Value two = g.constant(2.0);
    const Value half = g.constant(0.5);
    const Value eps = g.constant(workEps());
    const Value minPos = g.constant(workMinPos());

    // Initialize Q = I_n and find max |A|.
    const Value scale = g.loop(n, Values{zero, zero}, [&](const Index& r, const Values& outer) -> Values {
      const Value rNum = outer[1];
      const Value rowMax = g.loop(n, Values{outer[0], zero}, [&](const Index& c, const Values& inner) -> Values {
        const Value cNum = inner[1];
        g.scratchStore(cell(qOff, r, n, c), fSel(fEq(rNum, cNum), one, zero));
        return Values{fMax(inner[0], fAbs(g.scratchLoad(cell(tOff, r, n, c)))),
                      g.apply(graphs.counterNext, Values{cNum})};
      })[0];
      return Values{rowMax, g.apply(graphs.counterNext, Values{rNum})};
    })[0];
    const Value hasWork = fGe(scale, minPos);
    const Value safeScale = fSel(hasWork, scale, one);

    // Scale T by 1 / scale (or zero if scale < minPos).
    g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        const Index addr = cell(tOff, r, n, c);
        g.scratchStore(addr, fSel(hasWork, fSafeDiv(g.scratchLoad(addr), safeScale), zero));
        return Values{};
      });
      return Values{};
    });

    // 1. Householder reduction to upper Hessenberg form (only needed for n >= 3).
    if (n > 2) {
      g.loop(n - 2, Values{zero}, [&](const Index& col, const Values& cv) -> Values {
        const Value colNum = cv[0];
        const Value colP1 = fAdd(colNum, one);
        const Value colP2 = fAdd(colNum, two);
        const Index colP1Idx = clampIdx(colP1, n - 1);
        const Value norm2 = g.loop(n, Values{zero, zero}, [&](const Index& r, const Values& rv) -> Values {
          const Value rNum = rv[1];
          const Value v = g.scratchLoad(cell(tOff, r, n, col));
          return Values{fAdd(rv[0], fSel(fGe(rNum, colP1), fMul(v, v), zero)),
                        g.apply(graphs.counterNext, Values{rNum})};
        })[0];
        const Value norm = fSafeSqrt(norm2);
        const Value x0 = g.scratchLoad(cell(tOff, colP1Idx, n, col));
        const Value alpha = fSel(fGe(x0, zero), fNeg(norm), norm);
        const Value v0 = fSub(x0, alpha);
        const Value tail2 = fMax(fSub(norm2, fMul(x0, x0)), zero);
        const Value vNorm2 = fAdd(fMul(v0, v0), tail2);
        const Value tau = fSel(fAnd(hasWork, fGt(vNorm2, minPos)), fSafeDiv(two, vNorm2), zero);
        // Store Householder vector v in vecOff.
        g.loop(n, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
          const Value rNum = rv[0];
          const Value tr = g.scratchLoad(cell(tOff, r, n, col));
          const Value vr = fSel(fEq(rNum, colP1), v0, fSel(fGt(rNum, colP1), tr, zero));
          g.scratchStore(vecCell(vecOff, r), vr);
          return Values{g.apply(graphs.counterNext, Values{rNum})};
        });
        // Left similarity: T = (I - tau v v^T) T for columns >= col.
        g.loop(n, Values{zero}, [&](const Index& j, const Values& jv) -> Values {
          const Value jNum = jv[0];
          const Value inCol = fAnd(fGt(tau, zero), fGe(jNum, colNum));
          const Value dot = g.loop(n, Values{zero}, [&](const Index& r, const Values& acc) -> Values {
            return Values{fAdd(acc[0], fMul(g.scratchLoad(vecCell(vecOff, r)), g.scratchLoad(cell(tOff, r, n, j))))};
          })[0];
          const Value factor = fMul(tau, dot);
          g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
            const Index addr = cell(tOff, r, n, j);
            const Value vr = g.scratchLoad(vecCell(vecOff, r));
            condStore(addr, inCol, fSub(g.scratchLoad(addr), fMul(factor, vr)));
            return Values{};
          });
          return Values{g.apply(graphs.counterNext, Values{jNum})};
        });
        // Clean sub-subdiagonal column `col`.
        condStore(cell(tOff, colP1Idx, n, col), fGt(tau, zero), alpha);
        g.loop(n, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
          const Value rNum = rv[0];
          condStore(cell(tOff, r, n, col), fAnd(hasWork, fGe(rNum, colP2)), zero);
          return Values{g.apply(graphs.counterNext, Values{rNum})};
        });
        // Right similarity: T = T (I - tau v v^T) and Q = Q (I - tau v v^T).
        g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
          const Value dotT = g.loop(n, Values{zero}, [&](const Index& j, const Values& acc) -> Values {
            return Values{fAdd(acc[0], fMul(g.scratchLoad(cell(tOff, r, n, j)), g.scratchLoad(vecCell(vecOff, j))))};
          })[0];
          const Value dotQ = g.loop(n, Values{zero}, [&](const Index& j, const Values& acc) -> Values {
            return Values{fAdd(acc[0], fMul(g.scratchLoad(cell(qOff, r, n, j)), g.scratchLoad(vecCell(vecOff, j))))};
          })[0];
          const Value facT = fMul(tau, dotT);
          const Value facQ = fMul(tau, dotQ);
          g.loop(n, Values{}, [&](const Index& j, const Values&) -> Values {
            const Value vj = g.scratchLoad(vecCell(vecOff, j));
            const Index tAddr = cell(tOff, r, n, j);
            const Index qAddr = cell(qOff, r, n, j);
            g.scratchStore(tAddr, fSub(g.scratchLoad(tAddr), fMul(facT, vj)));
            g.scratchStore(qAddr, fSub(g.scratchLoad(qAddr), fMul(facQ, vj)));
            return Values{};
          });
          return Values{};
        });
        return Values{g.apply(graphs.counterNext, Values{colNum})};
      });
    }

    // 2. Francis double-shift implicit QR algorithm on upper Hessenberg T.
    const LongType maxIters = 40 * n;
    g.loop(maxIters, Values{g.constant(static_cast<double>(n - 1)), zero, zero},
           [&](const Index&, const Values& state) -> Values {
             const Value iuVal = state[0];
             const Value iterVal = state[1];
             const Value shiftVal = state[2];
             const Value active = fAnd(hasWork, fGe(iuVal, zero));
             const Index iuIdx = clampIdx(iuVal, n - 1);
             const Value ium1Val = fSub(iuVal, one);
             const Index ium1Idx = clampIdx(ium1Val, n - 1);
             const Value ium2Val = fSub(iuVal, two);
             const Index ium2Idx = clampIdx(ium2Val, n - 1);

             // Find largest il <= iu with negligible subdiagonal T[il, il - 1].
             const Value ilVal = g.loop(n, Values{zero, zero}, [&](const Index& i, const Values& iv) -> Values {
               const Value iNum = iv[1];
               const Index im1Idx = clampIdx(fSub(iNum, one), n - 1);
               const Value sub = fAbs(g.scratchLoad(cell(tOff, i, n, im1Idx)));
               const Value diagSum = fAdd(fAbs(g.scratchLoad(cell(tOff, im1Idx, n, im1Idx))),
                                          fAbs(g.scratchLoad(cell(tOff, i, n, i))));
               const Value small = fLe(sub, fMax(minPos, fMul(eps, diagSum)));
               const Value hit = fAnd(fAnd(fGt(iNum, zero), fLe(iNum, iuVal)), small);
               return Values{fSel(hit, iNum, iv[0]), g.apply(graphs.counterNext, Values{iNum})};
             })[0];

             const Value is1x1 = fAnd(active, fEq(ilVal, iuVal));
             const Value is2x2 = fAnd(active, fEq(ilVal, ium1Val));
             const Value isStep = fAnd(active, fLt(ilVal, ium1Val));

             // Case 1: 1x1 block deflated.
             condStore(cell(tOff, iuIdx, n, iuIdx), is1x1,
                       fAdd(g.scratchLoad(cell(tOff, iuIdx, n, iuIdx)), shiftVal));
             condStore(cell(tOff, iuIdx, n, ium1Idx), fAnd(is1x1, fGt(iuVal, zero)), zero);

             // Case 2: 2x2 block deflated (split via Givens rotation if eigenvalues are real).
             const Index t00Addr = cell(tOff, ium1Idx, n, ium1Idx);
             const Index t01Addr = cell(tOff, ium1Idx, n, iuIdx);
             const Index t10Addr = cell(tOff, iuIdx, n, ium1Idx);
             const Index t11Addr = cell(tOff, iuIdx, n, iuIdx);
             const Value a2 = fAdd(g.scratchLoad(t00Addr), shiftVal);
             const Value d2 = fAdd(g.scratchLoad(t11Addr), shiftVal);
             const Value b2 = g.scratchLoad(t01Addr);
             const Value c2 = g.scratchLoad(t10Addr);
             condStore(t00Addr, is2x2, a2);
             condStore(t11Addr, is2x2, d2);
             const Value p2 = fMul(half, fSub(a2, d2));
             const Value q2 = fAdd(fMul(p2, p2), fMul(b2, c2));
             const Value isReal2 = fAnd(is2x2, fGe(q2, zero));
             const Value z2 = fSafeSqrt(q2);
             const Value gP = fSel(fGe(p2, zero), fAdd(p2, z2), fSub(p2, z2));
             const Value r2 = fSafeSqrt(fAdd(fMul(gP, gP), fMul(c2, c2)));
             const Value doGivens = fAnd(isReal2, fGt(r2, zero));
             const Value cs2 = fSel(doGivens, fSafeDiv(gP, r2), one);
             const Value sn2 = fSel(doGivens, fNeg(fSafeDiv(c2, r2)), zero);
             g.loop(n, Values{zero}, [&](const Index& col, const Values& cv) -> Values {
               const Value colNum = cv[0];
               const Value applyL = fAnd(doGivens, fGe(colNum, ium1Val));
               const Index a0 = cell(tOff, ium1Idx, n, col);
               const Index a1 = cell(tOff, iuIdx, n, col);
               const Value v0 = g.scratchLoad(a0);
               const Value v1 = g.scratchLoad(a1);
               condStore(a0, applyL, fSub(fMul(cs2, v0), fMul(sn2, v1)));
               condStore(a1, applyL, fAdd(fMul(sn2, v0), fMul(cs2, v1)));
               return Values{g.apply(graphs.counterNext, Values{colNum})};
             });
             g.loop(n, Values{zero}, [&](const Index& row, const Values& rv) -> Values {
               const Value rowNum = rv[0];
               const Value applyRT = fAnd(doGivens, fLe(rowNum, iuVal));
               const Index a0 = cell(tOff, row, n, ium1Idx);
               const Index a1 = cell(tOff, row, n, iuIdx);
               const Value v0 = g.scratchLoad(a0);
               const Value v1 = g.scratchLoad(a1);
               condStore(a0, applyRT, fSub(fMul(v0, cs2), fMul(v1, sn2)));
               condStore(a1, applyRT, fAdd(fMul(v0, sn2), fMul(v1, cs2)));
               const Index q0 = cell(qOff, row, n, ium1Idx);
               const Index q1 = cell(qOff, row, n, iuIdx);
               const Value u0 = g.scratchLoad(q0);
               const Value u1 = g.scratchLoad(q1);
               condStore(q0, doGivens, fSub(fMul(u0, cs2), fMul(u1, sn2)));
               condStore(q1, doGivens, fAdd(fMul(u0, sn2), fMul(u1, cs2)));
               return Values{g.apply(graphs.counterNext, Values{rowNum})};
             });
             condStore(t10Addr, isReal2, zero);
             condStore(cell(tOff, ium1Idx, n, ium2Idx), fAnd(is2x2, fGt(iuVal, one)), zero);

             // Case 3: Francis double-shift implicit QR bulge chase on [il .. iu] (requires n >= 3).
             Value nextShift = shiftVal;
             if (n > 2) {
               const Value exc10 = fAnd(isStep, fOr(fEq(iterVal, g.constant(10.0)), fEq(iterVal, g.constant(20.0))));
               const Value diagIu = g.scratchLoad(cell(tOff, iuIdx, n, iuIdx));
               const Value diagIum1 = g.scratchLoad(cell(tOff, ium1Idx, n, ium1Idx));
               const Value subProd =
                   fMul(g.scratchLoad(cell(tOff, iuIdx, n, ium1Idx)), g.scratchLoad(cell(tOff, ium1Idx, n, iuIdx)));
               nextShift = fSel(exc10, fAdd(shiftVal, diagIu), shiftVal);
               g.loop(n, Values{zero}, [&](const Index& i, const Values& iv) -> Values {
                 const Value iNum = iv[0];
                 const Index dAddr = cell(tOff, i, n, i);
                 condStore(dAddr, fAnd(exc10, fLe(iNum, iuVal)), fSub(g.scratchLoad(dAddr), diagIu));
                 return Values{g.apply(graphs.counterNext, Values{iNum})};
               });
               const Value excS = fAdd(fAbs(g.scratchLoad(cell(tOff, iuIdx, n, ium1Idx))),
                                       fAbs(g.scratchLoad(cell(tOff, ium1Idx, n, ium2Idx))));
               const Value s0 = fSel(exc10, fMul(g.constant(0.75), excS), diagIu);
               const Value s1 = fSel(exc10, fMul(g.constant(0.75), excS), diagIum1);
               const Value s2 = fSel(exc10, fMul(g.constant(-0.4375), fMul(excS, excS)), subProd);

               const Index ilIdx = clampIdx(ilVal, n - 1);
               const Index ilP1Idx = clampIdx(fAdd(ilVal, one), n - 1);
               const Index ilP2Idx = clampIdx(fAdd(ilVal, two), n - 1);
               const Value mm = g.scratchLoad(cell(tOff, ilIdx, n, ilIdx));
               const Value rr = fSub(s0, mm);
               const Value ss = fSub(s1, mm);
               const Value subIl = g.scratchLoad(cell(tOff, ilP1Idx, n, ilIdx));
               const Value h0 = fAdd(fSafeDiv(fSub(fMul(rr, ss), s2), subIl), g.scratchLoad(cell(tOff, ilIdx, n, ilP1Idx)));
               const Value h1 = fSub(fSub(fSub(g.scratchLoad(cell(tOff, ilP1Idx, n, ilP1Idx)), mm), rr), ss);
               const Value h2 = g.scratchLoad(cell(tOff, ilP2Idx, n, ilP1Idx));

               // Chase 3-element Householder reflector k = il .. iu - 2.
               g.loop(n - 2, Values{zero}, [&](const Index& k, const Values& kv) -> Values {
                 const Value kNum = kv[0];
                 const Value activeK = fAnd(isStep, fAnd(fGe(kNum, ilVal), fLe(kNum, ium2Val)));
                 const Value firstK = fEq(kNum, ilVal);
                 const Index km1Idx = clampIdx(fSub(kNum, one), n - 1);
                 const Index kp1Idx = clampIdx(fAdd(kNum, one), n - 1);
                 const Index kp2Idx = clampIdx(fAdd(kNum, two), n - 1);
                 const Value x0 = fSel(firstK, h0, g.scratchLoad(cell(tOff, k, n, km1Idx)));
                 const Value x1 = fSel(firstK, h1, g.scratchLoad(cell(tOff, kp1Idx, n, km1Idx)));
                 const Value x2 = fSel(firstK, h2, g.scratchLoad(cell(tOff, kp2Idx, n, km1Idx)));
                 const Value n2 = fAdd(fMul(x0, x0), fAdd(fMul(x1, x1), fMul(x2, x2)));
                 const Value nm = fSafeSqrt(n2);
                 const Value alp = fSel(fGe(x0, zero), fNeg(nm), nm);
                 const Value v0 = fSub(x0, alp);
                 const Value vn2 = fAdd(fMul(v0, v0), fAdd(fMul(x1, x1), fMul(x2, x2)));
                 const Value doH = fAnd(activeK, fGt(vn2, minPos));
                 const Value tauH = fSel(doH, fSafeDiv(two, vn2), zero);
                 const Value updateSub = fAnd(doH, fNot(firstK));
                 condStore(cell(tOff, k, n, km1Idx), updateSub, alp);
                 condStore(cell(tOff, kp1Idx, n, km1Idx), updateSub, zero);
                 condStore(cell(tOff, kp2Idx, n, km1Idx), updateSub, zero);
                 // Left apply to T[k..k+2, k..n-1].
                 g.loop(n, Values{zero}, [&](const Index& j, const Values& jv) -> Values {
                   const Value jNum = jv[0];
                   const Value inJ = fAnd(doH, fGe(jNum, kNum));
                   const Index a0 = cell(tOff, k, n, j);
                   const Index a1 = cell(tOff, kp1Idx, n, j);
                   const Index a2 = cell(tOff, kp2Idx, n, j);
                   const Value t0 = g.scratchLoad(a0), t1 = g.scratchLoad(a1), t2 = g.scratchLoad(a2);
                   const Value fac = fMul(tauH, fAdd(fMul(v0, t0), fAdd(fMul(x1, t1), fMul(x2, t2))));
                   condStore(a0, inJ, fSub(t0, fMul(fac, v0)));
                   condStore(a1, inJ, fSub(t1, fMul(fac, x1)));
                   condStore(a2, inJ, fSub(t2, fMul(fac, x2)));
                   return Values{g.apply(graphs.counterNext, Values{jNum})};
                 });
                 // Right apply to T[0..min(iu, k+3), k..k+2] and Q[0..n-1, k..k+2].
                 const Value rMax = fMin(iuVal, fAdd(kNum, g.constant(3.0)));
                 g.loop(n, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
                   const Value rNum = rv[0];
                   const Value inR = fAnd(doH, fLe(rNum, rMax));
                   const Index a0 = cell(tOff, r, n, k);
                   const Index a1 = cell(tOff, r, n, kp1Idx);
                   const Index a2 = cell(tOff, r, n, kp2Idx);
                   const Value t0 = g.scratchLoad(a0), t1 = g.scratchLoad(a1), t2 = g.scratchLoad(a2);
                   const Value facT = fMul(tauH, fAdd(fMul(t0, v0), fAdd(fMul(t1, x1), fMul(t2, x2))));
                   condStore(a0, inR, fSub(t0, fMul(facT, v0)));
                   condStore(a1, inR, fSub(t1, fMul(facT, x1)));
                   condStore(a2, inR, fSub(t2, fMul(facT, x2)));
                   const Index q0 = cell(qOff, r, n, k);
                   const Index q1 = cell(qOff, r, n, kp1Idx);
                   const Index q2 = cell(qOff, r, n, kp2Idx);
                   const Value u0 = g.scratchLoad(q0), u1 = g.scratchLoad(q1), u2 = g.scratchLoad(q2);
                   const Value facQ = fMul(tauH, fAdd(fMul(u0, v0), fAdd(fMul(u1, x1), fMul(u2, x2))));
                   condStore(q0, doH, fSub(u0, fMul(facQ, v0)));
                   condStore(q1, doH, fSub(u1, fMul(facQ, x1)));
                   condStore(q2, doH, fSub(u2, fMul(facQ, x2)));
                   return Values{g.apply(graphs.counterNext, Values{rNum})};
                 });
                 return Values{g.apply(graphs.counterNext, Values{kNum})};
               });

               // Final 2-element Householder reflector at rows (iu - 1, iu).
               const Value y0 = g.scratchLoad(cell(tOff, ium1Idx, n, ium2Idx));
               const Value y1 = g.scratchLoad(cell(tOff, iuIdx, n, ium2Idx));
               const Value yn = fSafeSqrt(fAdd(fMul(y0, y0), fMul(y1, y1)));
               const Value yAlp = fSel(fGe(y0, zero), fNeg(yn), yn);
               const Value w0 = fSub(y0, yAlp);
               const Value wn2 = fAdd(fMul(w0, w0), fMul(y1, y1));
               const Value doH2 = fAnd(isStep, fGt(wn2, minPos));
               const Value tau2 = fSel(doH2, fSafeDiv(two, wn2), zero);
               condStore(cell(tOff, ium1Idx, n, ium2Idx), doH2, yAlp);
               condStore(cell(tOff, iuIdx, n, ium2Idx), doH2, zero);
               g.loop(n, Values{zero}, [&](const Index& j, const Values& jv) -> Values {
                 const Value jNum = jv[0];
                 const Value inJ = fAnd(doH2, fGe(jNum, ium1Val));
                 const Index a0 = cell(tOff, ium1Idx, n, j);
                 const Index a1 = cell(tOff, iuIdx, n, j);
                 const Value t0 = g.scratchLoad(a0), t1 = g.scratchLoad(a1);
                 const Value fac = fMul(tau2, fAdd(fMul(w0, t0), fMul(y1, t1)));
                 condStore(a0, inJ, fSub(t0, fMul(fac, w0)));
                 condStore(a1, inJ, fSub(t1, fMul(fac, y1)));
                 return Values{g.apply(graphs.counterNext, Values{jNum})};
               });
               g.loop(n, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
                 const Value rNum = rv[0];
                 const Value inR = fAnd(doH2, fLe(rNum, iuVal));
                 const Index a0 = cell(tOff, r, n, ium1Idx);
                 const Index a1 = cell(tOff, r, n, iuIdx);
                 const Value t0 = g.scratchLoad(a0), t1 = g.scratchLoad(a1);
                 const Value facT = fMul(tau2, fAdd(fMul(t0, w0), fMul(t1, y1)));
                 condStore(a0, inR, fSub(t0, fMul(facT, w0)));
                 condStore(a1, inR, fSub(t1, fMul(facT, y1)));
                 const Index q0 = cell(qOff, r, n, ium1Idx);
                 const Index q1 = cell(qOff, r, n, iuIdx);
                 const Value u0 = g.scratchLoad(q0), u1 = g.scratchLoad(q1);
                 const Value facQ = fMul(tau2, fAdd(fMul(u0, w0), fMul(u1, y1)));
                 condStore(q0, doH2, fSub(u0, fMul(facQ, w0)));
                 condStore(q1, doH2, fSub(u1, fMul(facQ, y1)));
                 return Values{g.apply(graphs.counterNext, Values{rNum})};
               });
               // Enforce strict zeros below the first subdiagonal inside the active block.
               g.loop(n, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
                 const Value rNum = rv[0];
                 g.loop(n, Values{zero}, [&](const Index& c, const Values& cv) -> Values {
                   const Value cNum = cv[0];
                   const Value subSub = fAnd(isStep, fGe(rNum, fAdd(cNum, two)));
                   condStore(cell(tOff, r, n, c), subSub, zero);
                   return Values{g.apply(graphs.counterNext, Values{cNum})};
                 });
                 return Values{g.apply(graphs.counterNext, Values{rNum})};
               });
             }

             const Value nextIu =
                 fSel(is1x1, fSub(iuVal, one), fSel(is2x2, fSub(iuVal, two), iuVal));
             const Value nextIter =
                 fSel(isStep, fAdd(iterVal, one), fSel(fOr(is1x1, is2x2), zero, iterVal));
             return Values{nextIu, nextIter, nextShift};
           });

    // 3. Rescale T by `scale`.
    g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        const Index addr = cell(tOff, r, n, c);
        g.scratchStore(addr, fMul(g.scratchLoad(addr), safeScale));
        return Values{};
      });
      return Values{};
    });
  }

  // helpers/impl/EigenValsAndVecs.cpp: real Schur -> eigenvalues [n, 2] and unit eigenvectors [n, n, 2].
  // Scratch: T [n * n], Q [n * n], vals [2 * n], vec [n].
  void eig() {
    const LongType n = s.n;
    const LongType tOff = 0;
    const LongType qOff = n * n;
    const LongType valsOff = 2 * n * n;
    const LongType vecOff = valsOff + 2 * n;
    const Value zero = g.constant(0.0);
    const Value one = g.constant(1.0);
    const Value two = g.constant(2.0);
    const Value half = g.constant(0.5);
    const Value eps = g.constant(workEps());

    copyIn(0, n, n, tOff, false);
    realSchur(tOff, qOff, vecOff);

    // Step 1: calcEigenVals from quasi-upper-triangular T into valsOff [n, 2].
    g.loop(n, Values{zero, zero}, [&](const Index& i, const Values& st) -> Values {
      const Value skip = st[0];
      const Value iNum = st[1];
      const Value hasNext = fLt(fAdd(iNum, one), g.constant(static_cast<double>(n)));
      const Index ip1Idx = clampIdx(fAdd(iNum, one), n - 1);
      const Value sub = fSel(hasNext, g.scratchLoad(cell(tOff, ip1Idx, n, i)), zero);
      const Value is2x2 = fAnd(fNot(skip), fAnd(hasNext, fNe(sub, zero)));
      const Value is1x1 = fAnd(fNot(skip), fNot(is2x2));
      const Value tii = g.scratchLoad(cell(tOff, i, n, i));
      const Value tip1 = g.scratchLoad(cell(tOff, ip1Idx, n, ip1Idx));
      const Value t01 = g.scratchLoad(cell(tOff, i, n, ip1Idx));
      const Value p = fMul(half, fSub(tii, tip1));
      const Value maxv = fMax(fAbs(p), fMax(fAbs(sub), fAbs(t01)));
      const Value p0 = fSafeDiv(p, maxv);
      const Value s0 = fSafeDiv(sub, maxv);
      const Value s1 = fSafeDiv(t01, maxv);
      const Value z = fMul(maxv, fSafeSqrt(fAbs(fAdd(fMul(p0, p0), fMul(s0, s1)))));
      const Value re2 = fAdd(tip1, p);
      condStore(cell(valsOff, i, 2, g.index(0)), is1x1, tii);
      condStore(cell(valsOff, i, 2, g.index(1)), is1x1, zero);
      condStore(cell(valsOff, i, 2, g.index(0)), is2x2, re2);
      condStore(cell(valsOff, i, 2, g.index(1)), is2x2, z);
      condStore(cell(valsOff, ip1Idx, 2, g.index(0)), is2x2, re2);
      condStore(cell(valsOff, ip1Idx, 2, g.index(1)), is2x2, fNeg(z));
      return Values{is2x2, g.apply(graphs.counterNext, Values{iNum})};
    });

    // Step 2: calcPseudoEigenVecs (EigenValsAndVecs.cpp:112-265) in place in upper triangle of T.
    const Value tNorm = g.loop(n, Values{zero, zero}, [&](const Index& j, const Values& jv) -> Values {
      const Value jNum = jv[1];
      const Value colStart = fMax(fSub(jNum, one), zero);
      const Value rowSum = g.loop(n, Values{jv[0], zero}, [&](const Index& k, const Values& kv) -> Values {
        const Value kNum = kv[1];
        const Value v = fAbs(g.scratchLoad(cell(tOff, j, n, k)));
        return Values{fAdd(kv[0], fSel(fGe(kNum, colStart), v, zero)), g.apply(graphs.counterNext, Values{kNum})};
      })[0];
      return Values{rowSum, g.apply(graphs.counterNext, Values{jNum})};
    })[0];
    const Value hasNorm = fNe(tNorm, zero);

    g.loop(n, Values{zero, zero}, [&](const Index&, const Values& colState) -> Values {
      const Value skipCol = colState[0];
      const Value stepNum = colState[1];
      const Value colNum = fSub(g.constant(static_cast<double>(n - 1)), stepNum);
      const Index colIdx = clampIdx(colNum, n - 1);
      const Value colM1Num = fSub(colNum, one);
      const Index colM1Idx = clampIdx(colM1Num, n - 1);
      const Value p = g.scratchLoad(cell(valsOff, colIdx, 2, g.index(0)));
      const Value q = g.scratchLoad(cell(valsOff, colIdx, 2, g.index(1)));
      const Value activeCol = fAnd(hasNorm, fNot(skipCol));
      const Value isReal = fAnd(activeCol, fEq(q, zero));
      const Value isCplx = fAnd(activeCol, fAnd(fLt(q, zero), fGt(colNum, zero)));

      // Real eigenvalue back-substitution into column `colIdx` of T.
      condStore(cell(tOff, colIdx, n, colIdx), isReal, one);
      g.loop(n, Values{zero, zero, colNum, zero}, [&](const Index&, const Values& rSt) -> Values {
        const Value lastr = rSt[0], lastw = rSt[1], lVal = rSt[2], sIdx = rSt[3];
        const Value iNum = fSub(fSub(colNum, one), sIdx);
        const Value validI = fAnd(isReal, fGe(iNum, zero));
        const Index iIdx = clampIdx(iNum, n - 1);
        const Index ip1Idx = clampIdx(fAdd(iNum, one), n - 1);
        const Value w = fSub(g.scratchLoad(cell(tOff, iIdx, n, iIdx)), p);
        const Value rSum = g.loop(n, Values{zero, zero}, [&](const Index& k, const Values& kv) -> Values {
          const Value kNum = kv[1];
          const Value inK = fAnd(fGe(kNum, lVal), fLe(kNum, colNum));
          const Value term = fMul(g.scratchLoad(cell(tOff, iIdx, n, k)), g.scratchLoad(cell(tOff, k, n, colIdx)));
          return Values{fAdd(kv[0], fSel(inK, term, zero)), g.apply(graphs.counterNext, Values{kNum})};
        })[0];
        const Value imI = g.scratchLoad(cell(valsOff, iIdx, 2, g.index(1)));
        const Value negIm = fLt(imI, zero);
        const Value solveHere = fAnd(validI, fNot(negIm));
        const Value realI = fEq(imI, zero);
        const Value tReal = fNeg(fSafeDiv(rSum, fSel(fNe(w, zero), w, fMul(eps, tNorm))));
        const Value x = g.scratchLoad(cell(tOff, iIdx, n, ip1Idx));
        const Value y = g.scratchLoad(cell(tOff, ip1Idx, n, iIdx));
        const Value dRe = fSub(g.scratchLoad(cell(valsOff, iIdx, 2, g.index(0))), p);
        const Value denom = fAdd(fMul(dRe, dRe), fMul(imI, imI));
        const Value tC = fSafeDiv(fSub(fMul(x, lastr), fMul(lastw, rSum)), denom);
        const Value tNext1 = fSafeDiv(fSub(fNeg(rSum), fMul(w, tC)), x);
        const Value tNext2 = fSafeDiv(fSub(fNeg(lastr), fMul(y, tC)), lastw);
        const Value tNext = fSel(fGt(fAbs(x), fAbs(lastw)), tNext1, tNext2);
        condStore(cell(tOff, iIdx, n, colIdx), solveHere, fSel(realI, tReal, tC));
        condStore(cell(tOff, ip1Idx, n, colIdx), fAnd(solveHere, fNot(realI)), tNext);
        const Value tMag = fAbs(g.scratchLoad(cell(tOff, iIdx, n, colIdx)));
        const Value rescale = fAnd(solveHere, fGt(fMul(fMul(eps, tMag), tMag), one));
        g.loop(n, Values{zero}, [&](const Index& rr, const Values& rrv) -> Values {
          const Value rrNum = rrv[0];
          const Index addr = cell(tOff, rr, n, colIdx);
          condStore(addr, fAnd(rescale, fGe(rrNum, iNum)), fSafeDiv(g.scratchLoad(addr), tMag));
          return Values{g.apply(graphs.counterNext, Values{rrNum})};
        });
        const Value nextLastr = fSel(fAnd(validI, negIm), rSum, lastr);
        const Value nextLastw = fSel(fAnd(validI, negIm), w, lastw);
        const Value nextL = fSel(solveHere, iNum, lVal);
        return Values{nextLastr, nextLastw, nextL, g.apply(graphs.counterNext, Values{sIdx})};
      });

      // Complex conjugate pair back-substitution into columns (col - 1, col) of T.
      const Value subCol = g.scratchLoad(cell(tOff, colIdx, n, colM1Idx));
      const Value supCol = g.scratchLoad(cell(tOff, colM1Idx, n, colIdx));
      const Value gtBranch = fGt(fAbs(subCol), fAbs(supCol));
      Value cdR, cdI;
      complexDiv(zero, fNeg(supCol), fSub(g.scratchLoad(cell(tOff, colM1Idx, n, colM1Idx)), p), q, cdR, cdI);
      const Value initR = fSel(gtBranch, fSafeDiv(q, subCol), cdR);
      const Value initI =
          fSel(gtBranch, fNeg(fSafeDiv(fSub(g.scratchLoad(cell(tOff, colIdx, n, colIdx)), p), subCol)), cdI);
      condStore(cell(tOff, colM1Idx, n, colM1Idx), isCplx, initR);
      condStore(cell(tOff, colM1Idx, n, colIdx), isCplx, initI);
      condStore(cell(tOff, colIdx, n, colM1Idx), isCplx, zero);
      condStore(cell(tOff, colIdx, n, colIdx), isCplx, one);
      g.loop(n, Values{zero, zero, zero, colM1Num, zero}, [&](const Index&, const Values& cSt) -> Values {
        const Value lastra = cSt[0], lastsa = cSt[1], lastw = cSt[2], lVal = cSt[3], sIdx = cSt[4];
        const Value iNum = fSub(fSub(colNum, two), sIdx);
        const Value validI = fAnd(isCplx, fGe(iNum, zero));
        const Index iIdx = clampIdx(iNum, n - 1);
        const Index ip1Idx = clampIdx(fAdd(iNum, one), n - 1);
        const Values rs = g.loop(n, Values{zero, zero, zero}, [&](const Index& k, const Values& kv) -> Values {
          const Value kNum = kv[2];
          const Value inK = fAnd(fGe(kNum, lVal), fLe(kNum, colNum));
          const Value tik = g.scratchLoad(cell(tOff, iIdx, n, k));
          return Values{fAdd(kv[0], fSel(inK, fMul(tik, g.scratchLoad(cell(tOff, k, n, colM1Idx))), zero)),
                        fAdd(kv[1], fSel(inK, fMul(tik, g.scratchLoad(cell(tOff, k, n, colIdx))), zero)),
                        g.apply(graphs.counterNext, Values{kNum})};
        });
        const Value ra = rs[0], sa = rs[1];
        const Value w = fSub(g.scratchLoad(cell(tOff, iIdx, n, iIdx)), p);
        const Value imI = g.scratchLoad(cell(valsOff, iIdx, 2, g.index(1)));
        const Value negIm = fLt(imI, zero);
        const Value solveHere = fAnd(validI, fNot(negIm));
        const Value realI = fEq(imI, zero);
        Value r1, i1;
        complexDiv(fNeg(ra), fNeg(sa), w, q, r1, i1);
        const Value x = g.scratchLoad(cell(tOff, iIdx, n, ip1Idx));
        const Value y = g.scratchLoad(cell(tOff, ip1Idx, n, iIdx));
        const Value dRe = fSub(g.scratchLoad(cell(valsOff, iIdx, 2, g.index(0))), p);
        Value vr = fSub(fAdd(fMul(dRe, dRe), fMul(imI, imI)), fMul(q, q));
        const Value vi = fMul(fMul(dRe, two), q);
        const Value vrZero = fAnd(fEq(vr, zero), fEq(vi, zero));
        vr = fSel(vrZero,
                  fMul(fMul(eps, tNorm),
                       fAdd(fAbs(w), fAdd(fAbs(q), fAdd(fAbs(x), fAdd(fAbs(y), fAbs(lastw)))))),
                  vr);
        Value r2, i2;
        complexDiv(fAdd(fSub(fMul(x, lastra), fMul(lastw, ra)), fMul(q, sa)),
                   fSub(fSub(fMul(x, lastsa), fMul(lastw, sa)), fMul(q, ra)), vr, vi, r2, i2);
        const Value tiR = fSel(realI, r1, r2);
        const Value tiI = fSel(realI, i1, i2);
        condStore(cell(tOff, iIdx, n, colM1Idx), solveHere, tiR);
        condStore(cell(tOff, iIdx, n, colIdx), solveHere, tiI);
        Value nR2, nI2;
        complexDiv(fSub(fNeg(lastra), fMul(y, tiR)), fSub(fNeg(lastsa), fMul(y, tiI)), lastw, q, nR2, nI2);
        const Value nR1 = fSafeDiv(fAdd(fSub(fNeg(ra), fMul(w, tiR)), fMul(q, tiI)), x);
        const Value nI1 = fSafeDiv(fSub(fSub(fNeg(sa), fMul(w, tiI)), fMul(q, tiR)), x);
        const Value xBig = fGt(fAbs(x), fAdd(fAbs(lastw), fAbs(q)));
        condStore(cell(tOff, ip1Idx, n, colM1Idx), fAnd(solveHere, fNot(realI)), fSel(xBig, nR1, nR2));
        condStore(cell(tOff, ip1Idx, n, colIdx), fAnd(solveHere, fNot(realI)), fSel(xBig, nI1, nI2));
        const Value tMag = fMax(fAbs(g.scratchLoad(cell(tOff, iIdx, n, colM1Idx))),
                                fAbs(g.scratchLoad(cell(tOff, iIdx, n, colIdx))));
        const Value rescale = fAnd(solveHere, fGt(fMul(fMul(eps, tMag), tMag), one));
        g.loop(n, Values{zero}, [&](const Index& rr, const Values& rrv) -> Values {
          const Value rrNum = rrv[0];
          const Value inR = fAnd(rescale, fGe(rrNum, iNum));
          const Index a0 = cell(tOff, rr, n, colM1Idx);
          const Index a1 = cell(tOff, rr, n, colIdx);
          condStore(a0, inR, fSafeDiv(g.scratchLoad(a0), tMag));
          condStore(a1, inR, fSafeDiv(g.scratchLoad(a1), tMag));
          return Values{g.apply(graphs.counterNext, Values{rrNum})};
        });
        const Value nextLastra = fSel(fAnd(validI, negIm), ra, lastra);
        const Value nextLastsa = fSel(fAnd(validI, negIm), sa, lastsa);
        const Value nextLastw = fSel(fAnd(validI, negIm), w, lastw);
        const Value nextL = fSel(solveHere, iNum, lVal);
        return Values{nextLastra, nextLastsa, nextLastw, nextL, g.apply(graphs.counterNext, Values{sIdx})};
      });

      return Values{isCplx, g.apply(graphs.counterNext, Values{stepNum})};
    });

    // Multiply Q = Q * T_upper (from j = n - 1 down to 0, using vecOff as colBuf).
    g.loop(n, Values{zero}, [&](const Index&, const Values& sv) -> Values {
      const Value stepNum = sv[0];
      const Value jNum = fSub(g.constant(static_cast<double>(n - 1)), stepNum);
      const Index jIdx = clampIdx(jNum, n - 1);
      g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
        const Value sum = g.loop(n, Values{zero, zero}, [&](const Index& k, const Values& kv) -> Values {
          const Value kNum = kv[1];
          const Value term = fMul(g.scratchLoad(cell(qOff, r, n, k)), g.scratchLoad(cell(tOff, k, n, jIdx)));
          return Values{fAdd(kv[0], fSel(fLe(kNum, jNum), term, zero)), g.apply(graphs.counterNext, Values{kNum})};
        })[0];
        g.scratchStore(vecCell(vecOff, r), sum);
        return Values{};
      });
      g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
        condStore(cell(qOff, r, n, jIdx), hasNorm, g.scratchLoad(vecCell(vecOff, r)));
        return Values{};
      });
      return Values{g.apply(graphs.counterNext, Values{stepNum})};
    });

    // Step 3: Store eigenvalues [n, 2] and normalized eigenvectors [n, n, 2].
    const Value prec = fMul(two, eps);
    g.loop(n, Values{}, [&](const Index& j, const Values&) -> Values {
      g.store(0, at(j, g.index(0)), g.scratchLoad(cell(valsOff, j, 2, g.index(0))));
      g.store(0, at(j, g.index(1)), g.scratchLoad(cell(valsOff, j, 2, g.index(1))));
      return Values{};
    });
    g.loop(n, Values{zero, zero}, [&](const Index& j, const Values& jSt) -> Values {
      const Value prevCplx = jSt[0];
      const Value jNum = jSt[1];
      const Value reJ = g.scratchLoad(cell(valsOff, j, 2, g.index(0)));
      const Value imJ = g.scratchLoad(cell(valsOff, j, 2, g.index(1)));
      const Value isLast = fEq(fAdd(jNum, one), g.constant(static_cast<double>(n)));
      const Value isReal = fOr(fLe(fAbs(imJ), fMul(fAbs(reJ), prec)), isLast);
      const Value isCplxFirst = fAnd(fNot(prevCplx), fNot(isReal));
      const Index jm1Idx = clampIdx(fSub(jNum, one), n - 1);
      const Index jp1Idx = clampIdx(fAdd(jNum, one), n - 1);
      // Compute norm2 for real column j, complex pair (j, j+1), or conjugate pair (j-1, j).
      const Value norm2 = g.loop(n, Values{zero}, [&](const Index& i, const Values& acc) -> Values {
        const Value re = fSel(prevCplx, g.scratchLoad(cell(qOff, i, n, jm1Idx)), g.scratchLoad(cell(qOff, i, n, j)));
        const Value im = fSel(prevCplx, fNeg(g.scratchLoad(cell(qOff, i, n, j))),
                              fSel(isCplxFirst, g.scratchLoad(cell(qOff, i, n, jp1Idx)), zero));
        return Values{fAdd(acc[0], fAdd(fMul(re, re), fMul(im, im)))};
      })[0];
      const Value norm = fSafeSqrt(norm2);
      const Value hasN = fGt(norm2, zero);
      g.loop(n, Values{}, [&](const Index& i, const Values&) -> Values {
        const Value re = fSel(prevCplx, g.scratchLoad(cell(qOff, i, n, jm1Idx)), g.scratchLoad(cell(qOff, i, n, j)));
        const Value im = fSel(prevCplx, fNeg(g.scratchLoad(cell(qOff, i, n, j))),
                              fSel(isCplxFirst, g.scratchLoad(cell(qOff, i, n, jp1Idx)), zero));
        g.store(1, at3(i, j, g.index(0)), fSel(hasN, fSafeDiv(re, norm), re));
        g.store(1, at3(i, j, g.index(1)), fSel(hasN, fSafeDiv(im, norm), im));
        return Values{};
      });
      return Values{isCplxFirst, g.apply(graphs.counterNext, Values{jNum})};
    });
  }

  // Principal real matrix square root via real Schur form A = Q * T * Q^T and Bjorck-Hammarling recurrence.
  // Scratch: T [n * n], Q [n * n], U [n * n], vec [n], syl [20].
  void sqrtm() {
    const LongType n = s.n;
    const LongType tOff = 0;
    const LongType qOff = n * n;
    const LongType uOff = 2 * n * n;
    const LongType vecOff = 3 * n * n;
    const LongType sylOff = vecOff + n;
    const Value zero = g.constant(0.0);
    const Value one = g.constant(1.0);
    const Value two = g.constant(2.0);
    const Value half = g.constant(0.5);

    copyIn(0, n, n, tOff, false);
    realSchur(tOff, qOff, vecOff);

    // Zero U.
    g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        g.scratchStore(cell(uOff, r, n, c), zero);
        return Values{};
      });
      return Values{};
    });

    // 1. Diagonal 1x1 and 2x2 blocks of U (Higham Eq. 6.13 for 2x2 real Schur blocks).
    g.loop(n, Values{zero, zero}, [&](const Index& i, const Values& st) -> Values {
      const Value skip = st[0];
      const Value iNum = st[1];
      const Value hasNext = fLt(fAdd(iNum, one), g.constant(static_cast<double>(n)));
      const Index ip1Idx = clampIdx(fAdd(iNum, one), n - 1);
      const Value c2 = fSel(hasNext, g.scratchLoad(cell(tOff, ip1Idx, n, i)), zero);
      const Value is2x2 = fAnd(fNot(skip), fAnd(hasNext, fNe(c2, zero)));
      const Value is1x1 = fAnd(fNot(skip), fNot(is2x2));
      const Value a2 = g.scratchLoad(cell(tOff, i, n, i));
      const Value b2 = g.scratchLoad(cell(tOff, i, n, ip1Idx));
      const Value d2 = g.scratchLoad(cell(tOff, ip1Idx, n, ip1Idx));
      // 1x1 block: sqrt(a2) (returns NaN when a2 < 0).
      condStore(cell(uOff, i, n, i), is1x1, fSqrt(a2));
      // 2x2 block: theta +/- i*mu -> sqrt = alpha +/- i*beta -> U_block = alpha*I + (M - theta*I)/(2*alpha).
      const Value theta = fMul(half, fAdd(a2, d2));
      const Value diff = fMul(half, fSub(a2, d2));
      const Value mu = fSafeSqrt(fAbs(fAdd(fMul(diff, diff), fMul(b2, c2))));
      const Value rad = fSafeSqrt(fAdd(fMul(theta, theta), fMul(mu, mu)));
      const Value alphaPos = fSafeSqrt(fMul(half, fAdd(rad, theta)));
      const Value betaNeg = fSafeSqrt(fMul(half, fSub(rad, theta)));
      const Value alpha = fSel(fGe(theta, zero), alphaPos, fSafeDiv(mu, fMul(two, betaNeg)));
      const Value twoAlpha = fMul(two, alpha);
      condStore(cell(uOff, i, n, i), is2x2, fAdd(alpha, fSafeDiv(fSub(a2, theta), twoAlpha)));
      condStore(cell(uOff, i, n, ip1Idx), is2x2, fSafeDiv(b2, twoAlpha));
      condStore(cell(uOff, ip1Idx, n, i), is2x2, fSafeDiv(c2, twoAlpha));
      condStore(cell(uOff, ip1Idx, n, ip1Idx), is2x2, fAdd(alpha, fSafeDiv(fSub(d2, theta), twoAlpha)));
      return Values{is2x2, g.apply(graphs.counterNext, Values{iNum})};
    });

    // 2. Superdiagonal blocks via Bjorck-Hammarling recurrence (Sqrtm.cpp:179-290).
    if (n > 1) {
      g.loop(n - 1, Values{one}, [&](const Index&, const Values& jv) -> Values {
        const Value jNum = jv[0];
        const Index jIdx = clampIdx(jNum, n - 1);
        const Index jm1Idx = clampIdx(fSub(jNum, one), n - 1);
        const Index jp1Idx = clampIdx(fAdd(jNum, one), n - 1);
        const Value validJ = fEq(g.scratchLoad(cell(tOff, jIdx, n, jm1Idx)), zero);
        const Value jHasNext = fLt(fAdd(jNum, one), g.constant(static_cast<double>(n)));
        const Value j2 = fAnd(jHasNext, fNe(g.scratchLoad(cell(tOff, jp1Idx, n, jIdx)), zero));

        g.loop(n, Values{zero}, [&](const Index&, const Values& iv) -> Values {
          const Value stepNum = iv[0];
          const Value iNum = fSub(fSub(jNum, one), stepNum);
          const Value inRange = fAnd(validJ, fGe(iNum, zero));
          const Index iIdx = clampIdx(iNum, n - 1);
          const Index im1Idx = clampIdx(fSub(iNum, one), n - 1);
          const Index ip1Idx = clampIdx(fAdd(iNum, one), n - 1);
          const Value validI =
              fAnd(inRange, fOr(fEq(iNum, zero), fEq(g.scratchLoad(cell(tOff, iIdx, n, im1Idx)), zero)));
          const Value iHasNext = fLt(fAdd(iNum, one), g.constant(static_cast<double>(n)));
          const Value i2 = fAnd(iHasNext, fNe(g.scratchLoad(cell(tOff, ip1Idx, n, iIdx)), zero));

          // Accumulate C = T[i..i+i2, j..j+j2] - sum_{k = i+1+i2}^{j-1} U[i..i+i2, k] * U[k, j..j+j2].
          const Value kStart = fAdd(fAdd(iNum, one), i2);
          const Values prod = g.loop(n, Values{zero, zero, zero, zero, zero},
                                     [&](const Index& k, const Values& kv) -> Values {
                                       const Value kNum = kv[4];
                                       const Value inK = fAnd(fGe(kNum, kStart), fLt(kNum, jNum));
                                       const Value u0k = g.scratchLoad(cell(uOff, iIdx, n, k));
                                       const Value u1k = g.scratchLoad(cell(uOff, ip1Idx, n, k));
                                       const Value uk0 = g.scratchLoad(cell(uOff, k, n, jIdx));
                                       const Value uk1 = g.scratchLoad(cell(uOff, k, n, jp1Idx));
                                       return Values{fAdd(kv[0], fSel(inK, fMul(u0k, uk0), zero)),
                                                     fAdd(kv[1], fSel(inK, fMul(u0k, uk1), zero)),
                                                     fAdd(kv[2], fSel(inK, fMul(u1k, uk0), zero)),
                                                     fAdd(kv[3], fSel(inK, fMul(u1k, uk1), zero)),
                                                     g.apply(graphs.counterNext, Values{kNum})};
                                     });
          const Value c00 = fSub(g.scratchLoad(cell(tOff, iIdx, n, jIdx)), prod[0]);
          const Value c01 = fSub(g.scratchLoad(cell(tOff, iIdx, n, jp1Idx)), prod[1]);
          const Value c10 = fSub(g.scratchLoad(cell(tOff, ip1Idx, n, jIdx)), prod[2]);
          const Value c11 = fSub(g.scratchLoad(cell(tOff, ip1Idx, n, jp1Idx)), prod[3]);

          const Value a00 = g.scratchLoad(cell(uOff, iIdx, n, iIdx));
          const Value a01 = g.scratchLoad(cell(uOff, iIdx, n, ip1Idx));
          const Value a10 = g.scratchLoad(cell(uOff, ip1Idx, n, iIdx));
          const Value a11 = g.scratchLoad(cell(uOff, ip1Idx, n, ip1Idx));
          const Value b00 = g.scratchLoad(cell(uOff, jIdx, n, jIdx));
          const Value b01 = g.scratchLoad(cell(uOff, jIdx, n, jp1Idx));
          const Value b10 = g.scratchLoad(cell(uOff, jp1Idx, n, jIdx));
          const Value b11 = g.scratchLoad(cell(uOff, jp1Idx, n, jp1Idx));

          // Case 1x1: x00 = c00 / (a00 + b00).
          const Value is11 = fAnd(validI, fAnd(fNot(i2), fNot(j2)));
          condStore(cell(uOff, iIdx, n, jIdx), is11, fSafeDiv(c00, fAdd(a00, b00)));

          // Case 2x1: (A + b00 * I) * [x00; x10] = [c00; c10].
          const Value is21 = fAnd(validI, fAnd(i2, fNot(j2)));
          {
            const Value m00 = fAdd(a00, b00), m11 = fAdd(a11, b00);
            const Value det = fSub(fMul(m00, m11), fMul(a01, a10));
            condStore(cell(uOff, iIdx, n, jIdx), is21, fSafeDiv(fSub(fMul(m11, c00), fMul(a01, c10)), det));
            condStore(cell(uOff, ip1Idx, n, jIdx), is21, fSafeDiv(fSub(fMul(m00, c10), fMul(a10, c00)), det));
          }

          // Case 1x2: [x00, x01] * (B + a00 * I) = [c00, c01]  <=>  (B^T + a00 * I) * [x00; x01] = [c00; c01].
          const Value is12 = fAnd(validI, fAnd(fNot(i2), j2));
          {
            const Value m00 = fAdd(b00, a00), m11 = fAdd(b11, a00);
            const Value det = fSub(fMul(m00, m11), fMul(b10, b01));
            condStore(cell(uOff, iIdx, n, jIdx), is12, fSafeDiv(fSub(fMul(m11, c00), fMul(b10, c01)), det));
            condStore(cell(uOff, iIdx, n, jp1Idx), is12, fSafeDiv(fSub(fMul(m00, c01), fMul(b01, c00)), det));
          }

          // Case 2x2: 4x4 Sylvester system (A (+) B^T) * vec(X) = vec(C) in sylOff [16 + 4].
          const Value is22 = fAnd(validI, fAnd(i2, j2));
          if (n >= 4) {
            const LongType rhsOff = sylOff + 16;
            g.scratchStore(cell(sylOff, g.index(0), 4, g.index(0)), fAdd(a00, b00));
            g.scratchStore(cell(sylOff, g.index(0), 4, g.index(1)), b10);
            g.scratchStore(cell(sylOff, g.index(0), 4, g.index(2)), a01);
            g.scratchStore(cell(sylOff, g.index(0), 4, g.index(3)), zero);
            g.scratchStore(cell(sylOff, g.index(1), 4, g.index(0)), b01);
            g.scratchStore(cell(sylOff, g.index(1), 4, g.index(1)), fAdd(a00, b11));
            g.scratchStore(cell(sylOff, g.index(1), 4, g.index(2)), zero);
            g.scratchStore(cell(sylOff, g.index(1), 4, g.index(3)), a01);
            g.scratchStore(cell(sylOff, g.index(2), 4, g.index(0)), a10);
            g.scratchStore(cell(sylOff, g.index(2), 4, g.index(1)), zero);
            g.scratchStore(cell(sylOff, g.index(2), 4, g.index(2)), fAdd(a11, b00));
            g.scratchStore(cell(sylOff, g.index(2), 4, g.index(3)), b10);
            g.scratchStore(cell(sylOff, g.index(3), 4, g.index(0)), zero);
            g.scratchStore(cell(sylOff, g.index(3), 4, g.index(1)), a10);
            g.scratchStore(cell(sylOff, g.index(3), 4, g.index(2)), b01);
            g.scratchStore(cell(sylOff, g.index(3), 4, g.index(3)), fAdd(a11, b11));
            g.scratchStore(vecCell(rhsOff, g.index(0)), c00);
            g.scratchStore(vecCell(rhsOff, g.index(1)), c01);
            g.scratchStore(vecCell(rhsOff, g.index(2)), c10);
            g.scratchStore(vecCell(rhsOff, g.index(3)), c11);
            // Gaussian elimination with partial pivoting on 4x4 system.
            g.loop(4, Values{zero}, [&](const Index& col, const Values& cv) -> Values {
              const Value colNum = cv[0];
              const Values piv = g.loop(4, Values{g.constant(-1.0), colNum, zero},
                                        [&](const Index& r, const Values& rv) -> Values {
                                          const Value rNum = rv[2];
                                          const Value mag = fAbs(g.scratchLoad(cell(sylOff, r, 4, col)));
                                          const Value take = fAnd(fGe(rNum, colNum), fGt(mag, rv[0]));
                                          return Values{fSel(take, mag, rv[0]), fSel(take, rNum, rv[1]),
                                                        g.apply(graphs.counterNext, Values{rNum})};
                                        });
              const Index pivIdx = clampIdx(piv[1], 3);
              const Value doSwap = fNe(piv[1], colNum);
              g.loop(4, Values{}, [&](const Index& c, const Values&) -> Values {
                const Index aC = cell(sylOff, col, 4, c);
                const Index aP = cell(sylOff, pivIdx, 4, c);
                const Value vC = g.scratchLoad(aC), vP = g.scratchLoad(aP);
                condStore(aC, doSwap, vP);
                condStore(aP, doSwap, vC);
                return Values{};
              });
              {
                const Index rC = vecCell(rhsOff, col);
                const Index rP = vecCell(rhsOff, pivIdx);
                const Value vC = g.scratchLoad(rC), vP = g.scratchLoad(rP);
                condStore(rC, doSwap, vP);
                condStore(rP, doSwap, vC);
              }
              const Value diag = g.scratchLoad(cell(sylOff, col, 4, col));
              g.loop(4, Values{zero}, [&](const Index& r, const Values& rv) -> Values {
                const Value rNum = rv[0];
                const Value below = fGt(rNum, colNum);
                const Value mult = fSel(below, fSafeDiv(g.scratchLoad(cell(sylOff, r, 4, col)), diag), zero);
                g.loop(4, Values{}, [&](const Index& c, const Values&) -> Values {
                  const Index addr = cell(sylOff, r, 4, c);
                  condStore(addr, below,
                            fSub(g.scratchLoad(addr), fMul(mult, g.scratchLoad(cell(sylOff, col, 4, c)))));
                  return Values{};
                });
                const Index rAddr = vecCell(rhsOff, r);
                condStore(rAddr, below, fSub(g.scratchLoad(rAddr), fMul(mult, g.scratchLoad(vecCell(rhsOff, col)))));
                return Values{g.apply(graphs.counterNext, Values{rNum})};
              });
              return Values{g.apply(graphs.counterNext, Values{colNum})};
            });
            // Back-substitution on 4x4 upper triangular system.
            g.loop(4, Values{zero}, [&](const Index&, const Values& sv) -> Values {
              const Value rNum = fSub(g.constant(3.0), sv[0]);
              const Index rIdx = clampIdx(rNum, 3);
              const Value sum = g.loop(4, Values{g.scratchLoad(vecCell(rhsOff, rIdx)), zero},
                                       [&](const Index& c, const Values& cv) -> Values {
                                         const Value cNum = cv[1];
                                         const Value term = fMul(g.scratchLoad(cell(sylOff, rIdx, 4, c)),
                                                                 g.scratchLoad(vecCell(rhsOff, c)));
                                         return Values{fSub(cv[0], fSel(fGt(cNum, rNum), term, zero)),
                                                       g.apply(graphs.counterNext, Values{cNum})};
                                       })[0];
              g.scratchStore(vecCell(rhsOff, rIdx), fSafeDiv(sum, g.scratchLoad(cell(sylOff, rIdx, 4, rIdx))));
              return Values{g.apply(graphs.counterNext, Values{sv[0]})};
            });
            condStore(cell(uOff, iIdx, n, jIdx), is22, g.scratchLoad(vecCell(rhsOff, g.index(0))));
            condStore(cell(uOff, iIdx, n, jp1Idx), is22, g.scratchLoad(vecCell(rhsOff, g.index(1))));
            condStore(cell(uOff, ip1Idx, n, jIdx), is22, g.scratchLoad(vecCell(rhsOff, g.index(2))));
            condStore(cell(uOff, ip1Idx, n, jp1Idx), is22, g.scratchLoad(vecCell(rhsOff, g.index(3))));
          }
          return Values{g.apply(graphs.counterNext, Values{stepNum})};
        });
        return Values{g.apply(graphs.counterNext, Values{jNum})};
      });
    }

    // 3. Back-transform result = Q * U * Q^T (first T_tmp = Q * U into tOff, then store T_tmp * Q^T).
    g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        const Value sum = g.loop(n, Values{zero}, [&](const Index& k, const Values& acc) -> Values {
          return Values{fAdd(acc[0], fMul(g.scratchLoad(cell(qOff, r, n, k)), g.scratchLoad(cell(uOff, k, n, c))))};
        })[0];
        g.scratchStore(cell(tOff, r, n, c), sum);
        return Values{};
      });
      return Values{};
    });
    g.loop(n, Values{}, [&](const Index& r, const Values&) -> Values {
      g.loop(n, Values{}, [&](const Index& c, const Values&) -> Values {
        const Value sum = g.loop(n, Values{zero}, [&](const Index& k, const Values& acc) -> Values {
          return Values{fAdd(acc[0], fMul(g.scratchLoad(cell(tOff, r, n, k)), g.scratchLoad(cell(qOff, c, n, k))))};
        })[0];
        g.store(0, at(r, c), sum);
        return Values{};
      });
      return Values{};
    });
  }
};

// The program of `s.op` for the matrix at batch position `invocation` (or column-parallel Stage 1 for rectangular SVD).
template <typename Region>
void emitLinalgProgram(Region& g, const LinalgGeometry& s, const typename Region::Index& invocation,
                       int stagePart = 0) {
  const LinalgGraphs graphs = linalgGraphsOf(s);
  if (stagePart == 1 && s.svdParallelQApply()) {
    const LongType longCols = s.svdLongCols();
    const typename Region::Index batchIdx = g.div(invocation, g.index(longCols));
    const typename Region::Index colIdx = g.rem(invocation, g.index(longCols));
    LinalgEmitter<Region> emitter(g, s, graphs, batchIdx);
    emitter.svdApplyQColumn(colIdx);
    return;
  }
  LinalgEmitter<Region> emitter(g, s, graphs, invocation);
  switch (s.op) {
    case LinalgOpKind::CHOLESKY:
      emitter.cholesky();
      return;
    case LinalgOpKind::QR:
      emitter.qr();
      return;
    case LinalgOpKind::LU:
      emitter.lu();
      return;
    case LinalgOpKind::SOLVE:
      emitter.solve();
      return;
    case LinalgOpKind::DETERMINANT:
      emitter.determinant();
      return;
    case LinalgOpKind::LOG_ABS_DETERMINANT:
      emitter.logDeterminant();
      return;
    case LinalgOpKind::LOGDET_CHOLESKY:
      emitter.logdetCholesky();
      return;
    case LinalgOpKind::LSTSQ:
      emitter.lstsq();
      return;
    case LinalgOpKind::INVERSE:
      emitter.inverse();
      return;
    case LinalgOpKind::SVD:
      emitter.svd();
      return;
    case LinalgOpKind::EIG:
      emitter.eig();
      return;
    case LinalgOpKind::SQRTM:
      emitter.sqrtm();
      return;
    default:
      break;
  }
  THROW_EXCEPTION("LINALG: the op has no central program");
}

} }  // namespace sd::kernelspec
#endif
