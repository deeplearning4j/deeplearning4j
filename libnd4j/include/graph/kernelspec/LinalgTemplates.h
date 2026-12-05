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
// The permutation is held as row numbers in the work type and narrowed to the output's index type at the store.
namespace sd { namespace kernelspec {

// ── geometry ────────────────────────────────────────────────────────────────

// The static geometry of one LINALG dispatch, from the contract and the operand shapes.
struct LinalgGeometry {
  LinalgOpKind op = LinalgOpKind::NONE;
  DataType storage = DataType::UNKNOWN;  // the operands' element type
  std::vector<LongType> batchShape;      // the matrix operand's leading axes
  LongType m = 0, n = 0, k = 0;          // rows, columns and min(rows, columns) of one matrix
  LongType nrhs = 0;                     // solve: the right-hand side's columns
  bool adjoint = false;                  // solve: the factored matrix is A^T

  LongType batches() const {
    LongType count = 1;
    for (LongType extent : batchShape) count *= extent;
    return count;
  }
  // One invocation per matrix of the batch.
  LongType invocations() const { return batches(); }

  // The elements of one invocation's scratch slice, in the work type.
  LongType sliceElements() const {
    switch (op) {
      case LinalgOpKind::CHOLESKY:
      case LinalgOpKind::DETERMINANT:
      case LinalgOpKind::LOG_ABS_DETERMINANT:
        return n * n;
      case LinalgOpKind::LU:
        return n * n + n;
      case LinalgOpKind::SOLVE:
        return n * n + 3 * n;
      case LinalgOpKind::QR:
        return m * n + m * k;
      default:
        return 0;
    }
  }
  LongType scratchElements() const { return invocations() * sliceElements(); }
};

// The magnitude a pivot must exceed to be used. The determinants gate on DataTypeUtils::min<T>() (the smallest
// positive normal value of T: DataTypeUtils.h holds FLT_MIN, 6.1035e-05 in HALF which is 2^-14, bfloat16's bit pattern
// 0x0080 which is 2^-126, and 2.2250738585072014e-308); lu and solve use any magnitude above zero.
inline double linalgPivotGate(LinalgOpKind op, DataType storage) {
  if (op != LinalgOpKind::DETERMINANT && op != LinalgOpKind::LOG_ABS_DETERMINANT) return 0.0;
  switch (storage) {
    case DataType::DOUBLE:
      return std::numeric_limits<double>::min();
    case DataType::HALF:
      return std::ldexp(1.0, -14);
    default:
      return static_cast<double>(std::numeric_limits<float>::min());
  }
}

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
};

inline LinalgGraphs linalgGraphsOf(const LinalgGeometry& s) {
  LinalgGraphs graphs;
  const double gate = linalgPivotGate(s.op, s.storage);
  const double infinity = std::numeric_limits<double>::infinity();
  // A step of the kind's arithmetic: rounded to T where native computes in T, left in the work type where native
  // computes in AggregateType<T> (cholesky; see "Arithmetic" above). A graph set serves one kind, so the graphs
  // cholesky shares with qr (mac, sqrtRound) round for qr and not for cholesky.
  const bool stepsRoundToStorage = s.op != LinalgOpKind::CHOLESKY;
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
  return graphs;
}

// One graph evaluation a program makes, with its INPUT count; admission asks the lane for each of them in the stage's
// types before any is emitted.
struct LinalgGraphUse {
  ExprGraph graph;
  int inputs = 0;
  const char* what = "";
};

// The graphs the program of `s.op` applies (the emitters below and this list are one statement: a graph an emitter
// applies is listed here, and the other way round).
inline std::vector<LinalgGraphUse> linalgGraphUses(const LinalgGeometry& s, const LinalgGraphs& graphs) {
  std::vector<LinalgGraphUse> uses;
  const auto add = [&](const ExprGraph& graph, int inputs, const char* what) {
    uses.push_back(LinalgGraphUse{graph, inputs, what});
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
  switch (s.op) {
    case LinalgOpKind::CHOLESKY:
      add(graphs.maskedMac, 5, "cholesky row sum");
      add(graphs.mac, 3, "cholesky diagonal sum");
      add(graphs.counterNext, 1, "row counter");
      add(graphs.subDiv, 3, "cholesky entry");
      add(graphs.sub, 2, "cholesky radicand");
      add(graphs.flagAllPositive, 2, "cholesky definiteness");
      add(graphs.sqrtRound, 1, "cholesky diagonal");
      add(graphs.nanUnlessPositive, 2, "cholesky outcome");
      break;
    case LinalgOpKind::QR:
      add(graphs.mac, 3, "qr dot product");
      add(graphs.sqrtRound, 1, "qr norm");
      add(graphs.smallFlag, 1, "qr dependent column");
      add(graphs.qColumn, 3, "qr Q column");
      add(graphs.zeroIfSmall, 2, "qr R entry");
      add(graphs.qrUpdate, 4, "qr orthogonalization");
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
    case LinalgOpKind::SOLVE:
      pivoting();
      add(graphs.permTerm, 4, "permuted right-hand side");
      add(graphs.step, 3, "substitution step");
      add(graphs.divide, 2, "substitution divide");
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
              graphs.subDiv, Values{g.load(0, at(colIndex, row)), rowSum, g.scratchLoad(cell(0, row, n, row))});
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
      const Value radicand = g.apply(graphs.sub, Values{g.load(0, at(colIndex, colIndex)), diagonalSum});
      positive = g.apply(graphs.flagAllPositive, Values{positive, radicand});
      g.scratchStore(cell(0, colIndex, n, colIndex), g.apply(graphs.sqrtRound, Values{radicand}));
    }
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
        g.store(0, at(i, jIndex), column);
        return Values{};
      });
      g.store(1, at(jIndex, jIndex), g.apply(graphs.zeroIfSmall, Values{small, norm}));
      if (j > 0) {
        g.loop(j, Values{}, [&](const Index& c, const Values&) -> Values {
          g.store(1, at(jIndex, c), zero);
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
          g.store(1, at(jIndex, c), g.apply(graphs.zeroIfSmall, Values{small, dot}));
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
};

// The program of `s.op` for the matrix at batch position `invocation`.
template <typename Region>
void emitLinalgProgram(Region& g, const LinalgGeometry& s, const typename Region::Index& invocation) {
  const LinalgGraphs graphs = linalgGraphsOf(s);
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
    default:
      break;
  }
  THROW_EXCEPTION("LINALG: the op has no central program");
}

} }  // namespace sd::kernelspec
#endif
