/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_LINEAR_SOLVE_TEMPLATES_H
#define LIBND4J_KERNELSPEC_LINEAR_SOLVE_TEMPLATES_H
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/TriangularSolveContract.h>

#include <string>
#include <vector>

// triangular_solve's build, written once over a carried Region (the
// RecurrentScan section of ScanTemplates.h documents the Region concept;
// this template additionally uses the invocation's indexed scratch:
//   Value scratchLoad(const Value& element);
//   void scratchStore(const Value& element, const Value& value)
// in the compute type).
//
// Algorithm (helpers/cpu/triangular_solve.cpp's lowerTriangularSolve /
// upperTriangularSolve, the native op's only call site, unitsOnDiag false):
//   forward = useAdjoint ? !isLower : isLower (the declarable op flips isLower
//   when it transposes A for the adjoint)
//   lower:  r = 0 .. n-1:       sum = b(r, j); c = 0 .. r-1 ascending:     sum -= A(r, c) * x(c, j)
//   upper:  r = n-1 .. 0:       sum = b(r, j); c = r+1 .. n-1 ascending:   sum -= A(r, c) * x(c, j)
//           x(r, j) = sum / A(r, r)
// the running sum accumulates in the compute type across every step of the
// row's reduction (HALF/BFLOAT16 widen to FLOAT32; FLOAT32/DOUBLE are their
// own accumulator, matching helpers/cpu/triangular_solve.cpp's `AccT sum`
// loop and its CUDA counterpart) and is rounded to T exactly once, at the
// divide graph below. With useAdjoint native solves against a physical transpose of A;
// the solve reads only the flipped triangle and the diagonal, so reading
// A(c, r) in place of A(r, c) is the same value.
//
// One invocation owns one (batch, column j): the columns of b and every
// batch slice are independent, the rows are not. Row r reads the x(c, j)
// already solved by the same invocation; outputs cannot be read back, so
// every solved x(c, j) also goes to the invocation's scratch slice
// [invocation * n, (invocation + 1) * n). The row loop is unrolled when the
// program is emitted (its neighbour count is the row's own static count);
// each row's neighbour sum is one LOOP carrying the running sum.
namespace sd { namespace kernelspec {

// The solve's static geometry, from the operand shapes.
struct TriangularSolveGeometry {
  std::vector<LongType> batchShape;  // a/b/output's shared leading dims
  LongType n = 0;                    // A is [.., n, n]
  LongType columns = 0;              // b is [.., n, columns]
  int a = 0, b = 1, output = 0;      // kernel operands

  LongType batches() const {
    LongType count = 1;
    for (LongType extent : batchShape) count *= extent;
    return count;
  }
  LongType invocations() const { return batches() * columns; }
  LongType scratchElements() const { return invocations() * n; }
};

// sum - A * x, kept at compute precision for the whole inner reduction (no
// storageRound here -- matches helpers/cpu/triangular_solve.cpp's/
// helpers/cuda/triangular_solve.cu's `AccT sum -= AccT(A) * AccT(x)` loop,
// which narrows only once, at the final divide): INPUT(0) = sum,
// INPUT(1) = A element, INPUT(2) = solved x. noContraction on every node
// keeps the multiply and subtract as two separate ops rather than a fused
// multiply-add, matching native's explicit, unfused sequencing.
inline ExprGraph triangularSolveStepGraph() {
  ExprGraph g = exprGraphOf([](ExprGraph& graph) { return graph.input(0) - graph.input(1) * graph.input(2); });
  for (size_t i = 0; i < g.nodes().size(); ++i) g.setNodePolicy(Expr(&g, static_cast<int32_t>(i)), DataType::UNKNOWN, true);
  return g;
}

// sum / A(r, r), rounded to the storage type.
inline ExprGraph triangularSolveDivideGraph() {
  return exprGraphOf([](ExprGraph& graph) { return storageRound(graph.input(0) / graph.input(1)); });
}

// The row/shape-level decline every lane shares (rank >= 2, equal ranks,
// square A, A's order matching b's rows, output shaped like b, identical
// batch dims), over plain shapes so admission and build decline through one
// procedure.
inline std::string triangularSolveShapeReason(const TriangularSolveContract& contract, const std::vector<LongType>& a,
                                              const std::vector<LongType>& b, const std::vector<LongType>& output) {
  if (!contract.supported()) return contract.reason;
  const size_t rank = a.size();
  if (rank < 2 || b.size() < 2 || output.size() < 2) return "triangular_solve operands must be at least rank 2";
  if (rank != b.size() || rank != output.size())
    return "triangular_solve's left/right/output operands must share the same rank (no leading-dim broadcast, "
           "matching native's allTensorsAlongDimension({-2,-1}) batch walk)";
  if (a[rank - 1] != a[rank - 2]) return "triangular_solve's left operand must be square in its last two dims";
  if (a[rank - 1] != b[rank - 2])
    return "triangular_solve's left/right operand shapes are incompatible on the contracted axis";
  if (output[rank - 1] != b[rank - 1] || output[rank - 2] != b[rank - 2])
    return "triangular_solve's output must match the right operand's shape";
  for (size_t d = 0; d + 2 < rank; ++d)
    if (a[d] != b[d] || a[d] != output[d])
      return "triangular_solve's left/right/output operands must share identical batch dims";
  return "";
}

// The geometry of an admitted solve (triangularSolveShapeReason empty).
inline TriangularSolveGeometry triangularSolveGeometry(const std::vector<LongType>& a, const std::vector<LongType>& b) {
  TriangularSolveGeometry s;
  s.batchShape.assign(a.begin(), a.end() - 2);
  s.n = a[a.size() - 1];
  s.columns = b[b.size() - 1];
  return s;
}

// One invocation's solve: `invocation` = batch * columns + column.
template <typename Region>
void emitTriangularSolveProgram(Region& g, const TriangularSolveContract& contract, const TriangularSolveGeometry& s,
                                const typename Region::Index& invocation) {
  using Value = typename Region::Value;
  using Index = typename Region::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  const ExprGraph step = triangularSolveStepGraph();
  const ExprGraph divide = triangularSolveDivideGraph();
  const Index column = g.rem(invocation, g.index(s.columns));
  Index batch = g.div(invocation, g.index(s.columns));
  Indices batchCoords(s.batchShape.size());
  for (size_t d = s.batchShape.size(); d-- > 0;) {
    batchCoords[d] = g.rem(batch, g.index(s.batchShape[d]));
    batch = g.div(batch, g.index(s.batchShape[d]));
  }
  const auto at = [&](const Index& row, const Index& col) {
    Indices coords = batchCoords;
    coords.push_back(row);
    coords.push_back(col);
    return coords;
  };
  const Index base = g.mul(invocation, g.index(s.n));
  const bool forward = contract.useAdjoint ? !contract.isLower : contract.isLower;
  for (LongType k = 0; k < s.n; ++k) {
    const LongType r = forward ? k : s.n - 1 - k;
    const LongType first = forward ? 0 : r + 1;
    const Index row = g.index(r);
    Value sum = g.load(s.b, at(row, column));
    if (k > 0) {
      sum = g.loop(k, Values{sum}, [&](const Index& round, const Values& carried) -> Values {
        const Index c = g.add(round, g.index(first));
        const Value aValue = g.load(s.a, contract.useAdjoint ? at(c, row) : at(row, c));
        const Value xValue = g.scratchLoad(g.add(base, c));
        return Values{g.apply(step, Values{carried[0], aValue, xValue})};
      })[0];
    }
    const Value x = g.apply(divide, Values{sum, g.load(s.a, at(row, row))});
    g.scratchStore(g.add(base, row), x);
    g.store(s.output, at(row, column), x);
  }
}

} }  // namespace sd::kernelspec
#endif
