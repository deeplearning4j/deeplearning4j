/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch NL: nlp / tsne / knn ops. See KernelSpecBatchRows.h.
//
// Rows (every one guarded by the NOT_EXCLUDED macro its op's own translation unit uses):
//   REDUCTION    knn_mindistance -- native's exact program as a RowGraph of existing rows (RowGraph.cpp's
//                kKnnMindistanceGraph): maximum, minimum, subtract, reduce_norm2.
//   HOST_EFFECT  cbow, cbow_inference, skipgram, skipgram_inference -- in-place Hogwild updates of the shared syn0 /
//                syn1 / syn1Neg tables they are handed (CONFIGURABLE_OP_IMPL, in-place, every output aliasing its
//                input), a state mutation the plan runs, never a tensor value a lane produces.
//   TERNARY_ELEMENTWISE  barnes_gains -- the exact body: out = (sgn(gradX) != sgn(epsilon) ? x + T(0.2) : x * T(0.8)),
//                raised to T(0.01) below it, over float storage.
//   REDUCTION    cell_contains, barnes_edge_forces -- each its composite RowGraph (RowGraph.cpp).
//   FUSED_LLM    barnes_symmetrized -- its composite RowGraph under the sparse ops' trait-0 convention (the
//                symmetrized CSR's size is the data's, OP_TRAIT_DYNAMIC_OUTPUT_SIZE: the graph takes it from the
//                values output's own extent).

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// A body-less HOST_EFFECT identity row (ADR-0169 decision 2): name, category, the arity its descriptor declares and
// the dtypes its DECLARE_TYPES admits at the operand that keys the census cell -- never a program (KernelSpec::validate
// rejects one on this category). category() resets the arity, so inputs() follows it.
KernelSpecBuilder hostEffectRow(const char* name, int inputs, uint32_t dtypes) {
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::HOST_EFFECT)
      .traits(kernelCategoryTrait(KernelCategory::HOST_EFFECT))
      .dtypes(dtypes)
      .inputs(inputs);
  return builder;
}

}  // namespace

bool registerNLRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_knn_mindistance)
  // kernels/knn_mindistance.cpp: CUSTOM_OP_IMPL(knn_mindistance, 3, 1, false, 0, 0). The distance from a point (input
  // 0) to the box [lowest, highest] (inputs 1 and 2), folded over every coordinate into a scalar of the input's type;
  // all three of one length and one type. DECLARE_TYPES: ALL_FLOATS in and out, REDUCTION | FULLY_WRITING |
  // DATA_DEPENDENT. The composite is native's own sequence (helpers/impl/knn_mindistance.cpp), defined in RowGraph.cpp
  // and listed in declaredRowGraphs() so the reference harness proves it against native.
  {
    extern const RowGraph kKnnMindistanceGraph;
    require(KernelSpecBuilder("knn_mindistance")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(3)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{8}, {8}, {8}})
                .composite(&kKnnMindistanceGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_cbow)
  // nlp/cbow.cpp, guard OP_cbow for both ops. cbow: CONFIGURABLE_OP_IMPL(cbow, 15, 15, true, 0, 0); input 0 (target)
  // is INT32, so the census cell is KDT_I32; the other operands are typed by DECLARE_TYPES (INT32 / ALL_INTS indices,
  // ALL_FLOATS tables, INT64 random state). cbow_inference: CONFIGURABLE_OP_IMPL(cbow_inference, 6, 6, true, -2, -2),
  // all six operands ALL_FLOATS.
  require(hostEffectRow("cbow", 15, KDT_I32).registerSpec(&rowErr));
  require(hostEffectRow("cbow_inference", 6, KDT_FLOAT_TYPES).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_skipgram)
  // nlp/skipgram.cpp, guard OP_skipgram for both ops. skipgram: CONFIGURABLE_OP_IMPL(skipgram, 12, 12, true, 0, 0);
  // input 0 (target) is INT32. skipgram_inference: CONFIGURABLE_OP_IMPL(skipgram_inference, 6, 6, true, -2, -2), all
  // six operands ALL_FLOATS.
  require(hostEffectRow("skipgram", 12, KDT_I32).registerSpec(&rowErr));
  require(hostEffectRow("skipgram_inference", 6, KDT_FLOAT_TYPES).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_barnes_gains)
  {
    // tsne/gains.cpp: OP_IMPL(barnes_gains, 3, 1, true), DECLARE_TYPES ANY same mode, TERNARY_ELEMENTWISE |
    // FULLY_WRITING. helpers/cpu/BarnesHutTsne.cpp barnes_gains_ and helpers/cuda/BarnesHutTsne.cu barnesGainsCuda
    // state one contract per element, every operation in T:
    //   res = sd_sign(grad) != sd_sign(eps) ? x + T(.2) : x * T(.8);   if (res < .01) res = T(.01)
    // sd_sign is sd_sgn (x < 0 ? -1 : x > 0 ? 1 : 0, so NaN and both zeros give 0): sgnEquation. The sum and the
    // product each round once to T (a float16 / bfloat16 operator rounds its result), and each constant is converted
    // to T once. The floor test: the CPU compares res against the double .01, CUDA against T(.01); no FLOAT32, HALF or
    // BFLOAT16 value lies in [T(.01), .01) or [.01, T(.01)), so both select the same elements, and the selected value
    // is T(.01) either way -- the body's compare in the row's compute agrees with both. A NaN res fails the test and
    // is kept. The row states float storage; an integer T truncates the three constants to 0 (T(.2) = T(.8) = T(.01)
    // = 0), a different equation no float body states, so the integer cells are not claimed and native runs them.
    KernelTypeSignature floating;
    floating.inputs.assign(3, KDT_FLOAT_TYPES);
    floating.output = KDT_FLOAT_TYPES;
    floating.bodyDescribes = true;
    require(KernelSpecBuilder("barnes_gains")
                .category(KernelCategory::TERNARY_ELEMENTWISE)
                .traits(ops::OP_TRAIT_TERNARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(3)
                .signature(floating)
                // applyTriplewiseLambda pairs the three operands element by element.
                .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::SAME_SHAPE,
                             KernelOperandAlignment::SAME_SHAPE})
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{4, 6}, {4, 6}, {4, 6}})
                .notes("t-SNE gain update: x + T(0.2) where gradX and epsilon differ in sign, else x * T(0.8), "
                       "floored at T(0.01); every operation rounds to the storage type")
                .body([](ExprGraph& g) {
                  const Expr x = g.input(0);
                  const Expr flipped = ne(sgnEquation(g.input(1)), sgnEquation(g.input(2)));
                  const Expr grown = storageRound(x + storageRound(g.c(0.2)));
                  const Expr shrunk = storageRound(x * storageRound(g.c(0.8)));
                  const Expr res = select(flipped, grown, shrunk);
                  return select(res < 0.01, storageRound(g.c(0.01)), res);
                })
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_cell_contains)
  // tsne/cell_contains.cpp: CUSTOM_OP_IMPL(cell_contains, 3, 1, false, 0, 1). Whether `point` lies in the cell
  // [corner - width, corner + width] on each of the first `dimension` (iArg 0) coordinates, compared in double, as
  // one scalar BOOL. DECLARE_TYPES: ANY in, BOOL out, REDUCTION | DATA_DEPENDENT.
  {
    extern const RowGraph kCellContainsGraph;
    require(KernelSpecBuilder("cell_contains")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(3)
                .iArgDefault("dimension", 0, 3)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3}, {3}, {3}})
                .composite(&kCellContainsGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_barnes_edge_forces)
  // tsne/edge_force.cpp: CUSTOM_OP_IMPL(barnes_edge_forces, 4, 1, false, 0, 1). For each of N rows (iArg 0), the
  // attractive force summed over the row's CSR neighbours (rowP / colP / valP) against dataP; the output has dataP's
  // shape and type. DECLARE_TYPES: ALL_INTS rowP and colP (input 0 keys the census cell), ALL_FLOATS valP, dataP and
  // the output, REDUCTION | FULLY_WRITING. The sample is a valid 4-row CSR (every column index < N), so the call
  // native runs reads inside dataP.
  {
    extern const RowGraph kBarnesEdgeForcesGraph;
    require(KernelSpecBuilder("barnes_edge_forces")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_INTEGER_TYPES)
                .inputs(4)
                .iArgDefault("N", 0, 4)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{5}, {6}, {6}, {4, 3}})
                .literalIntInput(/*operandIndex*/ 0, {0, 1, 3, 4, 6}, DataType::INT32, {5}, /*atProbeDType*/ true)
                .literalIntInput(/*operandIndex*/ 1, {1, 0, 2, 3, 1, 2}, DataType::INT32, {6})
                .composite(&kBarnesEdgeForcesGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_barnes_symmetrized)
  // tsne/symmetrized.cpp: CUSTOM_OP_IMPL(barnes_symmetrized, 3, 3, false, 0, -1). P + P^T of an N-row CSR (rowP /
  // colP INT32, valP ALL_INTS | ALL_FLOATS) as a new CSR whose length the shape function counts from the operand
  // VALUES (helpers::barnes_row_count; it throws on a non-positive count), so the sample is a valid 3-row CSR.
  // DECLARE_TYPES: FULLY_WRITING | DATA_DEPENDENT | DYNAMIC_OUTPUT_SIZE, no category trait.
  // Composite: kBarnesSymmetrizedGraph (RowGraph.cpp buildBarnesSymmetrizedGraph): each edge's reverse edge from an
  // N x N pair table, each stored entry's place from its row's offset and its rank among the row's stored entries, the
  // entry count being the values output's own extent.
  {
    extern const RowGraph kBarnesSymmetrizedGraph;
    require(KernelSpecBuilder("barnes_symmetrized")
                .category(KernelCategory::FUSED_LLM)
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_I32)
                .inputs(3)
                // CUSTOM_OP_IMPL(barnes_symmetrized, 3, 3, false, 0, -1): native admits a call with at least one I arg
                // (validateArguments), so the sample states N, rowP's own row count.
                .iArgDefault("N", 0, 3)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{4}, {3}, {3}})
                .literalIntInput(/*operandIndex*/ 0, {0, 1, 2, 3}, DataType::INT32, {4})
                .literalIntInput(/*operandIndex*/ 1, {1, 2, 0}, DataType::INT32, {3})
                .composite(&kBarnesSymmetrizedGraph)
                .registerSpec(&rowErr));
  }
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
