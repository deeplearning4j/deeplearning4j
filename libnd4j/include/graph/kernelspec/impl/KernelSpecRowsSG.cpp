/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch SG: segment / unsorted_segment ops (ADR-0132 semantics),
// statistics and selection ops, detection ops -- REDUCE or SCATTER regions
// selected by data. See KernelSpecBatchRows.h.
//
// Segment rows. Each is an index-tensor SCATTER (IndexMovement.h) along axis 0
// into a fresh output, with the op's segment reduction: output row s, column e
// folds, in ascending row order, every data row r whose id is s
// (ScatterIndexTemplates.h segmentIndexProgramOf, helpers/segment_semantics.h).
// The ids are validated before every call (IndexCheckGuard's segment rule:
// sorted order or [0, numSegments), and the output extent the shape function
// sized from them), so no lane reads an id outside the output.
//   input 0  data, rank >= 1
//   input 1  ids, one per data row
//   input 2  unsorted only, optional: numSegments (iArg 0 otherwise)
// The sample ids leave one segment empty, so the empty-segment value of every
// reduction is part of what a lane is compared on.
//
// Body-less rows (the KernelSpecRowsQT.cpp / KernelSpecRowsMO.cpp precedent). percentile, nth_element, histogram,
// histogram_fixed_width, bincount, confusion_matrix and the three non_max_suppression ops cannot yet be stated
// EXACTLY, and a row whose lanes compute something other than native is worse than no row, so each registers a row
// WITHOUT a body or program: every lane declines it with RouteCause::NO_PROGRAM and native runs it exactly as before.
// The row states the native contract the catalog checks -- identity, arity, a sample call native executes, admission
// through native DECLARE_TYPES (effectiveKernelSpecDtypes, so the hand mask narrows nothing) -- and its notes name the
// primitive whose landing upgrades it to a program:
//   percentile, nth_element         (c) a select-k / order-statistic OrderKind over the reduced axes.
//   histogram, histogram_fixed_width (a) a computed-index scatter-add (bin = f(value)) with an in-range ADD mode;
//                                    histogram also a min/max reduce for its edges.
//   bincount                        (a) with a drop-out-of-range ADD mode and optional weights; its output extent is
//                                    DYNAMIC_OUTPUT_SIZE (max(values) + 1, clamped).
//   confusion_matrix                (a) with a SECOND index operand (row = label, column = prediction).
//   non_max_suppression[_v3/_overlaps] a greedy suppression over score order whose selected count is a runtime
//                                    value (DYNAMIC_OUTPUT_SIZE).
// Every row is FUSED_LLM: kernelCategoryTrait(FUSED_LLM) is 0, so it states nothing the descriptor does not, and a
// REDUCTION row without a reduction program would read as a fusable reduce member.

#include <graph/kernelspec/IndexMovement.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <string>

namespace sd {
namespace kernelspec {

namespace {

KernelSpecBuilder segmentRow(const char* name, SegmentReduction reduction, IndexMonoid monoid, bool sorted) {
  IndexMovement movement{IndexDirection::SCATTER, monoid, /*indexOperand*/ 1, /*dataOperand*/ -1,
                         /*shapeOperand*/ -1, /*updatesOperand*/ 0, /*axis*/ 0, /*indexDepth*/ 0};
  movement.segment = reduction;
  movement.sortedSegments = sorted;
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::DATA_MOVEMENT)
      .traits(ops::OP_TRAIT_DATA_MOVEMENT)
      .dtypes(KDT_COMMON_TYPES)
      .inputs(2)
      .sourceCoordKind(SourceCoordKind::INDIRECT)
      .indexMovement(movement)
      .sampleInputShapes({{4, 3}, {4}});
  if (sorted) {
    // Segments 0 and 2 hold two rows each, segment 1 none: a [3, 3] output.
    builder.literalIntInput(/*operandIndex*/ 1, {0, 0, 2, 2}, DataType::INT32, {4})
        .notes(std::string("Sorted segment ") + segmentReductionName(reduction) +
               " of input0 rows by input1 ids, ascending row order; ids validated ascending and non-negative");
  } else {
    // Segments 0 and 2 hold two rows each, segments 1 and 3 none: a [4, 3] output.
    builder.literalIntInput(/*operandIndex*/ 1, {2, 0, 2, 0}, DataType::INT32, {4})
        .iArgDefault("numSegments", 0, 4)
        .notes(std::string("Unsorted segment ") + segmentReductionName(reduction) +
               " of input0 rows by input1 ids, ascending row order; ids validated in [0, numSegments)");
  }
  return builder;
}

// The backprop of a segment reduction (IndexMovement::segmentRows GRADIENT,
// ScatterIndexTemplates.h segmentRowProgramOf): output 0 is shaped like the
// data, row r, column e the gradient of the segment ids[r] names (0 when it
// names none of gradOut's rows); output 1 the ids copied.
//   input 0  data, rank >= 1
//   input 1  ids, one per data row
//   input 2  gradOut, one row per segment
// Native's backprops validate no id. The prod, mean and sqrt_n backprops
// instantiate floating outputs only.
KernelSpecBuilder segmentGradientRow(const char* name, SegmentReduction reduction, IndexMonoid monoid, bool sorted) {
  IndexMovement movement{IndexDirection::SCATTER, monoid, /*indexOperand*/ 1, /*dataOperand*/ -1,
                         /*shapeOperand*/ -1, /*updatesOperand*/ 0, /*axis*/ 0, /*indexDepth*/ 0};
  movement.segment = reduction;
  movement.sortedSegments = sorted;
  movement.segmentRows = SegmentRowForm::GRADIENT;
  movement.gradientOperand = 2;
  const bool floatingOnly = reduction == SegmentReduction::PROD || reduction == SegmentReduction::MEAN ||
                            reduction == SegmentReduction::SQRT_N;
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::DATA_MOVEMENT)
      .traits(ops::OP_TRAIT_DATA_MOVEMENT)
      .dtypes(floatingOnly ? KDT_FLOAT_TYPES : (KDT_FLOAT_TYPES | KDT_INTEGER_TYPES))
      .inputs(3)
      .sourceCoordKind(SourceCoordKind::INDIRECT)
      .indexMovement(movement);
  if (sorted) {
    // Segments 0 and 2 hold two rows each, segments 1 and 3 none; the gradient holds a row for
    // every id a caller's four data rows may name in ascending order.
    builder.sampleInputShapes({{4, 3}, {4}, {4, 3}})
        .literalIntInput(/*operandIndex*/ 1, {0, 0, 2, 2}, DataType::INT32, {4})
        .notes(std::string("Backprop of the sorted segment ") + segmentReductionName(reduction) +
               ": each input0 row takes the gradient of its input1 id's input2 row; output 1 copies the ids");
  } else {
    // Segments 0 and 2 hold two rows each, segments 1 and 3 none: a [4, 3] gradient.
    builder.sampleInputShapes({{4, 3}, {4}, {4, 3}})
        .literalIntInput(/*operandIndex*/ 1, {2, 0, 2, 0}, DataType::INT32, {4})
        .iArgDefault("numSegments", 0, 4)
        .notes(std::string("Backprop of the unsorted segment ") + segmentReductionName(reduction) +
               ": each input0 row takes the gradient of its input1 id's input2 row; output 1 copies the ids");
  }
  return builder;
}

// segment_softmax and its backprop (IndexMovement::segmentRows SOFTMAX /
// SOFTMAX_GRADIENT): the output is shaped like the logits; row r, column e
// is the softmax over the rows of segment ids[r] in column e (RowSoftmaxTemplates.h),
// or its gradient softmaxGradient(out, grad, the segment's sum of grad * out).
// The ids are sorted and lie in [0, K), K = iArg 0, validated before every
// call (IndexCheckGuard::rowShapedSegments).
//   input 0  logits, rank >= 1
//   input 1  ids, one per logits row
//   backprop: input 2 the forward output, input 3 its gradient
KernelSpecBuilder segmentSoftmaxRow(const char* name, bool gradient) {
  IndexMovement movement{IndexDirection::SCATTER, IndexMonoid::REPLACE, /*indexOperand*/ 1, /*dataOperand*/ -1,
                         /*shapeOperand*/ -1, /*updatesOperand*/ 0, /*axis*/ 0, /*indexDepth*/ 0};
  movement.sortedSegments = true;
  movement.segmentRows = gradient ? SegmentRowForm::SOFTMAX_GRADIENT : SegmentRowForm::SOFTMAX;
  if (gradient) {
    movement.forwardOperand = 2;
    movement.gradientOperand = 3;
  }
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::DATA_MOVEMENT)
      .traits(ops::OP_TRAIT_DATA_MOVEMENT)
      .dtypes(KDT_FLOAT_TYPES)
      .inputs(gradient ? 4 : 2)
      .sourceCoordKind(SourceCoordKind::INDIRECT)
      .indexMovement(movement)
      .sampleInputShapes(gradient ? std::vector<std::vector<int64_t>>{{4, 3}, {4}, {4, 3}, {4, 3}}
                                  : std::vector<std::vector<int64_t>>{{4, 3}, {4}})
      // Segments 0 and 2 hold two rows each, segments 1 and 3 none, of K = 4: every id four
      // sorted data rows may name lies in [0, K).
      .literalIntInput(/*operandIndex*/ 1, {0, 0, 2, 2}, DataType::INT32, {4})
      .iArgDefault("K", 0, 4)
      .notes(gradient ? std::string("Backprop of the softmax over the input0 rows of each sorted input1 segment")
                      : std::string("Softmax over the input0 rows of each sorted input1 segment, per column"));
  return builder;
}

}  // namespace

bool registerSGRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
  };
  using R = SegmentReduction;
  using M = IndexMonoid;
  (void)require;
#if NOT_EXCLUDED(OP_segment_sum)
  require(segmentRow("segment_sum", R::SUM, M::ADD, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_prod)
  require(segmentRow("segment_prod", R::PROD, M::MUL, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_max)
  require(segmentRow("segment_max", R::MAX, M::MAX, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_min)
  require(segmentRow("segment_min", R::MIN, M::MIN, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_mean)
  require(segmentRow("segment_mean", R::MEAN, M::ADD, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_sum)
  require(segmentRow("unsorted_segment_sum", R::SUM, M::ADD, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_prod)
  require(segmentRow("unsorted_segment_prod", R::PROD, M::MUL, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_max)
  require(segmentRow("unsorted_segment_max", R::MAX, M::MAX, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_min)
  require(segmentRow("unsorted_segment_min", R::MIN, M::MIN, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_mean)
  require(segmentRow("unsorted_segment_mean", R::MEAN, M::ADD, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_sqrt_n)
  require(segmentRow("unsorted_segment_sqrt_n", R::SQRT_N, M::ADD, false).registerSpec(&rowErr));
#endif
  // The backprops are registered by the op files of their forwards.
#if NOT_EXCLUDED(OP_segment_sum)
  require(segmentGradientRow("segment_sum_bp", R::SUM, M::ADD, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_prod)
  require(segmentGradientRow("segment_prod_bp", R::PROD, M::MUL, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_max)
  require(segmentGradientRow("segment_max_bp", R::MAX, M::MAX, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_min)
  require(segmentGradientRow("segment_min_bp", R::MIN, M::MIN, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_mean)
  require(segmentGradientRow("segment_mean_bp", R::MEAN, M::ADD, true).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_sum)
  require(segmentGradientRow("unsorted_segment_sum_bp", R::SUM, M::ADD, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_prod)
  require(segmentGradientRow("unsorted_segment_prod_bp", R::PROD, M::MUL, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_max)
  require(segmentGradientRow("unsorted_segment_max_bp", R::MAX, M::MAX, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_min)
  require(segmentGradientRow("unsorted_segment_min_bp", R::MIN, M::MIN, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_mean)
  require(segmentGradientRow("unsorted_segment_mean_bp", R::MEAN, M::ADD, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unsorted_segment_sqrt_n)
  require(segmentGradientRow("unsorted_segment_sqrt_n_bp", R::SQRT_N, M::ADD, false).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_segment_softmax)
  require(segmentSoftmaxRow("segment_softmax", false).registerSpec(&rowErr));
  require(segmentSoftmaxRow("segment_softmax_bp", true).registerSpec(&rowErr));
#endif

  // Body-less rows (see the note at the top): no program, so native runs each.
#if NOT_EXCLUDED(OP_percentile)
  // percentile (broadcastable/percentile.cpp:32-104): input of rank > 0, ANY same mode (:69-75); tArg 0 q in
  // [0, 100] required, tArg 1 interpolation (default 2, nearest), tArg 2 keepDims (default 0); iArgs the reduced
  // axes (none: every axis). Sample the median of [3, 4] along axis 1 -> [3].
  {
    extern const RowGraph kPercentileGraph;
    require(KernelSpecBuilder("percentile")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .iArgDefault("axis", 0, 1)
                .sampleInputShapes({{3, 4}})
                .sampleTArgs({50.0})
                .notes("composite RowGraph: q-th percentile over arbitrary iArg axes via permute + top_k + gather")
                .composite(&kPercentileGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_nth_element)
  // nth_element (parity_ops/nth_element.cpp:28-75): input of rank > 0, ANY in and out; n (input 1, a CONTROL input
  // read as a number) in [0, lastDim); iArg 0 reverse (default 0). Sample the element of order 1 along the last axis
  // of [3, 4] -> [3].
  {
    extern const RowGraph kNthElementGraph;
    require(KernelSpecBuilder("nth_element")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(2)
                .sampleInputShapes({{3, 4}})
                .literalIntInput(1, {1}, DataType::INT32)
                .notes("composite RowGraph: n-th order statistic along the last axis (ascending or reverse) via top_k + gather")
                .composite(&kNthElementGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_histogram)
  // histogram (transforms/histogram.cpp:32-54): input ALL_INTS / ALL_FLOATS; iArg 0 numBins required; output INT64
  // [numBins] (ALL_INTS admitted). Sample [3, 4] into four bins; lowered through kHistogramGraph (KEYED_FOLD Option S).
  {
    extern const RowGraph kHistogramGraph;
    require(KernelSpecBuilder("histogram")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                .inputs(1)
                .iArgDefault("numBins", 0, 4)
                .sampleInputShapes({{3, 4}})
                .notes("composite RowGraph (ADR-0204 2b): counts per equal-width bin between input min/max via KEYED_FOLD Option (S)")
                .composite(&kHistogramGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_histogram_fixed_width)
  // histogram_fixed_width (transforms/histogram_fixed_width.cpp:32-69): input ANY, range [2] with range[0] <
  // range[1] (:43-46), nbins from input 2 or iArg 0 (default 100); output ALL_INDICES (INT64 [nbins]). Sample [3, 4]
  // over the range [0, 10) into five bins. Two-input floating calls lower through kHistogramFixedWidthGraph
  // (KEYED_FOLD Option S); integer (128-bit exact quotient), bool, FP8, empty and 3-input calls decline to native.
  {
    extern const RowGraph kHistogramFixedWidthGraph;
    require(KernelSpecBuilder("histogram_fixed_width")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(2)
                .iArgDefault("nbins", 0, 5)
                .sampleInputShapes({{3, 4}, {2}})
                .sampleInputValues({{}, {0.0, 10.0}})
                .notes("composite RowGraph (ADR-0204 2b): fixed-width clamped counts for 2-input floating values via KEYED_FOLD Option (S)")
                .composite(&kHistogramFixedWidthGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_bincount)
  // bincount (parity_ops/bincount.cpp:32-117): values ALL_INTS; optional weights (input 1), whose type is then the
  // output's, and min / max lengths (iArgs or inputs); output INT64 [max(values) + 1] by default. Sample six
  // non-negative values -> [5]. Single-input counts lower through kBincountGraph and the values with their weights
  // through kBincountWeightedGraph (KEYED_FOLD Option S, folding in weights.cpp's accumulator for the output's type).
  {
    extern const RowGraph kBincountGraph;
    extern const RowGraph kBincountWeightedGraph;
    require(KernelSpecBuilder("bincount")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_INTEGER_TYPES)
                .inputs(1)
                .sampleInputShapes({{6}})
                .sampleInputValues({{0.0, 2.0, 1.0, 2.0, 4.0, 1.0}})
                .notes("composite RowGraph (ADR-0204 2b): counts, or sums of weights, per bin via KEYED_FOLD Option (S), "
                       "out-of-range keys dropped; output extent DYNAMIC_OUTPUT_SIZE")
                .composite(&kBincountGraph)
                .compositeAlternatives({&kBincountWeightedGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_confusion_matrix)
  // confusion_matrix (parity_ops/confusion_matrix.cpp:37-123): labels and predictions equal-length vectors of
  // ALL_INDICES (INT32 / INT64), every value in [0, numClasses); optional weights (input 2); iArg 0 numClasses (else
  // max + 1); output ALL_INDICES [numClasses, numClasses] (DArg 0, default INT64). Sample five pairs over four classes;
  // unweighted 2-input calls lower through kConfusionMatrixGraph (KEYED_FOLD Option S).
  {
    extern const RowGraph kConfusionMatrixGraph;
    extern const RowGraph kConfusionMatrixWeightedGraph;
    require(KernelSpecBuilder("confusion_matrix")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_I32 | KDT_I64)
                .inputs(2)
                .iArgDefault("numClasses", 0, 4)
                .sampleInputShapes({{5}, {5}})
                .sampleInputValues({{0.0, 1.0, 2.0, 3.0, 1.0}, {0.0, 2.0, 2.0, 3.0, 1.0}})
                .notes("composite RowGraph (ADR-0204 2b): unweighted and weighted 2D class-pair counts flattened onto KEYED_FOLD Option (S)")
                .composite(&kConfusionMatrixGraph)
                .compositeAlternatives({&kConfusionMatrixWeightedGraph})
                .registerSpec(&rowErr));
  }
#endif

  // The three non_max_suppression ops (parity_ops/non_max_suppression.cpp:55-178, non_max_suppression_overlaps.cpp):
  // boxes [N, 4] (the overlaps form: a square [N, N] overlaps matrix) and scores [N], one floating type (:85-89);
  // maxOutputSize from input 2 or iArg 0 (required); overlap and score thresholds from inputs 3 / 4 or tArgs 0 / 1
  // (defaults 0.5 and -inf); output INT32 [min(maxOut, N)], narrowed to the selected count (DYNAMIC_OUTPUT_SIZE).
  // Sample three boxes, the first two overlapping (IoU 0.9) and the third apart, scores descending.
#if NOT_EXCLUDED(OP_non_max_suppression)
  require(KernelSpecBuilder("non_max_suppression")
              .compactionProgram(KernelSpec::CompactionKind::NON_MAX_SUPPRESSION)
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(ops::OP_TRAIT_DATA_DEPENDENT | ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE)
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(2)
              .iArgDefault("maxOutputSize", 0, 3)
              .sampleInputShapes({{3, 4}, {3}})
              .sampleInputValues({{0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.9, 2.0, 2.0, 3.0, 3.0}, {0.9, 0.8, 0.7}})
              .notes("greedy IoU suppression in score order (V2), selected count a runtime value (DYNAMIC_OUTPUT_SIZE)")
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_non_max_suppression_v3)
  require(KernelSpecBuilder("non_max_suppression_v3")
              .compactionProgram(KernelSpec::CompactionKind::NON_MAX_SUPPRESSION)
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(ops::OP_TRAIT_DATA_DEPENDENT | ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE)
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(2)
              .iArgDefault("maxOutputSize", 0, 3)
              .sampleInputShapes({{3, 4}, {3}})
              .sampleInputValues({{0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.9, 2.0, 2.0, 3.0, 3.0}, {0.9, 0.8, 0.7}})
              .notes("greedy IoU suppression in score order (V3), selected count a runtime value (DYNAMIC_OUTPUT_SIZE)")
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_non_max_suppression_overlaps)
  // The overlaps form: a symmetric [3, 3] overlaps matrix, boxes 0 and 1 overlapping by 0.8, box 2 by none.
  require(KernelSpecBuilder("non_max_suppression_overlaps")
              .compactionProgram(KernelSpec::CompactionKind::NON_MAX_SUPPRESSION)
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(ops::OP_TRAIT_DATA_DEPENDENT | ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE)
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(2)
              .iArgDefault("maxOutputSize", 0, 3)
              .sampleInputShapes({{3, 3}, {3}})
              .sampleInputValues({{1.0, 0.8, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.9, 0.8, 0.7}})
              .notes("greedy suppression over a precomputed overlaps matrix in score order, selected count "
                     "a runtime value (DYNAMIC_OUTPUT_SIZE)")
              .registerSpec(&rowErr));
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
