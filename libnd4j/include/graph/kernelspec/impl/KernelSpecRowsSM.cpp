/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch SM: sampling / CTC ops (TokenSampler/TokenFilter, CtcOpKind).
// See KernelSpecBatchRows.h.
//
// Every op of this batch registers a body-less FUSED_LLM row (KernelSpecRowsQT.cpp's
// "Body-less rows"): the row names the op, its operand count, its arguments and a
// sample call native accepts, and declares no program, so native runs each op exactly
// as before and every lane declines it for want of one. No row asserts semantics no
// lane runs. FUSED_LLM because kernelCategoryTrait(FUSED_LLM) is 0: the row states no
// trait the op-local descriptor lacks (DATA_MOVEMENT or CONSTANT_GENERATION would need
// the op's own trait and read as a fusable member). Admission is the op's own
// DECLARE_TYPES (effectiveKernelSpecDtypes), so KDT_COMMON_TYPES narrows nothing.
// None of the ops can be stated exactly as a program with today's primitives,
// templates and contracts. The blocker and the lowering route are recorded per op below:
// a program is a composition over primitives (ADR-0184 decision 3) added to these rows
// once the primitives it names exist, never a new op-shaped expansion or contract. No
// op is mapped onto a program whose draw stream, NaN rule or outputs differ from native's.
//
// random_multinomial (generic/random/multinomial.cpp): CUSTOM_OP_IMPL(random_multinomial, 2, 1):
//   logits [batch, classes] (rank 2, non-empty; floating or integer), numSamples an INT32
//   one-element shape-value input (> 0), iArg 0 the class axis (default rank - 1), iArg 1
//   or a D_ARG the index output type (INT64 default); out [batch, numSamples]. Its draw
//   comes from the context generator (STATEFUL). Route: a categorical draw composed from
//   the serial prefix scan and a SELECT over a stream source declared once in
//   RandomGenerationContract.h, as for the two samplers below.
//   Sample: logits [2, 5]; numSamples a literal INT32 {3}.
//
// ctc_greedy_decoder (generic/nn/ctc_greedy_decoder.cpp), ctc_beam
// (generic/decoder/ctc_beam_op.cpp): no row; native, or a delegation op list.
//   The CTC family's central program is the forward-backward lattice of ctc_loss /
//   ctc_loss_grad alone (RowProgramKind::CTC, RowDispatch.h; CtcLatticeTemplates.h,
//   built on the carried-region primitives, ADR-0184 decision 3), and
//   ctc_stage::reasonOf declines every other CTC op. Neither decoder has a lattice,
//   so no row path is kept open for the two: each stays the native op, or is listed
//   on the op list of a delegation backend whose vendor implements it. The central
//   dispatcher runs it on another lane or natively otherwise.
//   Native semantics, for a composition over primitives. Greedy decode is an argmax
//   per frame under ADR-0182's index rule -- the first NaN's index wins, otherwise
//   the first maximum, on CPU and CUDA alike -- then blank and adjacent-repeat
//   collapse, a per-row compaction, and a log-prob sum accumulated in
//   AccT = AggregateType<T> and rounded to T once; its primitive route is an ARGMAX,
//   a shifted compare and a store at a computed index (ADR-0184 "Building blocks").
//   Beam search (a pointer-linked prefix tree with a per-frame partial sort,
//   helpers/impl/ctcBeam.cpp) has no such route and stays native.
//   Samples: logits [2, 5, 4]; sequence lengths a literal INT32 {5, 3} at operand 1;
//   greedy iArgs {mergeRepeated 1, blank -1}; beam iArgs {blank -1, beamWidth 3,
//   nbest 2}.
//
// gpu_top_k_sample, gpu_top_p_sample (generic/nn/gpu_top_{k,p}_sample.cpp): class B.
//   They do not follow token_sample's contract, and ADR-0182 says so for the
//   standalone draw ("tokenSampleDrawRow and the other sampler contracts keep their
//   own no-candidate terminals"). Both call helpers::tokenSampleDraw
//   (helpers/cpu/token_sample.cpp tokenSampleDraw_ / tokenSampleDrawRow, "distinct
//   from tokenSample_"), which differs from TokenSamplerExpansion::TOKEN_SAMPLE
//   (TokenSamplerContract.h, emitTokenSampleProgram) in:
//     - the draw stream. u_b = RandomGenerator::relativeT<AccT>(b) of generator G
//       (ADR-0126: one value per row, the generator advanced by the row count). A
//       seed > 0 builds a local RandomGenerator(seed, seed ^ 0xdeadbeef) and leaves
//       the context generator untouched; otherwise G is the context generator, which
//       rewindH(batch) advances only after a non-greedy draw with no caller uniforms.
//       token_sample draws Philox tokenSampleUniform(root, row, draw), two draws per
//       row, with the root from resolveTokenSampleSeed / tokenSampleContextRoot and a
//       one-step context advance. Neither stream source RandomGenerationContract.h
//       can state fits: CONTEXT with applySeedArgument (any nonzero seed, mutates the
//       persistent generator) and LOCAL_ROOT_SEED(rootSeed, seedArg) (a fixed root
//       word) both differ from a seed > 0 gate with both state words from the seed.
//     - operands and outputs. Input 1 is floating caller uniforms (token_sample's is
//       an INT32 allow-mask); gpu_top_p_sample's input 2 is an integer token history
//       whose penalties rewrite a copy of the last position; two outputs (INT64 tokens
//       and the probability of each token under the kept distribution, in the logits
//       type); no decode-policy IArg tail.
//     - arguments. gpu_top_k_sample: iArgs {topK 50, seed 0}, tArg temperature 1.
//       gpu_top_p_sample: iArg seed, tArgs {topP 0.9, temperature 1, repetition 1,
//       frequency 0, presence 0}.
//     - math. An unsaturated multiply by 1/temperature, the k-th largest positive
//       weight (nth_element), a sorted-prefix top-p threshold, and a pick of the first
//       token whose cumulative weight exceeds u * total (the last kept token when
//       rounding leaves none); token_sample saturates the scaled logit and masks reads.
//   NaN: both take no NaN candidate (greedy skips it, a NaN weight is never kept),
//   which is ADR-0182's token_sample rule; no new NaN rule is needed.
//   Route (ADR-0184 decision 3): compose the draw from the token-program
//   primitives -- the k-th largest positive weight and the sorted-prefix top-p
//   threshold are sorts, the cumulative weight is the serial prefix scan, and the
//   first token whose cumulative weight exceeds u * total is a SELECT (ADR-0184
//   "Token programs, scans and top-k on whole-tensor lanes") -- with u_b drawn from
//   a stream source declared once in RandomGenerationContract.h
//   (describeRandomStreamSource) that states "a local (seed, seed ^ 0xdeadbeef)
//   generator when seed > 0, else the context generator advanced by the row
//   count". No TokenSamplerExpansion or emitTokenDrawProgram is added for the
//   standalone draw. The row would be DATA_MOVEMENT like token_sample's, whose op
//   declares OP_TRAIT_DATA_MOVEMENT (token_sample.cpp); these two declare only
//   OP_TRAIT_FULLY_WRITING | OP_TRAIT_STATEFUL, so the same category-trait gate
//   applies.
//   Samples: logits [3, 7]; top_k iArgs {3, 11}, tArgs {0.8}; top_p iArgs {11},
//   tArgs {0.9, 0.8}.
//
// top_k_renorm, top_p_renorm (generic/nn/top_k_renorm_ops.cpp): class B.
//   Softmax over each row of rank 1 or 2 logits, a per-row threshold (the k-th
//   largest probability / the nucleus cutoff), zero below it, divide by the kept sum;
//   AccT = AggregateType<T> throughout with one cast at the store
//   (helpers/cpu/top_k_renorm.cpp and, since the CUDA kernels keep the probabilities in
//   AccT -- in the output when it is AccT, else in an AccT row scratch -- the CUDA
//   helper too). A -inf logit under a finite maximum weighs exactly 0 on both (sd_exp's
//   [-88, 88] clamp would give it exp(-88)). A row with NO candidate -- every column
//   <= the dtype's mask sentinel (token_sample_semantics.h, NaN is never a sentinel) --
//   is all-NaN in every column on both lanes (ADR-0182:149-170), never a zero row. Not a
//   RowGraph: composites are MATMUL-only
//   single-output row calls (KernelSpec::composite, RowGraph.h). Not the token-filter
//   program: its stage 1 reads NaN and -inf as the mask sentinel and filters the LAST
//   position of rank 1 to 3 logits (TokenFilterContract.h), whereas these ops
//   propagate NaN through the softmax (ADR-0182: a softmax row max is a stabilizer, a
//   NaN element already makes its row NaN) and write probabilities, not logits.
//   Route (ADR-0184 decision 3): softmax, a per-row sort-threshold, a SELECT that
//   zeroes below it and the divide by the kept sum, composed over the token-program
//   primitives (ADR-0184 "Token programs, scans and top-k on whole-tensor lanes")
//   with ADR-0182's NaN rule above. No RENORM expansion is added to the
//   token-filter family (TokenSamplerExpansion, describeTokenFilterContract,
//   emitTokenFilterProgram): its tokenProbabilityGraph / tokenKeyAtLeastGraph /
//   tokenNucleusStepGraph stages exist only in masked form, so the composition
//   reads the logits unmasked itself. The native tie
//   contract now agrees: CPU and CUDA top_k_renorm / top_p_renorm keep every token tied
//   with the cutoff probability, as every sampler does (token_sample_semantics.h,
//   "every cutoff KEEPS TIES"); the CUDA threshold is the EXACT k-th largest
//   probability / nucleus boundary probability (a bisection on the probability's bit
//   pattern, not on its value), and top_p's p is compared in AccT, not narrowed to
//   float. As for the two samplers
//   above, a DATA_MOVEMENT row needs OP_TRAIT_DATA_MOVEMENT on the op; these declare
//   only OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_FULLY_WRITING.
//   Samples: logits [3, 7]; top_k_renorm iArgs {3}; top_p_renorm tArgs {0.9}.

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <system/op_boilerplate.h>

#include <string>

namespace sd {
namespace kernelspec {

bool registerSMRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_ctc_greedy_decoder)
  // CUSTOM_OP_IMPL(ctc_greedy_decoder, 1, 2, false, 0, 2): logits [batch 2, time 5, classes 4]; the optional sequence
  // lengths a literal INT32 {5, 3}; iArgs mergeRepeated 1 and blank -1 (both required; a negative blank is the last
  // class) -> decoded INT64 [batch, time] and the log-probability in the logits type.
  require(KernelSpecBuilder("ctc_greedy_decoder")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .iArgDefault("mergeRepeated", 0, 1)
              .iArgDefault("blank", 1, -1)
              .sampleInputShapes({{2, 5, 4}, {2}})
              .literalIntInput(1, {5, 3}, DataType::INT32, {2})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_ctc_beam)
  // CUSTOM_OP_IMPL(ctc_beam, 2, 3, false, 0, -2): logits [2, 5, 4] and sequence lengths a literal INT32 {5, 3};
  // iArgs blank -1, beamWidth 3, nbest 2 (nbest <= beamWidth) -> the nbest sequences, their log-probabilities and
  // lengths.
  require(KernelSpecBuilder("ctc_beam")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .iArgDefault("blank", 0, -1)
              .iArgDefault("beamWidth", 1, 3)
              .iArgDefault("nbest", 2, 2)
              .sampleInputShapes({{2, 5, 4}, {2}})
              .literalIntInput(1, {5, 3}, DataType::INT32, {2})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_gpu_top_k_sample)
  // CUSTOM_OP_IMPL(gpu_top_k_sample, 1, 2, false, 0, 0): logits [3, 7], no caller uniforms; iArgs topK 3 and seed 11
  // (a seed > 0 draws from a local generator, so the context generator is untouched); tArg temperature 0.8 -> INT64
  // tokens [3] and their probabilities [3] in the logits type.
  {
    extern const RowGraph kGpuTopKSampleGraph;
    extern const RowGraph kGpuTopKSampleDoubleGraph;
    extern const RowGraph kGpuTopKSampleUniformsGraph;
    extern const RowGraph kGpuTopKSampleUniformsDoubleGraph;
    require(KernelSpecBuilder("gpu_top_k_sample")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .iArgDefault("topK", 0, 3)
                .iArgDefault("seed", 1, 11)
                .sampleTArgs({0.8})
                .sampleInputShapes({{3, 7}})
                .composite(&kGpuTopKSampleGraph)
                .compositeAlternatives({&kGpuTopKSampleDoubleGraph, &kGpuTopKSampleUniformsGraph,
                                        &kGpuTopKSampleUniformsDoubleGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_gpu_top_p_sample)
  // CUSTOM_OP_IMPL(gpu_top_p_sample, 1, 2, false, 0, 0): logits [3, 7], no caller uniforms or token history; iArg
  // seed 11; tArgs topP 0.9 and temperature 0.8 (the penalties keep their neutral defaults).
  {
    extern const RowGraph kGpuTopPSampleGraph;
    extern const RowGraph kGpuTopPSampleDoubleGraph;
    extern const RowGraph kGpuTopPSampleUniformsGraph;
    extern const RowGraph kGpuTopPSampleUniformsDoubleGraph;
    require(KernelSpecBuilder("gpu_top_p_sample")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .iArgDefault("seed", 0, 11)
                .sampleTArgs({0.9, 0.8})
                .sampleInputShapes({{3, 7}})
                .composite(&kGpuTopPSampleGraph)
                .compositeAlternatives({&kGpuTopPSampleDoubleGraph, &kGpuTopPSampleUniformsGraph,
                                        &kGpuTopPSampleUniformsDoubleGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_random_multinomial)
  // CUSTOM_OP_IMPL(random_multinomial, 2, 1, false, 0, 0): logits [2, 5]; numSamples a literal INT32 {3} (the shape
  // function reads its value) -> INT64 indices [2, 3].
  require(KernelSpecBuilder("random_multinomial")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .sampleInputShapes({{2, 5}, {1}})
              .literalIntInput(1, {3}, DataType::INT32, {1})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_top_k_renorm)
  // CUSTOM_OP_IMPL(top_k_renorm, 1, 1, false, 0, 1): logits [3, 7] (rank 1 or 2); iArg k 3 (> 0, required).
  {
    extern const RowGraph kTopKRenormGraph;
    extern const RowGraph kTopKRenormRank1Graph;
    extern const RowGraph kTopKRenormNoFilterGraph;
    extern const RowGraph kTopKRenormRank1NoFilterGraph;
    require(KernelSpecBuilder("top_k_renorm")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .iArgDefault("k", 0, 3)
                .sampleInputShapes({{3, 7}})
                .composite(&kTopKRenormGraph)
                .compositeAlternatives({&kTopKRenormRank1Graph, &kTopKRenormNoFilterGraph,
                                        &kTopKRenormRank1NoFilterGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_top_p_renorm)
  // CUSTOM_OP_IMPL(top_p_renorm, 1, 1, false, 1, 0): logits [3, 7]; tArg p 0.9 (in (0, 1], required).
  {
    extern const RowGraph kTopPRenormGraph;
    extern const RowGraph kTopPRenormRank1Graph;
    require(KernelSpecBuilder("top_p_renorm")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .sampleTArgs({0.9})
                .sampleInputShapes({{3, 7}})
                .composite(&kTopPRenormGraph)
                .compositeAlternatives({&kTopPRenormRank1Graph})
                .registerSpec(&rowErr));
  }
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
