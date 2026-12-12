/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch AU: audio / signal ops (ops/declarable/generic/{audio,signal}/*.cpp over
// helpers/{cpu,cuda}/{audio,signal}.*). See KernelSpecBatchRows.h.
//
// Two rows state the op's exact program (pre_emphasis and a_weighting, class A below). Nine more are
// body-less identity rows (class I: audio_normalize, chroma_features, spectral_centroid,
// spectral_rolloff, zero_crossing_rate, hann_window, hamming_window, blackman_window, mel_filterbank):
// the op's name, the category its own DECLARE_TYPES names, its arity, its dtypes and a sample native
// accepts, and no body -- every lane implements a row from its declaration, so a body the vocabulary
// cannot state would either name a program no lane has or approximate the native arithmetic, and
// neither is coverage; a body-less row is declined by every lane with the primitive its route below
// names. Five class I rows state their program as a RowGraph over existing rows instead (RowGraph.cpp:
// audio_normalize per mode, spectral_centroid, spectral_rolloff per fold, zero_crossing_rate per signal rank,
// pitch_detection per lag range -- its descriptor states REDUCTION: each frame's lag search folds into one pitch);
// their B / C entries below describe native's arithmetic, which each graph's own comment maps to its nodes.
// The seven spectral ops (audio_resample, dft, stft, mel_spectrogram, mfcc, whisper_mel_spectrogram, griffin_lim)
// are class S rows (KernelCategory::SPECTRAL, below); every one but dft states its program as a RowGraph too (dft is
// body-less until its own is stated).
//
// Classes used below: A = the exact row is registered here. B = one primitive is missing (an ExprOp,
// a scalar leaf, a fold-order property of an existing primitive -- each entry lists exactly which);
// once it exists the row is a few lines over existing primitives. C = the op is a composition
// (framing, an O(n^2) transform, a scan or search, an iteration) of primitives, some of which are
// the building blocks ADR-0184 lists. D = native is itself undefined for the case (none).
// Route (ADR-0184 decision 3): every B and C entry below is a composition over primitives. A missing
// capability is a primitive every lowering lane implements, with native's arithmetic as its
// reference semantics (a transcendental leaf under ADR-0179, a building block under ADR-0184),
// never a window kind, a generator value family, a transform contract or a framing program.
//
// ── A: pre_emphasis (generic/audio/pre_emphasis.cpp; preEmphasis_ in helpers/cpu/audio.cpp and
//    preEmphasisKernel in helpers/cuda/audio.cu state one contract) ──
//   y[b, 0] = x[b, 0];   y[b, i] = x[b, i] - T(coefficient) * x[b, i - 1]   (i >= 1)
// Every operation is in the storage type T and rounds once (a float16/bfloat16 operator rounds its
// result, the host build contracts nothing), the coefficient converts once from the double tArg 0
// (default 0.97), and sample 0 is a plain copy, so a NaN or -0 there is preserved. The body is
// INPUT_SHIFTED(0, -1) -- the previous sample, whose wrap at sample 0 the first-sample SELECT masks
// -- under NATIVE_FLOAT with a STORAGE_ROUND on each native T rounding (the same statement the
// `scale` and `lrelu` rows make for their T(tArg)).
// Rank: native takes the last axis as the sample axis and every leading axis as batch (rank 1 is one
// signal, rank >= 3 flattens its leading axes), so sample 0 of each row is a plain copy. The
// first-sample test reads OUTPUT_COORD(-1), the output's own coordinate along its LAST axis
// (exprOutputCoordAxis counts a negative axis from the end), so one body serves every rank >= 1. A
// rank-0 call has no sample axis: alignKernelExprOperands declines it with a named reason and
// native runs it, which rejects it (the REQUIRE_TRUE on the input rank in pre_emphasis.cpp). dtypes
// F16|BF16|F32|F64 are DECLARE_TYPES' ALL_FLOATS in and out; the output type is input 0's, as the
// shape function derives it.
//
// ── B: one primitive missing ──
// a_weighting (a_weighting.cpp; aWeighting_ in helpers/cpu/audio.cpp): a unary map evaluated in
//   DOUBLE for every float storage (ra = num / den guarded at 1e-30; out = T(ra > 1e-30 ?
//   20 * log10(ra) + 2 : -100)), log10 being sd::math::sd_log10_raw: ADR-0196's project-owned
//   binary64 log10 (templatemath.h, the composeLogarithmInBase sequence), with no host libm or
//   libdevice call. LOG10 is the unary ExprOp (KernelExpr.h) that every lowering lane composes from
//   that same sequence (ADR-0196 (3)), so the row is one ExprGraph body; the descriptor states OP_TRAIT_UNARY_ELEMENTWISE | FULLY_WRITING (a_weighting.cpp
//   DECLARE_TYPES).
// hann_window / hamming_window / blackman_window (generic/signal/window_functions.cpp; hannWindow_,
//   hammingWindow_ and blackmanWindow_ in helpers/cpu/signal.cpp): CONSTANT_GENERATION (each op's
//   DECLARE_TYPES states it) whose size is input 0's VALUE and whose element is a double cosine sum
//   of 2*pi*i/denom (denom = periodic ? size : size - 1; periodic is iArg 0, default true), cast to
//   T once; a symmetric one-sample window (denom 0) is 1. describeConstantGeneration
//   (RowDispatchSelect.cpp) resolves only FILL, the listed ConstantGenIotaKind values and RNG; a
//   window is none of them, and no kind is added for it. Route (ADR-0184 decision 3): a body over
//   OUTPUT_COORD(0), CONST, COS and SELECT (periodic, and denom > 0) under constant generation, with
//   the size as a value leaf and periodic through the integer-argument scalar leaf (an ADR-0184
//   building block); no window kind and no contract struct.
// mel_filterbank (mel_filterbank.cpp; melFilterbank_, hzToMel and melToHz in helpers/cpu/audio.cpp):
//   a zero-input generator whose element is a pure function of (m, k) and host double math --
//   sd_log10_raw (ADR-0196), std::pow -- cast to T (the output type is D arg 0, FLOAT32 when absent). Route
//   (ADR-0184 decision 3): a body over OUTPUT_COORD(0) and OUTPUT_COORD(1) with the LOG10 primitive
//   (see a_weighting), the existing POW, and the integer-argument scalar leaf for numMelBins,
//   fftSize and sampleRate (iArgs 0-2; SCALAR_PARAM binds tArgs only), the two edges staying tArgs;
//   no generator value family. The descriptor states OP_TRAIT_CONSTANT_GENERATION | FULLY_WRITING
//   (mel_filterbank.cpp DECLARE_TYPES).
// audio_normalize (audio_normalize.cpp; audioNormalize_ in helpers/cpu/audio.cpp): out = x * scale
//   per row, scale = double(cur) > 1e-10 ? T(target) / cur : 0, cur = max |x| (strict `>`, so a NaN
//   is skipped) or, for iArg 0 = 1, an RMS that accumulates sequentially in T. The descriptor states
//   OP_TRAIT_NORMALIZATION | FULLY_WRITING (audio_normalize.cpp DECLARE_TYPES). Route (ADR-0184
//   decision 3): the max-abs mode is an authored NormProgram (a composition of passes) and iArg 0 is
//   structural, so a row (none is registered yet: the op runs native) would state that mode under
//   requiredIArg(0, 0), and a call with iArg 0 = 1 would decline to native. The two modes are not two
//   iArg variants (IArgVariants.h): a variant is an
//   ExprGraph MAP body of a registered row, which a NormProgram is not. The RMS mode's in-T sequential
//   sum is not what a widened-accumulator SUM
//   states for HALF/BFLOAT16: that is a fold-order gap in the REDUCE primitive (a serial in-T
//   accumulation every lowering lane implements, ADR-0184 decision 5), not a per-op serial pass.
// audio_resample (audio_resample.cpp; audioResample_ in helpers/cpu/audio.cpp): fixed 16-tap Lanczos
//   (a = 8, no antialias scaling) over the in-range taps, each weight computed in double and
//   converted to T, sum and weight sum accumulated in T, out = sum / weightSum when
//   double(weightSum) > 1e-10, else 0. ResizeTemplates.h has a SPAN program only for
//   LANCZOS3/LANCZOS5 (host spans, antialiased), and this op does not need one. Route (ADR-0184
//   decision 3): TAKE over the 16 taps (the source position from OUTPUT_COORD and the two
//   sample-rate iArgs through the integer-argument scalar leaf, the out-of-range taps masked by
//   SELECT), the weight as ExprOps (SIN, DIV and the |x| tests) and REDUCE for the two sums; no
//   fixed-support Lanczos program. The descriptor states FULLY_WRITING | OP_TRAIT_SPECTRAL
//   (audio_resample.cpp DECLARE_TYPES); a row of this op keeps whatever category its program has and
//   the descriptor then states that bit too.
//
// ── C: a composition over primitives (ADR-0184 decision 3) ──
// dft (dft.cpp; dft_ in helpers/cpu/signal.cpp) and stft (stft.cpp; stft_ in the same file): an
//   O(n^2) transform accumulated in T in ascending n with the angle rounded to T before cos/sin:
//   dft folds the complex term `acc + (re * cos(a) - im * sin(a))`, stft the real frame term
//   `acc + frame[n] * cos(a)` (and sin). MATMUL contracts take tensor operands and the TILED_DOT /
//   SERIAL_FMA orders, which do not state that per-term fold. Route (ADR-0184 decision 3): a trig
//   basis generated from OUTPUT_COORD (the angle rounded to T, then COS / SIN), a CONTRACT with
//   native's serial per-term fold, and an unfold primitive for the frames (composed from TAKE /
//   OFFSET over an IOTA-built frame index); no transform contract and no framing program. stft adds
//   the window multiply, an ExprOp, and its shape function pins FLOAT32 (stft.cpp): the op runs the
//   helper in T = the signal's type (the window converted to T, a dense T temporary when the output
//   is not already one) and assigns the result into the FLOAT32 output.
// mel_spectrogram, mfcc, whisper_mel_spectrogram (mel_spectrogram.cpp, mfcc.cpp,
//   whisper_mel_spectrogram.cpp; melSpectrogram_, mfcc_ and whisperMelSpectrogram_ in
//   helpers/cpu/audio.cpp): a periodic Hann frame, an O(n^2) per-frame transform in T (sd_cos /
//   sd_sin), power, the in-op mel filterbank matmul in T, then sd_log(max(., 1e-10)) and a DCT-II
//   (mfcc: each T is multiplied by a double std::cos, so part of its arithmetic is double) or
//   sd_log10_raw (ADR-0196), a per-batch max clamp and a rescale (whisper; LOG10 again). Route (ADR-0184
//   decision 3): the dft / stft composition above (the unfold, the Hann window as ExprOps, the trig
//   basis and the per-term fold) feeding the mel_filterbank body and a CONTRACT for the mel matmul,
//   then LOG / LOG10 ExprOps, a REDUCE max for the per-batch clamp and, for mfcc, a second
//   trig-basis CONTRACT for the DCT-II; no dft contract, mel generator or frame-extraction program.
// griffin_lim (griffin_lim.cpp; griffinLim_ in helpers/cpu/audio.cpp): numIterations (iArg 2) rounds
//   of ISTFT/STFT carrying a phase estimate. Route (ADR-0184 decision 3): a RowGraph LOOP (ADR-0156
//   P5) whose trip count is that integer argument and whose carried tensor is the phase estimate,
//   the body being the dft / stft composition above.
// chroma_features (chroma_features.cpp; chromaFeatures_ in helpers/cpu/audio.cpp): a scatter-add into
//   numChroma bins by a host-derived map (numChroma * log2(f / 261.63), fmod by numChroma, then
//   % numChroma; frequency bin 0 is skipped) accumulated sequentially in T. IndexMovement scatters
//   by an index OPERAND, and there is no LOG2. Route (ADR-0184 decision 3): the bin index is an
//   ExprOp composition over OUTPUT_COORD (the LOG2 primitive, a unary ExprOp like LOG10, with FMOD
//   and the integer cast), sampleRate, fftSize and numChroma come through the integer-argument
//   scalar leaf, and the accumulation is a store at a computed index that adds in ascending
//   frequency order in T (an ADR-0184 building block). The descriptor states OP_TRAIT_REDUCTION |
//   FULLY_WRITING (the frequency axis folds from bins into numChroma bins).
// pitch_detection (pitch_detection.cpp; pitchDetection_ in helpers/cpu/audio.cpp): per frame, a lag
//   loop with bounds computed from three scalars (sampleRate, minFreq and maxFreq, clamped at
//   frameLength), a normalized autocorrelation (three serial in-T folds over frameLength - lag
//   samples) and a strict-first-max threshold test (maxCorr > 0.2). Route (ADR-0184 decision 3):
//   the frames come from the unfold above, the lag loop is a loop with a data-dependent trip count
//   (an ADR-0184 building block; the inner fold's trip count frameLength - lag follows the loop
//   index), and the strict-first-max over the lags is native's own comparison order inside that
//   loop; no framed-correlation or argmax program.
// spectral_centroid, spectral_rolloff (spectral_centroid.cpp, spectral_rolloff.cpp; spectralCentroid_
//   and spectralRolloff_ in helpers/cpu/audio.cpp): REDUCTION over axis 1 of a rank-3
//   [batch, bins, frames] input. ReduceAxesArg offers only INPUT_THEN_IARGS, IARGS_THEN_INPUT,
//   LAST_AXIS and ALL_AXES (the iArgs here are {sampleRate, fftSize}); freqScale = T(sampleRate) /
//   T(fftSize) comes from iArgs; the centroid folds two accumulators sequentially in T and the
//   rolloff needs a total pass and a running-prefix first match against T(percent) * total. Route
//   (ADR-0184 decision 3): freqScale through the integer-argument scalar leaf; axis 1 is moved last
//   by PERMUTE so the reduction is the LAST_AXIS REDUCE (with the same in-T serial fold order as
//   audio_normalize's RMS); the rolloff's running prefix is the PREFIX token and its first match a
//   first-index REDUCE.
// zero_crossing_rate (zero_crossing_rate.cpp; zeroCrossingRate_ in helpers/cpu/audio.cpp):
//   hop-strided frames with an adjacent-pair sign-change count; REDUCE over LAST_AXIS covers whole
//   rows only. Route (ADR-0184 decision 3): the frames come from the unfold (TAKE / OFFSET over an
//   IOTA-built frame index), the adjacent pair is the OFFSET-shifted frame read against itself, the
//   crossing test is two compares in an ExprOp, and the count is a REDUCE over the frame axis,
//   divided by T(frameLength - 1); no frame program.

#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

#if NOT_EXCLUDED(OP_hann_window) || NOT_EXCLUDED(OP_hamming_window) || NOT_EXCLUDED(OP_blackman_window)
constexpr int64_t kWindowHann = 0;
constexpr int64_t kWindowHamming = 1;
constexpr int64_t kWindowBlackman = 2;
constexpr int64_t kWindowSymmetricSelector = 0;
constexpr int64_t kWindowPeriodicSelector = 1;
constexpr double kWindowPi = 3.14159265358979323846;

std::string windowOperandExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 1)
    return "window op: expects 1 size input, got " + std::to_string(call.inputShapes.size());
  if (call.inputLength(0) < 1)
    return "window op: size input (input 0) is empty";
  if (call.outputShape.size() != 1 || call.outputShape[0] < 1)
    return "window op: output must be a non-empty 1-D vector";
  return "";
}

int64_t selectWindowVariant(const LongType* iArgs, int numIArgs, int64_t /*param*/) {
  // Omitted iArg 0 defaults to periodic = true (window_functions.cpp).
  return (numIArgs > 0 && iArgs != nullptr && iArgs[0] == 0) ? kWindowSymmetricSelector
                                                              : kWindowPeriodicSelector;
}

void buildWindowVariant(const KernelSpec& /*base*/, int64_t selector, int64_t param, KernelSpec* variant) {
  variant->hasBody = true;
  variant->alignments = {KernelOperandAlignment::FIRST_ELEMENT};
  variant->operandExtent = &windowOperandExtent;

  KernelTypeSignature intSig;
  intSig.inputs = {KDT_INTEGER_TYPES};
  intSig.output = KDT_F32;
  intSig.outputRule = KernelOutputRule::ANY_IN_MASK;
  intSig.compute = KernelComputeType::OUTPUT;
  intSig.bodyDescribes = true;
  variant->signatures = {intSig};

  const bool periodic = (selector != kWindowSymmetricSelector);
  ExprGraph g;
  const int32_t f64First = static_cast<int32_t>(g.nodes().size());
  const Expr i = g.outputCoord(0);
  const Expr n = g.outputExtent(0);
  Expr denom = n;
  Expr hasDenom;
  if (!periodic) {
    denom = g.binary(ExprOp::SUB, n, g.c(1.0));
    hasDenom = g.binary(ExprOp::CMP_GT, denom, g.c(0.0));
    denom = select(hasDenom, denom, g.c(1.0));
  }

  const Expr angle2 = g.binary(ExprOp::DIV, g.binary(ExprOp::MUL, g.c(2.0 * kWindowPi), i), denom);
  const Expr cos2 = g.unary(ExprOp::COS, angle2);
  Expr value;
  if (param == kWindowHann) {
    value = g.binary(ExprOp::MUL, g.c(0.5), g.binary(ExprOp::SUB, g.c(1.0), cos2));
  } else if (param == kWindowHamming) {
    value = g.binary(ExprOp::SUB, g.c(0.54), g.binary(ExprOp::MUL, g.c(0.46), cos2));
  } else {
    const Expr angle4 = g.binary(ExprOp::DIV, g.binary(ExprOp::MUL, g.c(4.0 * kWindowPi), i), denom);
    const Expr cos4 = g.unary(ExprOp::COS, angle4);
    const Expr head = g.binary(ExprOp::SUB, g.c(0.42), g.binary(ExprOp::MUL, g.c(0.5), cos2));
    value = g.binary(ExprOp::ADD, head, g.binary(ExprOp::MUL, g.c(0.08), cos4));
  }
  if (!periodic) value = select(hasDenom, value, g.c(1.0));

  const int32_t f64Last = static_cast<int32_t>(g.nodes().size());
  for (int32_t node = f64First; node < f64Last; ++node) g.setNodePolicy(Expr(&g, node), DataType::DOUBLE, true);
  g.setRoot(value);
  variant->body = std::move(g);
}
#endif

}  // namespace

bool registerAURows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;
#if NOT_EXCLUDED(OP_pre_emphasis)
  {
    // The all-T float signature the elementwise rows share (builtinNativeFloatSignature): input and
    // output carry one storage type from ALL_FLOATS, NATIVE_FLOAT compute, the body exact.
    KernelTypeSignature floating;
    floating.inputs.assign(1, KDT_FLOAT_TYPES);
    floating.output = KDT_FLOAT_TYPES;
    floating.bodyDescribes = true;
    require(KernelSpecBuilder("pre_emphasis")
                .category(KernelCategory::UNARY_ELEMENTWISE)
                // DECLARE_TYPES(pre_emphasis)'s own addTraits(): a per-element map that reads its
                // NEIGHBOUR, so never a same-position chain member or in-place alias.
                .traits(ops::OP_TRAIT_UNARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_OFFSET_READ)
                .usesOffsetRead(true)
                // Any output rank >= 1: the sample axis is the last one (the body's OUTPUT_COORD(-1)),
                // so no requiredOutputRank pins the body to one rank.
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .signature(floating)
                // pre_emphasis.cpp: block.numT() > 0 ? T_ARG(0) : 0.97, and the op declares a
                // variable tArg count, so the scalar is optional.
                .scalar("coefficient", 0, 0.97)
                // Three batch rows over a prime sample count: the wrap and the first-sample select
                // both matter, and no axis is degenerate.
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 17}})
                .notes("Pre-emphasis along the last axis of an input of any rank >= 1 (the leading axes are "
                       "batch): sample 0 of each row is copied, sample i is x[i] - T(coefficient) * x[i - 1]; "
                       "every operation rounds to the storage type")
                .body([](ExprGraph& g) {
                  const Expr x = g.input(0);
                  // The previous sample along the last axis; at sample 0 it wraps to the last one,
                  // which the select below never takes.
                  const Expr previous = g.inputShifted(0, -1);
                  // preEmphasis_ in helpers/cpu/audio.cpp: `const T coeff = static_cast<T>(coefficient)`.
                  const Expr coefficient = storageRound(g.scalarParam(0));
                  // The output's own coordinate along its last axis, the sample axis at every rank;
                  // sample 0 is preEmphasis_'s plain copy.
                  const Expr firstSample = eq(g.outputCoord(-1), g.c(0.0));
                  // preEmphasis_: `in - coeff * prev` in T, the product and the difference
                  // each rounded to T.
                  return select(firstSample, x, storageRound(x - storageRound(coefficient * previous)));
                })
                .registerSpec(&rowErr));
  }
#endif
  // ── Class S: body-less SPECTRAL identity rows (KernelCategory::SPECTRAL, whose trait OP_TRAIT_SPECTRAL each op's
  // DECLARE_TYPES states with FULLY_WRITING, ALL_FLOATS in and out). These are the seven spectral ops the class list
  // above leaves without a row until the category existed; each route (B / C above) is the program a lane composes
  // once its primitives land. Each sample is a call native's shape function accepts: a 16-point FFT at 16 kHz, a
  // signal of at least one frame.
#if NOT_EXCLUDED(OP_audio_resample)
  // audio_resample.cpp: CUSTOM_OP_IMPL(audio_resample, 1, 1, false, 0, 2); a rank-1 or rank-2 signal, iArgs
  // {origSampleRate, targetSampleRate} both required. The program is a RowGraph (RowGraph.cpp buildAudioResampleGraph):
  // the 16-tap Lanczos weight table and the two folds over it.
  {
    extern const RowGraph kAudioResampleGraph;
    require(KernelSpecBuilder("audio_resample")
                .category(KernelCategory::SPECTRAL)
                .traits(ops::OP_TRAIT_SPECTRAL | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .iArgDefault("origSampleRate", 0, 16000)
                .iArgDefault("targetSampleRate", 1, 8000)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 64}})
                .composite(&kAudioResampleGraph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_dft)
  // signal/dft.cpp: CUSTOM_OP_IMPL(dft, 1, 1, false, 0, -2); a [..., N, 2] (re, im) input, iArgs {axis = -2,
  // inverse = 0, onesided = 0} all optional.
  require(KernelSpecBuilder("dft")
              .category(KernelCategory::SPECTRAL)
              .traits(ops::OP_TRAIT_SPECTRAL | ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(1)
              .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 8, 2}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_stft)
  // signal/stft.cpp: CUSTOM_OP_IMPL(stft, 2, 1, false, 0, -2); a rank-1..3 ALL_FLOATS signal and the scalar ALL_INTS
  // frame step, a VALUE the shape function reads (e<int>(0)); the window (input 2) and the frame length (input 3) are
  // optional, so the frame is the default 256 samples and the signal holds at least one. The program is a RowGraph per
  // arity (RowGraph.cpp buildStftGraph): the frames gathered at the step's run-time value, and a LOOP over the samples
  // folding each bin's two sums.
  {
    extern const RowGraph kStftGraph;
    extern const RowGraph kStftWindowGraph;
    extern const RowGraph kStftWindowLengthGraph;
    require(KernelSpecBuilder("stft")
                .category(KernelCategory::SPECTRAL)
                .traits(ops::OP_TRAIT_SPECTRAL | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(2)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 320}, {1}})
                .literalIntInput(/*operandIndex*/ 1, {64}, DataType::INT32, {1})
                .composite(&kStftGraph)
                .compositeAlternatives({&kStftWindowGraph, &kStftWindowLengthGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_mel_spectrogram)
  // mel_spectrogram.cpp: CUSTOM_OP_IMPL(mel_spectrogram, 1, 1, false, -2, -2); iArgs {sampleRate, fftSize, hopLength,
  // numMelBins}, tArgs {lowerEdgeHz = 0, upperEdgeHz = 8000, power = 2} optional. The program is a RowGraph built from
  // the call's edges on the mel scale and its power form (RowGraph.cpp buildMelSpectrogramGraph): the declared graph
  // is this sample call's, and callBuiltRowGraph builds every other call's.
  {
    extern const RowGraph kMelSpectrogramGraph;
    require(KernelSpecBuilder("mel_spectrogram")
                .category(KernelCategory::SPECTRAL)
                .traits(ops::OP_TRAIT_SPECTRAL | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .iArgDefault("sampleRate", 0, 16000)
                .iArgDefault("fftSize", 1, 16)
                .iArgDefault("hopLength", 2, 8)
                .iArgDefault("numMelBins", 3, 4)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 64}})
                .composite(&kMelSpectrogramGraph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_mfcc)
  // mfcc.cpp: CUSTOM_OP_IMPL(mfcc, 1, 1, false, -2, -2); iArgs {sampleRate, fftSize, hopLength, numMelBins, numMfcc
  // <= numMelBins}, the edges optional. The program is a RowGraph built from the call's edges on the mel scale
  // (RowGraph.cpp buildMfccGraph): the declared graph is this sample call's, and callBuiltRowGraph builds every other
  // call's.
  {
    extern const RowGraph kMfccGraph;
    require(KernelSpecBuilder("mfcc")
                .category(KernelCategory::SPECTRAL)
                .traits(ops::OP_TRAIT_SPECTRAL | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .iArgDefault("sampleRate", 0, 16000)
                .iArgDefault("fftSize", 1, 16)
                .iArgDefault("hopLength", 2, 8)
                .iArgDefault("numMelBins", 3, 4)
                .iArgDefault("numMfcc", 4, 3)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 64}})
                .composite(&kMfccGraph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_whisper_mel_spectrogram)
  // whisper_mel_spectrogram.cpp: CUSTOM_OP_IMPL(whisper_mel_spectrogram, 1, 1, false, -2, -2); iArgs {sampleRate,
  // fftSize, hopLength, numMelBins, targetFrames}, the edges optional. The program is a RowGraph per pair of edges
  // (RowGraph.cpp buildWhisperMelSpectrogramGraph): the sample's 7 frames pad to its 8 target frames.
  {
    extern const RowGraph kWhisperMelSpectrogramGraph;
    require(KernelSpecBuilder("whisper_mel_spectrogram")
                .category(KernelCategory::SPECTRAL)
                .traits(ops::OP_TRAIT_SPECTRAL | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .iArgDefault("sampleRate", 0, 16000)
                .iArgDefault("fftSize", 1, 16)
                .iArgDefault("hopLength", 2, 8)
                .iArgDefault("numMelBins", 3, 4)
                .iArgDefault("targetFrames", 4, 8)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 64}})
                .composite(&kWhisperMelSpectrogramGraph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_griffin_lim)
  // griffin_lim.cpp: CUSTOM_OP_IMPL(griffin_lim, 1, 1, false, 0, -2); a rank-3 [batch, bins, frames] magnitude
  // spectrum, iArgs {fftSize, hopLength, numIterations}; the output is [batch, (frames - 1) * hopLength + fftSize].
  // The program is one RowGraph (RowGraph.cpp buildGriffinLimGraph): numIterations rounds of the inverse transform,
  // the overlap-add and the forward transform, each fold in native's own order and type.
  {
    extern const RowGraph kGriffinLimGraph;
    require(KernelSpecBuilder("griffin_lim")
                .category(KernelCategory::SPECTRAL)
                .traits(ops::OP_TRAIT_SPECTRAL | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .iArgDefault("fftSize", 0, 16)
                .iArgDefault("hopLength", 1, 4)
                .iArgDefault("numIterations", 2, 2)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{1, 9, 5}})
                .composite(&kGriffinLimGraph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_a_weighting)
  {
    // aWeighting_ (helpers/cpu/audio.cpp, aWeightingKernel in helpers/cuda/audio.cu: one contract) evaluates in
    // DOUBLE whatever the storage: the frequency widens once, and the result narrows once to the output type.
    KernelTypeSignature doubleSignature;
    doubleSignature.inputs.assign(1, KDT_FLOAT_TYPES);
    doubleSignature.output = KDT_FLOAT_TYPES;
    doubleSignature.compute = KernelComputeType::DOUBLE;
    doubleSignature.bodyDescribes = true;
    require(KernelSpecBuilder("a_weighting")
                .category(KernelCategory::UNARY_ELEMENTWISE)
                // DECLARE_TYPES(a_weighting)'s own addTraits(): out[i] is a function of frequencies[i] alone.
                .traits(ops::OP_TRAIT_UNARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING)
                // Any rank >= 1: every element is independent, so no body is pinned to one rank.
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .signature(doubleSignature)
                // Frequencies on both sides of every pole of the filter, and a value with den <= 1e-30 (0), so the
                // guarded branches and the log10 all run.
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 17}})
                .notes("IEC 61672 A-weighting of each element's frequency in dB, evaluated in DOUBLE: "
                       "20 * log10(ra) + 2 where ra > 1e-30, else -100, narrowed once to the storage type")
                .body([](ExprGraph& g) {
                  const Expr f = g.input(0);
                  const Expr f2 = f * f;
                  // num = 12194.0 * 12194.0 * f2 * f2, folded left to right as the C++ expression is.
                  const Expr num = ((12194.0 * 12194.0) * f2) * f2;
                  // den = (f2 + 20.6 * 20.6) * sqrt((f2 + 107.7 * 107.7) * (f2 + 737.9 * 737.9)) * (f2 + 12194.0 * 12194.0)
                  const Expr den = ((f2 + 20.6 * 20.6) * sqrt((f2 + 107.7 * 107.7) * (f2 + 737.9 * 737.9))) *
                                   (f2 + 12194.0 * 12194.0);
                  // ra = (den > 1e-30) ? num / den : 0.0
                  const Expr ra = select(den > 1e-30, num / den, g.c(0.0));
                  // aWeight = (ra > 1e-30) ? 20.0 * log10(ra) + 2.0 : -100.0
                  const Expr decibels = 20.0 * g.unary(ExprOp::LOG10, ra) + 2.0;
                  return select(ra > 1e-30, decibels, g.c(-100.0));
                })
                .registerSpec(&rowErr));
  }
#endif

  // ── Class I: body-less identity rows (ADR-0169 decision 2, the shape KernelSpecOpTable.cpp's categoryRow()
  // builds). Each states the category its op's own DECLARE_TYPES names (CATEGORY_TRAIT_MISSING), a trait subset of
  // that descriptor (TRAIT_DRIFT), the arity, the op's dtypes and the call arguments a sample needs so native's shape
  // function accepts it. The sample signals and spectra are a 16-point FFT at 16 kHz (fftSize / 2 + 1 = 9 bins), small
  // enough for every shape function's REQUIRE_TRUE on the frame count.
  const auto identityRow = [](const char* name, KernelCategory category, uint64_t traits, int inputs,
                              uint32_t dtypes) {
    KernelSpecBuilder builder(name);
    builder.category(category).traits(traits).dtypes(dtypes).inputs(inputs);
    return builder;
  };
  (void)identityRow;
#if NOT_EXCLUDED(OP_audio_normalize)
  // audio_normalize.cpp: CUSTOM_OP_IMPL(audio_normalize, 1, 1, false, -2, -2); NORMALIZATION | FULLY_WRITING over
  // ALL_FLOATS in and out, the output has the input's shape and type. tArg 0 (target level, default 1) and iArg 0 (RMS
  // mode, default peak) are optional, so the default call is the sample. The program is a RowGraph per mode
  // (RowGraph.cpp buildAudioNormalizeGraph): the peak graph at the default call, the RMS graph at I arg 0 = 1.
  {
    extern const RowGraph kAudioNormalizePeakGraph;
    extern const RowGraph kAudioNormalizeRmsGraph;
    require(identityRow("audio_normalize", KernelCategory::NORMALIZATION,
                        ops::OP_TRAIT_NORMALIZATION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_FLOAT_TYPES)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 17}})
                .composite(&kAudioNormalizePeakGraph)
                .compositeAlternatives({&kAudioNormalizeRmsGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_chroma_features)
  // chroma_features.cpp: one rank-3 [batch, bins, frames] magnitude spectrum folded over its frequency axis into
  // numChroma bins (REDUCTION | FULLY_WRITING, ALL_FLOATS). iArgs {sampleRate, fftSize, numChroma}. The program is a
  // RowGraph per chroma map (RowGraph.cpp buildChromaFeaturesGraph): the declared graph at the sample call, every
  // other call's built from its own map.
  {
    extern const RowGraph kChromaFeaturesGraph;
    require(identityRow("chroma_features", KernelCategory::REDUCTION,
                        ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_FLOAT_TYPES)
                .iArgDefault("sampleRate", 0, 16000)
                .iArgDefault("fftSize", 1, 16)
                .iArgDefault("numChroma", 2, 12)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 9, 4}})
                .composite(&kChromaFeaturesGraph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_spectral_centroid)
  // spectral_centroid.cpp: the frequency-weighted mean of each frame of a rank-3 [batch, bins, frames] spectrum,
  // folded over axis 1 (REDUCTION | FULLY_WRITING, ALL_FLOATS). iArgs {sampleRate, fftSize}. The program is a
  // RowGraph (RowGraph.cpp buildSpectralCentroidGraph).
  {
    extern const RowGraph kSpectralCentroidGraph;
    require(identityRow("spectral_centroid", KernelCategory::REDUCTION,
                        ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_FLOAT_TYPES)
                .iArgDefault("sampleRate", 0, 16000)
                .iArgDefault("fftSize", 1, 16)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 9, 4}})
                .composite(&kSpectralCentroidGraph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_spectral_rolloff)
  // spectral_rolloff.cpp: the frequency below which T(percent) of each frame's energy lies, over axis 1 of a rank-3
  // [batch, bins, frames] spectrum (REDUCTION | FULLY_WRITING, ALL_FLOATS). iArgs {sampleRate, fftSize}; tArg 0 is
  // the percent, default 0.85, in (0, 1]. The program is a RowGraph per fold (RowGraph.cpp
  // buildSpectralRolloffGraph): a cumsum scan where the scan's accumulator is the storage type (FLOAT32, DOUBLE) and a
  // serial LOOP over the bins where it is not (HALF, BFLOAT16).
  {
    extern const RowGraph kSpectralRolloffGraph;
    extern const RowGraph kSpectralRolloffSerialGraph;
    require(identityRow("spectral_rolloff", KernelCategory::REDUCTION,
                        ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_FLOAT_TYPES)
                .iArgDefault("sampleRate", 0, 16000)
                .iArgDefault("fftSize", 1, 16)
                .sampleTArgs({0.85})
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 9, 4}})
                .composite(&kSpectralRolloffGraph)
                .compositeAlternatives({&kSpectralRolloffSerialGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_zero_crossing_rate)
  // zero_crossing_rate.cpp: per hop-strided frame of a rank-1 or rank-2 signal, the adjacent-pair sign-change count
  // over frameLength - 1 (REDUCTION | FULLY_WRITING, ALL_FLOATS). iArgs {frameLength >= 2, hopLength}; the signal
  // holds at least one frame. The program is a RowGraph per signal rank (RowGraph.cpp buildZeroCrossingRateGraph).
  {
    extern const RowGraph kZeroCrossingRateGraph;
    extern const RowGraph kZeroCrossingRateRank1Graph;
    require(identityRow("zero_crossing_rate", KernelCategory::REDUCTION,
                        ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_FLOAT_TYPES)
                .iArgDefault("frameLength", 0, 16)
                .iArgDefault("hopLength", 1, 8)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 64}})
                .composite(&kZeroCrossingRateGraph)
                .compositeAlternatives({&kZeroCrossingRateRank1Graph})
                .registerSpec(&rowErr));
  }
#endif
  // hann_window / hamming_window / blackman_window (signal/window_functions.cpp, each CUSTOM_OP_IMPL(.., 1, 1, false,
  // 0, -2) under its own guard): CONSTANT_GENERATION | FULLY_WRITING | VALUE_DEPENDENT_SHAPE; input 0 is the window
  // size, an ALL_INTS VALUE the shape function reads (e<LongType>(0)), so the sample states it as a literal at the
  // swept integer type; the output is a FLOAT32 vector of that size. iArg 0 (periodic) is optional.
#if NOT_EXCLUDED(OP_hann_window)
  require(identityRow("hann_window", KernelCategory::CONSTANT_GENERATION,
                      ops::OP_TRAIT_CONSTANT_GENERATION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_INTEGER_TYPES)
              .literalIntInput(/*operandIndex*/ 0, {8}, DataType::INT32, {1}, /*atProbeDType*/ true)
              .iArgDefault("periodic", 0, 1)
              .alternativeSampleCall({}, {0})
              .alternativeSampleCall({}, {0}, {}, {LiteralIntInputSpec{0, {1}, DataType::INT32, {1}, true}})
              .registerSpec(&rowErr));
  require(declareIArgVariants("hann_window",
                              IArgVariantFamily{&selectWindowVariant, &buildWindowVariant},
                              kWindowHann, &rowErr));
#endif
#if NOT_EXCLUDED(OP_hamming_window)
  require(identityRow("hamming_window", KernelCategory::CONSTANT_GENERATION,
                      ops::OP_TRAIT_CONSTANT_GENERATION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_INTEGER_TYPES)
              .literalIntInput(/*operandIndex*/ 0, {8}, DataType::INT32, {1}, /*atProbeDType*/ true)
              .iArgDefault("periodic", 0, 1)
              .alternativeSampleCall({}, {0})
              .alternativeSampleCall({}, {0}, {}, {LiteralIntInputSpec{0, {1}, DataType::INT32, {1}, true}})
              .registerSpec(&rowErr));
  require(declareIArgVariants("hamming_window",
                              IArgVariantFamily{&selectWindowVariant, &buildWindowVariant},
                              kWindowHamming, &rowErr));
#endif
#if NOT_EXCLUDED(OP_blackman_window)
  require(identityRow("blackman_window", KernelCategory::CONSTANT_GENERATION,
                      ops::OP_TRAIT_CONSTANT_GENERATION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_INTEGER_TYPES)
              .literalIntInput(/*operandIndex*/ 0, {8}, DataType::INT32, {1}, /*atProbeDType*/ true)
              .iArgDefault("periodic", 0, 1)
              .alternativeSampleCall({}, {0})
              .alternativeSampleCall({}, {0}, {}, {LiteralIntInputSpec{0, {1}, DataType::INT32, {1}, true}})
              .registerSpec(&rowErr));
  require(declareIArgVariants("blackman_window",
                              IArgVariantFamily{&selectWindowVariant, &buildWindowVariant},
                              kWindowBlackman, &rowErr));
#endif
#if NOT_EXCLUDED(OP_mel_filterbank)
  // mel_filterbank.cpp: CUSTOM_OP_IMPL(mel_filterbank, 0, 1, false, -2, -2), a zero-input generator
  // (CONSTANT_GENERATION | FULLY_WRITING) whose [numMelBins, fftSize / 2 + 1] output takes its type from D arg 0
  // (ALL_FLOATS, FLOAT32 when absent), the census cell of a zero-input row. iArgs {numMelBins, fftSize, sampleRate}
  // are required; the edges (tArgs 0 / 1, default 0 and 8000 Hz) are optional.
  require(identityRow("mel_filterbank", KernelCategory::CONSTANT_GENERATION,
                      ops::OP_TRAIT_CONSTANT_GENERATION | ops::OP_TRAIT_FULLY_WRITING, 0, KDT_FLOAT_TYPES)
              .iArgDefault("numMelBins", 0, 4)
              .iArgDefault("fftSize", 1, 16)
              .iArgDefault("sampleRate", 2, 16000)
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_pitch_detection)
  // pitch_detection.cpp: per hop-strided frame of a rank-1 or rank-2 signal, a normalized-autocorrelation lag search
  // over [sampleRate / maxFreq, sampleRate / minFreq] (clamped at frameLength) folded into one pitch per frame
  // (REDUCTION | DATA_DEPENDENT | FULLY_WRITING, ALL_FLOATS). iArgs {sampleRate, frameLength, hopLength}; tArgs
  // {minFreq, maxFreq} keep their defaults (80, 1000 Hz), so at 8 kHz the lags run 8..63 inside a 64-sample frame.
  // The program is a RowGraph built from the call's lag range (RowGraph.cpp buildPitchDetectionGraph): the declared
  // graph is this sample call's, and callBuiltRowGraph builds every other range's.
  {
    extern const RowGraph kPitchDetectionGraph;
    require(identityRow("pitch_detection", KernelCategory::REDUCTION,
                        ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING, 1, KDT_FLOAT_TYPES)
                .iArgDefault("sampleRate", 0, 8000)
                .iArgDefault("frameLength", 1, 64)
                .iArgDefault("hopLength", 2, 32)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 128}})
                .composite(&kPitchDetectionGraph)
                .registerSpec(&rowErr));
  }
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
