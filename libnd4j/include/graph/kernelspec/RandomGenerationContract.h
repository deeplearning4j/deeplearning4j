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

#ifndef LIBND4J_KERNELSPEC_RANDOMGENERATIONCONTRACT_H
#define LIBND4J_KERNELSPEC_RANDOMGENERATIONCONTRACT_H

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>

// THE single generation template every RNG / constant-generation row and
// every lane (CPU-MLIR, Vulkan, NVRTC, PTX, Triton, OpenVINO/oneDNN-Graph/...)
// converges on (ADR-0126, ADR-0141 RNG contract; KernelSpec.h's
// ConstantGenRngKind). RngPhiloxBuilder.h/.cpp (the Philox mixing network
// alone) was folded into this file:
// there is now exactly ONE RNG abstraction, not two. Prefer this header for
// declarations only; every non-trivial body lives in
// impl/RandomGenerationContract.cpp (header edits invalidate every TU that
// includes this file's ccache entry -- KernelSpec.h already changed this
// round, so this file stays a thin, rarely-touched declaration surface).
//
// This is NOT one monolithic ExprGraph body: a KernelSpec row's `compute`
// field is one KernelComputeType for its entire emitted body
// (KernelExprEmitter.cpp), and Philox's mixing network only has meaning under
// INTEGRAL compute (ExprOp::POSITION_WORD / MUL_HI / BIT_XOR are
// exprOpIsIntegralOnly) while the distribution math after relativeT's bridge
// only has meaning under FLOAT/DOUBLE compute -- there is no single declared
// compute type both halves share, and no ExprOp cast token exists to flip
// compute type mid-graph. So this follows the SAME "Contract" shape
// ReduceContract.h already established for multi-pass rows: a decode/
// semantics layer every lane's OWN interpreter drives, with the lane
// supplying the one piece no shared ExprGraph can express -- a single native
// value-converting (never bit-reinterpreting) unsigned-integer -> float/
// double cast between Phase A and Phase B.
//
// A lane implementing a ConstantGenRngKind row:
//   1. Builds Phase A (INTEGRAL compute) through its own ExprGraph
//      interpreter (kernelspec::emitExpr against the lane's existing
//      ExprLaneTable -- POSITION_WORD/MUL_HI/BIT_XOR/ADD/MUL/SHR/CMP_LT/
//      SELECT are already sealed on every lane that maps or supplies them).
//      Phase A's counter words (the Philox "index") are ALWAYS lane-supplied
//      ExprOp::INPUT leaves bound to real runtime values -- a draw's
//      destination position, a redraw/trial/attempt loop's own iteration
//      variable, or a tensor's runtime element count -- NEVER compile-time
//      host constants: every quantity a non-trivial RNG row's native
//      counter formula touches (middle, stride, k, trials, t, n) is read
//      from a buffer, a loop-carried value, or an op argument at kernel
//      EXECUTION or lowering time on every lane this file has been checked
//      against (confirmed directly against VulkanOpLowerings.cpp's existing
//      MLIR: `middle`/`stride`/`total` are arith::DivUIOp/RemUIOp results, a
//      redraw loop's `k` is an scf::WhileOp-carried SSA value, never a C++
//      host uint64_t). ExprOp::SCALAR_PARAM (a compile-time host double,
//      VulkanExprLane::scalars) is reserved for genuinely graph-structural
//      constants a row's OWN C++ code decides once per ExprGraph built --
//      this file never requires it, and every helper below takes its
//      operands as ordinary Expr so the caller decides INPUT vs SCALAR_PARAM
//      vs CONST_F however its own lane needs to.
//   2. Casts each raw Phase A word to the row's FLOAT/DOUBLE compute type
//      with its own native value-converting cast instruction (Vulkan:
//      arith::UIToFPOp; CPU-MLIR: its own int->float cast; NVRTC/PTX:
//      __uint2float_rn / cvt.rn.f32.u32 family; Triton: tl.cast). This is
//      NEVER the native bit-trick (`bitcast<float>(0x3f800000 | shifted)`),
//      and never a signed cast -- see relativeFloatFromShiftedCast's comment
//      for why the two are bit-exactly equal only when the cast is
//      value-converting and unsigned.
//   3. Builds the relevant Phase B body (also through its own ExprGraph
//      interpreter) with the Phase 2 cast result(s) bound as INPUT leaves
//      and the op's own mean/stddev/prob/lambda/lo/hi/x bound as whatever
//      leaf kind the lane's own argument materializes as (again, the
//      caller's choice -- this file is parametric over Expr).
//   4. For paired/search/redraw/trial/attempt programs, the shared
//      RandomGenerationSchedule below owns counter addressing, loop bounds,
//      state transitions, acceptance and exhaustion. The lane materializes
//      only a generic masked device repeat and typed arithmetic/load/select
//      primitives. State is per output element; a SIMD repeat uses any(active)
//      only to decide when its block can stop, never to share samples or counts.
//      ExprGraph remains the scalar math vocabulary; no backend owns a second
//      distribution-specific loop or equation.
//
// Every formula below is cited against its native definition
// (ops/random_ops.h, ops/special_random_ops.h). This file introduces NO new ExprOp token and touches no other
// lane's files -- every primitive it calls (POSITION_WORD, MUL_HI, BIT_XOR,
// ADD, MUL, SHR, SELECT, CMP_*, SQRT, LOG, LOG1P, EXP, FLOOR, SIN, COS) is
// already ExprLaneTable-sealed on every lane per KernelExpr.h.
namespace sd {
namespace graph {
// Thin forward declaration only -- see applyRandomSeedArgument below. Mirrors the
// same-purpose declarations in VulkanEagerExecutor.h/VulkanSegmentRecorder.h/
// autoregressive_decode.h; pulling in the full RandomGenerator.h here would defeat
// this file's own "thin, rarely-touched declaration surface" goal (see above).
class RandomGenerator;
}  // namespace graph

namespace kernelspec {

// Row admission is shared with every consumer. The ABI number describes native
// operand conventions only; distribution math is selected by kind, never a lane's
// op-name/number catalog. Missing/non-RNG rows are errors, not uniform draws.
struct RandomGenerationOperands {
  int extraArguments = 0;
  bool readsX = false;
  bool readsY = false;
  int requiredInputs = 0;
  // True only when every one of this distribution's own parameter(i, ordinal) reads
  // (describeRandomGenerationSchedule) is already gated per-parameter on tensor coverage
  // (i < count ? tensor : scalar argument) -- i.e. the handler never calls an unconditional
  // scalar argument() for a parameter tensors could fully supply. Every other kind's
  // handler reads at least one parameter unconditionally (GAUSSIAN/LOG_NORMAL/
  // TRUNCATED_NORMAL's stddev, BINOMIAL's probability when !probabilityPerElement) and
  // must keep requiring arguments.size() >= extraArguments.
  bool parametersMayComeFromTensors = false;
  // The ordinal (0-based, among extraArguments) of the first trailing extra argument that
  // is optional ON THE CUSTOM IDENTITY ALONE: that ordinal and every later one default to
  // customExtraArgumentDefault instead of requiring a real tensor or scalar argument.
  // -1 (default) means every extraArgument stays required on every identity -- true for
  // every kind except GammaDistribution, where the modern random_gamma op has no TArg path
  // for its rate at all: helpers/cpu/random.cpp's fillRandomGamma_ reads
  // "rateBuf != nullptr ? rateBuf[p] : C(1)" when the optional 3rd (beta) tensor input is
  // absent (gamma.cpp passes beta as nullptr), never a scalar argument. The legacy opNumber
  // ABI for the same kind has no such default -- RandomLauncher::fillGamma always supplies
  // both extraParams -- so this never applies when row->identity == KernelIdentityKind::LEGACY.
  int customOptionalExtraArgumentsFrom = -1;
  // The literal value substituted for every ordinal >= customOptionalExtraArgumentsFrom.
  // Meaningless while customOptionalExtraArgumentsFrom is -1.
  double customExtraArgumentDefault = 0.0;
  // The data operand (0-based among the op's own tensor operands) whose storage the op draws and
  // accumulates in; -1: the output's. Choice<X, P> (ops/special_random_ops.h) draws relativeT<P> and
  // walks its CDF in the probabilities' P while the source and the output stay X.
  int drawnInput = -1;
};
// Native invocation ABI, shared by every recorder and compiled consumer. Linspace
// is included only as the deterministic legacy carrier, not an RNG program.
std::optional<RandomGenerationOperands> describeRandomGenerationOperands(int nativeAbi);

// Shared refusal text every lane throws with when a caller's operand set is short of
// requiredInputs -- the legacy CPU/CUDA execRandom host entry points
// (legacy/cpu/NativeOpExecutioner_random.cpp, legacy/cuda/NativeOpExecutioner_random.cu) and
// Vulkan's own executeRandom (legacy/vulkan/NativeOpExecutioner_random.cpp) all call this
// instead of building the message themselves, so the same malformed request produces
// byte-identical text regardless of which backend handled it.
std::string formatRandomGenerationOperandError(int nativeAbi, int required, int got);

// The legacy execRandom invocation's operand wiring, for an executor that has no slot
// and no RowDispatch (every legacy backend's execRandom: CPU, CUDA and Vulkan), and the
// only place an operand's presence is decided: whether to pass x, whether to pass y, and
// how many extra arguments (in the op's type) the native op reads.
//   passX = readsX && hasX;
//   passY = readsY && hasY && !(the op reads y alone && yIsZ)
// hasX / hasY say whether the caller supplied that tensor at all; yIsZ is the "y given as
// z" convention a y-alone sampler (GaussianDistribution and friends) is called with to
// mean "no y". An operand not passed reaches the kernel as null, so no kernel re-reads the
// convention. THROWs formatRandomGenerationOperandError(...) when the passed operand count
// is short of describeRandomGenerationOperands(nativeAbi)'s requiredInputs, and for an
// unrecognized nativeAbi.
struct RandomGenerationWiring {
  bool passX = false;
  bool passY = false;
  int extraArguments = 0;
};
RandomGenerationWiring requireRandomGenerationWiring(int nativeAbi, bool hasX, bool hasY, bool yIsZ);

struct RandomGenerationProgram {
  ConstantGenRngKind kind = ConstantGenRngKind::UNRESOLVED;
  int nativeAbi = -1;
  bool inverted = false;
  bool probabilityPerElement = false;
  std::string reason;
  bool ok() const { return reason.empty() && kind != ConstantGenRngKind::UNRESOLVED; }
};
RandomGenerationProgram describeRandomGenerationProgram(const KernelSpec* row);
// Structural RNG program; lanes consume PermutationTemplates.h, not a scalar
// distribution schedule. Draw count depends on dimension zero, never dtype/rank.
bool isRandomPermutationRow(const KernelSpec* row);

// Simple-distribution program consumed by the ordinary ExprLaneTable walker.
// INPUT ABI: uniform={raw,lo,hi}; Bernoulli={raw,p}; dropout={raw,x,p};
// alpha-dropout={raw,x,p,alphaPrime,a,b}; merge={raw,threshold,x,y};
// exponential={sample,lambda}. Exponential sample is the ranged draw or an
// already-loaded input; sampleIsInput distinguishes the native overloads.
// Every T-typed intermediate has an explicit STORAGE_ROUND barrier. Lanes bind
// storage to the declared output type, compute to f32 (or f64 for DOUBLE).
void buildRandomGenerationPostprocess(ExprGraph& g, const RandomGenerationProgram& program,
                                     bool sampleIsInput = false);

// Binding instructions for a single-draw MAP program. These describe the native
// operand ABI, not a backend's distribution catalog. A lane binds the named
// leaves, then walks body through its ordinary ExprLaneTable.
// Every role is native's graph-execution ABI (LegacyRandomOp::validateAndExecute_ and the custom op bodies), never
// execRandom's eager x / y: TENSOR names a slot input by its absolute ordinal, element for element or (scalar) its
// element 0, the arg->e<T>(0) a legacy op reads a parameter tensor as.
struct RandomGenerationMapInput {
  enum class Source : uint8_t { DRAW, ARGUMENT, TENSOR, CONSTANT };
  Source source = Source::DRAW;
  int ordinal = 0;
  bool scalar = false;
  // CONSTANT: a value native supplies itself, exact in the draw storage T (randomuniform's absent max,
  // DataTypeUtils::max<T>()).
  double constant = 0.0;
};
struct RandomGenerationMap {
  ExprGraph body;
  std::vector<RandomGenerationMapInput> inputs;
  std::string reason;
  bool ok() const { return reason.empty(); }
};
RandomGenerationMap describeRandomGenerationMap(const KernelSpec* row, int tensorInputs,
                                                int scalarArguments, DataType storage);

// Higher-order device program. IDs are SSA values, including block arguments;
// the program owns distribution control flow, counter addressing and draw order.
// Lanes supply only typed arithmetic/loads, ExprGraph walking and a masked repeat
// primitive. A repeat stops when its bound is reached OR no active SIMD lane
// remains; inactive lanes retain their carries. No lane dispatches on RNG kind.
enum class RandomScheduleOp : uint8_t {
  CONSTANT, POSITION, ARGUMENT, LOAD, DRAW, EXPRESSION,
  ADD, SUBTRACT, MULTIPLY, DIVIDE, REMAINDER, LESS, SELECT, AND, NOT,
  TO_COMPUTE, TO_COUNT, REPEAT
};
// VALUE: a loaded tensor element carried/selected/stored in its own output
// storage dtype, never promoted through COMPUTE (which is always floating,
// randomFamilyComputeType -- RandomStageHooks.cpp). Used by CHOICE's chosen
// source element so an INT32/INT64/BOOL/etc. value is never rounded through
// a floating intermediate.
enum class RandomScheduleType : uint8_t { INDEX, COUNT, COMPUTE, PREDICATE, VALUE };
struct RandomScheduleInstruction {
  RandomScheduleOp op = RandomScheduleOp::CONSTANT;
  RandomScheduleType type = RandomScheduleType::COMPUTE;
  std::vector<int> inputs;
  std::vector<int> outputs;
  ExprGraph expression;
  double constant = 0;
  int64_t integer = 0;  // Index constants must never pass through double (>2^53).
  int ordinal = 0;
  bool floatDraw = false;  // CounterSampling always uses relativeT<float>.
  // REPEAT: uniform bounds, private SSA block args, last carry is active.
  int64_t first = 0;
  int64_t limit = 0;
  int iteration = -1;
  std::vector<int> carried;
  std::vector<RandomScheduleInstruction> body;
  std::vector<int> yields;
};
struct RandomGenerationSchedule {
  std::vector<RandomScheduleInstruction> instructions;
  int values = 0;
  int result = -1;
  std::string reason;
  bool ok() const { return reason.empty() && result >= 0; }
};
// Shapes, not just lengths: GAMMA/POISSON's modern identity reads each
// parameter tensor at materialized_param[position % paramLength], where
// materialized_param is that tensor numpy-broadcast to paramShape (the
// broadcast of every parameter tensor's own shape, i.e. the suffix of
// outputShape the op's own shape function appends after the explicit "new
// shape" prefix -- gamma.cpp/poisson.cpp DECLARE_SHAPE_FN, randomParameter()
// at helpers/impl/random.cpp:29-40). A flat i % tensor->lengthOf() only
// equals that for a tensor already shaped exactly like paramShape; a
// length-only signature cannot recover the broadcast coordinate mapping for
// a tensor shaped differently (e.g. alpha [2,3] vs beta [2,1]). Lengths are
// derived from these shapes inside the implementation; callers no longer
// pass them separately.
RandomGenerationSchedule describeRandomGenerationSchedule(const KernelSpec* row,
    const std::vector<std::vector<int64_t>>& inputShapes, const std::vector<double>& arguments,
    const std::vector<int64_t>& outputShape, DataType storage, bool legacyPerElementParams = false);

template <typename V>
struct RandomGenerationScheduleLane {
  using Value = V;
  using Body = std::function<std::vector<V>(V, const std::vector<V>&)>;
  std::function<std::vector<V>(const RandomScheduleInstruction&, const std::vector<V>&)> primitive;
  std::function<std::vector<V>(int64_t, int64_t, const std::vector<V>&, const Body&)> repeat;
};

// The same interpreter drives scalar Vulkan and block-vector Triton. Backend
// repeat implementations only materialize structured control flow and any(active)
// reduction; they never know which distribution is executing.
template <typename Lane>
typename Lane::Value emitRandomGenerationSchedule(const RandomGenerationSchedule& program, Lane& lane) {
  if (!program.ok()) THROW_EXCEPTION("cannot emit an unresolved random schedule");
  using Value = typename Lane::Value;
  std::vector<Value> values(program.values);
  std::function<void(const std::vector<RandomScheduleInstruction>&)> walk;
  walk = [&](const std::vector<RandomScheduleInstruction>& code) {
    for (const auto& instruction : code) {
      std::vector<Value> inputs;
      for (int id : instruction.inputs) inputs.push_back(values[id]);
      std::vector<Value> outputs;
      if (instruction.op == RandomScheduleOp::REPEAT) {
        outputs = lane.repeat(instruction.first, instruction.limit, inputs,
            [&](Value iteration, const std::vector<Value>& carried) {
              values[instruction.iteration] = iteration;
              for (size_t i = 0; i < carried.size(); ++i) values[instruction.carried[i]] = carried[i];
              walk(instruction.body);
              std::vector<Value> result;
              for (int id : instruction.yields) result.push_back(values[id]);
              return result;
            });
      } else {
        outputs = lane.primitive(instruction, inputs);
      }
      if (outputs.size() != instruction.outputs.size())
        THROW_EXCEPTION("random schedule primitive result arity mismatch");
      for (size_t i = 0; i < outputs.size(); ++i) values[instruction.outputs[i]] = outputs[i];
    }
  };
  walk(program.instructions);
  return values[program.result];
}

// Shared Box-Muller and loop-update expressions. Control flow, tensor loads,
// unsigned value-converting casts and stores remain lane primitives.
Expr buildGaussianValue(Expr r0, Expr r1, Expr mean, Expr stddev, bool sine);
Expr buildTruncatedNormalDistance(Expr stddev);
Expr buildChoiceCumulative(Expr cumulative, Expr probability);
Expr buildBinomialCount(Expr count, Expr success);
Expr buildExponentialValue(Expr sample, Expr lambda);
constexpr int64_t kTruncatedNormalRedraws = 32;

// Scalar state transitions used by native loop templates. These are shared
// graphs, not formulas a GPU backend may re-encode. INPUT ordinals follow the
// names below. Loop-carried predicates bridge to numeric 0/1 inputs (ExprGraph
// INPUT leaves are numeric); outputs of comparisons are native predicates.
enum class RandomGenerationStep : uint8_t {
  POISSON_VALID,          // lambda
  POISSON_USE_KNUTH,      // lambda
  POISSON_DEFAULT,        // lambda
  POISSON_COUNT,          // count, stopped
  POISSON_ACCEPT,         // fastAccept, fastReject, secondAccept
  GAMMA_VALID_BETA,       // beta
  GAMMA_VALID_ALPHA,      // alpha
  GAMMA_BOOST,            // alpha
  GAMMA_SHAPE,            // alpha
  GAMMA_INVALID,          // validBeta, native NaN value
  GAMMA_FINISH           // boost, boostedValue, value, beta
};
void buildRandomGenerationStep(ExprGraph& g, RandomGenerationStep step);
double randomGenerationMinPositive(DataType storage);
double randomGenerationScalar(double argument, DataType storage);
bool randomGenerationTrialsValid(double argument, DataType storage);
int randomGenerationTrials(double argument, DataType storage);

// Native scaleUnitIntoIntegerRange: the storage-width unsigned span, the
// draw-precision product, its unsigned truncation and the storage-width sum.
// Every lane walks these graphs through its existing expression table, and
// supplies only its generic value-converting WIDEN/NARROW primitive.
struct IntegerRandomUniformProgram {
  ExprGraph span, product, result;
  DataType storage = DataType::UNKNOWN;
  DataType unsignedStorage = DataType::UNKNOWN;
  DataType compute = DataType::FLOAT32;
};
IntegerRandomUniformProgram integerRandomUniformProgram(DataType storage);
template <typename Value, typename Expression, typename Convert>
Value emitIntegerRandomUniform(const IntegerRandomUniformProgram& program, Value unit, Value low, Value high,
                               Expression expression, Convert convert) {
  const auto span = expression(program.span, program.storage, program.storage, std::vector<Value>{low, high});
  if (span.size() != 1) THROW_EXCEPTION("integer uniform span result arity mismatch");
  // Native holds the span and the offset in Bits, the unsigned type of the storage's width
  // (scaleUnitIntoIntegerRange's static_cast<Bits> / static_cast<T>): the storage-width difference
  // read as unsigned, and the unsigned offset read back as the storage. Both are the framework's
  // integer conversion (INTEGER_WRAP), stated as conversions so every value carries the type it
  // holds; an unsigned storage is its own Bits and converts nothing.
  const Value unsignedSpan = convert(span.front(), program.storage, program.unsignedStorage);
  const Value floating = convert(unsignedSpan, program.unsignedStorage, program.compute);
  const auto scaled = expression(program.product, program.compute, program.compute, std::vector<Value>{unit, floating});
  if (scaled.size() != 1) THROW_EXCEPTION("integer uniform product result arity mismatch");
  const Value unsignedOffset = convert(scaled.front(), program.compute, program.unsignedStorage);
  const Value offset = convert(unsignedOffset, program.unsignedStorage, program.storage);
  const auto result = expression(program.result, program.storage, program.storage, std::vector<Value>{low, high, offset});
  if (result.size() != 1) THROW_EXCEPTION("integer uniform result arity mismatch");
  return result.front();
}

// Native scaleUnitIntoIntegerRange<double> for INT64 / UINT64 storage (RandomGenerator.h: the 52-bit unit draw times
// the span rounded to a double, that product rounded to a double, truncated into Bits, added to or subtracted from
// `from`), computed exactly on UINT32 words: no DOUBLE and no 64-bit arithmetic runs. `words` (INTEGRAL, UINT32)
// reads the DOUBLE draw program's words (word1, word0 >> 12), from's low and high words and to's low and high words,
// and returns the result's low word with its high word as a second output. `high` (INTEGRAL at `storage`) returns a
// bound's high word (HIGH_WORD_64; its low word is the storage's own wrap into UINT32). `join` (INTEGRAL at
// `storage`) joins the result's two words, each converted into `storage`, into the value (WORDS_TO_64).
struct WideIntegerRandomUniformProgram {
  ExprGraph words, high, join;
  DataType storage = DataType::UNKNOWN;
};
WideIntegerRandomUniformProgram wideIntegerRandomUniformProgram(DataType storage);

// ─────────────────────────── Phase A (INTEGRAL compute) ───────────────────────

// The Philox4x32-10 mixing network's two output words. word0 alone is
// RandomGenerator::xoroshiro32(index)'s result; (word1, word0) together
// (word1 as the high 32 bits) are xoroshiro64(index)'s. Native never reads
// the block's words 2/3 after the rounds (the counter's own node-state slot,
// scrambled but unused for output) -- this builder does not return them.
struct PhiloxWords {
  Expr word0;
  Expr word1;
};

// Appends one Philox4x32-10 block to `g` (10 rounds, unrolled) and returns
// its two output words. Bit-exact to sd::graph::RandomGenerator::philoxBlock
// (graph/RandomGenerator.h). counterLo/counterHi are the 64-bit counter's
// low/high words (the Philox "index", built however the caller's row needs,
// per this file's own header note on INPUT vs SCALAR_PARAM above);
// nodeLo/nodeHi are the generator's node-state words (_nodeState);
// rootLo/rootHi are the generator's root-state words (_rootState, the Philox
// key -- never mutated by a block, only its two LOCAL copies inside the
// rounds advance).
PhiloxWords buildPhiloxBlock(ExprGraph& g, Expr counterLo, Expr counterHi, Expr nodeLo, Expr nodeHi, Expr rootLo,
                              Expr rootHi);

// Convenience for the common per-element draw (UniformDistribution,
// BernoulliDistribution, and the first word every other distribution's base
// draw reads): the counter is the destination element's own flat linear
// index, via POSITION_WORD directly.
PhiloxWords buildPhiloxBlockAtOwnPosition(ExprGraph& g, Expr nodeLo, Expr nodeHi, Expr rootLo, Expr rootHi);

// A 64-bit value as two 32-bit INTEGRAL words (lo = bits 0-31, hi = bits
// 32-63), the same split ExprOp::POSITION_WORD and PhiloxWords already use.
struct Word64 {
  Expr lo;
  Expr hi;
};

// Carry-aware 64-bit add of two Word64 values, with the same wraparound +
// carry a plain uint64_t add has when decomposed into two uint32_t halves:
// the low half wraps (plain ADD under INTEGRAL compute already wraps two's-
// complement), and the carry out of the low half is exactly "sumLo < lo0" as
// an UNSIGNED comparison (CMP_LT has unsigned meaning under INTEGRAL
// compute) -- no dedicated carry primitive needed, only CMP_LT + SELECT,
// both already-sealed tokens. Proved exhaustively against plain Python
// 64-bit arithmetic (500000 random 64-bit pairs, 0 mismatches). THE general
// offset-combining primitive every multi-draw/bounded-loop kind below uses.
Word64 add64(ExprGraph& g, Expr lo0, Expr hi0, Expr lo1, Expr hi1);

// 64-bit product of a small (< 2^32, e.g. an attempt/trial index or element
// count) runtime value `smallLo` by a 64-bit `stride`, truncated to 64 bits
// -- every bounded loop in this family has an attempt/trial count small
// enough that the product never needs to go beyond 64 bits, exactly as
// native's own plain size_t/sd::LongType multiplication (random_ops.h's
// `j * n + e`, `2 * k * n + e`, `3 * k * n + e`, ...; special_random_ops.h's
// `2 * k * stride + e`) never does either.
Word64 mul64BySmall(ExprGraph& g, Expr smallLo, Expr strideLo, Expr strideHi);
// Native element + drawNumber * length, including high-word carry. Also
// binomial's trial + trials * element when position=trial and stride=element.
Word64 buildStridedCounter(ExprGraph& g, Word64 position, Expr drawNumber, Word64 stride);

// A compile-time-constant Word64 (CONST_F leaves) -- for the rare offset
// that really is known when the ExprGraph itself is built in C++ (most of
// this family's offsets are NOT, see the header note on INPUT vs
// SCALAR_PARAM above; this exists for completeness and for callers outside
// this RNG family that do have a true compile-time 64-bit constant).
Word64 constWord64(ExprGraph& g, uint64_t value);

// The general offset counter every multi-draw / bounded-loop kind in this
// family needs: position + offset, where `offset` is itself a Word64 the
// caller builds from whatever mix of INPUT leaves and add64/mul64BySmall/
// constWord64 calls its own native formula requires. Examples: GAUSSIAN's
// paired draw: offset = (middleLo, middleHi) (two INPUT leaves bound to the
// lane's own runtime middle = total/2, as VulkanOpLowerings.cpp's
// middle64 already computes); TRUNCATED_NORMAL's k-th redraw: offset =
// mul64BySmall(2*k, strideLo, strideHi) (k an INPUT leaf bound to the lane's
// own loop-carried iteration value, pre-doubled by the caller or folded into
// `smallLo` -- either convention is equivalent, caller's choice); random_ops.h
// CounterSampling's j-th/k-th draw: offset = mul64BySmall(j_or_k, nLo, nHi)
// (the output length n as the "stride", j/k as the small runtime index).
// offset == constWord64(g, 0) for the base, unpaired draw -- callers may
// also skip this function entirely and call buildPhiloxBlockAtOwnPosition
// directly in that case, as before.
PhiloxWords buildOffsetDraw(ExprGraph& g, Word64 offset, Expr nodeLo, Expr nodeHi, Expr rootLo, Expr rootHi);

// The SHR-only half of RandomGenerator::relativeT<float>'s bit trick: `word0
// >> 9`, a 23-bit UNSIGNED integer still in INTEGRAL compute. The caller's
// lane casts this to FLOAT with its own native value-converting unsigned-int
// cast (step 2 of the Contract's lifecycle above); relativeFloatFromShiftedCast
// finishes the composition in Phase B. This is Phase A's only output for
// every float32-output RNG row.
Expr relativeFloatShiftedWord(ExprGraph& g, Expr word0);
// Native relativeLong: zero-extended Philox words in unsigned 64-bit compute.
Expr relativeLongFromWords(ExprGraph& g, Expr word0, Expr word1);

// The two SHR-only halves of RandomGenerator::relativeT<double>'s bit trick:
// word1 unshifted (already an exact 32-bit integer) and `word0 >> 12` (a
// 20-bit unsigned integer). The caller's lane casts BOTH to DOUBLE with its
// own native value-converting cast; relativeDoubleFromShiftedCast finishes
// the composition in Phase B. Phase A's output pair for every float64-output
// RNG row.
struct RelativeDoubleShiftedWords {
  Expr word1;
  Expr shiftedWord0;
};
RelativeDoubleShiftedWords relativeDoubleShiftedWords(ExprGraph& g, Expr word0, Expr word1);

// ─────────────────────────── Phase A->B bridge helpers ─────────────────────────

// Finishes RandomGenerator::relativeT<float>(index)'s composition given the
// lane's bridged-to-float cast of relativeFloatShiftedWord's raw integer
// (still holding the exact value of word0>>9). A single MUL by exactly
// 2^-23 -- exact, no rounding, because word0>>9 is a 23-bit integer (floats
// hold all integers up to 2^24 exactly) and dividing by a power of two only
// adjusts the exponent. Proved bit-exact against relativeT<float>'s own bit
// trick for 200000 random (index, root, node) triples, 0 mismatches.
Expr relativeFloatFromShiftedCast(Expr shiftedAsFloat);

// Finishes RandomGenerator::relativeT<double>(index)'s composition given the
// lane's bridged-to-double casts of word1 (exact, unshifted) and
// relativeDoubleShiftedWords' shiftedWord0 (word0>>12, exact). `hi*2^20 + lo`
// is itself exact (the sum is always < 2^52, and both operands are already
// exact integers as doubles), then one more exact-exponent-only DIV by 2^52.
// Proved bit-exact against relativeT<double>'s own bit trick for 200000
// random triples, 0 mismatches.
Expr relativeDoubleFromShiftedCast(Expr word1AsDouble, Expr shiftedWord0AsDouble);

// A relative draw is a program, not an RNG engine primitive. In particular,
// choosing word0 >> 9 versus (word1, word0 >> 12) versus both words as one
// unsigned 64-bit value (INT64's relativeLong), the unsigned conversion, its
// precision, and the final widening belong here, not in a lane's driver.
// Inputs of `words`: counter low/high, node low/high, root low/high (UINT32).
// `words` has one output per word the draw consumes; `relative` combines them,
// held in `drawType` (UINT64 for the INT64 relativeLong), into `resultType`.
struct RandomRelativeDrawProgram {
  ExprGraph words;
  ExprGraph relative;
  DataType drawType = DataType::FLOAT32;
  DataType resultType = DataType::FLOAT32;
};
RandomRelativeDrawProgram relativeRandomDrawProgram(DataType compute, bool floatDraw);

// `expression` walks the lane's EXISTING ExprLaneTable; `convert` is its
// value-converting WIDEN/NARROW primitive (never a bitcast). Neither callback
// decides a formula, conversion type, or ordering, and no RNG-specific scalar
// arithmetic table is introduced. This template runs unchanged for scalar
// CPU/Vulkan values and vector Triton values.
// The UINT32 words `program.words` computes from the six input words, before any bridge into a
// floating type: (word1, word0 >> 12) for a DOUBLE draw, word0 >> 9 for a FLOAT32 one.
template <typename Value, typename Expression>
std::vector<Value> emitRandomDrawWords(const RandomRelativeDrawProgram& program, const std::vector<Value>& inputs,
                                       Expression expression) {
  if (inputs.size() != 6) THROW_EXCEPTION("relative draw requires six UINT32 words");
  std::vector<Value> words = expression(program.words, DataType::UINT32, DataType::UINT32, inputs);
  if (words.size() != static_cast<size_t>(program.words.outputCount()))
    THROW_EXCEPTION("relative draw word result arity mismatch");
  return words;
}

template <typename Value, typename Expression, typename Convert>
Value emitRandomRelativeDraw(const RandomRelativeDrawProgram& program, const std::vector<Value>& inputs,
                             Expression expression, Convert convert) {
  const std::vector<Value> words = emitRandomDrawWords(program, inputs, expression);
  std::vector<Value> bridged;
  for (const Value& word : words) bridged.push_back(convert(word, DataType::UINT32, program.drawType));
  const auto result = expression(program.relative, program.drawType, program.drawType, bridged);
  if (result.size() != 1) THROW_EXCEPTION("relative draw result arity mismatch");
  return convert(result.front(), program.drawType, program.resultType);
}

// Native BernoulliDistribution<T> (random_ops.h) for a draw held in DOUBLE (a DOUBLE output, or the
// DOUBLE buffer an 8-byte integer output draws in) with a scalar probability p: p >= relativeT<double>.
// relativeT<double> is k * 2^-52 with k = (word1 << 20) | (word0 >> 12) < 2^52, and both sides are exact
// doubles, so the trial is the integer test k < T: T = floor(p * 2^52) + 1 for p in [0, 1), 2^52 for
// p >= 1, 0 for p < 0 or NaN. `body` (INTEGRAL, UINT32) reads word1, word0 >> 12 (the DOUBLE draw
// program's words), thresholdHigh and thresholdLow, and returns 1 for a success and 0 otherwise. No
// DOUBLE arithmetic runs, so a lane without f64 runs the trial exactly.
//
// A scalar p tensor (`input` >= 0, the slot input that holds it) states the same threshold in-kernel, exactly, from p
// held in any storage native's arg->e<double>(0) reads (randomBernoulliWordsTensorProgram); no DOUBLE arithmetic runs.
// A floating p is a TAKE of its storage bits as `bits`, held in `wordsCompute`; an integer or BOOL p loads its value
// into INT64 (`bits` UNKNOWN). An INT64 hold (DOUBLE's bits, an integer's value) enters `threshold` as two words, its
// high word through `high` (INTEGRAL, INT64: HIGH_WORD_64) and its low word through INT64's own wrap into UINT32; a
// narrower floating p enters as one UINT32 word, its bits zero-extended. `threshold` (INTEGRAL, UINT32) returns
// thresholdHigh with thresholdLow as a second output -- the encoding the constants above hold for a tArg.
struct RandomBernoulliWordsProgram {
  ExprGraph body;
  uint32_t thresholdHigh = 0;
  uint32_t thresholdLow = 0;
  int input = -1;
  DataType bits = DataType::UNKNOWN;
  DataType wordsCompute = DataType::UNKNOWN;
  ExprGraph threshold, high;
};
RandomBernoulliWordsProgram randomBernoulliWordsProgram(double probability);
// Whether randomBernoulliWordsTensorProgram states p held in `storage`: every floating storage (the FP8 formats
// through DOUBLE), every integer storage and BOOL.
bool randomBernoulliWordsReadsTensor(DataType storage);
RandomBernoulliWordsProgram randomBernoulliWordsTensorProgram(int input, DataType storage);

// Native randomuniform's TArg bound: truncate into the output's integer
// storage, then materialize its exact bits. Invalid/non-finite/out-of-range
// arguments are rejected before a host floating-to-integer cast can be UB.
struct IntegerRandomUniformBound {
  int64_t bits = 0;
  bool ok = false;
};
IntegerRandomUniformBound integerRandomUniformBound(double argument, uint32_t width, bool isUnsigned);
IntegerRandomUniformBound integerRandomUniformBound(double argument, DataType storage);

// The floating type a random draw runs in for an output of `storage` (defined in
// impl/RandomStageHooks.cpp, the one authority every consumer reads): a floating storage's
// AggregateType (FLOAT32 for HALF / BFLOAT16 / FLOAT32 and the FP8 formats, DOUBLE for DOUBLE);
// BOOL / INT* / UINT* storage draws in FLOAT32 (DOUBLE for 8-byte integers) and the draw is
// converted to the storage once, on store. The native legacy random op
// (ops/declarable/impl/LegacyRandomOp.cpp) allocates its draw buffer in this type.
DataType randomFamilyComputeType(DataType storage);

// The type a random draw's values are held in until the store: native's T, the type its draw loops
// (loops/{cpu,cuda}/random) are instantiated in. Every rounded step of a shared random body
// (storageRound, a scalar argument) rounds into this type. A floating storage the loops instantiate
// (HALF / BFLOAT16 / FLOAT32 / DOUBLE) is drawn in itself; every other storage (BOOL, INT*, UINT*,
// FP8) is drawn in randomFamilyComputeType(storage) and converted to the storage once, on store
// (LegacyRandomOp::validateAndExecuteStored_). Defined beside randomFamilyComputeType.
DataType randomFamilyDrawStorage(DataType storage);

// random_ops.h's CounterSampling::openUniform<C>(rng, counter): the SAME
// relativeT<float> bridge above, ADDITIONALLY offset by exactly 2^-24
// (never clamped like buildEpsClamped's affine form below -- a different,
// additive-only adjustment). `relativeFloatAsCompute` is the row's compute-
// type (float or double) cast of relativeFloatFromShiftedCast's result --
// CounterSampling ALWAYS bridges through the float32 relativeT (never
// relativeT<double>) regardless of whether the row's own math then runs in
// float or double (random_ops.h's own doc comment: "Math runs in double for
// double outputs and in float for every other output type" describes the
// SUBSEQUENT Poisson/Gamma arithmetic, not this bridge) -- so a double-math
// row's caller up-casts relativeFloatFromShiftedCast's f32 result to f64
// with its own lane-native cast BEFORE calling this, exactly as it would any
// other Phase A->B bridge cast.
Expr buildOpenUniform(Expr relativeFloatAsCompute);

// ─────────────────────────── Phase B (FLOAT/DOUBLE compute) ───────────────────

// UNIFORM (ConstantGenRngKind::UNIFORM; randomuniform; ops/random_ops.h's
// UniformDistribution::op, which is exactly RandomGenerator::relativeT(index,
// from, to) = from + T(t * (to - from))). `r` is the row's already-finished
// [0, 1) relative draw; `lo`/`hi` are extraParams[0]/[1].
Expr buildUniformFromRelative(Expr r, Expr lo, Expr hi);

// BERNOULLI (ConstantGenRngKind::BERNOULLI; random_bernoulli;
// ops/random_ops.h's BernoulliDistribution::op: `extraParams[0] >=
// relativeT<T>(idx) ? 1 : 0`). `prob` is extraParams[0].
Expr buildBernoulliFromRelative(Expr r, Expr prob);

// EXPONENTIAL (ConstantGenRngKind::EXPONENTIAL; random_exponential;
// ops/random_ops.h's ExponentialDistribution::op). Native draws `x` from
// RandomGenerator::relativeT(idx, min_positive, 1 - min_positive) rather than
// the plain [0, 1) draw -- the caller passes that already-ranged `x` as `r`
// here (buildUniformFromRelative with those exact bounds, matching native's
// own min_positive/1-min_positive clamp word-for-word). `lambda` is
// extraParams[0]. xVal = -log(x); result = xVal <= 0 ? 0 : xVal / lambda.
Expr buildExponentialFromRangedDraw(Expr x, Expr lambda);

// ExponentialDistributionInv (legacy opNumber 14, ops/random_ops.h):
// result = -log(1 - x) / lambda, where x is either an already-drawn [0, 1)
// relative sample or an existing input element (caller's choice of `oneMinusX`
// convention -- pass `1 - x` or `1 - loadedInput` as `oneMinusX` either way).
Expr buildExponentialInvFromOneMinusX(Expr oneMinusX, Expr lambda);

// GAUSSIAN (ConstantGenRngKind::GAUSSIAN; random_normal routes through the
// same SpecialRandomOp middle-pairing path as the legacy GaussianDistribution
// opNumber, special_random_ops.h). Produces BOTH paired outputs in one Phase
// B graph: value at the base position `e` and value at `e + middle`. `r0` is
// the base draw's relative float/double (offset 0 in Phase A), `r1` is the
// paired draw's (offset `middle`); both already eps-clamped by the caller
// (buildEpsClamped below) the same way native's own `eps + r*(1-eps)` is.
// `mean`/`stddev` are extraParams 0/1 (or y/argument 1, per the row's own
// input convention). Matches special_random_ops.h's GaussianDistribution::
// sample pairing (z[e] = radius*cos(2*pi*r1)*stddev + mean; z[e+middle] =
// radius*sin(2*pi*r1)*stddev + mean).
struct GaussianPair {
  Expr valueAtE;
  Expr valueAtEPlusMiddle;
};
GaussianPair buildGaussianPairFromRelatives(Expr r0, Expr r1, Expr mean, Expr stddev);

// LOG_NORMAL (ConstantGenRngKind::LOG_NORMAL; legacy opNumber 10,
// special_random_ops.h's LogNormalDistribution, which shares
// GaussianDistribution's exact pairing/sample path and differs only in this
// one extra step applied AFTER the stddev/mean affine combine (`value =
// exp(value)` on the same `normal*stddev+mean` GAUSSIAN already produces).
// VulkanOpLowerings.cpp has no op-number switch for this family --
// random-generation rows dispatch through the shared RowDispatch/RandomStageHooks path, not a per-op
// Vulkan "case 6/10" arm. Call with either field of a GaussianPair built
// from the SAME r0/r1/mean/stddev this LogNormal row's own Phase A/B draw
// produced. The
// extra step is sd_exp<T, T>, so the body is expEquation (HALF's 65504 cap
// and NaN propagation included).
Expr buildLogNormalFromGaussian(Expr gaussianValue);

// The `eps + r*(1-eps)` clamp special_random_ops.h applies to every raw
// relative draw it feeds into a log/sqrt (GaussianDistribution and
// TruncatedNormalDistribution both do this -- keeps the draw strictly inside
// (0, 1), away from log(0)). `eps` is the native epsilon constant (currently
// 1e-5 for the Gaussian/TruncatedNormal family -- callers pass the exact
// literal their row's native counterpart uses).
Expr buildEpsClamped(Expr r, double eps);

// TRUNCATED_NORMAL (ConstantGenRngKind::TRUNCATED_NORMAL; legacy opNumber 11,
// special_random_ops.h's TruncatedNormalDistribution::sample). One redraw
// attempt's value, mirroring the exact mul/add order native uses:
// `value = (radius * trig) * stddev + mean`, where `trig` is cos(2*pi*r1)
// for the base attempt (sinBranch == false) or sin(2*pi*r1) for every
// bounded-redraw attempt (native's redraw loop always uses cos for its OWN
// pairing; the sin/cos BRANCH choice only applies to the very first,
// unpaired draw -- see sample()'s sinBranch ternary -- callers select which
// trig function to pass in according to that same rule, not this helper).
Expr buildTruncatedNormalValue(Expr radius, Expr trig, Expr stddev, Expr mean);

// The accept test native's TruncatedNormalDistribution::sample uses to
// decide whether a drawn value needs a redraw: ORDERED (NaN-propagating,
// matching C++'s plain `>`/`<`, never an unordered predicate) comparison
// against mean +/- 2*|stddev| in VALUE SPACE, not a symmetric standardized-
// space shortcut -- the two are mathematically equivalent in real arithmetic
// but round differently in IEEE754 at the boundary, so only this exact
// value-space form is bit-exact to native. `ds` is `2 * abs(stddev)`,
// computed once by the caller and passed to every attempt's accept test.
Expr buildTruncatedNormalOutOfBounds(Expr value, Expr mean, Expr ds);

// DROPOUT (ConstantGenRngKind::DROPOUT; legacy opNumber 1/2,
// special_random_ops.h's DropOut / DropOutInverted). A single base draw (the
// row's own UNIFORM Phase A/B, no pairing) gating an EXISTING input `x`
// (an ordinary ExprOp::INPUT leaf in Phase B alongside the draw): `r >= p`
// selects the zero branch in both; DropOutInverted additionally divides the
// kept value by `p`.
Expr buildDropoutFromRelative(Expr r, Expr x, Expr p);
Expr buildDropoutInvertedFromRelative(Expr r, Expr x, Expr p);

// ALPHA_DROPOUT (ConstantGenRngKind::ALPHA_DROPOUT; legacy opNumber 12,
// special_random_ops.h's AlphaDropOut). Same single base draw and existing-
// input `x` as DROPOUT above; the kept branch is `alphaPrime` where the draw
// reaches `p`, else `x`, then the whole thing is rescaled by `a` and shifted
// by `b0` (`value = a*kept + b0`).
Expr buildAlphaDropoutFromRelative(Expr r, Expr x, Expr p, Expr alphaPrime, Expr a, Expr b0);

// BINOMIAL (ConstantGenRngKind::BINOMIAL; legacy opNumber 8/9, mirrored from
// the native CPU/CUDA trial loop). VulkanOpLowerings.cpp carries no op-number
// switch for this kind (the prior
// per-op "case 8/9" arm and its `mulAdd(index, trials32, t32)` counter helper
// were retired with the legacy Vulkan op catalog); the counter below is the
// single source of truth every lane -- Vulkan included, once wired -- must
// reproduce exactly. ONE trial's success indicator (1.0 or 0.0): `r <
// probability`. The caller's own bounded loop (trip count = the row's
// runtime `trials` argument, NOT a fixed constant like the kinds below)
// accumulates this across `trials` calls, each with a fresh counter from
// buildOffsetDraw(mul64BySmall(elementIndex, trialsLo, trialsHi) + trialIndex, ...)
// -- i.e. offset = element*trials + t, matching native's own `e * trials + t`
// counter exactly.
Expr buildBinomialTrialSuccess(Expr r, Expr probability);

// PROBABLISTIC_MERGE (ConstantGenRngKind::PROBABLISTIC_MERGE; legacy opNumber
// 3, random_ops.h's ProbablisticMerge::op). ONE base draw, same counter
// convention as UNIFORM/BERNOULLI (no pairing, no attempt loop): `r` is the
// row's own relativeT<T>(idx), never openUniform. `value = r <= threshold ?
// y : x` (random_ops.h: `randVal <= threshold ? valueY : valueX`).
Expr buildProbablisticMergeFromRelative(Expr r, Expr threshold, Expr x, Expr y);

// CHOICE (ConstantGenRngKind::CHOICE; legacy opNumber 5,
// special_random_ops.h's Choice::specialOp/specialOpCuda). The CDF search
// LOOP over the probability array y (running cumulative sum, first-match
// selection from x, forced acceptance on the last element) is native loop
// scaffolding the calling lane drives itself -- ExprGraph has no loop
// construct, and the loop's trip count is y's own runtime length, not a
// fixed attempt budget like POISSON/GAMMA below. This builder is only ONE
// iteration's accept test: `r <= cumulativeProbability` (special_random_ops.h:
// `prob <= cumProb`); the lane ORs in its own `f == lastIndex` force-accept
// and keeps the first-match-wins carry state, exactly as it already does
// without this builder.
Expr buildChoiceReached(Expr r, Expr cumulativeProbability);

// ─────────────────── POISSON / GAMMA (CounterSampling, random_ops.h) ───────────
//
// Both are bounded ATTEMPT loops the lane drives natively (scf::ForOp /
// scf::WhileOp for Vulkan, same shape as TRUNCATED_NORMAL's redraw loop
// above); every builder below is ONE attempt's pure step, with the running
// state (product/count for Poisson-Knuth; the loop's own early-return value
// for Poisson-PTRS/Gamma-Marsaglia-Tsang) carried by the LANE's own
// loop-carried values, never by this file (ExprGraph has no loop construct).
// The three draw budgets below are the exact constants native mirrors
// (random_ops.h's CounterSampling); every lane's attempt loop MUST use
// these, not its own copy of the magic numbers.
constexpr int64_t kPoissonKnuthDraws = 64;     // CounterSampling::kPoissonKnuthDraws
constexpr int64_t kPoissonPtrsAttempts = 32;   // CounterSampling::kPoissonPtrsAttempts
constexpr int64_t kGammaAttempts = 16;          // CounterSampling::kGammaAttempts

// random_ops.h's CounterSampling::openUniform<C>, exposed as its own entry
// point (rather than only buildOpenUniform's relative-draw form above) for
// callers that already have the bridged-to-compute-type cast of
// relativeFloatFromShiftedCast's result in hand -- identical function,
// named to match this section's other CounterSampling-prefixed builders.
inline Expr counterSamplingOpenUniform(Expr relativeFloatAsCompute) { return buildOpenUniform(relativeFloatAsCompute); }

// Poisson-Knuth (lambda < 10), one draw j's step: given the running product
// and this draw's open uniform, the new product. The caller's loop exits
// (and accepts `count` so far) as soon as `poissonKnuthShouldStop` is true,
// exactly mirroring native's `if (!(product > limit)) break;` -- the caller
// increments its own running `count` by 1 for every iteration that did NOT
// stop (native's `count = count + 1` happens AFTER the break check, i.e. on
// every draw that keeps the product above the limit).
Expr poissonKnuthStep(Expr runningProduct, Expr draw);
Expr poissonKnuthShouldStop(Expr newProduct, Expr limit);
// `limit = exp(-lambda)`, native's loop-invariant computed once.
Expr poissonKnuthLimit(Expr lambda);

// Poisson-PTRS (lambda >= 10) per-attempt quantities (random_ops.h's
// poissonSample PTRS branch, attempt k). The caller supplies this attempt's
// two open uniforms U_raw (openUniform at base) and V (openUniform at
// base+n) along with the loop-invariant slam/logLambda/b/a/twoA/logInvAlpha/
// vr (poissonPtrsInvariants below computes these once per element, not per
// attempt). Returns {candidate k (float), accept (bool), reject (bool)} --
// when neither accept nor reject is true the caller's loop must try the
// SECOND (log-domain) accept test below before moving to the next attempt;
// when BOTH are false after that second test the attempt is simply skipped
// (native's bare `continue`).
struct PoissonPtrsInvariants {
  Expr slam;         // sqrt(lambda)
  Expr logLambda;     // log(lambda)
  Expr b;
  Expr a;
  Expr twoA;
  Expr logInvAlpha;
  Expr vr;
};
PoissonPtrsInvariants poissonPtrsInvariants(Expr lambda);
struct PoissonPtrsAttempt {
  Expr kk;                 // floor(...) candidate
  Expr fastAccept;         // us >= 0.07 && V <= vr
  Expr fastReject;         // kk < 0 || (us < 0.013 && V > us)
  Expr us;                 // 0.5 - |U|, needed by the caller's second test
};
PoissonPtrsAttempt poissonPtrsAttempt(Expr U, Expr V, const PoissonPtrsInvariants& inv, Expr lambda);
// The second (log-domain) accept test, only evaluated by the caller when
// neither fastAccept nor fastReject held: log(V) + logInvAlpha -
// log(a/us^2 + b) <= poissonLogBound(kk, lambda, logLambda).
Expr poissonPtrsSecondAccept(Expr V, Expr us, Expr kk, Expr lambda, const PoissonPtrsInvariants& inv);
// The modern identity's bound: -lambda + k*logLambda - log(k!), with
// log(k!) = lgamma(k+1) read directly through the LGAMMA intrinsic
// (KernelExpr.h, composeLgamma in KernelExprMath.cpp) -- the same
// math::sd_lgamma<T,T>(k + T(1)) call native samplePoisson's PTRS branch
// makes (random_samplers.h:146). The legacy identity
// (CounterSampling::poissonSample, random_ops.h) bounds with its own
// log-factorial table below k = 10 and a rearranged Stirling series above;
// RandomGenerationContract.cpp's counterSamplingPoissonLogBound mirrors that
// one, so each identity reproduces its own native sampler.
Expr poissonLogBound(Expr k, Expr lambda, Expr logLambda);

// Gamma-Marsaglia-Tsang, one attempt k's step (random_ops.h's gammaSample).
// Given this attempt's three open uniforms r0/r1/u and the loop-invariant
// d/c, returns {value if accepted this attempt, accepted}. The caller's loop
// keeps its own running `value` (seeded with `d`, native's pre-loop default
// for the "every attempt rejected" case) and overwrites it with this
// attempt's value + stops as soon as `accepted` is true (native's
// `value = d * v; break;`).
struct GammaAttempt {
  Expr value;
  Expr accepted;
};
GammaAttempt gammaMarsagliaTsangAttempt(Expr r0, Expr r1, Expr u, Expr d, Expr c);
// d = shape - 1/3, c = 1/sqrt(9d), where shape = alpha (alpha >= 1) or
// alpha + 1 (alpha < 1, the "boost" case -- native's `shape`/`d`/`c` locals).
struct GammaShapeParams {
  Expr d;
  Expr c;
};
GammaShapeParams gammaShapeParams(Expr shape);
// The alpha < 1 boost's final rescale: value * exp(log(ub) / alpha), applied
// by the caller only when alpha < 1 (native's `if (boost)` block), using the
// attempt loop's own open uniform at counter 3*kGammaAttempts*n+e.
Expr gammaBoostRescale(Expr value, Expr ub, Expr alpha);

// Vulkan's production SCF loops consume the attempt and state-transition
// graphs above. Other lanes must explicitly bind the same programs or report
// primitive native supply; existence of a row is not emitted device support.
//
// token_sample (DATA_MOVEMENT category, not CONSTANT_GENERATION -- see
// KernelSpecOpTable.cpp) and the deterministic constant generators
// (fill/zeros_like/ones_as/zeros_as/range/lin_space) are NOT part of this
// RNG contract: the deterministic generators already have their own
// position-keyed ConstantGenExpansion::IOTA / FILL rows and need no Philox
// draw at all, and token_sample's categorical sampling-from-logits shape is
// closer to a reduction+select than a per-element RNG draw. token_sample's
// own decoded field set, seed resolution (FIXED vs. CONTEXT_ROOT), and
// temperature/top-k/top-p semantics live in the separate
// kernelspec::TokenSamplerContract (TokenSamplerContract.h); its compiled
// Triton lane (TritonTokenProgram.inc) binds that contract directly
// and never goes through this file's RandomGenerationContract or its
// TritonRandomProgram.cpp lane. token_sample takes a seed IArg of its own
// (IArg 1), but it is OUT of the seed-argument contract immediately below
// too -- see that section's own note on why its seed convention does not
// match native's applySeedArgument oracle. DROPOUT
// and ALPHA_DROPOUT are CONSTANT_GENERATION/RNG rows and keep a Philox draw,
// but are ALSO out of the seed-argument contract below for the same kind of
// reason as token_sample -- see that section's note on dropoutStream(). Their
// seed override is instead described by the separate stream-source contract
// (RandomStreamSource / describeRandomStreamSource) further down
// this file.

// ── Shared seed-argument contract (ADR-0126) ───────────────────────────────
//
// native's ops/declarable/helpers/random.h::applySeedArgument is the ONE
// oracle: a nonzero seed IArg resets the generator to
// (seed, seed ^ 0xdeadbeef) immediately before every draw, on every
// execution (not only the first) -- the draw itself then advances the
// generator with rewindH exactly as it always does. Which ops take a seed
// IArg, and at which IArg ordinal, is a per-row fact (KernelSpec::
// randomSeedArgument, set in KernelSpecOpTable.cpp), never an op-name switch
// in any lane. A row with no seed convention leaves randomSeedArgument at
// its default (-1); describeRandomSeedArgument reports that as "no seed
// argument" rather than throwing, so every lane can call it unconditionally
// on any row -- RNG-generation rows and non-RNG rows alike. token_sample is
// explicitly OUT of this contract despite taking a seed IArg of its own
// (IArg 1, nn/token_sample.cpp): its gate is `seed <= 0` (not != 0) and its
// target state comes from tokenSampleContextRoot/resolveTokenSampleSeed
// (token_sample_semantics.h, shared correctly across CPU/CUDA/Vulkan
// already), never native's applySeedArgument (seed, seed ^ 0xdeadbeef) this
// contract wraps -- leave its row's randomSeedArgument at -1 and do not
// route it through applyRandomSeedArgument below. dropout/alpha_dropout are
// ALSO explicitly OUT despite taking a seed IArg of their own (IArg 0,
// dropout.cpp/alpha_dropout.cpp): helpers/cpu/dropout.cpp's
// dropoutStream(seed, rng) builds a LOCAL RandomGenerator(DROPOUT_ROOT_SEED,
// seed) for a nonzero seed and never reads or mutates the persistent
// context generator passed in (dropOutFunctor/alphaDropOutFunctor only call
// rng.rewindH in the seed == 0 branch) -- applyRandomSeedArgument's
// rng.setStates(seed, seed ^ 0xdeadbeef) on that SAME persistent generator
// has no native counterpart for a seeded dropout call and would wrongly
// corrupt every op downstream of dropout in the same plan. Leave their
// rows' randomSeedArgument at -1 too, and so does fused_bias_dropout_residual
// (IArg 0, nn/fused_llm_ops.cpp), whose mask is drawn from the same local
// dropout stream (describeStochasticBiasSumProgram below).
struct RandomSeedArgument {
  bool present = false;  // true iff this row declares a seed IArg at all
  int ordinal = -1;      // IArg index of the seed, meaningful only when present
};

// Row-only, shape-free: reads row->randomSeedArgument, never an op-name
// switch. Returns "no seed argument" for row == nullptr.
RandomSeedArgument describeRandomSeedArgument(const KernelSpec* row);

// THE one seed-apply helper every lane (CPU-MLIR, Triton, Vulkan) calls
// instead of hand-rolling helpers::applySeedArgument plus a conditional
// device-state publish. `seedValue` is the seed IArg's raw int64 value (0 ==
// unseeded; applySeedArgument's own zero-check is the no-op gate, so callers
// never need to branch on seedValue themselves). Always publishes the write
// via graph::randomStateHostWritten after applying it: a no-op outside CUDA,
// and on CUDA the same mechanism randomStateAcquire's capturing path already
// relies on for set_seed -- the refreshed device copy is captured as part of
// the segment's own graph nodes, so a captured graph's replay re-applies
// this fixed (seed, seed ^ 0xdeadbeef) target every time it replays, not
// only on the capture that first recorded it. There is no host-only side
// channel: the value a replay sees is read from device state written by a
// node inside that same captured graph.
void applyRandomSeedArgument(graph::RandomGenerator& rng, int64_t seedValue);

// ── Shared stream-source contract ───────────────────────────────────────────
//
// dropout/alpha_dropout (and any future row with the same shape) do not fit
// the applyRandomSeedArgument oracle above at all: for a non-zero seed IArg,
// native (helpers/cpu/dropout.cpp's dropoutStream(), helpers/cuda/dropout.cu's
// baseRng) constructs a throwaway RandomGenerator(DROPOUT_ROOT_SEED, seed) and
// NEVER reads or mutates the persistent context generator; for seed == 0 it
// still reads/advances the persistent generator exactly like any CONTEXT draw
// (rewindH on CPU, randomStateAdvance behind the seed==0 lease on CUDA). This
// is a per-row STREAM SOURCE, described here as CONTEXT (the default -- draws
// read/advance the persistent context generator as every other RNG row
// already does) vs LOCAL_ROOT_SEED(rootSeed, seedArgumentOrdinal) (draws from
// a row-fixed root seed combined with the row's own seed IArg). The two
// KernelSpec fields backing this (randomStreamRootSeed,
// randomLocalStreamSeedArgument -- KernelSpec.h) are deliberately SEPARATE
// from randomSeedArgument above: that field feeds the CONTEXT-mutating
// applyRandomSeedArgument oracle, and reusing it for a LOCAL_ROOT_SEED row
// would reintroduce the exact persistent-generator corruption bug
// fixed for dropout/alpha_dropout (both rows' randomSeedArgument stays -1).
//
// Capture/replay note for LOCAL_ROOT_SEED rows: the seed IArg is a per-plan
// constant (an op IArg, not a runtime placeholder), so for a non-zero seed
// the resolved RandomGenerator(rootSeed, seedValue) is itself a plan-time
// constant -- exactly like native CUDA's `const graph::RandomGenerator
// baseRng(DROPOUT_ROOT_SEED, seed);`, it is baked into the compiled kernel
// (CPU-MLIR constant-fold, Triton/Vulkan kernel-launch constant) with no
// per-replay host/device sync at all, the same way any other IArg-derived
// compile-time constant already flows through these lanes. Only the seed == 0
// branch needs the existing per-replay re-apply mechanics (randomStateAcquire
// / randomStateHostWritten, the same ones CONTEXT rows and
// applyRandomSeedArgument above already use) because that branch's value
// depends on the persistent generator's current (mutable) state.
//
// The central dispatcher (RowDispatchSelect.cpp describeRuntimeState) is the
// only caller on the plan path: it resolves describeRandomSeedArgument() and
// describeRandomStreamSource() once per slot into RowDispatch's
// randomStateSource / randomSeedArgument / randomStreamSource /
// randomSeedValue, and runtimeStateGenerator / runtimeStateBytes /
// advanceRuntimeState (RowDispatch.h section 2b) derive the draw's generator
// from them. No lane calls a random describer or hand-codes
// dropout/alpha_dropout (or their ConstantGenRngKind); the row is the single
// source of truth.
struct RandomStreamSource {
  bool isLocalRootSeed = false;    // false == CONTEXT (default stream)
  int64_t rootSeed = 0;            // meaningful only when isLocalRootSeed
  int16_t seedArgumentOrdinal = -1;  // IArg ordinal of the row's seed, ditto
};

// Row-only, shape-free: reads row->randomStreamRootSeed /
// row->randomLocalStreamSeedArgument, never an op-name switch. Returns the
// CONTEXT default (isLocalRootSeed == false) for row == nullptr or
// row->randomStreamRootSeed == 0.
RandomStreamSource describeRandomStreamSource(const KernelSpec* row);

// ── Custom dropout family (generic/random/dropout.cpp, helpers/dropout.h) ───
//
// The custom dropout / alpha_dropout ops share ConstantGenRngKind::DROPOUT /
// ALPHA_DROPOUT with the legacy DropOut / DropOutInverted / AlphaDropOut random
// ops, but NOT their equations (buildDropoutFromRelative & co. above):
//   * keep(n) = keepProb >= 1 || (double)relativeT<float>(n) < keepProb -- a
//     FLOAT draw for every storage dtype (legacy draws relativeT<T>), never
//     storage-rounded; keepProb = T_ARG(0), or 1 - T_ARG(0) under dropout's
//     inverting B_ARG(0) (the output is never scaled by 1/p);
//   * math in AggregateType<T> (FLOAT for HALF/BFLOAT16/FLOAT32, DOUBLE for
//     DOUBLE) narrowed to T once: dropout out = keep ? x : 0, alpha_dropout
//     out = keep ? a*x + b : a*alphaPrime + b;
//   * output 1 (optional) is the binary keep mask, keep ? 1 : 0, in T;
//   * the draw index n is the element's logical C-order index, or with the
//     optional noise-shape input 1 its coordinates projected on the right-
//     aligned noise shape (emitDropoutNoiseIndex below);
//   * the stream is RandomGenerator(DROPOUT_ROOT_SEED, node)
//     (describeRandomStreamSource), node 0 mapping to the constructor's
//     default (buildDropoutStreamNodeWords below).
// A lane binds this program instead of describeRandomGenerationMap/Schedule
// whenever isDropoutFamilyRow(row) holds.
bool isDropoutFamilyRow(const KernelSpec* row);
// True when the row's draw is relativeT<float> for every storage dtype (the
// custom dropout family); every other row draws relativeT<T>.
bool randomDrawIsFloatForEveryStorage(const KernelSpec* row);

struct DropoutFamilyProgram {
  std::string reason;
  bool ok() const { return reason.empty(); }
  bool alpha = false;
  // keepProb validated in [0, 1], as the native op REQUIRE_TRUEs it.
  double keepProbability = 0.0;
  // Smallest FLOAT32 >= keepProbability: for any float draw r,
  // r < keepThreshold <=> (double)r < keepProbability, so every lane decides
  // keep exactly at float width. keepProbability == 1 gives 1.0f, which every
  // relativeT<float> draw in [0, 1) is below.
  float keepThreshold = 0.0f;
  int noiseInput = -1;  // input ordinal of the noise-shape vector, -1: per-element draw
  bool writesMask = false;
  // Compute = AggregateType<T>. INPUT 0 = the float draw converted to compute,
  // INPUT 1 = x converted to compute. Root = output 0; when writesMask, the one
  // additional output is the mask.
  ExprGraph body;
};
// tArgs/bArgs are the slot's own arguments; tensorInputs/outputs its wiring.
DropoutFamilyProgram describeDropoutFamilyProgram(const KernelSpec* row, int tensorInputs, int outputs,
                                                  const double* tArgs, int numTArgs, const bool* bArgs,
                                                  int numBArgs, DataType storage);

// RandomGenerator(root, node)'s constructor maps node 0 to its default node
// state. INTEGRAL compute; INPUT 0/1 = the node's low/high words; root = the
// mapped low word, the one additional output = the mapped high word.
void buildDropoutStreamNodeWords(ExprGraph& g);

// ── Stochastic bias sum (KernelSpec::stochasticBiasSum) ─────────────────────
//
// helpers/cpu/fused_llm_ops.cpp's fusedBiasDropoutResidual_ in AggregateType<T>,
// narrowed to T once:
//   value = x + bias[n % features]
//   value = keep(n) ? value * scale : 0        (only when training && p > 0)
//   out   = value + residual
// keepProb = 1 - T_ARG(0), scale = 1 / keepProb (1 when keepProb == 0), keep(n)
// is the custom dropout family's float-draw test above at the element's logical
// C-order index n, drawn from the row's local stream (describeRandomStreamSource).
// Without the stochastic stage the row's own argumentBody (x + bias + residual)
// is the whole program, so a lane binds metaArgumentBodyRow(row) as an ordinary
// MAP; only applyDropout calls bind this body.
struct StochasticBiasSumProgram {
  std::string reason;
  bool ok() const { return reason.empty(); }
  bool applyDropout = false;  // training (B_ARG 0) && p > 0
  double keepProbability = 1.0;
  float keepThreshold = 1.0f;  // DropoutFamilyProgram::keepThreshold's rule
  double scale = 1.0;
  // Compute = AggregateType<T>. INPUT 0 = the float draw converted to compute,
  // INPUT 1/2/3 = x, the element's bias value and residual converted to compute.
  ExprGraph body;
};
// tArgs/bArgs are the slot's own arguments; tensorInputs/outputs its wiring.
StochasticBiasSumProgram describeStochasticBiasSumProgram(const KernelSpec* row, int tensorInputs, int outputs,
                                                          const double* tArgs, int numTArgs, const bool* bArgs,
                                                          int numBArgs);

// helpers/dropout.h's dropoutNoiseIndex over a lane's 64-bit integer values.
// `linear` is the element's logical C-order index into `shape` (the input's
// extents); noiseDim(d) is the d-th noise-shape entry as a 64-bit integer,
// read from the noise input at run time. Without a noise shape (noiseRank 0)
// the index is `linear` itself. All arithmetic is one ExprGraph, interpreted
// by the lane's existing INT64 ExprLaneTable; there is no counter-lane API.
// Inputs: linear, then (noise dimension, input extent) per trailing axis.
ExprGraph dropoutNoiseIndexGraph(int noiseRank);
template <typename Value, typename NoiseDim, typename Integer, typename Expression>
Value emitDropoutNoiseIndex(Value linear, const std::vector<int64_t>& shape, int noiseRank,
                            NoiseDim noiseDim, Integer integer, Expression expression) {
  if (noiseRank < 0 || noiseRank > static_cast<int>(shape.size()))
    THROW_EXCEPTION("dropout noise rank exceeds the input rank");
  if (noiseRank == 0) return linear;
  std::vector<Value> inputs{linear};
  for (int d = 0; d < noiseRank; ++d) {
    inputs.push_back(noiseDim(d));
    inputs.push_back(integer(shape[shape.size() - noiseRank + d]));
  }
  const auto values = expression(dropoutNoiseIndexGraph(noiseRank), DataType::INT64, DataType::INT64, inputs);
  if (values.size() != 1) THROW_EXCEPTION("dropout noise index result arity mismatch");
  return values.front();
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RANDOMGENERATIONCONTRACT_H
