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

#ifndef LIBND4J_KERNELSPEC_BUILTIN_REGISTRATION_H
#define LIBND4J_KERNELSPEC_BUILTIN_REGISTRATION_H

// Internal to the builtin catalog translation units (KernelSpecPilots.cpp,
// KernelSpecFusedMembers.cpp and KernelSpecOpTable.cpp) plus
// DenseRecurrenceContract.cpp, which binds these same named equations for
// lstmLayer/gru/sru's gate/cell/out activations (denseRecurrenceActivation)
// instead of restating any of this math; not part of the public KernelSpec
// surface.

#include <graph/kernelspec/KernelSpec.h>
#include <math/KernelMathConstants.h>
#include <ops/op_types.h>
#include <system/common.h>

#include <limits>
#include <string>
#include <utility>

namespace sd {
namespace kernelspec {

// The all-T float signature shared by the builtin elementwise specs: every
// input and the output carry one storage type from SD_FLOAT_TYPES, and the body
// is the exact equation under the NATIVE_FLOAT contract.
inline KernelTypeSignature builtinNativeFloatSignature(int numInputs) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), KDT_FLOAT_TYPES);
  signature.output = KDT_FLOAT_TYPES;
  signature.bodyDescribes = true;
  return signature;
}

constexpr uint32_t kBuiltinNonFloatTypes = KDT_INTEGER_TYPES | KDT_BOOL;
constexpr const char* kBuiltinIntegralFunctor = "the same functor in the integer/bool storage type";

// A native instantiation the body does not express: integer/bool storage the
// float body is not authored for, or a non-float compute over it.
inline KernelTypeSignature builtinNonFloatSignature(int numInputs, KernelComputeType compute, std::string note) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), kBuiltinNonFloatTypes);
  signature.output = kBuiltinNonFloatTypes;
  signature.compute = compute;
  signature.note = std::move(note);
  return signature;
}

inline KernelTypeSignature builtinIntegralSignature(int numInputs, std::string note) {
  return builtinNonFloatSignature(numInputs, KernelComputeType::INTEGRAL, std::move(note));
}

// The all-T integer signature: every input and the output carry one storage
// type from SD_INTEGER_TYPES, and the body computes in it (INTEGRAL), the same
// functor native instantiates for that type.
inline KernelTypeSignature builtinIntegerSignature(int numInputs) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), KDT_INTEGER_TYPES);
  signature.output = KDT_INTEGER_TYPES;
  signature.compute = KernelComputeType::INTEGRAL;
  signature.bodyDescribes = true;
  return signature;
}

// The bool instantiation beside a described integer one: native runs the same
// functor over bool storage, which the body does not state.
inline KernelTypeSignature builtinBoolSignature(int numInputs, std::string note) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), KDT_BOOL);
  signature.output = KDT_BOOL;
  signature.compute = KernelComputeType::INTEGRAL;
  signature.note = std::move(note);
  return signature;
}

// The bool instantiation where the lane body genuinely folds/describes bool
// itself, rather than aliasing an undescribed native-only instantiation.
// Same-mode REDUCTION rows resolve a BOOL accumulator to the equivalent
// MAX/MIN monoid via reduceProgramOf's contract overload (ReduceContract.cpp),
// and a lane whose compute machinery folds that resolved monoid on its own
// integer/i1 storage (CpuKernelExprLane.cpp's mlirIntegerComputeType path,
// and any other lane with an integral REDUCE compute path) describes real
// behavior, not a stand-in for native the way builtinBoolSignature's
// undescribed default does. builtinBoolSignature itself stays undescribed for
// the other ops that attach bool through it.
inline KernelTypeSignature builtinDescribedBoolSignature(int numInputs, std::string note) {
  KernelTypeSignature signature = builtinBoolSignature(numInputs, std::move(note));
  signature.bodyDescribes = true;
  return signature;
}

// REDUCE_FLOAT over an integer or bool X: the declarable reduce_mean /
// reduce_norm1 / reduce_norm2 / reduce_norm_max / reduce_sqnorm rows and the
// legacy REDUCE_FLOAT tuples (Entropy / LogEntropy / ShannonEntropy and the
// rest of that family) all run DECLARE_ACCUMULATION_SIMD_SAFE_OP
// (op_macros_reduce.h). The output is one member of KDT_FLOAT_TYPES decoupled
// from X (pickFloatingType of a non-real X is
// Environment::defaultFloatDataType()), ANY_IN_MASK. The functor converts X
// straight to InterType = AggregateType<Z>::type -- FLOAT32 for a
// HALF/BFLOAT16/FLOAT32 Z, DOUBLE for a DOUBLE Z -- and folds there, so X never
// rounds through Z storage: OUTPUT_AGGREGATE. A bool X is the same:
// execReduceFloat/execReduceFloatScalar select X over SD_COMMON_TYPES on CPU
// and CUDA, and static_cast<InterType>(bool) is exactly 0 or 1.
inline KernelTypeSignature reduceFloatFamilyMixedInputSignature() {
  KernelTypeSignature signature;
  signature.inputs = {KDT_INTEGER_TYPES | KDT_BOOL};
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT_AGGREGATE;
  signature.bodyDescribes = true;
  signature.note =
      "integer/bool X converted straight to AggregateType<Z>::type (FLOAT32, or DOUBLE for a DOUBLE Z) and "
      "folded there, never through Z storage (OUTPUT_AGGREGATE)";
  return signature;
}

// REDUCE_FLOAT over a FLOAT X, for the float Z in `outputs`: the selector above (BUILD_DOUBLE_SELECTOR(xType, zType,
// ReduceFloatFunction, ..., SD_COMMON_TYPES, SD_FLOAT_TYPES), NativeOpExecutioner_reduce.cpp/.cu) instantiates a float
// X against every float Z too, and Norm1 / Norm2 / NormFrobenius / NormP convert X straight to InterType =
// AggregateType<Z>::type (static_cast<InterType>(d1); NormP's InterType is AggregateType<Z> for a non-integral X),
// fold and finish there, and store to Z once: the integer case's OUTPUT_AGGREGATE, with the scalar parameters held in
// Z (valueStorage is the output, KernelExprEmitter.cpp; native's extras.argumentsAsT(z)). On the diagonal (Z == X)
// AggregateType<Z> is X's own DOUBLE_OR_FLOAT32 accumulator -- NATIVE_FLOAT's compute (nativeFloatCompute is
// doubleOrFloat32Accumulator, KernelExprEmitter.cpp) -- and the fold accumulates in aggregate(outputType) under any
// compute (ReduceContract.cpp), so this one signature states builtinNativeFloatSignature's uniform instantiations bit
// for bit, and the off-diagonal ones besides. Used only by rows whose own native op computes every pair it admits.
inline KernelTypeSignature reduceFloatFamilyFloatInputSignature(uint32_t inputs = KDT_FLOAT_TYPES,
                                                                uint32_t outputs = KDT_FLOAT_TYPES) {
  KernelTypeSignature signature;
  signature.inputs = {inputs};
  signature.output = outputs;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT_AGGREGATE;
  signature.bodyDescribes = true;
  signature.note =
      "float X converted straight to AggregateType<Z>::type (FLOAT32, or DOUBLE for a DOUBLE Z) for each float Z and "
      "folded there (OUTPUT_AGGREGATE); Z == X is the uniform NATIVE_FLOAT instantiation, the same arithmetic";
  return signature;
}

// REDUCE_FLOAT over a float X whose op converts each element to Z's storage before it reduces it, for the float Z in
// `outputs`: NormMax's sd_abs<Z, Z>(static_cast<Z>(x)) (ops.h positionalNormMaxValue). OUTPUT compute: the contract
// reads each element NARROWed to Z and WIDENed from it (ReduceContract::inputViaOutput, KernelTemplates.h's
// reduceElementValue) and folds in aggregate(Z) as every reduce_float row does. Stated only for the (X, Z) pairs where
// that read differs from the direct conversion into AggregateType<Z> (a DOUBLE X into a HALF/BFLOAT16 Z rounds once
// into Z, never through FLOAT32 first).
inline KernelTypeSignature reduceFloatOutputComputeSignature(uint32_t inputs, uint32_t outputs) {
  KernelTypeSignature signature;
  signature.inputs = {inputs};
  signature.output = outputs;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT;
  signature.bodyDescribes = true;
  signature.note =
      "float X converted to Z's storage first (static_cast<Z>(x), one rounding), then read in AggregateType<Z>::type "
      "and folded there (OUTPUT)";
  return signature;
}

// An index reduction over float storage (argmax / argmin / argamax / argamin,
// FirstIndex / LastIndex): the output is a position, INT64 unless a dArg
// overrides it, decoupled from X -- ANY_IN_MASK, not SAME_AS_INPUT0
// (KernelSpec.cpp's index-reduction claim). The fold's compared value is the
// row's index map in the lane's NATIVE_FLOAT compute, which states native
// exactly only for `inputs` the row's map reads without a storage rounding.
inline KernelTypeSignature reduceIndexFloatSignature(uint32_t inputs = KDT_FLOAT_TYPES) {
  KernelTypeSignature signature;
  signature.inputs = {inputs};
  signature.output = KDT_I64;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::NATIVE_FLOAT;
  signature.bodyDescribes = true;
  return signature;
}

// The same position over an integer input. The fold compares in the storage
// type itself (INTEGRAL) -- an integer compare is exact, never lossy.
inline KernelTypeSignature reduceIndexIntegerSignature() {
  KernelTypeSignature signature = reduceIndexFloatSignature(KDT_INTEGER_TYPES);
  signature.compute = KernelComputeType::INTEGRAL;
  return signature;
}

// The same position over storage the row's index map does not state: `note`
// names what native runs there instead.
inline KernelTypeSignature undescribedReduceIndexSignature(uint32_t inputs, std::string note) {
  KernelTypeSignature signature = reduceIndexFloatSignature(inputs);
  if ((inputs & KDT_FLOAT_TYPES) == 0) signature.compute = KernelComputeType::INTEGRAL;
  signature.bodyDescribes = false;
  signature.note = std::move(note);
  return signature;
}

constexpr const char* kBuiltinBoolFunctor = "the same functor in bool storage";

// ── Functor equations ──
// One statement of each native functor's math. Every row whose kernel runs the
// functor binds its equation; the rows differ only in where the operands come
// from (a legacy tuple's tensor input, a declarable's tArg scalar, a fused
// member's fixed constant), so no functor is written twice.

// sd_exp<T, T>, rounded to T: exp of x clamped to [-88, 88]. The HALF
// specialization caps the float result at 65504 before the cast, so HALF exp
// never returns inf; no other storage type can overflow from exp(88), so the
// probe is true only for HALF.
inline Expr expEquation(Expr x) {
  auto* g = x.graph();
  auto r = storageRound(sdExp(x));
  return select(eq(r, g->c(std::numeric_limits<double>::infinity())), g->c(math::kernel::kHalfMax), r);
}

// sd_expm1<T, T>, rounded to T: expm1 of x clamped to [-88, 88]. The HALF
// specialization caps the float result at 65504 exactly as sd_exp<float16>.
inline Expr expm1Equation(Expr x) {
  auto* g = x.graph();
  auto r = storageRound(sdExpm1(x));
  return select(eq(r, g->c(std::numeric_limits<double>::infinity())), g->c(math::kernel::kHalfMax), r);
}

// sd_sigmoid: compute in AggregateType and narrow only where the row stores.
inline Expr sigmoidEquation(Expr x) { return sigmoid(x); }

// GELU's legacy functor first rounds its FLOAT literal to storage, then the
// scaled input and sigmoid. This is not fused_gelu's DOUBLE-literal contract.
inline Expr fastGeluEquation(Expr x) {
  auto k = storageRound(x.graph()->c(static_cast<double>(math::kernel::kFastGeluScaleF32)));
  return x * storageRound(sigmoidEquation(storageRound(k * x)));
}

// PreciseGELU: keep every native storage-width boundary, including typed pi
// before sqrt(2/pi). A precomputed sqrt(2/pi) would change HALF/BFLOAT16 math.
inline Expr preciseGeluEquation(Expr x) {
  auto* g = x.graph();
  auto sp = storageRound(sqrt(storageRound(2.0 / storageRound(g->c(math::kernel::kPi)))));
  auto cube = storageRound(pow(x, 3.0));
  auto xp = storageRound(x + storageRound(storageRound(g->c(math::kernel::kTanhGeluCubic)) * cube));
  return storageRound(x / 2.0) * storageRound(1.0 + sdTanh(storageRound(sp * xp)));
}

// The declarable silu stores its sigmoid before multiplying by x. Swish's
// AggregateType computation is a different contract (KernelExpr::silu).
inline Expr siluEquation(Expr x) { return storageRound(sigmoidEquation(x)) * x; }

inline Expr sigmoidDerivativeEquation(Expr x) {
  auto s = storageRound(sigmoidEquation(x));
  return storageRound(s * storageRound(1.0 - s));
}

inline Expr tanhDerivativeEquation(Expr x) {
  auto t = sdTanh(x);
  return storageRound(1.0 - storageRound(t * t));
}

// SELUDerivative's products are taken left to right in storage width.
inline Expr seluDerivativeEquation(Expr x) {
  auto* g = x.graph();
  auto lambda = storageRound(g->c(SELU_LAMBDA));
  auto alpha = storageRound(g->c(SELU_ALPHA));
  return select(x > 0.0, lambda, storageRound(storageRound(alpha * lambda) * expEquation(x)));
}

// scalar::RELU: x < t ? t : x. NaN and -0 pass through.
inline Expr reluEquation(Expr x, Expr threshold) { return select(x < threshold, threshold, x); }

// thresholdRelu_ (helpers/activations.cpp): x > (T)threshold ? x : 0, the
// threshold rounded to T once.
inline Expr thresholdedReluEquation(Expr x, Expr threshold) {
  return select(x > storageRound(threshold), x, x.graph()->c(0.0));
}

// scalar::RELU6: r = x < t ? t : x; r < 6 ? r : 6. RELU6(NaN) is 6.
inline Expr relu6Equation(Expr x, Expr threshold) {
  auto r = reluEquation(x, threshold);
  return select(r < 6.0, r, x.graph()->c(6.0));
}

// scalar::LeakyRELU: x < 0 ? alpha * x : x.
inline Expr leakyReluEquation(Expr x, Expr alpha) { return select(x < 0.0, alpha * x, x); }

// transform::Affine: scale * x + shift, the product and the sum each rounded
// to T; scale/shift are the raw tArgs, rounded to T here (callers pass them
// unrounded).
inline Expr affineEquation(Expr x, Expr scale, Expr shift) {
  return storageRound(storageRound(scale) * x) + storageRound(shift);
}

// transform::ScaledTanh: alpha * sd_tanh<T, T>(beta * x), the product inside
// tanh rounded to T; alpha/beta are the raw tArgs, rounded to T here (callers
// pass them unrounded).
inline Expr scaledTanhEquation(Expr x, Expr alpha, Expr beta) {
  return storageRound(alpha) * sdTanh(storageRound(storageRound(beta) * x));
}

// transform::SELU: d1 > 0 ? (X)lambda * d1 : (X)lambda * ((X)alpha * sd_expm1<X, X>(d1)).
inline Expr seluEquation(Expr x) {
  auto lambda = storageRound(x.graph()->c(SELU_LAMBDA));
  auto alpha = storageRound(x.graph()->c(SELU_ALPHA));
  return select(x > 0.0, lambda * x, lambda * storageRound(alpha * expm1Equation(x)));
}

// transform::SoftSign: (Z)x / ((Z)1 + sd_abs(x)); the sum is a T.
inline Expr softSignEquation(Expr x) { return x / storageRound(1.0 + abs(x)); }

// transform::HardTanh: x < -1 ? -1 : (x > 1 ? 1 : x). NaN and -0 pass through.
inline Expr hardTanhEquation(Expr x) {
  auto* g = x.graph();
  return select(x < -1.0, g->c(-1.0), select(x > 1.0, g->c(1.0), x));
}

// sd_sgn<T, T> and transform::Sign: x < 0 ? -1 : (x > 0 ? 1 : 0), so NaN and
// both zeros give 0.
inline Expr sgnEquation(Expr x) {
  auto* g = x.graph();
  return select(x < 0.0, g->c(-1.0), select(x > 0.0, g->c(1.0), g->c(0.0)));
}

// Where native's sd_log<X, Z> evaluates (templatemath.h's math_eval_t, the
// wider of X and Z): STORAGE for sd_log<T, T>, whose p_log<T> substitutes
// SD_EPSILON as a T; COMPUTE for a call whose result type is wider than its
// argument (sd_log<X, InterType>, sd_log<X, BinaryComputeType>, or one already
// in that compute type), whose p_log substitutes it in that wider type.
enum class LogEvaluation { STORAGE, COMPUTE };

// sd_log: p_log substitutes SD_EPSILON for a zero, in the type `evaluation`
// names. Unrounded; a caller that reads the log as a T rounds it. The COMPUTE
// substitute is static_cast<ComputeT>(SD_EPSILON) (ExprNode::computeCastConst):
// SD_EPSILON itself at a floating compute, and its truncation, 0, at an integral
// one (p_log<T>'s generic fallback, platformmath.h).
inline Expr logEquation(Expr x, LogEvaluation evaluation = LogEvaluation::STORAGE) {
  auto* g = x.graph();
  auto epsilon = g->c(static_cast<double>(SD_EPSILON));
  if (evaluation == LogEvaluation::COMPUTE) g->markComputeCastConst(epsilon);
  return log(select(eq(x, g->c(0.0)), evaluation == LogEvaluation::STORAGE ? storageRound(epsilon) : epsilon, x));
}

// sd_log2: p_log2 substitutes SD_EPSILON for a zero exactly as p_log does (same
// evaluation types, same substitute), then takes the project's log2 (ADR-0196:
// math/LogarithmCompositions.h, which every lane composes for ExprOp::LOG2). Not
// log(x) / ln(2): that is a different rounding sequence from native's leaf.
inline Expr log2Equation(Expr x, LogEvaluation evaluation = LogEvaluation::STORAGE) {
  auto* g = x.graph();
  auto epsilon = g->c(static_cast<double>(SD_EPSILON));
  if (evaluation == LogEvaluation::COMPUTE) g->markComputeCastConst(epsilon);
  return g->unary(ExprOp::LOG2,
                  select(eq(x, g->c(0.0)), evaluation == LogEvaluation::STORAGE ? storageRound(epsilon) : epsilon, x));
}

// Mod: x - trunc(x / y) * y, each step a T. Under INTEGRAL compute
// division already truncates and TRUNC is the identity: C's %.
inline Expr modEquation(Expr x, Expr y) {
  return x - storageRound(x.graph()->unary(ExprOp::TRUNC, storageRound(x / y)) * y);
}

// SquaredSubtract / SquaredReverseSubtract: d = a - b as a T, then d * d.
inline Expr squaredDifferenceEquation(Expr a, Expr b) {
  auto d = storageRound(a - b);
  return d * d;
}

// sd_elu<T, T>: x >= 0 ? x : alpha * sd_expm1<T, T>(x), alpha already a T.
// >= keeps -0 on the identity arm. The exponential arm is read only for x < 0
// (or a NaN x), where expm1 lies in [-1, 0) and never overflows, so it is
// sd_expm1 rounded to T without expm1Equation's HALF overflow cap: that cap's
// +inf literal is a constant no integer storage holds, and the functor runs
// over integer storage too (x >= 0 ? x : alpha * (T)expm1f(x)).
inline Expr eluEquation(Expr x, Expr alpha) { return select(x >= 0.0, x, alpha * storageRound(sdExpm1(x))); }

// sd_eluderivative<T, T>: x >= 0 ? 1 : alpha * sd_exp<T, T>(x), alpha already a T.
// As eluEquation: exp lies in (0, 1) on the arm that reads it, so no overflow cap.
inline Expr eluDerivativeEquation(Expr x, Expr alpha) {
  return select(x >= 0.0, x.graph()->c(1.0), alpha * storageRound(sdExp(x)));
}

// Registers the specs fused_elementwise_chain members state their math with
// (the legacy-transform and native-fused specs plus silu) and binds every
// FusedElemOp code to its spec. Called once from registerBuiltinKernelSpecs,
// after the canonical pilots it binds to; throws (THROW_EXCEPTION) on any
// registration or binding failure.
void registerFusedMemberKernelSpecs();

// Registers the op table's category rows: one identity-keyed row per op that
// any backend admits and that no expression spec above already states, plus
// the legacy tuples that run those ops' kernels. Called once from
// registerBuiltinKernelSpecs after registerFusedMemberKernelSpecs; throws
// (THROW_EXCEPTION) on any registration failure.
void registerOpTableKernelSpecs();

// Declares the modern declarable rows registerOpTableKernelSpecs() just added
// (selu, softplus, softsign, hardtanh, relu6) as extraTargets of the FUSED
// code their legacy-wrapper row (bound in registerFusedMemberKernelSpecs(),
// which runs before the op table rows exist) already states the same math
// for -- ADR-0141 Sec.1, so a caller resolving either row's name reaches the
// code without a name comparison. Called once from registerBuiltinKernelSpecs
// after registerOpTableKernelSpecs; throws (THROW_EXCEPTION) on any binding
// failure.
void registerFusedExtraTargetKernelSpecs();

// Resolves a legacy (family, opNum) tuple to an existing spec through a
// descriptor alias. The tuple must be a native legacy op and its real wrapper
// descriptor must carry the target's category trait, the same proof an
// explicit legacy row gives. Returns false with *error set otherwise.
bool addLegacyDescriptorAlias(int legacyFamily, int legacyOpNum, const std::string& specName,
                              std::string* error);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_BUILTIN_REGISTRATION_H
