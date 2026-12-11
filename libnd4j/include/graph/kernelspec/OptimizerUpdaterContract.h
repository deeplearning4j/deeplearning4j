/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_OPTIMIZERUPDATERCONTRACT_H
#define LIBND4J_KERNELSPEC_OPTIMIZERUPDATERCONTRACT_H

#include <array/DataType.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/OptimizerUpdaterKind.h>
#include <math/templatemath.h>
#include <system/common.h>
#include <system/type_boilerplate.h>
#include <types/types.h>
#include <limits>
#include <vector>

namespace sd { namespace kernelspec {

struct OptimizerUpdaterContract {
  OptimizerUpdaterKind kind = OptimizerUpdaterKind::NONE;
  int operands = 0;                 // inputs AND outputs, gradient/update first
  int tArgs = 0;                    // alternative: this many scalar tensor inputs
  int coefficients = 0;
  bool iteration = false;           // optional IArg(0), native default zero
  bool roleMatchedAliases = true;   // output i may exactly alias input i
  bool ok() const { return operands != 0; }
};

inline OptimizerUpdaterContract describeOptimizerUpdater(OptimizerUpdaterKind kind) {
  using K = OptimizerUpdaterKind;
  switch (kind) {
    case K::SGD: return {kind, 1, 1, 1, false, true};
    case K::NESTEROVS: return {kind, 2, 2, 3, false, true};
    case K::ADA_GRAD: return {kind, 2, 2, 2, false, true};
    case K::RMS_PROP: return {kind, 2, 3, 4, false, true};
    case K::ADA_DELTA: return {kind, 3, 2, 3, false, true};
    case K::ADAM:
    case K::ADABELIEF: return {kind, 3, 4, 6, true, true};
    case K::ADA_MAX: return {kind, 3, 4, 4, true, true};
    case K::NADAM: return {kind, 3, 4, 7, true, true};
    case K::AMS_GRAD: return {kind, 4, 4, 6, true, true};
    default: return {};
  }
}

struct OptimizerUpdaterCoefficients {
  int count = 0;
  double values[8] = {};
};

// Compute type of every IR updater lane: f64 for DOUBLE, f32 otherwise.
inline DataType optimizerUpdaterComputeType(DataType storage) {
  return floatAccumulatorOf(storage, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
}

// Native reads a tensor hyperparameter as e<double>(0), which is exact, and casts
// that double to T once. A lane loads it into the compute type, then rounds to T:
// one rounding, except a DOUBLE hyperparameter for a HALF/BFLOAT16 update, which
// would round through f32 first. Every lane declines that pair.
inline bool optimizerUpdaterHyperparameterRoundsOnce(DataType storage, DataType hyperparameter) {
  return hyperparameter != DataType::DOUBLE || optimizerUpdaterComputeType(storage) == storage;
}

// The storage types the native updater helpers instantiate: the native float storage types
// (NativeFloatStorage.h) -- the two FP8 formats have no native updater instantiation.
inline bool optimizerUpdaterStorageType(DataType type) { return isNativeFloatStorage(type); }

// Why a scalar tensor of dtype `hyperparameter` cannot drive a `storage` update, or null.
inline const char* optimizerUpdaterHyperparameterRejection(DataType storage, DataType hyperparameter) {
  if (!optimizerUpdaterStorageType(hyperparameter)) return "must be floating point";
  if (!optimizerUpdaterHyperparameterRoundsOnce(storage, hyperparameter))
    return "is DOUBLE for a HALF/BFLOAT16 update; it would round twice where native rounds once";
  return nullptr;
}

// Native promotes every storage type narrower than double (FLOAT32, HALF, BFLOAT16)
// to double in `1.0 - x`, `T / double` and `T + 1e-32` (float16.h/bfloat16.h promote
// mixed operations with `double` to `double`, then round once on assignment to `T`).
// True when this update evaluates one of those steps on the device: ADA_MAX's
// literal add, and the bias correction when the hyperparameters are tensors.
inline bool optimizerUpdaterUsesDoubleSteps(OptimizerUpdaterKind kind, DataType storage,
                                            bool tensorHyperparameters) {
  if (storage == DataType::DOUBLE) return false;
  return kind == OptimizerUpdaterKind::ADA_MAX ||
         (tensorHyperparameters && describeOptimizerUpdater(kind).iteration);
}

// The native helper's coefficient expression, written once over lane primitives.
// T is the update's storage type and every V a lane returns holds a T value:
//   V hyper(int i)             static_cast<T>(hyperparameter i)
//   V iteration()              static_cast<T>(IArg(0))
//   V constant(double)         static_cast<T>(literal)
//   V add/sub/mul(V, V), V negate(V), V sqrt(V), V pow(V, V)   T arithmetic
//   W literalMinus(double, V)  native `literal - x`: double for T=float/double,
//                              T for HALF/BFLOAT16, whose mixed operators round
//   V narrow(W)                assigning a W to T
//   V divideWide(V, W)         native `T / W`, rounded to T once
//   B isZero/isNan/isInf(V), B any(B, B), V select(B, V, V)
template <typename V, typename Lane>
inline bool emitOptimizerUpdaterCoefficients(OptimizerUpdaterKind kind, Lane& lane, std::vector<V>& out) {
  using K = OptimizerUpdaterKind;
  out.clear();
  const auto contract = describeOptimizerUpdater(kind);
  if (!contract.ok()) return false;
  auto oneMinus = [&](V x) { return lane.sub(lane.constant(1), x); };
  auto guardedEpsilon = [&](V epsilon) {
    return lane.select(lane.isZero(epsilon), lane.constant(1e-7), epsilon);
  };
  auto orEpsilon = [&](V value, V epsilon) {
    return lane.select(lane.any(lane.any(lane.isNan(value), lane.isZero(value)), lane.isInf(value)),
                       epsilon, value);
  };
  auto biasPower = [&](V beta) { return lane.pow(beta, lane.add(lane.iteration(), lane.constant(1))); };
  switch (kind) {
    case K::SGD: out = {lane.hyper(0)}; break;
    case K::NESTEROVS: {
      const V lr = lane.hyper(0), momentum = lane.hyper(1);
      out = {lr, momentum, lane.sub(lane.negate(momentum), lane.constant(1))};
      break;
    }
    case K::ADA_GRAD: {
      const V lr = lane.hyper(0), epsilon = guardedEpsilon(lane.hyper(1));
      out = {lr, epsilon};
      break;
    }
    case K::RMS_PROP: {
      const V lr = lane.hyper(0), decay = lane.hyper(1), epsilon = lane.hyper(2);
      out = {lr, decay, oneMinus(decay), epsilon};
      break;
    }
    case K::ADA_DELTA: {
      const V rho = lane.hyper(0), epsilon = guardedEpsilon(lane.hyper(1));
      out = {rho, oneMinus(rho), epsilon};
      break;
    }
    case K::ADAM:
    case K::ADABELIEF:
    case K::AMS_GRAD: {
      const V lr = lane.hyper(0), beta1 = lane.hyper(1), beta2 = lane.hyper(2);
      const V epsilon = guardedEpsilon(lane.hyper(3));
      const auto bias1 = lane.literalMinus(1.0, biasPower(beta1));
      const auto bias2 = lane.literalMinus(1.0, biasPower(beta2));
      const V epsilonT = lane.divideWide(lane.mul(lr, lane.sqrt(lane.narrow(bias2))), bias1);
      out = {beta1, oneMinus(beta1), beta2, oneMinus(beta2), orEpsilon(epsilonT, epsilon), epsilon};
      break;
    }
    case K::ADA_MAX: {
      const V lr = lane.hyper(0), beta1 = lane.hyper(1), beta2 = lane.hyper(2);
      const V epsilon = guardedEpsilon(lane.hyper(3));
      const V epsilonT = lane.divideWide(lr, lane.literalMinus(1.0, biasPower(beta1)));
      out = {beta1, oneMinus(beta1), beta2, orEpsilon(epsilonT, epsilon)};
      break;
    }
    case K::NADAM: {
      const V lr = lane.hyper(0), beta1 = lane.hyper(1), beta2 = lane.hyper(2);
      const V epsilon = guardedEpsilon(lane.hyper(3));
      const V mbeta1T = lane.narrow(lane.literalMinus(1.0, biasPower(beta1)));
      out = {lr, beta1, oneMinus(beta1), beta2, oneMinus(beta2), mbeta1T, epsilon};
      break;
    }
    default: return false;
  }
  return out.size() == static_cast<size_t>(contract.coefficients);
}

// Host lane: native's own C++ expressions in T, so a coefficient is bit-for-bit
// the value helpers/cpu/updater*.cpp computes.
template <typename T>
struct OptimizerUpdaterHostLane {
  const double* args;
  int iterationNumber;
  T hyper(int i) const { return static_cast<T>(args[i]); }
  T iteration() const { return static_cast<T>(iterationNumber); }
  T constant(double value) const { return static_cast<T>(value); }
  T add(T a, T b) const { return a + b; }
  T sub(T a, T b) const { return a - b; }
  T mul(T a, T b) const { return a * b; }
  T negate(T a) const { return -a; }
  T sqrt(T a) const { return math::sd_sqrt<T, T>(a); }
  T pow(T a, T b) const { return math::sd_pow<T, T, T>(a, b); }
  auto literalMinus(double literal, T x) const { return literal - x; }
  template <typename W> T narrow(W wide) const { return static_cast<T>(wide); }
  template <typename W> T divideWide(T a, W wide) const { return static_cast<T>(a / wide); }
  bool isZero(T a) const { return a == 0; }
  bool isNan(T a) const { return math::sd_isnan(a); }
  bool isInf(T a) const { return math::sd_isinf(a); }
  bool any(bool a, bool b) const { return a || b; }
  T select(bool condition, T a, T b) const { return condition ? a : b; }
};

// Coefficients are metadata, never tensor data: device lanes must not read a
// scalar tensor back to the host to call this routine.
template <typename T>
inline bool computeOptimizerUpdaterCoefficients(OptimizerUpdaterKind kind,
    const double* args, int iterationNumber, OptimizerUpdaterCoefficients& out) {
  out = {};
  if (args == nullptr) return false;
  OptimizerUpdaterHostLane<T> lane{args, iterationNumber};
  std::vector<T> values;
  if (!emitOptimizerUpdaterCoefficients<T>(kind, lane, values)) return false;
  for (const T& value : values) out.values[out.count++] = static_cast<double>(value);
  return true;
}

// The host coefficients of a `storage` update, computed in that storage type.
inline bool computeOptimizerUpdaterCoefficients(OptimizerUpdaterKind kind, DataType storage,
    const double* args, int iterationNumber, OptimizerUpdaterCoefficients& out) {
  out = {};
  if (!optimizerUpdaterStorageType(storage)) return false;
  bool computed = false;
  BUILD_SINGLE_SELECTOR(storage, computed = computeOptimizerUpdaterCoefficients,
                        (kind, args, iterationNumber, out), SD_FLOAT_TYPES);
  return computed;
}

// Shared multi-output elementwise DSL. Drivers bind all inputs BEFORE
// evaluating this transition and store all results AFTER it; exact role aliases
// are then race-free. The arithmetic callbacks implement native T operations,
// including storage-width rounding for HALF/BFLOAT16. sqrt likewise returns T,
// not an unrounded AccT. greater(a, b) is the lane's C++ `a > b` (false on a
// NaN either side and on two zeros) and select(B, V, V) its pick; the contract
// composes sd_max (a > b ? a : b) from them, never a NaN-propagating maximum.
// Every state used by a later expression is explicitly materialized by hold.
// AddMaterialized/SubMaterialized are the ONLY points in this function where
// both arguments may legally bottom out at a MUL in a lane's own ExprGraph:
// every call site below is reached because the native helper
// (ops/declarable/helpers/{cpu,cuda}/updater*.{cpp,cu}) now computes that
// exact sum/difference through sd::math::sd_add_materialized instead of a
// plain +/-. A lane whose own native arithmetic contracts one product into
// an FMA (NativeFmaPolicy::CONTRACT_ONE_PRODUCT -- NVRTC/PTX/Vulkan) cannot
// be allowed to guess which of two products a compiler's DAG combiner would
// fuse, so every two-product sum states the boundary explicitly here,
// exactly once, rather than leaving each lane to re-derive it. Every other
// add/sub below has at most one product operand and keeps the artifact's
// normal contraction policy. subMaterialized is a plain negate composed with
// addMaterialized at the OptimizerUpdaterValues layer (the same
// sd_add_materialized(x, -(y*z)) convention cross.cu/cross.h already use),
// so a lane implements only ONE new primitive.
template <typename V, typename Add, typename Sub, typename Mul, typename Div,
          typename Sqrt, typename Abs, typename Greater, typename Select, typename AddLiteral, typename Hold,
          typename AddMaterialized, typename SubMaterialized>
inline std::vector<V> emitOptimizerUpdater(OptimizerUpdaterKind kind,
    const std::vector<V>& in, const std::vector<V>& c,
    Add add, Sub sub, Mul mul, Div div, Sqrt sqrt, Abs abs,
    Greater greater, Select select, AddLiteral addLiteral, Hold hold,
    AddMaterialized addMaterialized, SubMaterialized subMaterialized) {
  using K = OptimizerUpdaterKind;
  const auto contract = describeOptimizerUpdater(kind);
  if (!contract.ok() || in.size() != static_cast<size_t>(contract.operands) ||
      c.size() != static_cast<size_t>(contract.coefficients))
    THROW_EXCEPTION("optimizer updater: bindings violate shared contract");
  auto maxOf = [&](const V& a, const V& b) { return select(greater(a, b), a, b); };
  const V g = in[0];
  switch (kind) {
    case K::SGD: return {mul(g, c[0])};
    case K::NESTEROVS: {
      const V prev = hold(mul(c[1], in[1]));
      // st = prevState - lr*grad: prevState (momentum*init, held in this
      // named local) and lr*grad are two independent products.
      const V state = hold(subMaterialized(prev, mul(c[0], g)));
      // up = prevState + momentumT*state: prevState reused, momentumT*state
      // freshly computed -- ALSO two independent products.
      return {addMaterialized(prev, mul(c[2], state)), state};
    }
    case K::ADA_GRAD: {
      const V state = hold(add(in[1], mul(g, g)));
      return {div(mul(c[0], g), add(sqrt(state), c[1])), state};
    }
    case K::RMS_PROP: {
      // st = init*decay + grad*grad*(1-decay): two independent products.
      const V state = hold(addMaterialized(mul(in[1], c[1]), mul(mul(g, g), c[2])));
      return {div(mul(c[0], g), add(sqrt(state), c[3])), state};
    }
    case K::ADA_DELTA: {
      // msg = rho*initMsg + grad*grad*rhoT: two independent products.
      const V msg = hold(addMaterialized(mul(c[0], in[1]), mul(mul(g, g), c[1])));
      const V update = hold(mul(g, div(sqrt(add(in[2], c[2])), sqrt(add(msg, c[2])))));
      // msdx = rho*initMsdx + update*update*rhoT: two independent products.
      const V msdx = hold(addMaterialized(mul(c[0], in[2]), mul(mul(update, update), c[1])));
      return {update, msg, msdx};
    }
    case K::ADAM:
    case K::ADABELIEF:
    case K::ADA_MAX:
    case K::AMS_GRAD: {
      // m = beta1*initM + grad*mbeta1: two independent products, shared by
      // all four kinds in this group.
      const V m = hold(addMaterialized(mul(c[0], in[2]), mul(g, c[1])));
      V u;
      if (kind == K::ADA_MAX)
        // max(beta2*initU, |grad|) + 1e-32: maxOf is a SELECT, not a product
        // -- not a two-product sum, native contraction policy unchanged.
        u = hold(addLiteral(maxOf(mul(c[2], in[1]), abs(g)), 1e-32));
      else if (kind == K::ADABELIEF) {
        const V belief = sub(g, m);
        // Inner sum beta2*initU + belief*belief*mbeta2 is two independent
        // products; the outer "+ epsilon" is not (epsilon is not a product)
        // so it keeps the plain add.
        u = hold(add(addMaterialized(mul(c[2], in[1]), mul(mul(belief, belief), c[3])), c[5]));
      } else
        // u = beta2*initU + grad*grad*mbeta2 (ADAM, AMS_GRAD): two
        // independent products.
        u = hold(addMaterialized(mul(c[2], in[1]), mul(mul(g, g), c[3])));
      if (kind == K::ADA_MAX) return {div(mul(m, c[3]), u), u, m};
      if (kind == K::AMS_GRAD) {
        const V h = hold(maxOf(in[3], u));
        return {div(mul(c[4], m), add(sqrt(h), c[5])), u, m, h};
      }
      return {div(mul(m, c[4]), add(sqrt(u), c[5])), u, m};
    }
    case K::NADAM: {
      const V scaledGrad = hold(mul(g, c[2]));
      // m = beta1*initM + scaledGrad: two independent products (scaledGrad
      // reused below).
      const V m = hold(addMaterialized(mul(c[1], in[2]), scaledGrad));
      // v = beta2*initV + grad*grad*mbeta2: two independent products.
      const V v = hold(addMaterialized(mul(c[3], in[1]), mul(mul(g, g), c[4])));
      // Inner numerator m*beta1 + scaledGrad: two independent products
      // (scaledGrad reused a second time).
      return {div(mul(c[0], div(addMaterialized(mul(m, c[1]), scaledGrad), c[5])),
                  add(sqrt(v), c[6])), v, m};
    }
    default: THROW_EXCEPTION("optimizer updater: unknown transition");
  }
}

// Device-independent conversion and arithmetic program. A lane supplies scalar
// tokens in their requested type, not native-T arithmetic compositions. In
// particular, storage rounding and the native double-literal steps belong here.
// ReadHyper returns the tensor's own storage value, never a host readback.
template <typename V, typename Primitives, typename ReadHyper, typename HyperType>
struct OptimizerUpdaterValues {
  Primitives& tokens;
  ReadHyper& readHyper;
  HyperType& hyperType;
  DataType storage;
  DataType compute;
  int iterationNumber;

  V cast(V x, DataType from, DataType to) const { return tokens.cast(x, from, to); }
  V literal(DataType type, double value) const { return tokens.literal(type, value); }
  V hold(V x) const { return cast(cast(x, compute, storage), storage, compute); }
  bool wide() const { return storage != DataType::DOUBLE; }
  V constant(double value) const { return cast(literal(storage, value), storage, compute); }
  V hyper(int i) const {
    return cast(cast(readHyper(i), hyperType(i), storage), storage, compute);
  }
  V iteration() const { return constant(static_cast<double>(iterationNumber)); }
  V add(V x, V y) const { return hold(tokens.add(x, y)); }
  V sub(V x, V y) const { return hold(tokens.sub(x, y)); }
  // A two-product sum/difference needs the SAME explicit, non-contracting
  // rounding boundary native now states via sd::math::sd_add_materialized
  // (math/MaterializedArithmetic.h) at every matching call site in
  // ops/declarable/helpers/{cpu,cuda}/updater*.{cpp,cu}: which of the two
  // products a lane's own compiler would otherwise fuse into an FMA is a
  // DAG/use-count choice, never a native-stated contract. Only
  // addMaterialized is a per-lane primitive (tokens.addMaterialized);
  // subMaterialized composes it with the lane's own negate, the identical
  // convention cross.cu/cross.h already use (x - y*z is
  // sd_add_materialized(x, -(y*z))).
  V addMaterialized(V x, V y) const { return hold(tokens.addMaterialized(x, y)); }
  V subMaterialized(V x, V y) const { return hold(tokens.addMaterialized(x, tokens.negate(y))); }
  V mul(V x, V y) const { return hold(tokens.mul(x, y)); }
  V div(V x, V y) const { return hold(tokens.div(x, y)); }
  V sqrt(V x) const { return hold(tokens.sqrt(x)); }
  V pow(V x, V y) const { return hold(tokens.pow(x, y)); }
  V abs(V x) const { return tokens.abs(x); }
  V negate(V x) const { return tokens.negate(x); }
  V greater(V x, V y) const { return tokens.greater(x, y); }
  V select(V condition, V x, V y) const { return tokens.select(condition, x, y); }
  V any(V x, V y) const { return tokens.any(x, y); }
  V isZero(V x) const { return tokens.equal(x, literal(compute, 0.0)); }
  V isNan(V x) const { return tokens.unordered(x, x); }
  V isInf(V x) const {
    return tokens.equal(abs(x), literal(compute, std::numeric_limits<double>::infinity()));
  }
  V addLiteral(V x, double value) const {
    if (!wide()) return add(x, literal(compute, value));
    V sum = tokens.add(cast(x, compute, DataType::DOUBLE), literal(DataType::DOUBLE, value));
    return cast(cast(sum, DataType::DOUBLE, storage), storage, compute);
  }
  V literalMinus(double value, V x) const {
    if (!wide()) return sub(literal(compute, value), x);
    return tokens.sub(literal(DataType::DOUBLE, value), cast(x, compute, DataType::DOUBLE));
  }
  V narrow(V x) const { return wide() ? cast(cast(x, DataType::DOUBLE, storage), storage, compute) : x; }
  V divideWide(V x, V divisor) const {
    if (!wide()) return div(x, divisor);
    V q = tokens.div(cast(x, compute, DataType::DOUBLE), divisor);
    return cast(cast(q, DataType::DOUBLE, storage), storage, compute);
  }
};

// All roles share logical C-order coordinates, irrespective of their storage
// order. Native INDEX2COORDS/COORDS2INDEX uses this same coordinate for every
// role. Choosing a different traversal for each operand corrupts mixed C/F
// state (the former CPU consumer did that).
template <typename I, typename Primitives>
inline std::vector<I> optimizerUpdaterCoordinates(Primitives& tokens, I linear,
    const std::vector<LongType>& shape) {
  std::vector<I> coordinates(shape.size());
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
    const I extent = tokens.indexConstant(shape[static_cast<size_t>(d)]);
    coordinates[static_cast<size_t>(d)] = tokens.indexRem(linear, extent);
    linear = tokens.indexDiv(linear, extent);
  }
  return coordinates;
}

// Project the shared coordinate through one role's strides. base is only a
// storage-ABI pointer adjustment (CPU raw memrefs' negative-stride origin),
// never a second NDArray view offset.
template <typename I, typename Primitives>
inline I optimizerUpdaterOffset(Primitives& tokens, const std::vector<I>& coordinates,
    const std::vector<LongType>& strides, LongType base = 0) {
  if (coordinates.size() != strides.size())
    THROW_EXCEPTION("optimizer updater program: coordinate/stride rank mismatch");
  I offset = tokens.indexConstant(base);
  for (size_t d = 0; d < coordinates.size(); ++d)
    offset = tokens.indexAdd(offset, tokens.indexMul(coordinates[d], tokens.indexConstant(strides[d])));
  return offset;
}

// One per-position state-update program for all ten rows. This owns the role
// reads, coefficient convention, conversions, transition and stores. Reading
// every role before writing any role is part of the program, not a lane recipe:
// role-matched aliases observe the original state even when output 0 aliases g.
// The callbacks are the storage ABI (READ/STORE and scalar coefficient words);
// the caller supplies only this position's device schedule and primitive tokens.
template <typename V, typename Primitives, typename ReadRole, typename ReadHyper,
          typename HyperType, typename ReadCoefficient, typename WriteRole>
inline void emitOptimizerUpdaterProgram(OptimizerUpdaterKind kind, DataType storage,
    const std::vector<LongType>& shape, V linear,
    bool tensorHyperparameters, int iterationNumber, Primitives& tokens,
    ReadRole readRole, ReadHyper readHyper, HyperType hyperType,
    ReadCoefficient readCoefficient, WriteRole writeRole) {
  const auto contract = describeOptimizerUpdater(kind);
  if (!contract.ok() || !optimizerUpdaterStorageType(storage))
    THROW_EXCEPTION("optimizer updater program: invalid bound contract");
  const DataType compute = optimizerUpdaterComputeType(storage);
  OptimizerUpdaterValues<V, Primitives, ReadHyper, HyperType> lane{
      tokens, readHyper, hyperType, storage, compute, iterationNumber};
  const auto coordinates = optimizerUpdaterCoordinates(tokens, linear, shape);
  std::vector<V> in;
  in.reserve(static_cast<size_t>(contract.operands));
  for (int role = 0; role < contract.operands; ++role)
    in.push_back(lane.cast(readRole(role, coordinates), storage, compute));
  std::vector<V> coefficients;
  if (tensorHyperparameters) {
    if (!emitOptimizerUpdaterCoefficients<V>(kind, lane, coefficients))
      THROW_EXCEPTION("optimizer updater program: coefficient contract rejected the bound kind");
  } else {
    coefficients.reserve(static_cast<size_t>(contract.coefficients));
    for (int c = 0; c < contract.coefficients; ++c) coefficients.push_back(readCoefficient(c));
  }
  const auto values = emitOptimizerUpdater<V>(kind, in, coefficients,
      [&](V x, V y) { return lane.add(x, y); }, [&](V x, V y) { return lane.sub(x, y); },
      [&](V x, V y) { return lane.mul(x, y); }, [&](V x, V y) { return lane.div(x, y); },
      [&](V x) { return lane.sqrt(x); }, [&](V x) { return lane.abs(x); },
      [&](V x, V y) { return lane.greater(x, y); },
      [&](V p, V x, V y) { return lane.select(p, x, y); },
      [&](V x, double value) { return lane.addLiteral(x, value); }, [](V x) { return x; },
      [&](V x, V y) { return lane.addMaterialized(x, y); }, [&](V x, V y) { return lane.subMaterialized(x, y); });
  for (int role = 0; role < contract.operands; ++role)
    writeRole(role, lane.cast(values[static_cast<size_t>(role)], compute, storage), coordinates);
}

} }
#endif
