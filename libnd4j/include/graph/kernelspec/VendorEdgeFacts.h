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

#ifndef LIBND4J_KERNELSPEC_VENDOREDGEFACTS_H
#define LIBND4J_KERNELSPEC_VENDOREDGEFACTS_H

#include <array/DataType.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

// What a vendor primitive computes differently from native, declared on the mapping that names the call.
//
// The vendor-op ruling (2026-11-28; coordinator rulings 8cdd2974, item C): every vendor op runs as the vendor op,
// and the fix-up that recomputed natively after the call is deleted. Where the vendor's result falls outside what
// the row's ULP figure and the value-class rule accept, the mapping declares that difference here. There is one fact
// per band of the value it reads (its operand, below), each with a kind, a figure and its source. vendorEdgeAccepts below is the
// ONE definition of what each kind accepts:
//   - the catalog prints every fact on a COVERAGE_DELEGATION_EDGE line (KernelSpecConsistency.cpp);
//   - the native helper sweep applies the facts (ReferenceLaneHarness.cpp's compareHelperToNative);
//   - platform-tests' VendorEdgeContract mirrors it line for line.
// A fact is a statement about the vendor, never a permission to be wrong elsewhere. Outside its band every element
// is held to the comparator's own rule, and a call whose operands do not index one-to-one with its output takes no
// INPUT0 fact at all.
//
// A fact reads one output element through the value x its `operand` names (VendorEdgeOperand):
//   - INPUT0: the call's leading operand at the element's own index (the elementwise input, or a gradient row's
//     forward input). A fact with `gradient` set also reads the incoming gradient g (operand 1, same index).
//   - NATIVE_OUTPUT: native's own result for the element. This is how a fact describes an activation the vendor
//     applies to a value the call holds no operand for: a matmul region's unfused activation runs over the matmul's
//     output, and native's result is where native's activation put that value.
//   - ROW_MAX: the FLOAT32 maximum of the element's reduction line as the vendor folds it (an attention row's
//     scale * q . k over its admitted keys). Only a comparator that folds the line can supply it, so the native
//     helper sweep skips such a fact.
//   - INPUT1: the call's second operand at the element's index under right-aligned broadcasting (a unit extent
//     repeats): prelu's alpha. A call whose second operand does not broadcast to the output takes no INPUT1 fact.
//   - PRE_ACTIVATION: the value an activation the vendor applies unfused read for the element (a matmul region's own
//     result before its activation). Native's result is past the activation and the call holds no operand for it, so
//     a NATIVE_OUTPUT band cannot always tell the edge apart: relu6 over a NaN element is native's high bound 6, the
//     same output as a finite element clamped there. Only a comparator that holds the pre-activation value can
//     supply it, so the native helper sweep skips such a fact.
// The band holds float(x): the vendors these facts describe compute in FLOAT32 whatever the storage.
//
// A band endpoint or the figure may name a parameter of the call instead of a value (VendorEdgeParam): one mapping
// serves every bound pair and every alpha, so a fact at the call's own clamp bound (clamp_bp's endpoint tie) or with
// the call's own alpha (lrelu_bp's x = 0) cannot state it as a number. The resolved call fixes the parameters
// (vendorEdgeResolve, from VendorEdgeCallParams), and an unresolved fact accepts nothing, so a call that does not
// carry the parameter is held to the comparator's own rule.
//
// A fact with `storage` set holds only for an output stored as that type (what one storage's vendor path does, such
// as a 16-bit store); DataType::ANY holds for every storage. A family therefore declares one fact list on the mapping
// of every storage it registers, and each fact selects its own storage.

namespace sd {
namespace kernelspec {

enum class VendorEdgeKind : uint8_t {
  // x is NaN: the vendor does not carry it through (a clamp, a max/min pick or an argument saturation picks a number),
  // so its result for a NaN operand is the vendor's own and is not compared. The band is not read.
  NAN_NOT_PROPAGATED = 0,
  // x in the band: where native returns a signed zero, the vendor may return the other one.
  SIGNED_ZERO = 1,
  // x in the band: the vendor returns a zero of either sign where native's finite result has magnitude <= figure
  // (an exp built in the exponent field reaches 0 above native's own argument clamp).
  FLUSH_TO_ZERO = 2,
  // x in the band: |vendor - native| <= figure * 2^-23 * max(1, |x|) (times |g| for a gradient fact), plus one ULP of
  // the output dtype at native's value (a narrow output's storage round). The vendor computes in FLOAT32, so the
  // figure is in FLOAT32 units whatever the storage. This is the absolute error a cancellation leaves. Both results
  // are finite.
  ABSOLUTE = 3,
  // x in the band: both results have one sign and a magnitude >= figure: native's finite cap on one side, an
  // infinity or a larger finite value on the other.
  OVERFLOW_CAP = 4,
  // x in the band (an endpoint of a gradient's support, `gradient` set): the vendor returns a zero or g * figure (the
  // interior derivative), whichever side of the endpoint it counts x on.
  BOUNDARY_PICK = 5,
  // x in the band: the vendor applies a scalar parameter at FLOAT32 where native first rounds it to the storage type.
  // Accepted: |vendor - native| <= figure * unit(dtype) * |native|, plus one ULP of the output dtype. Both finite.
  PARAMETER_ROUNDING = 6,
  // x in the band, `gradient` set, g not finite: the vendor's derivative factor (a zero, or a value that cancelled to
  // zero) times an infinite or NaN gradient is not native's, so the result is the vendor's own and is not compared.
  NONFINITE_GRADIENT = 7,
  // The element's reduction line has a non-finite maximum x (operand ROW_MAX): the vendor's softmax over the line
  // evaluates exp(+inf - +inf) = NaN where native takes the limiting one-hot weight, so the result is the vendor's
  // own and is not compared. The band is not read.
  NONFINITE_ROW_MAX = 8,
  // x is NaN (INPUT0, a NATIVE_OUTPUT a clamp passed NaN through, or the PRE_ACTIVATION a clamp read): the vendor's
  // clamp returns its bound, the
  // figure (CLAMP_LOW or CLAMP_HIGH of the call: oneDNN's clip is min(max(x, lo), hi), and max(NaN, lo) is lo),
  // within one ULP of the output dtype. The band is not read.
  CLAMP_NAN_PICK = 9,
  // x (a parameter operand, INPUT1) is not finite: the vendor multiplies it by a zero native never forms (prelu's
  // alpha * min(0, x) at x >= 0 is NaN for an infinite alpha), so the result is the vendor's own and is not compared.
  // The band is not read.
  NONFINITE_OPERAND = 10,
  // x in the band (INPUT0, or the PRE_ACTIVATION an unfused activation read): the vendor's result is m times a factor
  // its exp flushed to zero (an exp built in the exponent field reaches 0 above native's own argument clamp), m the
  // incoming gradient g for a gradient fact and x otherwise, where native's factor is a positive number. So the vendor
  // returns a zero of either sign where native's finite result has magnitude <= figure * max(1, |x|) (times |g| for a
  // gradient fact, g finite: the figure bounds native's factor), and, for a forward fact at an infinite x, NaN where
  // native's product is that infinity.
  FLUSHED_FACTOR = 11,
};

inline constexpr int kVendorEdgeKindCount = 12;

inline const char* vendorEdgeKindName(VendorEdgeKind kind) {
  switch (kind) {
    case VendorEdgeKind::NAN_NOT_PROPAGATED:
      return "NAN_NOT_PROPAGATED";
    case VendorEdgeKind::SIGNED_ZERO:
      return "SIGNED_ZERO";
    case VendorEdgeKind::FLUSH_TO_ZERO:
      return "FLUSH_TO_ZERO";
    case VendorEdgeKind::ABSOLUTE:
      return "ABSOLUTE";
    case VendorEdgeKind::OVERFLOW_CAP:
      return "OVERFLOW_CAP";
    case VendorEdgeKind::BOUNDARY_PICK:
      return "BOUNDARY_PICK";
    case VendorEdgeKind::PARAMETER_ROUNDING:
      return "PARAMETER_ROUNDING";
    case VendorEdgeKind::NONFINITE_GRADIENT:
      return "NONFINITE_GRADIENT";
    case VendorEdgeKind::NONFINITE_ROW_MAX:
      return "NONFINITE_ROW_MAX";
    case VendorEdgeKind::CLAMP_NAN_PICK:
      return "CLAMP_NAN_PICK";
    case VendorEdgeKind::NONFINITE_OPERAND:
      return "NONFINITE_OPERAND";
    case VendorEdgeKind::FLUSHED_FACTOR:
      return "FLUSHED_FACTOR";
  }
  return "UNKNOWN";
}

// The value a fact reads as x (the header comment above).
enum class VendorEdgeOperand : uint8_t {
  INPUT0 = 0,
  NATIVE_OUTPUT = 1,
  ROW_MAX = 2,
  INPUT1 = 3,
  PRE_ACTIVATION = 4,
};

inline constexpr int kVendorEdgeOperandCount = 5;

inline const char* vendorEdgeOperandName(VendorEdgeOperand operand) {
  switch (operand) {
    case VendorEdgeOperand::INPUT0:
      return "INPUT0";
    case VendorEdgeOperand::NATIVE_OUTPUT:
      return "NATIVE_OUTPUT";
    case VendorEdgeOperand::ROW_MAX:
      return "ROW_MAX";
    case VendorEdgeOperand::INPUT1:
      return "INPUT1";
    case VendorEdgeOperand::PRE_ACTIVATION:
      return "PRE_ACTIVATION";
  }
  return "UNKNOWN";
}

// What a band endpoint or the figure holds (the header comment above): its own value, or a parameter of the call.
enum class VendorEdgeParam : uint8_t {
  VALUE = 0,
  // The call's clamp bounds, rounded to the call's storage type as native compares them.
  CLAMP_LOW = 1,
  CLAMP_HIGH = 2,
  // The call's activation alpha (the leaky slope), at FLOAT32 as the vendor applies it.
  ACTIVATION_ALPHA = 3,
};

inline constexpr int kVendorEdgeParamCount = 4;

inline const char* vendorEdgeParamName(VendorEdgeParam param) {
  switch (param) {
    case VendorEdgeParam::VALUE:
      return "VALUE";
    case VendorEdgeParam::CLAMP_LOW:
      return "CLAMP_LOW";
    case VendorEdgeParam::CLAMP_HIGH:
      return "CLAMP_HIGH";
    case VendorEdgeParam::ACTIVATION_ALPHA:
      return "ACTIVATION_ALPHA";
  }
  return "UNKNOWN";
}

// One declared vendor edge.
struct VendorEdgeFact {
  VendorEdgeKind kind = VendorEdgeKind::SIGNED_ZERO;
  // The value the fact reads as x.
  VendorEdgeOperand operand = VendorEdgeOperand::INPUT0;
  // The output storage the fact holds for; DataType::ANY: every storage.
  DataType storage = DataType::ANY;
  // The band of float(x) the fact covers. NaN is never inside a band.
  double bandLo = -std::numeric_limits<double>::infinity();
  double bandHi = std::numeric_limits<double>::infinity();
  bool loInclusive = true;
  bool hiInclusive = true;
  // The fact also reads the incoming gradient g (operand 1).
  bool gradient = false;
  // The kind's own figure (see VendorEdgeKind). 0.0 where the kind reads none.
  double figure = 0.0;
  // Where the fact comes from: the vendor source and its derivation or measurement, one token without spaces.
  const char* source = "";
  // A call parameter each band endpoint or the figure holds instead of its own value (VALUE: the value above). A
  // parameter field leaves its value at the default (bandLo -inf, bandHi +inf, figure 0) until vendorEdgeResolve
  // writes the call's.
  VendorEdgeParam bandLoParam = VendorEdgeParam::VALUE;
  VendorEdgeParam bandHiParam = VendorEdgeParam::VALUE;
  VendorEdgeParam figureParam = VendorEdgeParam::VALUE;
};

// A fact over the whole line, every other field defaulted.
inline VendorEdgeFact vendorEdge(VendorEdgeKind kind, const char* source) {
  VendorEdgeFact fact;
  fact.kind = kind;
  fact.source = source;
  return fact;
}

// A fact over the band [lo, hi] (inclusive flags as given).
inline VendorEdgeFact vendorEdge(VendorEdgeKind kind, double lo, bool loInclusive, double hi, bool hiInclusive,
                                 double figure, bool gradient, const char* source) {
  VendorEdgeFact fact;
  fact.kind = kind;
  fact.bandLo = lo;
  fact.loInclusive = loInclusive;
  fact.bandHi = hi;
  fact.hiInclusive = hiInclusive;
  fact.figure = figure;
  fact.gradient = gradient;
  fact.source = source;
  return fact;
}

// `fact` reading `operand` as x instead of input 0.
inline VendorEdgeFact vendorEdgeOn(VendorEdgeOperand operand, VendorEdgeFact fact) {
  fact.operand = operand;
  return fact;
}

// `fact` holding only for an output stored as `storage`.
inline VendorEdgeFact vendorEdgeFor(DataType storage, VendorEdgeFact fact) {
  fact.storage = storage;
  return fact;
}

// `fact` over the band from the call's `lo` to the call's `hi` (VALUE keeps that endpoint's own value).
inline VendorEdgeFact vendorEdgeBetween(VendorEdgeParam lo, VendorEdgeParam hi, VendorEdgeFact fact) {
  fact.bandLoParam = lo;
  fact.bandHiParam = hi;
  return fact;
}

// `fact` with the call's `param` as its figure.
inline VendorEdgeFact vendorEdgeFigureFrom(VendorEdgeParam param, VendorEdgeFact fact) {
  fact.figureParam = param;
  return fact;
}

// Whether `fact` still names a parameter (vendorEdgeResolve has not fixed it).
inline bool vendorEdgeUnresolved(const VendorEdgeFact& fact) {
  return fact.bandLoParam != VendorEdgeParam::VALUE || fact.bandHiParam != VendorEdgeParam::VALUE ||
         fact.figureParam != VendorEdgeParam::VALUE;
}

// The parameters of one resolved call a fact may name. NaN: the call carries no such parameter.
struct VendorEdgeCallParams {
  double clampLow = std::numeric_limits<double>::quiet_NaN();
  double clampHigh = std::numeric_limits<double>::quiet_NaN();
  double activationAlpha = std::numeric_limits<double>::quiet_NaN();

  double value(VendorEdgeParam param) const {
    switch (param) {
      case VendorEdgeParam::CLAMP_LOW:
        return clampLow;
      case VendorEdgeParam::CLAMP_HIGH:
        return clampHigh;
      case VendorEdgeParam::ACTIVATION_ALPHA:
        return activationAlpha;
      case VendorEdgeParam::VALUE:
        break;
    }
    return std::numeric_limits<double>::quiet_NaN();
  }
};

// `fact` with every parameter it names replaced by the call's value, into `resolved`. False when the call carries a
// parameter the fact names (NaN), or the resolved band is empty: the fact does not hold for the call, and a
// comparator applies no such fact.
inline bool vendorEdgeResolve(const VendorEdgeFact& fact, const VendorEdgeCallParams& params,
                              VendorEdgeFact& resolved) {
  resolved = fact;
  if (fact.bandLoParam != VendorEdgeParam::VALUE) {
    resolved.bandLo = params.value(fact.bandLoParam);
    resolved.bandLoParam = VendorEdgeParam::VALUE;
  }
  if (fact.bandHiParam != VendorEdgeParam::VALUE) {
    resolved.bandHi = params.value(fact.bandHiParam);
    resolved.bandHiParam = VendorEdgeParam::VALUE;
  }
  if (fact.figureParam != VendorEdgeParam::VALUE) {
    resolved.figure = params.value(fact.figureParam);
    resolved.figureParam = VendorEdgeParam::VALUE;
  }
  if (std::isnan(resolved.bandLo) || std::isnan(resolved.bandHi) || std::isnan(resolved.figure)) return false;
  return resolved.bandLo <= resolved.bandHi;
}

// The output dtype's ULP at magnitude 1 (its machine epsilon). 0.0 for a dtype no fact is stated for.
inline double vendorEdgeUnit(DataType type) {
  switch (type) {
    case DataType::DOUBLE:
      return std::ldexp(1.0, -52);
    case DataType::FLOAT32:
      return std::ldexp(1.0, -23);
    case DataType::HALF:
      return std::ldexp(1.0, -10);
    case DataType::BFLOAT16:
      return std::ldexp(1.0, -7);
    default:
      return 0.0;
  }
}

// One ULP of `type` at `value`: 0.0 at zero, at a non-finite value, and for a dtype without a unit.
inline double vendorEdgeUlpAt(DataType type, double value) {
  const double unit = vendorEdgeUnit(type);
  if (unit == 0.0 || value == 0.0 || !std::isfinite(value)) return 0.0;
  return unit * std::ldexp(1.0, std::ilogb(value));
}

// Whether float(x) lies in the fact's band.
inline bool vendorEdgeBandHolds(const VendorEdgeFact& fact, double x) {
  if (std::isnan(x)) return false;
  const double f = static_cast<double>(static_cast<float>(x));
  const bool aboveLo = fact.loInclusive ? f >= fact.bandLo : f > fact.bandLo;
  const bool belowHi = fact.hiInclusive ? f <= fact.bandHi : f < fact.bandHi;
  return aboveLo && belowHi;
}

// Whether `fact` accepts the element pair (native, vendor) of an output stored as `type`, at the value x its operand
// names and, for a gradient fact, incoming gradient g (NaN when the call has none, which no gradient fact accepts).
// A fact that still names a call parameter accepts nothing (vendorEdgeResolve first).
inline bool vendorEdgeAccepts(const VendorEdgeFact& fact, DataType type, double x, double g, double native,
                              double vendor) {
  if (vendorEdgeUnresolved(fact)) return false;
  if (fact.storage != DataType::ANY && fact.storage != type) return false;
  if (fact.kind == VendorEdgeKind::NAN_NOT_PROPAGATED) return std::isnan(x);
  if (fact.kind == VendorEdgeKind::NONFINITE_ROW_MAX || fact.kind == VendorEdgeKind::NONFINITE_OPERAND)
    return !std::isfinite(x);
  if (fact.kind == VendorEdgeKind::CLAMP_NAN_PICK)
    return std::isnan(x) && !std::isnan(vendor) &&
           (vendor == fact.figure || std::fabs(vendor - fact.figure) <= vendorEdgeUlpAt(type, fact.figure));
  if (!vendorEdgeBandHolds(fact, x)) return false;
  switch (fact.kind) {
    case VendorEdgeKind::SIGNED_ZERO:
      return native == 0.0 && vendor == 0.0;
    case VendorEdgeKind::FLUSH_TO_ZERO:
      return vendor == 0.0 && std::isfinite(native) && std::fabs(native) <= fact.figure;
    case VendorEdgeKind::ABSOLUTE: {
      if (!std::isfinite(native) || !std::isfinite(vendor)) return false;
      double scale = std::max(1.0, std::fabs(x));
      if (fact.gradient) {
        if (!std::isfinite(g)) return false;
        scale *= std::fabs(g);
      }
      return std::fabs(vendor - native) <= fact.figure * std::ldexp(1.0, -23) * scale + vendorEdgeUlpAt(type, native);
    }
    case VendorEdgeKind::OVERFLOW_CAP:
      return !std::isnan(native) && !std::isnan(vendor) && std::signbit(native) == std::signbit(vendor) &&
             std::fabs(native) >= fact.figure && std::fabs(vendor) >= fact.figure;
    case VendorEdgeKind::BOUNDARY_PICK: {
      if (!fact.gradient || !std::isfinite(g)) return false;
      if (vendor == 0.0) return true;
      const double interior = g * fact.figure;
      return std::fabs(vendor - interior) <= vendorEdgeUlpAt(type, interior);
    }
    case VendorEdgeKind::PARAMETER_ROUNDING:
      if (!std::isfinite(native) || !std::isfinite(vendor)) return false;
      return std::fabs(vendor - native) <=
             fact.figure * vendorEdgeUnit(type) * std::fabs(native) + vendorEdgeUlpAt(type, native);
    case VendorEdgeKind::NONFINITE_GRADIENT:
      return fact.gradient && !std::isfinite(g);
    case VendorEdgeKind::FLUSHED_FACTOR: {
      if (!fact.gradient && std::isinf(x)) return std::isnan(vendor) && std::isinf(native);
      if (vendor != 0.0 || !std::isfinite(native)) return false;
      double scale = std::max(1.0, std::fabs(x));
      if (fact.gradient) {
        if (!std::isfinite(g)) return false;
        scale *= std::fabs(g);
      }
      return std::fabs(native) <= fact.figure * scale;
    }
    case VendorEdgeKind::NAN_NOT_PROPAGATED:
    case VendorEdgeKind::NONFINITE_ROW_MAX:
    case VendorEdgeKind::CLAMP_NAN_PICK:
    case VendorEdgeKind::NONFINITE_OPERAND:
      return false;
  }
  return false;
}

// Why `fact` is not a well-formed declaration (empty when it is): the catalog's VENDOR_EDGE_MALFORMED issue.
inline std::string vendorEdgeFactDefect(const VendorEdgeFact& fact) {
  if (static_cast<int>(fact.kind) >= kVendorEdgeKindCount) return "an unknown kind";
  if (static_cast<int>(fact.operand) >= kVendorEdgeOperandCount) return "an unknown operand";
  // Operand 1 indexes with operand 0: only an INPUT0 fact has a gradient to read.
  if (fact.gradient && fact.operand != VendorEdgeOperand::INPUT0) return "a gradient fact that does not read INPUT0";
  // The row maximum is read only by the kind that states it, and that kind reads nothing else.
  if ((fact.kind == VendorEdgeKind::NONFINITE_ROW_MAX) != (fact.operand == VendorEdgeOperand::ROW_MAX))
    return "NONFINITE_ROW_MAX and the ROW_MAX operand go together";
  // A parameter operand's non-finite value is a fact about that operand alone, and it is the only fact INPUT1 is
  // read for: the second operand is otherwise the gradient a gradient fact reads.
  if ((fact.kind == VendorEdgeKind::NONFINITE_OPERAND) != (fact.operand == VendorEdgeOperand::INPUT1))
    return "NONFINITE_OPERAND and the INPUT1 operand go together";
  if (fact.kind == VendorEdgeKind::CLAMP_NAN_PICK && fact.operand != VendorEdgeOperand::INPUT0 &&
      fact.operand != VendorEdgeOperand::NATIVE_OUTPUT && fact.operand != VendorEdgeOperand::PRE_ACTIVATION)
    return "CLAMP_NAN_PICK reads INPUT0, NATIVE_OUTPUT or PRE_ACTIVATION";
  // The flushed factor multiplies the activation's own input: native's result past the activation is no such value.
  if (fact.kind == VendorEdgeKind::FLUSHED_FACTOR && fact.operand != VendorEdgeOperand::INPUT0 &&
      fact.operand != VendorEdgeOperand::PRE_ACTIVATION)
    return "FLUSHED_FACTOR reads INPUT0 or PRE_ACTIVATION";
  for (const VendorEdgeParam param : {fact.bandLoParam, fact.bandHiParam, fact.figureParam})
    if (static_cast<int>(param) >= kVendorEdgeParamCount) return "an unknown parameter";
  // A parameter endpoint or figure states no value of its own: vendorEdgeResolve writes the call's.
  if (fact.bandLoParam != VendorEdgeParam::VALUE && fact.bandLo != -std::numeric_limits<double>::infinity())
    return "a parameter band endpoint that states a value";
  if (fact.bandHiParam != VendorEdgeParam::VALUE && fact.bandHi != std::numeric_limits<double>::infinity())
    return "a parameter band endpoint that states a value";
  if (fact.figureParam != VendorEdgeParam::VALUE && fact.figure != 0.0) return "a parameter figure that states a value";
  const bool readsBand = fact.kind != VendorEdgeKind::NAN_NOT_PROPAGATED &&
                         fact.kind != VendorEdgeKind::NONFINITE_ROW_MAX &&
                         fact.kind != VendorEdgeKind::CLAMP_NAN_PICK && fact.kind != VendorEdgeKind::NONFINITE_OPERAND;
  if (!readsBand && (fact.bandLoParam != VendorEdgeParam::VALUE || fact.bandHiParam != VendorEdgeParam::VALUE))
    return "a band parameter on a kind that reads no band";
  // A parameter figure is an interior derivative (BOUNDARY_PICK: the call's alpha) or a picked bound
  // (CLAMP_NAN_PICK); every other kind's figure is a property of the vendor, never of the call.
  if (fact.figureParam != VendorEdgeParam::VALUE && fact.kind != VendorEdgeKind::BOUNDARY_PICK &&
      fact.kind != VendorEdgeKind::CLAMP_NAN_PICK)
    return "a parameter figure on a kind whose figure is the vendor's own";
  if (fact.kind == VendorEdgeKind::CLAMP_NAN_PICK && fact.figureParam != VendorEdgeParam::CLAMP_LOW &&
      fact.figureParam != VendorEdgeParam::CLAMP_HIGH)
    return "CLAMP_NAN_PICK picks the call's CLAMP_LOW or CLAMP_HIGH";
  const std::string source = fact.source == nullptr ? std::string() : std::string(fact.source);
  if (source.empty()) return "no source";
  if (source.find_first_of(" \t\n") != std::string::npos) return "a source with whitespace: '" + source + "'";
  if (std::isnan(fact.bandLo) || std::isnan(fact.bandHi) || fact.bandLo > fact.bandHi) return "an empty or NaN band";
  if (std::isnan(fact.figure) || fact.figure < 0.0) return "a negative or NaN figure";
  switch (fact.kind) {
    case VendorEdgeKind::FLUSH_TO_ZERO:
    case VendorEdgeKind::ABSOLUTE:
    case VendorEdgeKind::OVERFLOW_CAP:
    case VendorEdgeKind::PARAMETER_ROUNDING:
    case VendorEdgeKind::FLUSHED_FACTOR:
      if (!(fact.figure > 0.0) || std::isinf(fact.figure)) return "a kind that needs a positive finite figure";
      break;
    case VendorEdgeKind::BOUNDARY_PICK:
      if (!fact.gradient) return "BOUNDARY_PICK reads the gradient";
      if (!std::isfinite(fact.figure)) return "BOUNDARY_PICK needs a finite interior derivative";
      break;
    case VendorEdgeKind::NONFINITE_GRADIENT:
      if (!fact.gradient) return "NONFINITE_GRADIENT reads the gradient";
      break;
    default:
      break;
  }
  return std::string();
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_VENDOREDGEFACTS_H
