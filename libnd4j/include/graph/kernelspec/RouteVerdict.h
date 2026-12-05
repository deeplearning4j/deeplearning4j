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

#ifndef LIBND4J_KERNELSPEC_ROUTEVERDICT_H
#define LIBND4J_KERNELSPEC_ROUTEVERDICT_H

// ADR-0168 "Central dispatch graph", section 1. The typed outcome of asking
// whether one route can realize one dispatch cell. A leaf header: it names an
// ExprOp / TensorOp / REDUCE monoid / DeviceCapability by ordinal so it
// includes none of their headers, and every admission layer can include it.
//
// Contract:
//  - A producer fills `cause` (and `primitive` / `capability` / `token`) at
//    the point where it knows the fact. A consumer reads those fields and
//    never searches `text`.
//  - `text` is the rendered explanation for people: logs, exception messages,
//    report detail. It is never the input of another admission answer.
//  - A plain string converts to DECLINE / UNCLASSIFIED, and an empty one to
//    ADMIT, so a predicate that only has prose keeps compiling and is
//    labelled honestly instead of being guessed at.
//  - Context is added with within() / because() (or `prefix + verdict` /
//    `verdict + suffix`, the same two), which keep the typed fields.

#include <system/common.h>

#include <cstdint>
#include <string>
#include <utility>

namespace sd {
namespace kernelspec {

enum class RouteOutcome : uint8_t {
  ADMIT = 0,   // the route realizes the cell
  SUPPLY = 1,  // the lane runs the cell's own native op as a native slot region
  DECLINE = 2  // the route does not realize the cell
};

// Why a route was supplied or declined. Append before COUNT_ only: the name
// table below and every `switch` over this enumeration are checked against
// COUNT_ by the compiler, never by a hand-kept count.
enum class RouteCause : uint8_t {
  NONE = 0,  // ADMIT

  // ── SUPPLY: the registered lane tables hand the slot to the native kernel ──
  SUPPLY_PRIMITIVE,       // a supplied ExprOp / TensorOp / REDUCE monoid (`primitive` names it)
  SUPPLY_PRECISION,       // a compute precision or type the lane's primitives cannot run at
  SUPPLY_ORDERED_PICK,    // a pick the lane's vendor primitive does not bind exactly
  SUPPLY_CONVERSION,      // a WIDEN / NARROW the lane's own coverage does not admit
  SUPPLY_ASSOCIATION,     // an association-sensitive fold (`primitive` names the monoid)
  SUPPLY_WHOLE_CONTRACT,  // a whole-space lane cannot expand the contraction the dispatcher requires

  // ── DECLINE: one primitive of the lane's token tables ──
  PRIMITIVE_REJECTED,     // the table rejects the primitive outright
  PRIMITIVE_UNREACHABLE,  // a composed primitive reaches one the table rejects (`primitive` is the reached one)
  PRIMITIVE_NOT_WALKED,   // an unassigned primitive reached a walk that never visits it
  PRIMITIVE_COMPOSED,     // a composed primitive reached legality unexpanded
  PRIMITIVE_DEVICE,       // the device lacks a capability the primitive requires (`capability`)
  PRIMITIVE_ADMISSION,    // the primitive's own per-invocation predicate declined
  PRIMITIVE_DTYPE,        // the primitive's own predicate declined for the dtype it was asked for

  // ── DECLINE: type contracts ──
  DTYPE_DOMAIN,             // a declared REJECT / STORAGE_ONLY dtype-domain cell
  CENTRAL_COMPUTE_TYPE,     // the central program bound a compute type no arithmetic runs in
  LANE_COMPUTE_TYPE,        // the lane's own compute-width gate
  LANE_TABLE_WIDEN,         // a WIDEN the lane's coverage does not admit (and does not supply)
  LANE_TABLE_NARROW,        // a NARROW the lane's coverage does not admit (and does not supply)
  LANE_ROUNDING_HELD_WIDE,  // an output rounding the lane would hold wide

  // ── DECLINE: program and region ──
  NO_PROGRAM,         // the row has no central primitive program
  CARRIED_REGION,     // a carried region the lane does not host (`token` is its kind)
  PROGRAM_TEMPLATE,   // a program-level admission (reduce / norm / contract / convolution / ...) declined
  CONVOLUTION_DTYPE,  // a convolution schedule's dtype requirement
  MAPPING,            // no registered API mapping resolves the region

  // ── DECLINE: probes ──
  EMISSION_DEFECT,  // admission answered legal and the lane's real emission then failed
  PROBE_MISSING,    // no probe binding exists for the cell (`token` names it)
  PROBE_INVALID,    // the probe binding is malformed (`token` names it)

  // ── DECLINE: device and vendor ──
  DEVICE_LIMIT,   // the device cannot hold or compute a type (`capability`)
  LIBRARY_LIMIT,  // a named vendor-library constraint (`token`)
  WORKING_SET,    // the cell's working set exceeds the device's

  // ── DECLINE: policy ──
  ROUTING_POLICY,       // an ADR-0167 rule excludes the route (`token` is the rule text)
  NUMERICS_PERMISSION,  // the route needs a numerics permission that is not granted
  PROFITABILITY,        // the route is legal and below a declared profitability floor
  COMPILE_SCOPE,        // the route is legal and outside the backend's compile scope

  // Prose no typed producer has claimed yet. A worklist, never a category.
  UNCLASSIFIED,

  COUNT_
};

inline constexpr int kRouteCauseCount = static_cast<int>(RouteCause::COUNT_);

inline const char* routeOutcomeName(RouteOutcome outcome) {
  switch (outcome) {
    case RouteOutcome::ADMIT: return "ADMIT";
    case RouteOutcome::SUPPLY: return "SUPPLY";
    case RouteOutcome::DECLINE: return "DECLINE";
  }
  THROW_EXCEPTION("RouteVerdict: unknown RouteOutcome");
  return "";
}

inline const char* routeCauseName(RouteCause cause) {
  switch (cause) {
    case RouteCause::NONE: return "NONE";
    case RouteCause::SUPPLY_PRIMITIVE: return "SUPPLY_PRIMITIVE";
    case RouteCause::SUPPLY_PRECISION: return "SUPPLY_PRECISION";
    case RouteCause::SUPPLY_ORDERED_PICK: return "SUPPLY_ORDERED_PICK";
    case RouteCause::SUPPLY_CONVERSION: return "SUPPLY_CONVERSION";
    case RouteCause::SUPPLY_ASSOCIATION: return "SUPPLY_ASSOCIATION";
    case RouteCause::SUPPLY_WHOLE_CONTRACT: return "SUPPLY_WHOLE_CONTRACT";
    case RouteCause::PRIMITIVE_REJECTED: return "PRIMITIVE_REJECTED";
    case RouteCause::PRIMITIVE_UNREACHABLE: return "PRIMITIVE_UNREACHABLE";
    case RouteCause::PRIMITIVE_NOT_WALKED: return "PRIMITIVE_NOT_WALKED";
    case RouteCause::PRIMITIVE_COMPOSED: return "PRIMITIVE_COMPOSED";
    case RouteCause::PRIMITIVE_DEVICE: return "PRIMITIVE_DEVICE";
    case RouteCause::PRIMITIVE_ADMISSION: return "PRIMITIVE_ADMISSION";
    case RouteCause::PRIMITIVE_DTYPE: return "PRIMITIVE_DTYPE";
    case RouteCause::DTYPE_DOMAIN: return "DTYPE_DOMAIN";
    case RouteCause::CENTRAL_COMPUTE_TYPE: return "CENTRAL_COMPUTE_TYPE";
    case RouteCause::LANE_COMPUTE_TYPE: return "LANE_COMPUTE_TYPE";
    case RouteCause::LANE_TABLE_WIDEN: return "LANE_TABLE_WIDEN";
    case RouteCause::LANE_TABLE_NARROW: return "LANE_TABLE_NARROW";
    case RouteCause::LANE_ROUNDING_HELD_WIDE: return "LANE_ROUNDING_HELD_WIDE";
    case RouteCause::NO_PROGRAM: return "NO_PROGRAM";
    case RouteCause::CARRIED_REGION: return "CARRIED_REGION";
    case RouteCause::PROGRAM_TEMPLATE: return "PROGRAM_TEMPLATE";
    case RouteCause::CONVOLUTION_DTYPE: return "CONVOLUTION_DTYPE";
    case RouteCause::MAPPING: return "MAPPING";
    case RouteCause::EMISSION_DEFECT: return "EMISSION_DEFECT";
    case RouteCause::PROBE_MISSING: return "PROBE_MISSING";
    case RouteCause::PROBE_INVALID: return "PROBE_INVALID";
    case RouteCause::DEVICE_LIMIT: return "DEVICE_LIMIT";
    case RouteCause::LIBRARY_LIMIT: return "LIBRARY_LIMIT";
    case RouteCause::WORKING_SET: return "WORKING_SET";
    case RouteCause::ROUTING_POLICY: return "ROUTING_POLICY";
    case RouteCause::NUMERICS_PERMISSION: return "NUMERICS_PERMISSION";
    case RouteCause::PROFITABILITY: return "PROFITABILITY";
    case RouteCause::COMPILE_SCOPE: return "COMPILE_SCOPE";
    case RouteCause::UNCLASSIFIED: return "UNCLASSIFIED";
    case RouteCause::COUNT_: break;
  }
  THROW_EXCEPTION("RouteVerdict: unknown RouteCause");
  return "";
}

// True for the causes a SUPPLY outcome carries; every other cause except NONE
// belongs to DECLINE.
inline constexpr bool routeCauseIsSupply(RouteCause cause) {
  return cause == RouteCause::SUPPLY_PRIMITIVE || cause == RouteCause::SUPPLY_PRECISION ||
         cause == RouteCause::SUPPLY_ORDERED_PICK || cause == RouteCause::SUPPLY_CONVERSION ||
         cause == RouteCause::SUPPLY_ASSOCIATION || cause == RouteCause::SUPPLY_WHOLE_CONTRACT;
}

// Which enumeration `RoutePrimitive::ordinal` indexes.
enum class RoutePrimitiveKind : uint8_t {
  NONE = 0,
  EXPR,          // kernelspec::ExprOp (KernelExpr.h)
  TENSOR,        // kernelspec::TensorOp (KernelTemplates.h)
  REDUCE_MONOID  // kernelspec::ReduceMonoid (ReduceContract.h)
};

struct RoutePrimitive {
  RoutePrimitiveKind kind = RoutePrimitiveKind::NONE;
  int16_t ordinal = -1;

  bool named() const { return kind != RoutePrimitiveKind::NONE; }
  bool operator==(const RoutePrimitive& other) const { return kind == other.kind && ordinal == other.ordinal; }
  bool operator!=(const RoutePrimitive& other) const { return !(*this == other); }
};

// The primitive behind an enumerator of ExprOp / TensorOp / ReduceMonoid. Kept
// as templates so this header includes none of those enumerations.
template <typename Op>
inline RoutePrimitive routeExprPrimitive(Op op) {
  return RoutePrimitive{RoutePrimitiveKind::EXPR, static_cast<int16_t>(op)};
}
template <typename Op>
inline RoutePrimitive routeTensorPrimitive(Op op) {
  return RoutePrimitive{RoutePrimitiveKind::TENSOR, static_cast<int16_t>(op)};
}
template <typename Monoid>
inline RoutePrimitive routeMonoidPrimitive(Monoid monoid) {
  return RoutePrimitive{RoutePrimitiveKind::REDUCE_MONOID, static_cast<int16_t>(monoid)};
}

class RouteVerdict {
 public:
  // ADMIT.
  RouteVerdict() = default;

  // Prose from a predicate with no typed producer yet: empty is ADMIT (the
  // historical "empty string means legal" contract), anything else is
  // DECLINE / UNCLASSIFIED. Implicit on purpose, so such a predicate can be
  // returned through a typed caller unchanged.
  RouteVerdict(const std::string& prose) : text_(prose) { classifyProse(); }
  RouteVerdict(std::string&& prose) : text_(std::move(prose)) { classifyProse(); }
  RouteVerdict(const char* prose) : text_(prose == nullptr ? "" : prose) { classifyProse(); }

  static RouteVerdict admit() { return RouteVerdict(); }
  // ADMIT with the REASSOCIATED property (ADR-0180): the lane folds a floating SUM / PROD in its library's
  // own order under the reassociated-folds permission, so its result is held to the reassociation bound,
  // never reported as exact.
  static RouteVerdict admitReassociated() {
    RouteVerdict verdict;
    verdict.reassociated_ = true;
    return verdict;
  }

  // The lane runs the slot as a native region. `text` must explain it: an
  // empty explanation would read as ADMIT wherever the text is still shown.
  static RouteVerdict supply(RouteCause cause, RoutePrimitive primitive, std::string text) {
    if (!routeCauseIsSupply(cause)) THROW_EXCEPTION("RouteVerdict::supply needs a SUPPLY_* cause");
    if (text.empty()) THROW_EXCEPTION("RouteVerdict::supply needs an explanation");
    RouteVerdict verdict;
    verdict.outcome_ = RouteOutcome::SUPPLY;
    verdict.cause_ = cause;
    verdict.primitive_ = primitive;
    verdict.text_ = std::move(text);
    return verdict;
  }
  static RouteVerdict supply(RouteCause cause, std::string text) {
    return supply(cause, RoutePrimitive{}, std::move(text));
  }

  static RouteVerdict decline(RouteCause cause, RoutePrimitive primitive, std::string text) {
    if (cause == RouteCause::NONE || cause == RouteCause::COUNT_ || routeCauseIsSupply(cause))
      THROW_EXCEPTION("RouteVerdict::decline needs a decline cause");
    if (text.empty()) THROW_EXCEPTION("RouteVerdict::decline needs an explanation");
    RouteVerdict verdict;
    verdict.outcome_ = RouteOutcome::DECLINE;
    verdict.cause_ = cause;
    verdict.primitive_ = primitive;
    verdict.text_ = std::move(text);
    return verdict;
  }
  static RouteVerdict decline(RouteCause cause, std::string text) {
    return decline(cause, RoutePrimitive{}, std::move(text));
  }

  // A named vendor-library constraint. `name` is the constraint's stable
  // identifier (the census reports LIBRARY_LIMIT:<name>); `text` explains it.
  static RouteVerdict libraryLimit(std::string name, std::string text) {
    if (name.empty()) THROW_EXCEPTION("RouteVerdict::libraryLimit needs the constraint's name");
    RouteVerdict verdict = decline(RouteCause::LIBRARY_LIMIT, std::move(text));
    verdict.token_ = std::move(name);
    return verdict;
  }

  // The structured operands of a cause. Each returns this verdict so a
  // producer states them in one expression.
  RouteVerdict& withPrimitive(RoutePrimitive primitive) {
    requireNotAdmit("withPrimitive");
    primitive_ = primitive;
    return *this;
  }
  // `capability` is a kernelspec::DeviceCapability ordinal (DeviceProfile.h).
  RouteVerdict& withCapability(int capability) {
    requireNotAdmit("withCapability");
    capability_ = static_cast<int16_t>(capability);
    return *this;
  }
  // A short structured operand: a carried-region kind, a library-limit name,
  // a probe binding, a routing rule. Never prose.
  RouteVerdict& withToken(std::string token) {
    requireNotAdmit("withToken");
    token_ = std::move(token);
    return *this;
  }

  RouteOutcome outcome() const { return outcome_; }
  RouteCause cause() const { return cause_; }
  const RoutePrimitive& primitive() const { return primitive_; }
  bool hasCapability() const { return capability_ >= 0; }
  int capability() const { return capability_; }
  const std::string& token() const { return token_; }

  bool admitted() const { return outcome_ == RouteOutcome::ADMIT; }
  // An ADMIT carrying the REASSOCIATED property (admitReassociated).
  bool reassociated() const { return admitted() && reassociated_; }
  bool supplied() const { return outcome_ == RouteOutcome::SUPPLY; }
  bool declined() const { return outcome_ == RouteOutcome::DECLINE; }
  // The same question `std::string::empty()` answered for an admission
  // string: true exactly when the route is admitted.
  bool empty() const { return admitted(); }

  // The rendered explanation. For final sinks only (see the header comment).
  const std::string& text() const { return text_; }
  // The same text for an exception message, the one final sink that takes a
  // C string.
  const char* c_str() const { return text_.c_str(); }

  // This verdict with context around its explanation; outcome, cause and
  // operands are unchanged. An ADMIT stays an ADMIT with no text.
  RouteVerdict within(const std::string& prefix) const {
    if (admitted()) return *this;
    RouteVerdict verdict = *this;
    verdict.text_ = prefix + text_;
    return verdict;
  }
  RouteVerdict because(const std::string& suffix) const {
    if (admitted()) return *this;
    RouteVerdict verdict = *this;
    verdict.text_ = text_ + suffix;
    return verdict;
  }

  // The same verdict re-labelled as a decline of `cause`: the layer that
  // knows why an inner prose answer was given states it once. Typed inner
  // verdicts are never re-labelled; only UNCLASSIFIED prose is.
  RouteVerdict classifiedAs(RouteCause cause) const {
    if (admitted() || cause_ != RouteCause::UNCLASSIFIED) return *this;
    if (cause == RouteCause::NONE || cause == RouteCause::COUNT_ || routeCauseIsSupply(cause))
      THROW_EXCEPTION("RouteVerdict::classifiedAs needs a decline cause");
    RouteVerdict verdict = *this;
    verdict.cause_ = cause;
    return verdict;
  }

  // The rendered text, for a caller that still holds a std::string. Dropping
  // a verdict to text loses its outcome, cause and operands, so the migration
  // check makes this conversion explicit: a translation unit compiled with
  // <sd_route_verdict_strict.h> on its include path (an empty marker header,
  // supplied through CPLUS_INCLUDE_PATH by the syntax replay) rejects every
  // place that flattens a verdict on its way to a consumer.
#if __has_include(<sd_route_verdict_strict.h>)
  explicit
#endif
  operator std::string() const { return text_; }

 private:
  void classifyProse() {
    if (text_.empty()) return;
    outcome_ = RouteOutcome::DECLINE;
    cause_ = RouteCause::UNCLASSIFIED;
  }
  void requireNotAdmit(const char* what) const {
    if (admitted()) THROW_EXCEPTION((std::string("RouteVerdict::") + what + " has no meaning on an ADMIT").c_str());
  }

  RouteOutcome outcome_ = RouteOutcome::ADMIT;
  RouteCause cause_ = RouteCause::NONE;
  RoutePrimitive primitive_;
  int16_t capability_ = -1;
  std::string token_;
  std::string text_;
  bool reassociated_ = false;
};

// Context written the way an admission layer writes it around prose:
// `prefix + verdict` is verdict.within(prefix) and `verdict + suffix` is
// verdict.because(suffix). The result is a verdict, so a layer that adds its
// own name in front of an inner answer keeps that answer's outcome, cause and
// operands. An ADMIT stays an ADMIT with no text.
inline RouteVerdict operator+(const std::string& prefix, const RouteVerdict& verdict) { return verdict.within(prefix); }
inline RouteVerdict operator+(const char* prefix, const RouteVerdict& verdict) {
  return verdict.within(prefix == nullptr ? "" : prefix);
}
inline RouteVerdict operator+(const RouteVerdict& verdict, const std::string& suffix) { return verdict.because(suffix); }
inline RouteVerdict operator+(const RouteVerdict& verdict, const char* suffix) {
  return verdict.because(suffix == nullptr ? "" : suffix);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ROUTEVERDICT_H
