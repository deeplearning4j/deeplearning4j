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

//
// Apple Accelerate framework - composed delegation builder primitive bodies (ADR-0159 Section 3a).
// See acceleratePrimitives.h for the one-class-per-primitive-kind design and accelerateOps.cpp for
// the row table + device profile. Every call sequence below is carried over verbatim from the
// hand-written PLATFORM_IMPL bodies it replaces (provenance noted per primitive); only the
// admission/dispatch plumbing (capability() instead of PLATFORM_CHECK, run() instead of
// PLATFORM_IMPL, ResolvedProgramCall attributes instead of iArg/tArg reads) is new.
//

#include "acceleratePrimitives.h"

#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/LayoutRegionMapping.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/RowDispatch.h>
#include <ops/declarable/platform/VendorNativeFixup.h>
#include <ops/ops.h>
#include <execution/Threads.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#ifdef HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace sd {
namespace ops {
namespace platforms {
namespace accelerate {

using kernelspec::callAttribute;
using kernelspec::callInts;
using kernelspec::callReals;
using kernelspec::ElementwiseBinaryRegion;
using kernelspec::decodeElementwiseBinaryRegion;
using kernelspec::decodeWindowRegion;
using kernelspec::ExprOp;
using kernelspec::ReduceFinalizeShape;
using kernelspec::ReduceMonoid;
using kernelspec::WindowRegion;

#ifdef HAVE_ACCELERATE

namespace {
bool isF32(const std::vector<NDArray*>& inputs) { return inputs[0]->dataType() == DataType::FLOAT32; }

// UNARY_MATH row dispatch, keyed by the central "unary_op" attribute instead of `call.entry`.
// RowDispatch.cpp's `classifyUnaryMathDispatch` classifies every UNARY_MATH row's one-stream MAP
// body into a `kernelspec::ExprOp`, and `unaryElementwiseMapping` projects that classification as
// the resolved call's "unary_op" integer attribute -- so every backend that registers a UNARY_MATH
// row (this one included) can read what the row actually computes instead of re-deriving it from a
// vendor-chosen entry string. The square row is registered as `ExprOp::POW` with the "unary_exponent"
// attribute 2.0, not as `ExprOp::MUL`. It is served by `vDSP_vsq` (stride-based, not the `vv*(y, x, &n)`
// shape every other entry shares); capability() accepts POW only when that exponent is exactly 2.0.
using F32Fn = void (*)(float*, const float*, const int*);
using F64Fn = void (*)(double*, const double*, const int*);
struct UnaryMathEntry { ExprOp op; F32Fn f32; F64Fn f64; };
const UnaryMathEntry kUnaryMathTable[] = {
    {ExprOp::EXP, vvexpf, vvexp},       {ExprOp::LOG, vvlogf, vvlog},
    {ExprOp::EXPM1, vvexpm1f, vvexpm1}, {ExprOp::LOG1P, vvlog1pf, vvlog1p},
    {ExprOp::SIN, vvsinf, vvsin},       {ExprOp::COS, vvcosf, vvcos},
    {ExprOp::TAN, vvtanf, vvtan},       {ExprOp::ASIN, vvasinf, vvasin},
    {ExprOp::ACOS, vvacosf, vvacos},    {ExprOp::ATAN, vvatanf, vvatan},
    {ExprOp::SINH, vvsinhf, vvsinh},    {ExprOp::COSH, vvcoshf, vvcosh},
    {ExprOp::ASINH, vvasinhf, vvasinh}, {ExprOp::ACOSH, vvacoshf, vvacosh},
    {ExprOp::ATANH, vvatanhf, vvatanh}, {ExprOp::RINT, vvnintf, vvnint},
};

const UnaryMathEntry* findUnaryMathEntry(ExprOp op) {
  for (const auto& entry : kUnaryMathTable)
    if (entry.op == op) return &entry;
  return nullptr;
}

// Normal-range test: false for NaN, +-inf, zero and subnormals.
template <typename T>
bool unaryNormal(T v) {
  const T a = v < T(0) ? -v : v;
  return a >= std::numeric_limits<T>::min() && a <= std::numeric_limits<T>::max();
}

// Dispatches ONCE on the row's op and calls body(trusted, native) with that row's own callables, so the
// element loop inside the fix-up carries no per-element switch (VendorNativeFixup's
// dispatchNativeActivation pattern). trusted(v) is true when the vendor result for `v` is inside the band
// where it is used unchanged; native(v) is native's own functor, which recomputes every other element.
template <typename T, typename Body>
void dispatchUnaryRow(ExprOp op, Body&& body) {
  switch (op) {
    case ExprOp::EXP:
      return body([](T v) { return (v == T(0) || unaryNormal(v)) && v >= T(-86) && v <= T(87); },
                  [](T v) -> T { return simdOps::Exp<T>::op(v, nullptr); });
    case ExprOp::LOG:
      return body([](T v) { return unaryNormal(v) && v > T(0); },
                  [](T v) -> T { return simdOps::Log<T>::op(v, nullptr); });
    case ExprOp::EXPM1:
      return body([](T v) { return unaryNormal(v) && v >= T(-86) && v <= T(87); },
                  [](T v) -> T { return simdOps::Expm1<T>::op(v, nullptr); });
    case ExprOp::LOG1P:
      return body([](T v) { return unaryNormal(v) && v > T(-0.99); },
                  [](T v) -> T { return simdOps::Log1p<T>::op(v, nullptr); });
    case ExprOp::SIN:
      return body([](T v) { return unaryNormal(v); }, [](T v) -> T { return simdOps::Sin<T>::op(v, nullptr); });
    case ExprOp::COS:
      return body([](T v) { return unaryNormal(v); },
                  [](T v) -> T { return simdOps::Cosine<T>::op(v, nullptr); });
    case ExprOp::TAN:
      return body([](T v) { return unaryNormal(v); }, [](T v) -> T { return simdOps::Tan<T>::op(v, nullptr); });
    case ExprOp::ATAN:
      return body([](T v) { return unaryNormal(v); }, [](T v) -> T { return simdOps::ATan<T>::op(v, nullptr); });
    case ExprOp::ASINH:
      return body([](T v) { return unaryNormal(v); },
                  [](T v) -> T { return simdOps::ASinh<T>::op(v, nullptr); });
    case ExprOp::ASIN:
      return body([](T v) { return unaryNormal(v) && std::abs(v) <= T(1); },
                  [](T v) -> T { return simdOps::ASin<T>::op(v, nullptr); });
    case ExprOp::ACOS:
      return body([](T v) { return unaryNormal(v) && std::abs(v) <= T(1); },
                  [](T v) -> T { return simdOps::ACos<T>::op(v, nullptr); });
    case ExprOp::ACOSH:
      return body([](T v) { return unaryNormal(v) && v >= T(1); },
                  [](T v) -> T { return simdOps::ACosh<T>::op(v, nullptr); });
    case ExprOp::ATANH:
      return body([](T v) { return unaryNormal(v) && std::abs(v) < T(1); },
                  [](T v) -> T { return simdOps::ATanh<T>::op(v, nullptr); });
    case ExprOp::SINH:
      return body([](T v) { return unaryNormal(v) && std::abs(v) <= (sizeof(T) == 4 ? T(88) : T(700)); },
                  [](T v) -> T { return simdOps::Sinh<T>::op(v, nullptr); });
    case ExprOp::COSH:
      return body([](T v) { return unaryNormal(v) && std::abs(v) <= (sizeof(T) == 4 ? T(88) : T(700)); },
                  [](T v) -> T { return simdOps::Cosh<T>::op(v, nullptr); });
    case ExprOp::RINT:
      return body([](T v) { return unaryNormal(v) && (v - std::floor(v)) != T(0.5); },
                  [](T v) -> T { return simdOps::Rint<T>::op(v, nullptr); });
    case ExprOp::POW: {
      // Square via vDSP_vsq: a result outside this band could be subnormal or overflow.
      const T lo = std::sqrt(T(2) * std::numeric_limits<T>::min());
      const T hi = std::sqrt(std::numeric_limits<T>::max() / T(2));
      return body(
          [lo, hi](T v) {
            const T a = v < T(0) ? -v : v;
            return a >= lo && a <= hi;
          },
          [](T v) -> T { return simdOps::Square<T>::op(v, nullptr); });
    }
    default:
      // capability() admits only kUnaryMathTable rows and square; the table matches the cases above 1:1.
      THROW_EXCEPTION(("accelerate.unaryMath: unary_op " + std::to_string(static_cast<int>(op)) +
                       " has no native fix-up row").c_str());
  }
}
}  // namespace

// ───────────────────────────── AccelerateUnaryMathPrimitive ────────────────────────────────────

// Each vForce/vDSP call below runs on every call. The native fix-up then recomputes, with native's own
// functor, the edge elements that the trust predicate rejects; the interior holds the row's declared ULP bound.
std::string AccelerateUnaryMathPrimitive::capability(const ResolvedProgramCall& call,
                                                      const std::vector<NDArray*>& inputs,
                                                      const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1) return "needs exactly one operand and one result";
  const std::string rejection = accelerateUtils::accelerateOperandRejection({inputs[0], outputs[0]});
  if (!rejection.empty()) return rejection;
  if (!kernelspec::packedOperandsDisjointOrIdentical(inputs[0], outputs[0]))
    return "operands must be packed and either disjoint or identical for the vendor fix-up";
  const kernelspec::ProgramAttribute* unaryOp = kernelspec::callAttribute(call, "unary_op");
  if (unaryOp == nullptr || unaryOp->integers.size() != 1)
    return "the central UNARY_MATH classification attribute is missing";
  const ExprOp op = static_cast<ExprOp>(unaryOp->integers[0]);
  if (op == ExprOp::POW) {
    const kernelspec::ProgramAttribute* exponent = kernelspec::callAttribute(call, "unary_exponent");
    if (exponent == nullptr || exponent->reals.size() != 1 || exponent->reals[0] != 2.0)
      return "POW is served only as square (unary_exponent 2.0)";
    return "";
  }
  if (findUnaryMathEntry(op) == nullptr) return "no vendor function for this UNARY_MATH classification";
  return "";
}

Status AccelerateUnaryMathPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                         const std::vector<NDArray*>& outputs) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const bool f32 = isF32(inputs);
  const int n = static_cast<int>(x->lengthOf());
  const ExprOp op = static_cast<ExprOp>(callInts(call, "unary_op").at(0));

  // Vendor call over the whole buffer: square is vDSP_vsq (stride-based), every other row a vv*(y, x, &n) entry.
  const UnaryMathEntry* entry = nullptr;
  if (op != ExprOp::POW) {
    entry = findUnaryMathEntry(op);
    if (entry == nullptr)
      THROW_EXCEPTION(("accelerate.unaryMath: no vendor function for unary_op " + std::to_string(static_cast<int>(op))).c_str());
  }
  const auto vendor = [&]() {
    if (op == ExprOp::POW) {
      if (f32) vDSP_vsq(x->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1, static_cast<vDSP_Length>(n));
      else vDSP_vsqD(x->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1, static_cast<vDSP_Length>(n));
    } else if (f32) {
      entry->f32(z->bufferAsT<float>(), x->bufferAsT<float>(), &n);
    } else {
      entry->f64(z->bufferAsT<double>(), x->bufferAsT<double>(), &n);
    }
  };
  // Native fix-up: every element the row's trust predicate rejects is recomputed by native's own functor.
  // The op is dispatched once here, not per element.
  const auto fixup = [&](auto tag) {
    using T = decltype(tag);
    dispatchUnaryRow<T>(op, [&](auto trusted, auto native) {
      vendorfixup::fixupEdgesAliasSafe<T>(*x, *z, trusted, native, vendor);
    });
  };
  if (f32) fixup(float());
  else fixup(double());
  return Status::OK;
}

// ───────────────────────────── AccelerateBinaryMathPrimitive ───────────────────────────────────
// `a`/`b` below are the API-order operands (ProgramApiMapping.operands = {0, 1}), which
// binaryElementwiseMapping's classifier already orders so that the row's body is literally
// `op(a, b)` -- a plain subtract/divide reproduces native's operand order with no extra decode.

// vdsp_max/vdsp_min (formerly comparison.cpp's hand-written maximum/minimum): native's
// MaxPairwise/MinPairwise (sd_max/sd_min, templatemath.h) return the SECOND operand on a NaN and on
// a +0/-0 tie; Apple documents vDSP_vmax/vDSP_vmin as a plain max/min with no NaN or signed-zero
// clause, and a vDSP kernel may flush subnormals. The rows run on every call and the vendor
// native fix-up (VendorNativeFixup.h) completes them: the vendor's pick is kept where it is the
// unique larger (smaller) value or the operands are equal -- neither operand NaN or subnormal and
// not a +0/-0 pair -- and every other element takes native's own sd_max / sd_min.

namespace {
// Nonzero with a magnitude below the smallest normal of T (false for NaN).
template <typename T>
bool subnormalValue(T v) {
  const T a = v < T(0) ? -v : v;
  return a != T(0) && a < std::numeric_limits<T>::min();
}

// Where vDSP_vmax / vDSP_vmin's pick is native's whatever their NaN / tie / flush rules are.
template <typename T>
bool pickTrusted(T a, T b) {
  if (std::isnan(a) || std::isnan(b)) return false;
  if (a == T(0) && b == T(0)) return false;
  return !subnormalValue(a) && !subnormalValue(b);
}

// The ELEMENTWISE_BINARY/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::ElementwiseBinaryRegion& binaryMathRegion(const ResolvedProgramCall& call,
                                                            kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::ElementwiseBinaryRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeElementwiseBinaryRegion(c); });
}
}  // namespace

std::string AccelerateBinaryMathPrimitive::capability(const ResolvedProgramCall& call,
                                                       const std::vector<NDArray*>& inputs,
                                                       const std::vector<NDArray*>& outputs,
                                                       kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 2 || outputs.size() != 1) return "needs exactly two operands and one result";
  const std::string rejection = accelerateUtils::accelerateOperandRejection({inputs[0], inputs[1], outputs[0]});
  if (!rejection.empty()) return rejection;
  if (!inputs[0]->isSameShape(inputs[1])) return "operands must share one shape (no broadcast row registered)";
  // Every entry is element-wise and exact-alias safe; the MAX/MIN fix-up reads both operands at linear
  // index i of the packed result, so a partial overlap is never admitted.
  if (!kernelspec::packedOperandsDisjointOrIdentical(inputs[0], outputs[0]) ||
      !kernelspec::packedOperandsDisjointOrIdentical(inputs[1], outputs[0]))
    return "Accelerate binary math needs packed, same-shape, same-order operands with no partial overlap";
  const kernelspec::ElementwiseBinaryRegion& region = binaryMathRegion(call, state);
  if (!region.ok()) return region.reason;
  switch (region.op) {
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL:
    case ExprOp::DIV:
    case ExprOp::POW:
    case ExprOp::MAX:
    case ExprOp::MIN:
      return "";
    default:
      return "no vDSP/vForce function for this ELEMENTWISE_BINARY/1 op";
  }
}

Status AccelerateBinaryMathPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                          const std::vector<NDArray*>& outputs,
                                          kernelspec::DelegationCallState& state) {
  NDArray* a = inputs[0];
  NDArray* b = inputs[1];
  NDArray* z = outputs[0];
  const bool f32 = isF32(inputs);
  const vDSP_Length n = static_cast<vDSP_Length>(a->lengthOf());
  const int nInt = static_cast<int>(n);

  // ADR-0159: dispatch on the central decoded ElementwiseBinaryRegion's `op` (ExprOp)
  // instead of `call.entry` -- accelerateOps.cpp registers exactly one ExprOp per entry
  // (ADD/"vdsp_add_*", SUB/"vdsp_sub_*", MUL/"vdsp_mul_*", DIV/"vdsp_div_*", MAX/"vdsp_max_*",
  // MIN/"vdsp_min_*", POW/"vforce_pow_*"), so this is the same selection `call.entry` used to make,
  // keyed centrally instead.
  const kernelspec::ElementwiseBinaryRegion& region = binaryMathRegion(call, state);
  if (!region.ok()) throw std::runtime_error("Accelerate binaryMath run: " + region.reason);
  const bool isAdd = region.op == ExprOp::ADD;
  const bool isSub = region.op == ExprOp::SUB;
  const bool isMul = region.op == ExprOp::MUL;
  const bool isDiv = region.op == ExprOp::DIV;
  const bool isPow = region.op == ExprOp::POW;
  const bool isMax = region.op == ExprOp::MAX;
  const bool isMin = region.op == ExprOp::MIN;

  if (isMax) {
    // vDSP_vmax, then native sd_max on every element pickTrusted rejects.
    const auto vendor = [&] {
      if (f32) vDSP_vmax(a->bufferAsT<float>(), 1, b->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1, n);
      else vDSP_vmaxD(a->bufferAsT<double>(), 1, b->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1, n);
    };
    const auto fixup = [&](auto tag) {
      using T = decltype(tag);
      vendorfixup::fixupEdgesBinaryAliasSafe<T>(
          *a, *b, *z, [](T x, T y) { return pickTrusted<T>(x, y); },
          [](T x, T y) -> T { return sd::math::sd_max<T>(x, y); }, vendor);
    };
    if (f32) fixup(float());
    else fixup(double());
  } else if (isMin) {
    // vDSP_vmin, then native sd_min on every element pickTrusted rejects.
    const auto vendor = [&] {
      if (f32) vDSP_vmin(a->bufferAsT<float>(), 1, b->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1, n);
      else vDSP_vminD(a->bufferAsT<double>(), 1, b->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1, n);
    };
    const auto fixup = [&](auto tag) {
      using T = decltype(tag);
      vendorfixup::fixupEdgesBinaryAliasSafe<T>(
          *a, *b, *z, [](T x, T y) { return pickTrusted<T>(x, y); },
          [](T x, T y) -> T { return sd::math::sd_min<T, T, T>(x, y); }, vendor);
    };
    if (f32) fixup(float());
    else fixup(double());
  } else if (isAdd) {
    if (f32) vDSP_vadd(a->bufferAsT<float>(), 1, b->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1, n);
    else vDSP_vaddD(a->bufferAsT<double>(), 1, b->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1, n);
  } else if (isSub) {
    // z = a - b: vDSP_vsub(A, B, C, n) computes C = B - A, so A = b, B = a.
    if (f32) vDSP_vsub(b->bufferAsT<float>(), 1, a->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1, n);
    else vDSP_vsubD(b->bufferAsT<double>(), 1, a->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1, n);
  } else if (isMul) {
    if (f32) vDSP_vmul(a->bufferAsT<float>(), 1, b->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1, n);
    else vDSP_vmulD(a->bufferAsT<double>(), 1, b->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1, n);
  } else if (isDiv) {
    // z = a / b: vDSP_vdiv(A, B, C, n) computes C = B / A, so A = b, B = a.
    if (f32) vDSP_vdiv(b->bufferAsT<float>(), 1, a->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1, n);
    else vDSP_vdivD(b->bufferAsT<double>(), 1, a->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1, n);
  } else if (isPow) {
    // z = pow(base = a, exponent = b): vvpowf(y, exponent, base, &n).
    if (f32) vvpowf(z->bufferAsT<float>(), b->bufferAsT<float>(), a->bufferAsT<float>(), &nInt);
    else vvpow(z->bufferAsT<double>(), b->bufferAsT<double>(), a->bufferAsT<double>(), &nInt);
  } else {
    THROW_EXCEPTION(("accelerate.binaryMath: no vendor function for entry " + call.entry).c_str());
  }
  return Status::OK;
}

// ───────────────────────────── AccelerateActivationPrimitive ───────────────────────────────────
// ADR-0184: one Accelerate function per row -- vDSP_vthr (RELU), vDSP_vclip (CLAMP, over the call's
// static literal bounds or its runtime bound operands) and vvtanh (TANH). An activation whose
// Accelerate form would chain several vDSP/vForce calls or finish in native code (sigmoid, silu, elu,
// selu, softplus, hardsigmoid, softsign, leaky relu) is not on the Accelerate list; the central
// dispatcher runs it elsewhere. Every listed function runs on every call. RELU and CLAMP pick NaN,
// the +-0 tie at a zero bound and the subnormals by vDSP's own convention, so the vendor native
// fix-up (VendorNativeFixup.h) recomputes exactly those elements with native's functor, NaN mapped
// per the descriptor's clampNan (relu6 HIGH_BOUND: native's RELU6 maps NaN to 6). TANH holds its
// declared ULP bound (accelerateTanhRunsWithinUlpBound).

namespace {

using kernelspec::EpilogueActivation;

// The offered ELEMENTWISE/1 activation of `call`, decoded once per call through its DelegationCallState.
const kernelspec::OfferedActivationRegion& accelerateOfferedActivation(const ResolvedProgramCall& call,
                                                                       kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::OfferedActivationRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeOfferedActivationRegion(c); });
}

// "" when Accelerate lists a vendor function for `offered` (vDSP_vthr for RELU, vDSP_vclip for CLAMP,
// vvtanh for TANH), else the mapping decline: any other activation has no single Accelerate function.
std::string accelerateMappingRejection(const kernelspec::EpilogueDescriptor& offered) {
  switch (offered.activation) {
    case EpilogueActivation::RELU:
    case EpilogueActivation::CLAMP:
    case EpilogueActivation::TANH:
      return std::string();
    default:
      return std::string("Accelerate has no single vDSP/vForce function for this activation");
  }
}

// vDSP_vthr (RELU, cutoff 0): C = A >= 0 ? A : 0 reads a NaN as not >= 0 (0, where native keeps the
// NaN) and may flush subnormals. Trusted at every normal nonzero value and the infinities. Native is
// simdOps::RELU at cutoff 0 (ops.h): v < 0 ? 0 : v.
template <typename T, typename Vendor>
void accelerateReluFixup(NDArray& x, NDArray& z, Vendor vendor) {
  vendorfixup::fixupEdgesAliasSafe<T>(
      x, z,
      [](T v) {
        const T a = v < T(0) ? -v : v;
        return a >= std::numeric_limits<T>::min();
      },
      [](T v) -> T { return v < T(0) ? T(0) : v; }, vendor);
}

// vDSP_vclip (CLAMP over [lo, hi], lo <= hi): its documented chain passes a NaN through, ties +-0 by
// its own rule at a zero bound and may flush subnormals. Trusted at every normal nonzero value, the
// infinities, and zero when neither bound is zero. Native maps NaN per clampNan (relu6 HIGH_BOUND,
// hardtanh ELEMENT, clip LOW_BOUND) and is otherwise, high bound first as helpers/cpu/clip.cpp:269-271,
// v > cHi ? hi : (v < cLo ? lo : v): lo / hi are the
// bound VALUES T(b), cLo / cHi the exact-compare thresholds ceil_T(b) / floor_T(b)
// (resolved by the caller through kernelspec::epilogueClampLowCompare / epilogueClampHighCompare, which own the
// NaN = the value rule). vDSP_vclip compares
// against the value, which is native everywhere except x = +-0 against a zero value whose threshold is not
// that zero (a nonzero bound rounded to zero); every +-0 is untrusted whenever a value is zero, so that
// cell is recomputed here. The bounds stay in the storage type T: a DOUBLE row is never compared at float
// precision. The high-first order is native's literal order. cLo <= cHi does NOT always hold: two ascending
// bounds strictly inside one gap between adjacent T values give cLo = ceil_T(b_lo) one step above
// cHi = floor_T(b_hi). No T value lies strictly between two adjacent T values, so x > cHi and x < cLo never
// both hold there and this select is native's for every x. The values still satisfy lo <= hi (ties round alike).
template <typename T, typename Vendor>
void accelerateClampFixup(NDArray& x, NDArray& z, T lo, T hi, T cLo, T cHi, kernelspec::EpilogueClampNaN nan,
                          Vendor vendor) {
  const bool zeroUntrusted = lo == T(0) || hi == T(0);
  vendorfixup::fixupEdgesAliasSafe<T>(
      x, z,
      [zeroUntrusted](T v) {
        if (v == T(0)) return !zeroUntrusted;
        const T a = v < T(0) ? -v : v;
        return a >= std::numeric_limits<T>::min();
      },
      [lo, hi, cLo, cHi, nan](T v) -> T {
        if (std::isnan(v)) {
          switch (nan) {
            case kernelspec::EpilogueClampNaN::LOW_BOUND:
              return lo;
            case kernelspec::EpilogueClampNaN::HIGH_BOUND:
              return hi;
            default:
              return v;
          }
        }
        return v > cHi ? hi : (v < cLo ? lo : v);
      },
      vendor);
}

}  // namespace

std::string AccelerateActivationPrimitive::capability(const ResolvedProgramCall& call,
                                                       const std::vector<NDArray*>& inputs,
                                                       const std::vector<NDArray*>& outputs,
                                                       kernelspec::DelegationCallState& state) const {
  if (inputs.empty() || outputs.size() != 1) return "needs at least one operand and exactly one result";
  const std::string operands = accelerateUtils::accelerateOperandRejection({inputs[0], outputs[0]});
  if (!operands.empty()) return operands;
  // Every entry is exact-alias safe (each vendor function is element-wise and reads x before writing
  // z); a partial overlap never is.
  if (!kernelspec::packedOperandsDisjointOrIdentical(inputs[0], outputs[0]))
    return "Accelerate activation needs packed, same-shape, same-order operands with no partial overlap";
  // A dynamic-bound CLAMP (clipbyvalue's runtime min/max) appends one bound operand per runtime
  // bound after the data operand (RowDispatch.cpp's classifyActivationDispatch); every other
  // activation, including a static CLAMP (literal bounds), reads exactly the one data operand.
  const kernelspec::OfferedActivationRegion& region = accelerateOfferedActivation(call, state);
  if (!region.ok()) return region.reason;
  const kernelspec::EpilogueDescriptor& offered = region.offered;
  size_t expectedInputs = 1;
  if (offered.activation == EpilogueActivation::CLAMP) {
    if (offered.clampLowInput >= 0) ++expectedInputs;
    if (offered.clampHighInput >= 0) ++expectedInputs;
  }
  if (inputs.size() != expectedInputs) return "accelerate.activation: unexpected operand count for this call";
  for (size_t i = 1; i < inputs.size(); ++i) {
    if (inputs[i] == nullptr || inputs[i]->lengthOf() < 1) return "accelerate.activation: missing clamp bound operand";
  }
  // Bounds known only at call time (a dynamic-bound CLAMP: clipbyvalue's runtime min/max) are resolved
  // before the vendor runs: kernelspec::resolveValueBakedClamp declines an inverted or NaN pair (no
  // single clamp), the same check oneDNN's ELEMENTWISE CLAMP applies. A clamp to [0, 0] is one clamp
  // and runs; accelerateClampFixup recomputes its +-0 tie natively. A static clamp's literal bounds were
  // already checked by classification.
  if (offered.activation == EpilogueActivation::CLAMP &&
      (offered.clampLowInput >= 0 || offered.clampHighInput >= 0)) {
    // A copy: resolveValueBakedClamp writes the bound values into it.
    kernelspec::EpilogueDescriptor resolved = offered;
    const std::string unresolved = kernelspec::resolveValueBakedClamp(inputs, resolved);
    if (!unresolved.empty()) return "accelerate.activation: " + unresolved;
  }
  return accelerateMappingRejection(offered);
}

Status AccelerateActivationPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                          const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const bool f32 = isF32(inputs);
  const int n = static_cast<int>(x->lengthOf());
  // ADR-0159: decoded through the central kernelspec::decodeOfferedActivation, not a direct
  // callReals("activation_parameters") read -- offered.activationAlpha is
  // parameters->reals[1], named through the one decode
  // every vendor's ELEMENTWISE/1 primitive shares.
  const kernelspec::OfferedActivationRegion& region = accelerateOfferedActivation(call, state);
  if (!region.ok()) throw std::runtime_error("Accelerate activation run: " + region.reason);
  const kernelspec::EpilogueDescriptor& offered = region.offered;

  // ADR-0159: dispatch on the central decoded `offered.activation` enum, not
  // `call.entry`.
  const auto len = static_cast<vDSP_Length>(n);
  switch (offered.activation) {
    case EpilogueActivation::RELU: {
      const auto vendor = [&] {
        if (f32) {
          float cutoff = 0.f;
          vDSP_vthr(x->bufferAsT<float>(), 1, &cutoff, z->bufferAsT<float>(), 1, len);
        } else {
          double cutoff = 0.0;
          vDSP_vthrD(x->bufferAsT<double>(), 1, &cutoff, z->bufferAsT<double>(), 1, len);
        }
      };
      if (f32) accelerateReluFixup<float>(*x, *z, vendor);
      else accelerateReluFixup<double>(*x, *z, vendor);
      return Status::OK;
    }
    case EpilogueActivation::CLAMP: {
      // ONE vDSP_vclip over the call's own bounds, never constants of this row. offered.clampLowInput/
      // clampHighInput >= 0: a dynamic bound read from an API operand (clipbyvalue's runtime min/max,
      // never a tArg literal -- offered.clampLow/clampHigh themselves carry NaN placeholders in that
      // case, EpilogueDescriptor.h's own doc); otherwise the bound is the tArg literal classification
      // already folded into offered.clampLow/clampHigh (relu6's [threshold, 6], a tArg-bound
      // clipbyvalue's [left, right]). This is the SAME central CLAMP row every vendor matches ("never
      // keyed on an op name", mirroring onednnOps.cpp's eltwise_clamp row); clipbyvalue's
      // helpers/cpu/clip.cpp body is the plain `_x > right ? right : (_x < left ? left : _x)` compare
      // vDSP_vclip's own documented pseudocode already uses. A NaN, the +-0 tie at a zero bound and the
      // subnormals are recomputed by accelerateClampFixup (NaN per offered.clampNan).
      // ONE source for the values and their compare thresholds: the descriptor, with a dynamic bound
      // resolved by the same kernelspec::resolveValueBakedClamp capability() admitted it through.
      kernelspec::EpilogueDescriptor bounds = offered;
      if (offered.clampLowInput >= 0 || offered.clampHighInput >= 0) {
        const std::string unresolved = kernelspec::resolveValueBakedClamp(inputs, bounds);
        if (!unresolved.empty()) throw std::runtime_error("accelerate.activation CLAMP run: " + unresolved);
      }
      if (f32) {
        float low = static_cast<float>(bounds.clampLow), high = static_cast<float>(bounds.clampHigh);
        accelerateClampFixup<float>(*x, *z, low, high, static_cast<float>(kernelspec::epilogueClampLowCompare(bounds)),
                                    static_cast<float>(kernelspec::epilogueClampHighCompare(bounds)), offered.clampNan,
                                    [&] {
          vDSP_vclip(x->bufferAsT<float>(), 1, &low, &high, z->bufferAsT<float>(), 1, len);
        });
      } else {
        double low = bounds.clampLow, high = bounds.clampHigh;
        accelerateClampFixup<double>(*x, *z, low, high, kernelspec::epilogueClampLowCompare(bounds),
                                     kernelspec::epilogueClampHighCompare(bounds), offered.clampNan, [&] {
          vDSP_vclipD(x->bufferAsT<double>(), 1, &low, &high, z->bufferAsT<double>(), 1, len);
        });
      }
      return Status::OK;
    }
    case EpilogueActivation::TANH:
      if (f32) vvtanhf(z->bufferAsT<float>(), x->bufferAsT<float>(), &n);
      else vvtanh(z->bufferAsT<double>(), x->bufferAsT<double>(), &n);
      return Status::OK;
    default:
      THROW_EXCEPTION(("accelerate.activation: no vendor function for activation " +
                        std::to_string(static_cast<int>(offered.activation))).c_str());
  }
  return Status::KERNEL_FAILURE;
}

// ───────────────────────────── AccelerateReducePrimitive ───────────────────────────────────────
// ADR-0184: one Accelerate function per row, over the whole buffer into a scalar -- vDSP_sve (SUM),
// vDSP_meanv (SUM / count), cblas_?asum (SUM of |x|) and cblas_?nrm2 (square root of the SUM of
// squares). A reduction Accelerate has no single function for (PROD, MAX / MIN, MAX of |x|,
// logsumexp, the MOMENTS-based variance / stdev) is not on the Accelerate list; the central
// dispatcher runs it elsewhere.

namespace {
enum class AccelerateReduceFunction { NONE, SUM, MEAN, ASUM, NRM2 };

// The one Accelerate function the call's central (monoid, finalize, premap) attributes name, or NONE.
AccelerateReduceFunction accelerateReduceFunction(const ResolvedProgramCall& call) {
  const auto* monoidAttr = kernelspec::callAttribute(call, "monoid");
  const auto* finalizeAttr = kernelspec::callAttribute(call, "reduce_finalize");
  if (monoidAttr == nullptr || monoidAttr->integers.size() != 1 || finalizeAttr == nullptr ||
      finalizeAttr->integers.size() != 1)
    return AccelerateReduceFunction::NONE;
  const auto monoid = static_cast<kernelspec::ReduceMonoid>(monoidAttr->integers[0]);
  const auto finalize = static_cast<kernelspec::ReduceFinalizeShape>(finalizeAttr->integers[0]);
  // reduce_premap tells reduce_norm1 / reduce_norm2 apart from the plain SUM rows: they share the
  // (monoid, finalize) pair of "vdsp_sum" / the SQRT shape and differ only in the premap, read
  // centrally rather than from `call.entry`.
  const auto* premapAttr = kernelspec::callAttribute(call, "reduce_premap");
  const auto premap = premapAttr != nullptr && premapAttr->integers.size() == 1
                          ? static_cast<kernelspec::ReducePreMap>(premapAttr->integers[0])
                          : kernelspec::ReducePreMap::NONE;
  if (monoid != ReduceMonoid::SUM) return AccelerateReduceFunction::NONE;
  if (premap == kernelspec::ReducePreMap::NONE && finalize == ReduceFinalizeShape::IDENTITY)
    return AccelerateReduceFunction::SUM;
  if (premap == kernelspec::ReducePreMap::NONE && finalize == ReduceFinalizeShape::DIVIDE_BY_COUNT)
    return AccelerateReduceFunction::MEAN;
  if (premap == kernelspec::ReducePreMap::ABS && finalize == ReduceFinalizeShape::IDENTITY)
    return AccelerateReduceFunction::ASUM;
  if (premap == kernelspec::ReducePreMap::SQUARE && finalize == ReduceFinalizeShape::SQRT)
    return AccelerateReduceFunction::NRM2;
  return AccelerateReduceFunction::NONE;
}
}  // namespace

std::string AccelerateReducePrimitive::capability(const ResolvedProgramCall& call,
                                                  const std::vector<NDArray*>& inputs,
                                                  const std::vector<NDArray*>& outputs,
                                                  kernelspec::DelegationCallState&) const {
  if (inputs.size() != 1 || outputs.size() != 1) return "accelerate.reduce needs one operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const std::string rejection = accelerateUtils::accelerateOperandRejection({x});
  if (!rejection.empty()) return rejection;
  const std::vector<LongType>& reduce = callInts(call, "reduce");
  if (reduce.size() != 3) return "the central reduce region is incomplete";
  const bool identity = reduce[1] != 0;
  if (identity) return "an empty axes input returns the input unchanged";
  if (!z->isScalar()) return "Accelerate REDUCE only serves a full reduction to a scalar";
  if (accelerateReduceFunction(call) == AccelerateReduceFunction::NONE)
    return "Accelerate has no single vDSP / BLAS function for this reduction";
  return "";
}

Status AccelerateReducePrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                      const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState&) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());
  const int count = static_cast<int>(x->lengthOf());
  const bool f32 = isF32(inputs);
  // ADR-0159: accelerateOps.cpp's REDUCE/1 rows register exactly one (monoid, finalize, premap)
  // triple per entry, so the central attributes decide the vendor function without re-deriving it
  // from the entry string.
  switch (accelerateReduceFunction(call)) {
    case AccelerateReduceFunction::SUM:
      if (f32) { float sum; vDSP_sve(x->bufferAsT<float>(), 1, &sum, n); z->p(0, sum); }
      else { double sum; vDSP_sveD(x->bufferAsT<double>(), 1, &sum, n); z->p(0, sum); }
      return Status::OK;
    case AccelerateReduceFunction::MEAN:
      if (f32) { float mean; vDSP_meanv(x->bufferAsT<float>(), 1, &mean, n); z->p(0, mean); }
      else { double mean; vDSP_meanvD(x->bufferAsT<double>(), 1, &mean, n); z->p(0, mean); }
      return Status::OK;
    // reduce_norm1 / reduce_norm2 (ADR-0159 Section 5 G16): BLAS cblas_sasum/cblas_dasum (L1) and
    // cblas_snrm2/cblas_dnrm2 (L2).
    case AccelerateReduceFunction::ASUM:
      if (f32) { z->p(0, cblas_sasum(count, x->bufferAsT<float>(), 1)); }
      else { z->p(0, cblas_dasum(count, x->bufferAsT<double>(), 1)); }
      return Status::OK;
    case AccelerateReduceFunction::NRM2:
      if (f32) { z->p(0, cblas_snrm2(count, x->bufferAsT<float>(), 1)); }
      else { z->p(0, cblas_dnrm2(count, x->bufferAsT<double>(), 1)); }
      return Status::OK;
    default:
      THROW_EXCEPTION("accelerate.reduce: unmapped monoid/finalize/premap combination");
  }
  return Status::KERNEL_FAILURE;
}

// ───────────────────────────── AccelerateIndexReducePrimitive ──────────────────────────────────
// ADR-0159 G16. Ported from comparison.cpp's Context-bound PLATFORM_IMPL(argmax/argmin,
// ENGINE_ACCELERATE) via vDSP_maxvi/vDSP_minvi (F32) / vDSP_maxviD/vDSP_minviD (DOUBLE). vDSP's
// index-reduction entry points scan the whole flattened buffer and have no per-axis form, so this
// primitive only admits a full reduction (every axis reduced, a scalar result) -- the identical
// restriction comparison.cpp's own PLATFORM_CHECK enforced via accelerateFullIndexReduction,
// read off the central "axes"/"reduce" attributes instead of re-deriving it per call.
// comparison.cpp's hand pair is DELETED: this primitive serves eager and DSP calls alike.
//
// Index dtype: the core's (accelerateOps.cpp binds the result kernelspec::denseAs(INT64), the
// width of vDSP_Length), so run() writes one INT64 position and the core narrows it into an
// INT32-declared result on commit.
//
// The NaN/tie FACT, decided centrally by kernelspec::reduceMonoidLegality: vDSP.h states
// vDSP_maxvi as `*C = -INFINITY; for (n...) if (*C < A[n]) { *C = A[n]; *I = n; }` (vDSP_minvi
// with `>` and +INFINITY) -- a strict compare, so ties keep the FIRST position, native's rule.
// The same pseudocode would also skip NaN, but Apple documents no NaN behaviour for the
// vectorized implementation, so run() implements ADR-0182's NaN-first itself (NanFirstPosition.h's
// contract): an operand holding a NaN reports its first NaN's position and vDSP picks only a NaN-free
// operand. The primitive's semantics are therefore FIRST_NAN_EXACT for every operand; no host proof
// gates the call (ADR-0201 Decision 4). The pseudocode never writes *I for an all -inf slice
// (argmax) or all +inf slice (argmin); run() seeds the position with 0, native's result there.
namespace {
const kernelspec::LibraryReduceSemantics kVdspIndexSemantics{kernelspec::LibraryNanRule::FIRST_NAN_EXACT,
                                                             kernelspec::LibraryTieRule::FIRST};

// The first NaN of the packed operand `data` (its linear order, the order vDSP_maxvi/minvi read), or n.
template <typename T>
vDSP_Length firstNanPosition(const T* data, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i)
    if (data[i] != data[i]) return i;
  return n;
}
}  // namespace

std::string AccelerateIndexReducePrimitive::capability(const ResolvedProgramCall& call,
                                                       const std::vector<NDArray*>& inputs,
                                                       const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1) return "accelerate.index_reduce needs one operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const std::string rejection = accelerateUtils::accelerateOperandRejection({x});
  if (!rejection.empty()) return rejection;
  if (z->lengthOf() != 1)
    return "Accelerate index REDUCE only serves a full reduction to one position (vDSP has no per-axis "
           "index-reduction entry point)";
  if (!accelerateUtils::accelerateFamilyStores(accelerateUtils::AccelerateFamily::INDEX, z->dataType()))
    return "Accelerate index reduce: the index output must be " +
           accelerateUtils::accelerateFamilyTypeNames(accelerateUtils::AccelerateFamily::INDEX);

  const auto* monoidAttr = kernelspec::callAttribute(call, "monoid");
  const auto* accumulatorAttr = kernelspec::callAttribute(call, "accumulator");
  if (monoidAttr == nullptr || monoidAttr->integers.size() != 1 || accumulatorAttr == nullptr ||
      accumulatorAttr->integers.size() != 1)
    return "the central reduce region has no monoid/accumulator attribute";
  const auto monoid = static_cast<kernelspec::ReduceMonoid>(monoidAttr->integers[0]);
  if (monoid != ReduceMonoid::ARGMAX && monoid != ReduceMonoid::ARGMIN)
    return "accelerate.index_reduce only implements the ARGMAX/ARGMIN monoids";

  const std::vector<LongType>& axes = callInts(call, "axes");
  if (axes.size() != static_cast<size_t>(x->rankOf()))
    return "Accelerate index REDUCE only serves a full reduction (every axis), not a partial one";

  const auto accumulator = static_cast<DataType>(accumulatorAttr->integers[0]);
  const std::string legality = kernelspec::reduceMonoidLegality(monoid, accumulator, kVdspIndexSemantics);
  if (!legality.empty()) return "vDSP_maxvi/vDSP_minvi: " + legality;
  return "";
}

Status AccelerateIndexReducePrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                           const std::vector<NDArray*>& outputs) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());
  const bool f32 = isF32(inputs);
  // denseAs(INT64) on the result (accelerateOps.cpp) is the core's index translation.
  if (z->dataType() != DataType::INT64 || z->lengthOf() != 1)
    throw std::runtime_error("accelerate.index_reduce: the core did not present a one-element INT64 result");

  const auto* monoidAttr = kernelspec::callAttribute(call, "monoid");
  if (monoidAttr == nullptr || monoidAttr->integers.size() != 1)
    throw std::runtime_error("accelerate.index_reduce: resolved call is missing its central monoid attribute");
  const auto monoid = static_cast<kernelspec::ReduceMonoid>(monoidAttr->integers[0]);
  if (monoid != ReduceMonoid::ARGMAX && monoid != ReduceMonoid::ARGMIN)
    throw std::runtime_error("accelerate.index_reduce: unmapped monoid");

  // Seeded with native's position for a slice no element ever beats (see the class comment). A NaN-holding
  // operand's position is its first NaN (ADR-0182); vDSP picks only a NaN-free one.
  vDSP_Length position = 0;
  if (f32) {
    const float* data = x->bufferAsT<float>();
    const vDSP_Length nan = firstNanPosition(data, n);
    float extreme;
    if (nan < n) position = nan;
    else if (monoid == ReduceMonoid::ARGMAX) vDSP_maxvi(data, 1, &extreme, &position, n);
    else vDSP_minvi(data, 1, &extreme, &position, n);
  } else {
    const double* data = x->bufferAsT<double>();
    const vDSP_Length nan = firstNanPosition(data, n);
    double extreme;
    if (nan < n) position = nan;
    else if (monoid == ReduceMonoid::ARGMAX) vDSP_maxviD(data, 1, &extreme, &position, n);
    else vDSP_minviD(data, 1, &extreme, &position, n);
  }
  z->p(0, static_cast<LongType>(position));
  return Status::OK;
}

// ───────────────────────────── AccelerateSortPrimitive ─────────────────────────────────────────
// legacy_sort (delegation-central-gaps G-B, kernelspec::sortRegionMapping). Ported verbatim from
// the deleted utilities.cpp PLATFORM_IMPL(legacy_sort, ENGINE_ACCELERATE): copy unless already
// aliased, then vDSP_vsort/vDSP_vsortD in place.
namespace {
// The ORDER/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::OrderRegion& sortOrderRegion(const ResolvedProgramCall& call,
                                               kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::OrderRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeOrderRegion(c); });
}
}  // namespace

std::string AccelerateSortPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                                const std::vector<NDArray*>& outputs,
                                                kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 1 || outputs.size() != 1) return "accelerate.order needs one operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const std::string rejection = accelerateUtils::accelerateOperandRejection({x});
  if (!rejection.empty()) return rejection;
  const kernelspec::OrderRegion& region = sortOrderRegion(call, state);
  if (!region.ok()) return region.reason;
  if (region.kind != kernelspec::OrderKind::FULL_SORT) return "accelerate.order only serves a whole-array sort";
  if (x->rankOf() != 1 || z->rankOf() != 1) return "accelerate.order only serves a rank-1 operand";
  // Apple documents no NaN-ordering guarantee for vDSP_vsort; native's OrderComparator places NaN
  // at a specific, direction-dependent end (OrderContract.h). run() places the NaNs itself and hands
  // vDSP only the NaN-free run (sortPlacingNaNs), so every operand sorts here (ADR-0201 Decision 4).
  return "";
}

namespace {
// OrderComparator's rule (OrderContract.h; native legacy_sort is std::stable_sort over
// helpers/top_k.h legacySortComesBefore) around a vendor sort that states neither a NaN rule nor
// stability:
//  - NaN ranks greatest magnitude-wise in both directions (ascending: last; descending: first);
//  - equal keys keep their original order in BOTH directions. Among non-NaN floating keys the only
//    equal keys with different bits are +0 and -0 (every other equal pair is bit-identical, so its
//    order is unobservable), and NaNs among themselves.
// One compaction pass moves the NaN-free run to the front and records the NaNs and the zeros, each
// in original order. The NaNs go to native's end, `sortRun` (vDSP) sorts only the NaN-free run, and
// the zero block -- contiguous in any sorted run, since every negative key sorts on one side of it
// and every positive key on the other, in either direction -- is rewritten in the recorded original
// sign order, whatever order vDSP left it in.
template <typename T, typename SortRun>
void sortPlacingNaNs(T* data, vDSP_Length n, bool descending, SortRun sortRun) {
  std::vector<T> nans;
  std::vector<T> zeros;
  vDSP_Length kept = 0;
  for (vDSP_Length i = 0; i < n; ++i) {
    const T value = data[i];
    if (value != value) {
      nans.push_back(value);
      continue;
    }
    if (value == static_cast<T>(0)) zeros.push_back(value);
    data[kept++] = value;
  }
  T* run = data;
  if (!nans.empty()) {
    if (descending) {
      std::memmove(data + nans.size(), data, static_cast<size_t>(kept) * sizeof(T));
      std::copy(nans.begin(), nans.end(), data);
      run = data + nans.size();
    } else {
      std::copy(nans.begin(), nans.end(), data + kept);
    }
  }
  if (kept > 0) sortRun(run, kept);
  if (zeros.size() < 2) return;
  vDSP_Length firstZero = 0;
  while (firstZero < kept && run[firstZero] != static_cast<T>(0)) ++firstZero;
  std::copy(zeros.begin(), zeros.end(), run + firstZero);
}
}  // namespace

Status AccelerateSortPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const kernelspec::OrderRegion& region = sortOrderRegion(call, state);
  const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());
  if (x != z && x->buffer() != z->buffer()) z->assign(x);
  const bool f32 = isF32(inputs);
  const int direction = region.descending ? -1 : 1;
  if (f32) {
    sortPlacingNaNs(z->bufferAsT<float>(), n, region.descending,
                    [direction](float* run, vDSP_Length length) { vDSP_vsort(run, length, direction); });
  } else {
    sortPlacingNaNs(z->bufferAsT<double>(), n, region.descending,
                    [direction](double* run, vDSP_Length length) { vDSP_vsortD(run, length, direction); });
  }
  return Status::OK;
}

// ───────────────────────────── AccelerateFillPrimitive ─────────────────────────────────────────

std::string AccelerateFillPrimitive::capability(const ResolvedProgramCall& call,
                                                const std::vector<NDArray*>& inputs,
                                                const std::vector<NDArray*>& outputs) const {
  if (outputs.size() != 1) return "accelerate.fill needs exactly one result";
  return accelerateUtils::accelerateOperandRejection({outputs[0]});
}

Status AccelerateFillPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs) {
  NDArray* output = outputs[0];
  const std::vector<double>& value = callReals(call, "value");
  const vDSP_Length n = static_cast<vDSP_Length>(output->lengthOf());
  if (output->dataType() == DataType::FLOAT32) {
    float v = static_cast<float>(value.at(0));
    vDSP_vfill(&v, output->bufferAsT<float>(), 1, n);
  } else {
    double v = value.at(0);
    vDSP_vfillD(&v, output->bufferAsT<double>(), 1, n);
  }
  return Status::OK;
}

// ───────────────────────────── AccelerateLayoutPrimitive ───────────────────────────────────────
// LAYOUT/1: REVERSE of every axis (no runtime axes operand) through ONE vDSP_vrvrs over the flattened
// buffer. CONCAT, PAD and TILE are not on the Accelerate list: each would assemble one result from
// several vendor calls (a fill plus a copy, one copy per operand or per repetition) and vDSP has no
// single concatenate / pad / tile function; the central dispatcher runs them elsewhere (ADR-0184).
namespace {
kernelspec::LayoutExpansion accelerateLayoutExpansionOf(const ResolvedProgramCall& call) {
  return static_cast<kernelspec::LayoutExpansion>(callInts(call, "expansion").at(0));
}
}  // namespace

std::vector<const char*> AccelerateLayoutPrimitive::attributeReads(const kernelspec::ProgramApiMapping&) const {
  return {"expansion", "axes", "axes_input"};
}

std::string AccelerateLayoutPrimitive::capability(const ResolvedProgramCall& call,
                                                   const std::vector<NDArray*>& inputs,
                                                   const std::vector<NDArray*>& outputs) const {
  if (outputs.size() != 1 || outputs[0] == nullptr) return "accelerate.layout needs exactly one result";
  if (accelerateLayoutExpansionOf(call) != kernelspec::LayoutExpansion::REVERSE)
    return "accelerate.layout only serves REVERSE: vDSP has no single concatenate, pad or tile function";
  NDArray* output = outputs[0];
  if (inputs.size() != 1 || inputs[0] == nullptr) return "accelerate.layout needs exactly one operand";
  NDArray* input = inputs[0];
  const std::string rejection = accelerateUtils::accelerateOperandRejection({input, output});
  if (!rejection.empty()) return rejection;
  if (input->rankOf() <= 0) return "accelerate.layout REVERSE needs a positive rank";
  const std::vector<LongType>& axesInput = callInts(call, "axes_input");
  if (axesInput.size() != 1 || axesInput[0] >= 0)
    return "accelerate.layout REVERSE declines a runtime axes operand";
  const std::vector<LongType>& axes = callInts(call, "axes");
  if (axes.size() != static_cast<size_t>(input->rankOf()))
    return "accelerate.layout REVERSE only serves a reverse of every axis";
  return "";
}

Status AccelerateLayoutPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                      const std::vector<NDArray*>& outputs) {
  NDArray* output = outputs[0];
  if (accelerateLayoutExpansionOf(call) != kernelspec::LayoutExpansion::REVERSE)
    THROW_EXCEPTION("accelerate.layout: unmapped LAYOUT/1 expansion");
  NDArray* input = inputs.at(0);
  const vDSP_Length n = static_cast<vDSP_Length>(input->lengthOf());
  // vDSP_vrvrs reverses in place, so the operand is staged into the result buffer first (a copy of
  // the operand, not a second vendor operation).
  if (output->dataType() == DataType::FLOAT32) {
    if (output != input) output->assign(input);
    vDSP_vrvrs(output->bufferAsT<float>(), 1, n);
  } else {
    if (output != input) output->assign(input);
    vDSP_vrvrsD(output->bufferAsT<double>(), 1, n);
  }
  return Status::OK;
}

// ───────────────────────────── AccelerateCastPrimitive ─────────────────────────────────────────
// CAST/1, from == to only (an identity copy): assign(x, y)'s same-shape, same-dtype case is
// exactly this -- see acceleratePrimitives.h's class comment. Mirrors onednnIdiomPrimitives.cpp's
// OneDnnCastPrimitive's capability()/run() shape (decodeCastRegion/CastRegionCall, RowDispatch.h),
// narrowed to the trivial from==to case cblas_?copy already serves exactly.
std::string AccelerateCastPrimitive::capability(const ResolvedProgramCall& call,
                                                const std::vector<NDArray*>& inputs,
                                                const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1) return "accelerate.cast needs one input and one output";
  const kernelspec::CastRegionCall region = kernelspec::decodeCastRegion(call);
  if (!region.ok()) return region.reason;
  if (region.from != region.to) return "accelerate.cast only serves the identity (from == to) case";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->dataType() != region.from || z->dataType() != region.to)
    return "accelerate.cast: operand dtype disagrees with the resolved (from, to) pair";
  if (!x->isSameShape(z)) return "accelerate.cast needs identically shaped operands (a cast never broadcasts)";
  return accelerateUtils::accelerateOperandRejection({x, z});
}

Status AccelerateCastPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const int n = static_cast<int>(x->lengthOf());
  if (x->dataType() == DataType::FLOAT32) cblas_scopy(n, x->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1);
  else if (x->dataType() == DataType::DOUBLE) cblas_dcopy(n, x->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1);
  else THROW_EXCEPTION("accelerate.cast: unmapped identity dtype");
  return Status::OK;
}

// ───────────────────────────── AccelerateAxpyPrimitive ─────────────────────────────────────────
// Ported from the deleted axpy.cpp hand file; the scale now comes from the central IDIOM region
// (decodeBinaryIdiomRegion), never kernelspec::describeEagerAxpyScale.

namespace {
// The ELEMENTWISE_BINARY/1 IDIOM region of `call`, decoded once per call through its DelegationCallState.
const ElementwiseBinaryRegion& axpyIdiomRegion(const ResolvedProgramCall& call,
                                               kernelspec::DelegationCallState& state) {
  return state.region<ElementwiseBinaryRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeBinaryIdiomRegion(c); });
}
}  // namespace

std::string AccelerateAxpyPrimitive::capability(const ResolvedProgramCall& call,
                                                const std::vector<NDArray*>& inputs,
                                                const std::vector<NDArray*>& outputs,
                                                kernelspec::DelegationCallState& state) const {
  const ElementwiseBinaryRegion& region = axpyIdiomRegion(call, state);
  if (!region.ok()) return region.reason;
  if (region.idiom != kernelspec::BinaryIdiom::AXPY) return "accelerate.axpy serves only the AXPY idiom";
  if (inputs.size() != (region.idiomScalarOperand ? 3u : 2u) || outputs.size() != 1)
    return "accelerate.axpy needs (x, y[, scale]) and one result";
  using kernelspec::ElementwisePlacement;
  if (region.placements.a != ElementwisePlacement::FULL || region.placements.b != ElementwisePlacement::FULL)
    return "accelerate.axpy needs x and y shaped like the result";
  NDArray* x = inputs[0];
  NDArray* y = inputs[1];
  NDArray* z = outputs[0];
  if (!x->isSameShape(y) || !z->isSameShape(x)) return "accelerate.axpy needs x, y and z of one shape";
  if (region.idiomScalarOperand && inputs[2]->lengthOf() != 1)
    return "accelerate.axpy needs a one-element scale operand";
  // x, y and z admitted together: one shared FLOAT32/DOUBLE dtype, dense C, length fits in int.
  return accelerateUtils::accelerateOperandRejection({x, y, z});
}

Status AccelerateAxpyPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  const ElementwiseBinaryRegion& region = axpyIdiomRegion(call, state);
  NDArray* x = inputs[0];
  NDArray* y = inputs[1];
  NDArray* z = outputs[0];
  // Native reads a tensor scale as e<double>(0) and casts it to Z (ExtraArguments); a bound scale
  // is already held in Z's storage (bindKernelExprTArgInputs).
  const double alpha = region.idiomScalarOperand ? inputs[2]->e<double>(0) : region.idiomScalar;
  const auto n = static_cast<int>(x->lengthOf());
  // ONE vendor function computes z = alpha * y + x, and both BLAS forms update their output in place, so z
  // must already hold one operand. z aliasing x runs z = alpha * y + z (cblas_?axpy). Any other z is staged
  // with y -- a native copy of the operand, as AccelerateSortPrimitive and AccelerateLayoutPrimitive stage
  // theirs, never a second vendor operation (ADR-0184) -- and runs z = 1 * x + alpha * z (catlas_?axpby).
  const bool zIsX = z->buffer() == x->buffer();
  const bool zIsY = z->buffer() == y->buffer();
  if (!zIsX && !zIsY) z->assign(y);
  if (x->dataType() == DataType::FLOAT32) {
    const float a = static_cast<float>(alpha);
    if (zIsX) cblas_saxpy(n, a, y->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1);
    else catlas_saxpby(n, 1.0f, x->bufferAsT<float>(), 1, a, z->bufferAsT<float>(), 1);
  } else {
    if (zIsX) cblas_daxpy(n, alpha, y->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1);
    else catlas_daxpby(n, 1.0, x->bufferAsT<double>(), 1, alpha, z->bufferAsT<double>(), 1);
  }
  return Status::OK;
}

// ───────────────────────────── AccelerateMatmulPrimitive ───────────────────────────────────────
// Byte span [lo, hi) touched by an operand whose strides are all positive (packed c-order
// matrices, the only layout this primitive admits) -- lifted verbatim from matmul.cpp's
// accelerateSpansOverlap, now colocated with the primitive it serves since matmul.cpp is deleted.
static bool accelerateMatmulSpansOverlap(const NDArray* p, const NDArray* q) {
  const auto span = [](const NDArray* a, const uint8_t*& lo, const uint8_t*& hi) {
    LongType last = 0;
    for (int d = 0; d < a->rankOf(); d++) last += (a->sizeAt(d) - 1) * a->strideAt(d);
    const auto element = static_cast<LongType>(DataTypeUtils::sizeOf(a->dataType()));
    lo = static_cast<const uint8_t*>(a->buffer());
    hi = lo + (last + 1) * element;
  };
  const uint8_t *pLo, *pHi, *qLo, *qHi;
  span(p, pLo, pHi);
  span(q, qLo, qHi);
  return pLo < qHi && qLo < pHi;
}

// contract_presentation (kernelspec::decodeContractPresentation, ADR-0159): the executor reshapes every contraction
// operand to rank 2 [rows, cols] when the call's batch is 1, else rank 3 [b, rows, cols] with b in
// {1, batch} -- b == 1 marks an operand SHARED across the batch (a rank-2 weight against a batched
// activation arrives as [1, K, N], not as a bare [K, N]). The fold is read from the call's own
// contract_presentation/extent attributes (RowDispatch.cpp already validated the broadcast at
// classification time -- presentContractOperand's outputPresented[0] == addressing.batch, left/
// right each 1 or that batch), never re-derived from the (already-reshaped) NDArrays' own
// rank/shape: those describe the operands AFTER the central adapter applied this exact fold.

std::string AccelerateMatmulPrimitive::capability(const ResolvedProgramCall& call,
                                                   const std::vector<NDArray*>& inputs,
                                                   const std::vector<NDArray*>& outputs) const {
  if (inputs.size() < 2 || outputs.size() != 1) return "Accelerate matmul needs two operands and one result";
  NDArray* a = inputs[0];
  NDArray* b = inputs[1];
  NDArray* c = outputs[0];
  if (a->isEmpty() || b->isEmpty() || c->isEmpty()) return "matmul operand is empty";
  if (!accelerateUtils::isAccelerateSupported(a->dataType()))
    return "Only " + accelerateUtils::accelerateFamilyTypeNames(accelerateUtils::AccelerateFamily::VECTOR) +
           " are supported by Accelerate BLAS";
  if (a->dataType() != b->dataType() || a->dataType() != c->dataType())
    return "matmul operands and result must share one data type";
  constexpr LongType kIntMax = std::numeric_limits<int>::max();
  if (a->lengthOf() > kIntMax || b->lengthOf() > kIntMax || c->lengthOf() > kIntMax)
    return "CBLAS sizes are int";
  kernelspec::ContractPresentationFold fold;
  const std::string presentationReason = kernelspec::decodeContractPresentation(call, fold);
  if (!presentationReason.empty()) return presentationReason;
  if ((fold.left.batch != 1 && fold.left.batch != fold.output.batch) ||
      (fold.right.batch != 1 && fold.right.batch != fold.output.batch))
    return "matmul batch dims do not broadcast (each side must be 1 or the broadcast batch)";
  if (!accelerateUtils::isContiguous(*a) || !accelerateUtils::isContiguous(*b) || !accelerateUtils::isContiguous(*c))
    return "matmul admits only packed c-contiguous operands (as stored -- a transposed operand is "
           "presented already transposed in storage, per the 'transpose' attribute)";
  if (accelerateMatmulSpansOverlap(c, a) || accelerateMatmulSpansOverlap(c, b))
    return "output must not overlap an input";
  return "";
}

// a and b are only read, but NDArray::sizeAt() and bufferAsT<T>() are non-const members, so the operands are
// taken as NDArray* (what run() holds), not const NDArray*.
template <typename T>
static void accelerateMatmulRunT(NDArray* a, NDArray* b, NDArray* c, bool transA, bool transB,
                                 LongType batch, double alpha, double beta) {
  const T* aBuf = a->bufferAsT<T>();
  const T* bBuf = b->bufferAsT<T>();
  T* cBuf = c->bufferAsT<T>();
  const int M = static_cast<int>(c->sizeAt(-2));
  const int N = static_cast<int>(c->sizeAt(-1));
  const int K = static_cast<int>(transA ? a->sizeAt(-2) : a->sizeAt(-1));
  const int lda = static_cast<int>(a->sizeAt(-1));
  const int ldb = static_cast<int>(b->sizeAt(-1));
  const int ldc = N;
  // Shared (b == 1) operands keep a zero step so every batch iteration re-reads the same slice.
  const LongType aBatch = a->rankOf() == 3 ? a->sizeAt(0) : 1;
  const LongType bBatch = b->rankOf() == 3 ? b->sizeAt(0) : 1;
  const LongType aStep = aBatch == 1 ? 0 : a->sizeAt(-2) * a->sizeAt(-1);
  const LongType bStep = bBatch == 1 ? 0 : b->sizeAt(-2) * b->sizeAt(-1);
  const LongType cStep = static_cast<LongType>(M) * N;
  const CBLAS_TRANSPOSE opA = transA ? CblasTrans : CblasNoTrans;
  const CBLAS_TRANSPOSE opB = transB ? CblasTrans : CblasNoTrans;
  const T alphaT = static_cast<T>(alpha);
  const T betaT = static_cast<T>(beta);
  for (LongType i = 0; i < batch; i++) {
    if constexpr (std::is_same_v<T, float>)
      cblas_sgemm(CblasRowMajor, opA, opB, M, N, K, alphaT, aBuf + i * aStep, lda, bBuf + i * bStep, ldb, betaT,
                  cBuf + i * cStep, ldc);
    else
      cblas_dgemm(CblasRowMajor, opA, opB, M, N, K, alphaT, aBuf + i * aStep, lda, bBuf + i * bStep, ldb, betaT,
                  cBuf + i * cStep, ldc);
  }
}

Status AccelerateMatmulPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                      const std::vector<NDArray*>& outputs) {
  NDArray* a = inputs[0];
  NDArray* b = inputs[1];
  NDArray* c = outputs[0];
  const auto& transpose = callInts(call, "transpose");
  const bool transA = transpose.at(0) != 0;
  const bool transB = transpose.at(1) != 0;
  const LongType batch = c->rankOf() == 3 ? c->sizeAt(0) : 1;
  // Bare CONTRACT/1's own guarantee: alpha=1, beta=0 (this backend registers no CONTRACT_EPILOGUE/1
  // row -- cblas's alpha/beta could honestly serve a LINEAR family, same as MPS's, but only the
  // bare row is registered; see accelerateOps.cpp's header).
  if (a->dataType() == DataType::FLOAT32)
    accelerateMatmulRunT<float>(a, b, c, transA, transB, batch, 1.0, 0.0);
  else
    accelerateMatmulRunT<double>(a, b, c, transA, transB, batch, 1.0, 0.0);
  return Status::OK;
}

// ───────────────────── AcceleratePoolingPrimitive / AccelerateConvolutionPrimitive ─────────────
// Shared WindowRegion -> kernelspec::ConvolutionContract bridge: translates the composed builder's
// resolved geometry into the exact fields accelerateUtils::bnnsPooling2dForward/Rejection and
// bnnsConvolutionForward/Rejection already read (accelerateUtils.cpp, unchanged by this pass). Only
// rank-2 spatial, forward-only regions bridge; everything else sets `reason` and the BNNS rejection
// functions are never reached (capability() checks `region.ok()`/`reason` first).
namespace {
kernelspec::ConvolutionContract windowRegionToConvolutionContract(const WindowRegion& region,
                                                                   kernelspec::ConvolutionExpansion expansion) {
  kernelspec::ConvolutionContract c;
  if (!region.ok()) { c.reason = region.reason; return c; }
  if (region.spatial != 2) { c.reason = "Accelerate BNNS covers spatial rank 2 only"; return c; }
  // Pooling (MAX_POOL/AVG_POOL) has no BNNS backward path registered (addPoolRows registers only
  // forward rows, so a pooling call here is always forwardOnly()); convolution's own backward is
  // the CONV_IM2COL_GEMM_BP windowRegionMapping row below (AccelerateConvolutionPrimitive), which
  // calls this bridge with `expansion` set to the plain forward CONV_IM2COL_GEMM/
  // DEPTHWISE_IM2COL_GEMM tag regardless of direction (ConvolutionContract::expansion never
  // encodes backward-ness; WindowRegion::forwardOnly() does).
  const bool isPool = expansion == kernelspec::ConvolutionExpansion::MAX_POOL ||
                       expansion == kernelspec::ConvolutionExpansion::AVG_POOL;
  if (isPool && !region.forwardOnly()) { c.reason = "Accelerate BNNS pooling covers the forward direction only"; return c; }
  c.expansion = expansion;
  c.rank = kernelspec::ConvSpatialRank::RANK_2D;
  c.isNCHW = region.channelsFirst;
  c.padMode = kernelspec::ConvPadMode::VALID;  // padBefore/padAfter are already resolved values.
  c.wFormat = region.weightLayout;
  c.depthMultiplier = region.depthMultiplier;
  c.hasBias = region.hasBias;
  for (int d = 0; d < 2; ++d) {
    c.kernel[d] = region.kernel[d];
    c.stride[d] = region.strides[d];
    c.dilation[d] = region.dilations.empty() ? 1 : region.dilations[d];
    c.padBefore[d] = region.padsBegin[d];
    c.padAfter[d] = region.padsEnd[d];
  }
  if (expansion == kernelspec::ConvolutionExpansion::AVG_POOL) {
    // windowRegionMapping's own construction (RowDispatch.cpp) sets exclude_pad = (includePad != 0)
    // ? 0 : 1 -- the OPPOSITE polarity of this field's name versus avgPoolIncludePad, confirmed by
    // reading that exact line rather than assuming from the name.
    c.avgPoolIncludePad = region.excludePad == 0;
    c.avgPoolDivides = true;
  }
  return c;
}

// The WINDOW/1 region of `call`, decoded once per call through its DelegationCallState.
const WindowRegion& accelerateWindowRegion(const ResolvedProgramCall& call, kernelspec::DelegationCallState& state) {
  return state.region<WindowRegion>(call, [](const ResolvedProgramCall& c) { return decodeWindowRegion(c); });
}
}  // namespace

// ADR-0159: `region.excludePad` (via the central kernelspec::decodeWindowPoolKind), not
// `call.entry` string matching, tells max apart from average -- windowRegionMapping
// (RowDispatch.cpp) attaches the "exclude_pad" literal ONLY for an average-pool row, so
// `excludePad >= 0` exactly marks one; a max-pool row never carries it. Accelerate's pooling rows
// have no backward (_bp) entry, so only `average` is read here.
std::string AcceleratePoolingPrimitive::capability(const ResolvedProgramCall& call,
                                                    const std::vector<NDArray*>& inputs,
                                                    const std::vector<NDArray*>& outputs,
                                                    kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 1 || outputs.size() != 1) return "Accelerate pooling needs one operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->isEmpty() || z->isEmpty()) return "pooling operand is empty";
  const WindowRegion& region = accelerateWindowRegion(call, state);
  if (!region.ok()) return region.reason;
  const bool avg = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly()).average;
  const auto contract =
      windowRegionToConvolutionContract(region, avg ? kernelspec::ConvolutionExpansion::AVG_POOL
                                                     : kernelspec::ConvolutionExpansion::MAX_POOL);
  if (!contract.supported()) return contract.reason;
  return accelerateUtils::bnnsPooling2dRejection(contract, x, z);
}

Status AcceleratePoolingPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                       const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const WindowRegion& region = accelerateWindowRegion(call, state);
  const bool avg = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly()).average;
  const auto contract = windowRegionToConvolutionContract(
      region, avg ? kernelspec::ConvolutionExpansion::AVG_POOL : kernelspec::ConvolutionExpansion::MAX_POOL);
  accelerateUtils::bnnsPooling2dForward(contract, x, z);
  return Status::OK;
}

// region.roles[0]/[1]/[2] = data/weights/bias input indices (-1 absent), the SAME convention
// cudnnPrimitives.cu's own CONVOLUTION/1 primitive reads (confirmed by reading its capability()/
// run() directly rather than assumed from the WindowRegion comment alone).
std::string AccelerateConvolutionPrimitive::capability(const ResolvedProgramCall& call,
                                                        const std::vector<NDArray*>& inputs,
                                                        const std::vector<NDArray*>& outputs,
                                                        kernelspec::DelegationCallState& state) const {
  const WindowRegion& region = accelerateWindowRegion(call, state);
  if (!region.ok()) return region.reason;
  // Read the row's own expansion (region.expansion, RowDispatch.h: "every vendor
  // primitive reads region.expansion directly instead of re-deriving an op-kind tag") rather than
  // assume CONV_IM2COL_GEMM -- this primitive also serves conv1d (rank 1), depthwise_conv2d
  // (DEPTHWISE_IM2COL_GEMM) and conv2d_bp (CONV_IM2COL_GEMM_BP) rows, registered in
  // accelerateOps.cpp, over the SAME accelerateUtils::bnnsConvolutionForward/Rejection call the
  // deleted conv1d.cpp/depthwise_conv2d.cpp PLATFORM_IMPL pairs ran directly (accelerateUtils.h
  // documents that call as "the BNNS convolution path shared by conv1d / conv2d /
  // depthwise_conv2d") and the new accelerateUtils::bnnsConvolutionBackward/Rejection for conv2d_bp.
  if (region.expansion != kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM &&
      region.expansion != kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM_BP &&
      region.expansion != kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM)
    return "Accelerate CONVOLUTION row only covers CONV_IM2COL_GEMM(_BP) and DEPTHWISE_IM2COL_GEMM";
  if (region.expansion == kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM && region.depthMultiplier != 0)
    return "Accelerate CONVOLUTION row: a CONV_IM2COL_GEMM call cannot carry a depth multiplier";
  if (region.roles.size() < 2 || region.roles[0] < 0 || region.roles[1] < 0)
    return "Accelerate CONVOLUTION region has no data/weights role";
  const size_t dataIdx = static_cast<size_t>(region.roles[0]);
  const size_t weightsIdx = static_cast<size_t>(region.roles[1]);
  if (dataIdx >= inputs.size() || weightsIdx >= inputs.size())
    return "Accelerate CONVOLUTION role index out of range";
  NDArray* x = inputs[dataIdx];
  NDArray* w = inputs[weightsIdx];
  if (x == nullptr || w == nullptr) return "Accelerate CONVOLUTION: missing data/weights operand";

  if (region.forwardOnly()) {
    if (outputs.size() != 1) return "Accelerate convolution needs exactly one result";
    NDArray* z = outputs[0];
    if (z == nullptr) return "Accelerate CONVOLUTION: missing output";
    NDArray* bias = nullptr;
    if (region.roles.size() > 2 && region.roles[2] >= 0) {
      const size_t biasIdx = static_cast<size_t>(region.roles[2]);
      if (biasIdx >= inputs.size()) return "Accelerate CONVOLUTION bias role index out of range";
      bias = inputs[biasIdx];
    }
    const auto contract = windowRegionToConvolutionContract(region, region.expansion);
    if (!contract.supported()) return contract.reason;
    return accelerateUtils::bnnsConvolutionRejection(contract, x, w, bias, z);
  }

  // Backward (conv2d_bp, CONV_IM2COL_GEMM_BP): region.extended = {pointwise, gradient (gradO's
  // INPUT index), dataGradientOutput, weightGradientOutput, pointwiseGradientOutput,
  // biasGradientOutput} -- the *Output entries are OUTPUT indices (ADR-0159; mirrors cuDNN's own
  // CONVOLUTION/1 backward decode, cudnnPrimitives.cu, substituting
  // accelerateUtils::bnnsConvolutionBackwardRejection for cuDNN's descriptor checks).
  if (region.expansion != kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM_BP)
    return "Accelerate CONVOLUTION backward row only covers CONV_IM2COL_GEMM_BP";
  if (region.extended.size() < 6) return "Accelerate CONVOLUTION backward region has incomplete extended roles";
  if (region.extended[1] < 0 || static_cast<size_t>(region.extended[1]) >= inputs.size())
    return "Accelerate CONVOLUTION backward has no upstream gradient (gradO) role";
  NDArray* gradO = inputs[static_cast<size_t>(region.extended[1])];
  NDArray* gradI = (region.extended[2] >= 0 && static_cast<size_t>(region.extended[2]) < outputs.size())
                        ? outputs[static_cast<size_t>(region.extended[2])]
                        : nullptr;
  NDArray* gradW = (region.extended[3] >= 0 && static_cast<size_t>(region.extended[3]) < outputs.size())
                        ? outputs[static_cast<size_t>(region.extended[3])]
                        : nullptr;
  NDArray* gradB = (region.extended[5] >= 0 && static_cast<size_t>(region.extended[5]) < outputs.size())
                        ? outputs[static_cast<size_t>(region.extended[5])]
                        : nullptr;
  const auto contract = windowRegionToConvolutionContract(region, kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM);
  if (!contract.supported()) return contract.reason;
  return accelerateUtils::bnnsConvolutionBackwardRejection(contract, x, w, gradO, gradI, gradW, gradB);
}

Status AccelerateConvolutionPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                           const std::vector<NDArray*>& outputs,
                                           kernelspec::DelegationCallState& state) {
  const WindowRegion& region = accelerateWindowRegion(call, state);
  NDArray* x = inputs[static_cast<size_t>(region.roles[0])];
  NDArray* w = inputs[static_cast<size_t>(region.roles[1])];

  if (region.forwardOnly()) {
    NDArray* bias = (region.roles.size() > 2 && region.roles[2] >= 0)
                        ? inputs[static_cast<size_t>(region.roles[2])]
                        : nullptr;
    NDArray* z = outputs[0];
    const auto contract = windowRegionToConvolutionContract(region, region.expansion);
    accelerateUtils::bnnsConvolutionForward(contract, x, w, bias, z);
    return Status::OK;
  }

  NDArray* gradO = inputs[static_cast<size_t>(region.extended[1])];
  NDArray* gradI = region.extended[2] >= 0 ? outputs[static_cast<size_t>(region.extended[2])] : nullptr;
  NDArray* gradW = region.extended[3] >= 0 ? outputs[static_cast<size_t>(region.extended[3])] : nullptr;
  NDArray* gradB = region.extended[5] >= 0 ? outputs[static_cast<size_t>(region.extended[5])] : nullptr;
  const auto contract = windowRegionToConvolutionContract(region, kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM);
  accelerateUtils::bnnsConvolutionBackward(contract, x, w, gradO, gradI, gradW, gradB);
  return Status::OK;
}

#else  // !HAVE_ACCELERATE -- every method throws; nothing is ever registered without the framework.

#define SD_ACCELERATE_PRIMITIVE_STUBS(Name)                                                                      \
  std::string Name::capability(const ResolvedProgramCall&, const std::vector<NDArray*>&,                        \
                               const std::vector<NDArray*>&) const {                                             \
    return "HAVE_ACCELERATE is not compiled in";                                                                 \
  }                                                                                                               \
  Status Name::run(const ResolvedProgramCall&, const std::vector<NDArray*>&, const std::vector<NDArray*>&) {    \
    THROW_EXCEPTION(#Name "::run called without HAVE_ACCELERATE");                                               \
    return Status::KERNEL_FAILURE;                                                                               \
  }

// The classes on StatefulVendorPrimitive implement only the state forms of capability()/run().
#define SD_ACCELERATE_STATEFUL_PRIMITIVE_STUBS(Name)                                                             \
  std::string Name::capability(const ResolvedProgramCall&, const std::vector<NDArray*>&,                        \
                               const std::vector<NDArray*>&, kernelspec::DelegationCallState&) const {          \
    return "HAVE_ACCELERATE is not compiled in";                                                                 \
  }                                                                                                               \
  Status Name::run(const ResolvedProgramCall&, const std::vector<NDArray*>&, const std::vector<NDArray*>&,      \
                   kernelspec::DelegationCallState&) {                                                          \
    THROW_EXCEPTION(#Name "::run called without HAVE_ACCELERATE");                                               \
    return Status::KERNEL_FAILURE;                                                                               \
  }

SD_ACCELERATE_PRIMITIVE_STUBS(AccelerateUnaryMathPrimitive)
SD_ACCELERATE_STATEFUL_PRIMITIVE_STUBS(AccelerateBinaryMathPrimitive)
SD_ACCELERATE_STATEFUL_PRIMITIVE_STUBS(AccelerateActivationPrimitive)
SD_ACCELERATE_STATEFUL_PRIMITIVE_STUBS(AccelerateReducePrimitive)
SD_ACCELERATE_PRIMITIVE_STUBS(AccelerateIndexReducePrimitive)
SD_ACCELERATE_PRIMITIVE_STUBS(AccelerateFillPrimitive)
SD_ACCELERATE_PRIMITIVE_STUBS(AccelerateMatmulPrimitive)
SD_ACCELERATE_STATEFUL_PRIMITIVE_STUBS(AcceleratePoolingPrimitive)
SD_ACCELERATE_STATEFUL_PRIMITIVE_STUBS(AccelerateConvolutionPrimitive)
#undef SD_ACCELERATE_PRIMITIVE_STUBS
#undef SD_ACCELERATE_STATEFUL_PRIMITIVE_STUBS

#endif  // HAVE_ACCELERATE

}  // namespace accelerate
}  // namespace platforms
}  // namespace ops
}  // namespace sd
