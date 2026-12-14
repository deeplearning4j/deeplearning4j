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

#include <array/DataTypeUtils.h>
#include <array/ScalarOperandTypes.h>
#include <execution/KernelStatusRecord.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/IndexReadProgram.h>
#include <graph/kernelspec/IntegralFloatBodySignature.h>
#include <graph/kernelspec/IntegralPromotedComputeType.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowTyping.h>
#include <graph/kernelspec/TransientElementwiseRow.h>
#include <graph/kernelspec/WidenedScalarSignature.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/clip_bound_words.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/float8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <type_traits>

namespace sd {
namespace kernelspec {

DtypeClass dtypeClassOf(DataType type) {
  switch (type) {
    case DataType::BOOL:
      return DtypeClass::BOOL;
    case DataType::INT8:
    case DataType::INT16:
    case DataType::INT32:
    case DataType::INT64:
    case DataType::UINT8:
    case DataType::UINT16:
    case DataType::UINT32:
    case DataType::UINT64:
      return DtypeClass::INTEGER;
    case DataType::FLOAT32:
    case DataType::DOUBLE:
      return DtypeClass::FLOAT;
    case DataType::HALF:
    case DataType::HALF2:
    case DataType::BFLOAT16:
      return DtypeClass::NARROW_FLOAT;
    case DataType::FLOAT8:
    case DataType::FLOAT8_E5M2:
      return DtypeClass::FP8;
    case DataType::QINT8:
    case DataType::QINT16:
      return DtypeClass::QUANTIZED;
    default:
      // UNKNOWN, UTF8/16/32, and any future addition this mapping has not
      // yet classified: no domain lookup applies.
      return DtypeClass::COUNT;
  }
}

const char* dtypeClassName(DtypeClass cls) {
  switch (cls) {
    case DtypeClass::BOOL:
      return "BOOL";
    case DtypeClass::INTEGER:
      return "INTEGER";
    case DtypeClass::FLOAT:
      return "FLOAT";
    case DtypeClass::NARROW_FLOAT:
      return "NARROW_FLOAT";
    case DtypeClass::FP8:
      return "FP8";
    case DtypeClass::QUANTIZED:
      return "QUANTIZED";
    default:
      return "NONE";
  }
}

const char* dtypeDomainModeName(DtypeDomainMode mode) {
  switch (mode) {
    case DtypeDomainMode::UNDECLARED:
      return "UNDECLARED";
    case DtypeDomainMode::NATIVE:
      return "NATIVE";
    case DtypeDomainMode::PROMOTE:
      return "PROMOTE";
    case DtypeDomainMode::STORAGE_ONLY:
      return "STORAGE_ONLY";
    case DtypeDomainMode::REJECT:
      return "REJECT";
    default:
      return "UNDECLARED";
  }
}

bool exprOpMovesBitsOnly(ExprOp op) {
  switch (op) {
    case ExprOp::INPUT:
    case ExprOp::SCALAR_PARAM:
    case ExprOp::CONST_F:
    case ExprOp::SELECT:
    case ExprOp::BITCAST:
      return true;
    default:
      return false;
  }
}

bool exprOpIsComparison(ExprOp op) {
  switch (op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
      return true;
    default:
      return false;
  }
}

ExprLiteral resolveExprLiteral(double value, DataType boundCompute, bool integral) {
  ExprLiteral literal;
  literal.present = true;
  literal.value = value;
  literal.type = boundCompute;
  literal.integral = integral;
  if (integral) literal.bits = integralConstantBits(value, boundCompute);
  return literal;
}

ExprLiteral resolveExprLiteral(const ExprNode& node, double value, DataType boundCompute, bool integral) {
  uint64_t carrierBits = 0;
  if (!positionCarrierConstantBits(node, carrierBits)) {
    // A precision-scoped constant (ExprNode::computeType, KernelExpr.h) is
    // materialized at its own declared type, exactly as its arithmetic
    // neighbours are evaluated (composeExprGraph's computeWidth, every lane's
    // node-policy scope). Resolving it at the row's ambient compute instead
    // rounded a DOUBLE composition's coefficients to FLOAT32 inside an F32 row
    // (lgamma's gammaCody/Stirling terms) before any double arithmetic ran.
    // A scoped node's own type decides whether its constant is integral (an
    // explicit ExprOp::CONVERT pair, ADR-0165 Decision 1, leaves the scope).
    const bool scoped = node.computeType != DataType::UNKNOWN;
    const DataType compute = scoped ? node.computeType : boundCompute;
    return resolveExprLiteral(value, compute, scoped ? elementTypeInfo(compute).isInteger() : integral);
  }
  ExprLiteral literal;
  literal.present = true;
  literal.value = value;
  literal.integral = true;
  literal.positionCarrier = true;
  literal.type = DataType::INT64;
  literal.bits = carrierBits;
  return literal;
}

ExprCompareOrder resolveExprCompareOrder(bool positionOperand, bool integral, DataType boundCompute) {
  ExprCompareOrder order;
  if (positionOperand) {
    order.domain = ExprCompareDomain::SIGNED;
    order.type = DataType::INT64;
    return order;
  }
  order.type = boundCompute;
  if (!integral)
    order.domain = ExprCompareDomain::FLOAT;
  else
    order.domain =
        elementTypeInfo(boundCompute).comparesUnsigned() ? ExprCompareDomain::UNSIGNED : ExprCompareDomain::SIGNED;
  return order;
}

namespace {

std::string nodeError(size_t index, ExprOp op, const char* problem) {
  return "KernelExpr node " + std::to_string(index) + " (" + exprOpName(op) + ") " + problem;
}

std::string dtypeTuple(const std::vector<DataType>& inputTypes, DataType outputType) {
  std::string tuple = "(";
  for (size_t i = 0; i < inputTypes.size(); ++i) {
    if (i > 0) tuple += ", ";
    tuple += kernelDTypeMaskName(kernelDTypeBit(inputTypes[i]));
  }
  return tuple + ") -> " + kernelDTypeMaskName(kernelDTypeBit(outputType));
}

// The KernelExpr INTEGRAL contract: native C++ integral promotion. Every one
// of INT8/UINT8/INT16/UINT16/BOOL promotes to signed `int` the moment it
// reaches a raw operator (+ - * unary- comparisons ?: && || ! & | ^ ~ << >>);
// a value narrows back to the storage type only at an explicit cast, a
// function-call boundary, or the op's own return. KernelSpec mirrors that by
// computing these five at INT32 (RowDispatchSelect.cpp's describeMap rewrites
// the body, composeIntegralPromotionGraph, so every lane still renders a
// function-boundary/width-defined node at the right width). INT32/UINT32/
// INT64/UINT64 do not promote in C++ (int can represent every INT8/UINT8/
// INT16/UINT16/BOOL value, but not every INT32/UINT32/INT64/UINT64 one) and
// compute at their own storage type unchanged, exactly as before.
// integralPromotedComputeType itself now lives in the shared
// graph/kernelspec/IntegralPromotedComputeType.h (ADR-0166 Section 8): this
// file's own copy, formerly named integralPromotedCompute and duplicated
// identically in KernelExprMath.cpp, is consolidated there; every call site
// below is renamed to the shared name.

}  // namespace

bool signatureCovers(const KernelTypeSignature& signature, const std::vector<DataType>& inputTypes,
                     DataType outputType) {
  if (signature.inputs.size() != inputTypes.size()) return false;
  // A call with no tensor operand (a zero-input row's generator: tri) has no input to key on: output 0's dtype keys
  // the variant (KernelSpec.cpp signaturesOverlap), whose output rule validation pins to ANY_IN_MASK.
  if (inputTypes.empty())
    return signature.outputRule == KernelOutputRule::ANY_IN_MASK &&
           (kernelDTypeBit(outputType) & signature.output) != 0;
  for (size_t i = 0; i < inputTypes.size(); ++i) {
    if ((kernelDTypeBit(inputTypes[i]) & signature.inputs[i]) == 0) return false;
    if (signature.sameInputTypes && inputTypes[i] != inputTypes[0]) return false;
  }
  if (signature.outputRule == KernelOutputRule::SAME_AS_INPUT0) return outputType == inputTypes[0];
  return (kernelDTypeBit(outputType) & signature.output) != 0;
}

namespace {

// True when node `index` of `nodes` holds a value no float operation produced:
// a leaf, or a SELECT between such values. Data movement keeps every bit on
// every registered environment (DeviceProfile.h's FloatEnvironment).
bool storedFloatValue(const std::vector<ExprNode>& nodes, int32_t index) {
  if (index < 0 || static_cast<size_t>(index) >= nodes.size()) return false;
  const ExprNode& node = nodes[static_cast<size_t>(index)];
  switch (node.op) {
    case ExprOp::INPUT:
    case ExprOp::SCALAR_PARAM:
    case ExprOp::CONST_F:
    case ExprOp::INPUT_SHIFTED: return true;
    case ExprOp::SELECT: return storedFloatValue(nodes, node.b) && storedFloatValue(nodes, node.c);
    default: return false;
  }
}

bool literalNode(const std::vector<ExprNode>& nodes, int32_t index) {
  return index >= 0 && static_cast<size_t>(index) < nodes.size() &&
         nodes[static_cast<size_t>(index)].op == ExprOp::CONST_F;
}

// The interval of trunc(x / y) over x in `a` and y in `b`, b excluding 0:
// x / y is monotone in each argument there, so the corners bound it.
ExprBound truncatedQuotientBound(const ExprBound& a, const ExprBound& b) {
  const double corners[4] = {a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi};
  ExprBound out{std::trunc(corners[0]), std::trunc(corners[0])};
  for (double corner : corners) {
    out.lo = std::min(out.lo, std::trunc(corner));
    out.hi = std::max(out.hi, std::trunc(corner));
  }
  return out;
}

}  // namespace

std::vector<ExprBound> exprIntegerBounds(const ExprGraph& graph, int width, const std::vector<ExprBound>* inputs,
                                         LongType positionLeafLimit, const ExprBound* positionCarrier) {
  // Either signedness: the least signed and the greatest unsigned value.
  const ExprBound range{-std::ldexp(1.0, width - 1), std::ldexp(1.0, width) - 1.0};
  const auto& nodes = graph.nodes();
  std::vector<ExprBound> bounds(nodes.size(), range);
  const auto at = [&](int32_t child) { return child >= 0 ? bounds[static_cast<size_t>(child)] : range; };
  const auto magnitude = [](const ExprBound& x) { return std::max(std::fabs(x.lo), std::fabs(x.hi)); };
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const ExprBound x = at(node.a), y = at(node.b);
    ExprBound out = range;
    switch (node.op) {
      case ExprOp::INPUT:
      case ExprOp::INPUT_SHIFTED:
        if (inputs != nullptr && node.index >= 0 && static_cast<size_t>(node.index) < inputs->size())
          out = (*inputs)[static_cast<size_t>(node.index)];
        break;
      case ExprOp::CONST_F:
        // A position-carrier infinity is the stated carrier's extreme (narrowPositionCarrierSentinel).
        if (node.positionCarrierConst && std::isinf(node.f) && positionCarrier != nullptr)
          out = node.f > 0.0 ? ExprBound{positionCarrier->hi, positionCarrier->hi}
                             : ExprBound{positionCarrier->lo, positionCarrier->lo};
        else
          out = {node.f, node.f};
        break;
      case ExprOp::NEG: out = {-x.hi, -x.lo}; break;
      case ExprOp::ABS:
        out = x.lo >= 0.0 ? x : x.hi <= 0.0 ? ExprBound{-x.hi, -x.lo} : ExprBound{0.0, magnitude(x)};
        break;
      case ExprOp::ADD: out = {x.lo + y.lo, x.hi + y.hi}; break;
      case ExprOp::SUB: out = {x.lo - y.hi, x.hi - y.lo}; break;
      case ExprOp::MUL: {
        const double products[4] = {x.lo * y.lo, x.lo * y.hi, x.hi * y.lo, x.hi * y.hi};
        out = {products[0], products[0]};
        for (double product : products) {
          out.lo = std::min(out.lo, product);
          out.hi = std::max(out.hi, product);
        }
        break;
      }
      // The INTEGRAL DIV: truncating, x / 0 = 0, so |x / y| <= |x| always.
      case ExprOp::DIV:
        if (y.lo > 0.0 || y.hi < 0.0) out = truncatedQuotientBound(x, y);
        else out = {-magnitude(x), magnitude(x)};
        break;
      // The dividend-sign remainder: no larger than the dividend, and below
      // the divisor's magnitude when the divisor is never 0.
      case ExprOp::FMOD: {
        const double limit = y.lo > 0.0 || y.hi < 0.0 ? magnitude(y) - 1.0 : magnitude(x);
        out = {x.lo >= 0.0 ? 0.0 : -std::min(-x.lo, limit), x.hi <= 0.0 ? 0.0 : std::min(x.hi, limit)};
        break;
      }
      case ExprOp::MIN: out = {std::min(x.lo, y.lo), std::min(x.hi, y.hi)}; break;
      case ExprOp::MAX: out = {std::max(x.lo, y.lo), std::max(x.hi, y.hi)}; break;
      case ExprOp::SELECT: {
        const ExprBound z = at(node.c);
        out = {std::min(y.lo, z.lo), std::max(y.hi, z.hi)};
        break;
      }
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE:
      case ExprOp::AND:
      case ExprOp::OR:
      case ExprOp::NOT: out = {0.0, 1.0}; break;
      // Integer-valued already.
      case ExprOp::FLOOR:
      case ExprOp::CEIL:
      case ExprOp::ROUND:
      case ExprOp::RINT:
      case ExprOp::TRUNC: out = x; break;
      // A position leaf: a coordinate below its extent, the extent, or a position among the reduced elements, each
      // within the dispatch's largest element count or extent when the caller states it.
      case ExprOp::OUTPUT_COORD:
      case ExprOp::OUTPUT_EXTENT:
      case ExprOp::REDUCE_POSITION:
        if (positionLeafLimit >= 0) out = {0.0, static_cast<double>(positionLeafLimit)};
        break;
      case ExprOp::BIT_AND:
        if (x.lo >= 0.0 && y.lo >= 0.0) out = {0.0, std::min(x.hi, y.hi)};
        else if (x.lo >= 0.0) out = {0.0, x.hi};
        else if (y.lo >= 0.0) out = {0.0, y.hi};
        break;
      default: break;
    }
    // A value the arithmetic could carry outside the type wraps into it.
    if (std::isnan(out.lo) || std::isnan(out.hi) || out.lo < range.lo || out.hi > range.hi) out = range;
    bounds[i] = out;
  }
  return bounds;
}

std::string floatEnvironmentNodeRejection(const DeviceProfile& device, const ExprGraph& graph, int32_t index,
                                          bool comparesOnBits, const char* laneName) {
  const FloatEnvironment& environment = device.floatEnvironment;
  const auto& nodes = graph.nodes();
  if (environment.native() || index < 0 || static_cast<size_t>(index) >= nodes.size()) return "";
  const ExprNode& node = nodes[static_cast<size_t>(index)];
  const auto decline = [&](const char* why) {
    return std::string(laneName != nullptr ? laneName : "lane") + " cannot emit " + exprOpName(node.op) +
           " on device " + (device.deviceId.empty() ? device.engine : device.deviceId) + ": " + why;
  };
  if (!environment.preservesInfNan) {
    switch (node.op) {
      // Data movement, logical ops and comparisons (decided on bit patterns
      // below) carry an infinity or NaN through unchanged.
      case ExprOp::INPUT:
      case ExprOp::SCALAR_PARAM:
      case ExprOp::CONST_F:
      case ExprOp::INPUT_SHIFTED:
      case ExprOp::INPUT_GATHER:
      case ExprOp::POSITION_WORD:
      // OUTPUT_COORD is a pure data-movement leaf too (an exact non-negative
      // count, converted to float by the lane's own int-to-float cast): it
      // can never itself be an infinity or NaN, so a device that cannot
      // preserve an infinity/NaN THROUGH arithmetic has nothing to lose here.
      case ExprOp::OUTPUT_COORD:
      // OUTPUT_EXTENT is the output's own axis extent, a constant of the call converted the same way: an exact
      // non-negative count, never itself an infinity or NaN.
      case ExprOp::OUTPUT_EXTENT:
      // SCALAR_INTEGRAL is an exact integer of the call converted the same way: never itself an infinity or NaN.
      case ExprOp::SCALAR_INTEGRAL:
      // REDUCE_POSITION is the same pure data-movement leaf as OUTPUT_COORD, just over a REDUCE
      // pass's own reduced axes instead of the output's: an exact non-negative count, never itself
      // an infinity or NaN.
      case ExprOp::REDUCE_POSITION:
      case ExprOp::SELECT:
      case ExprOp::BITCAST:
      case ExprOp::AND:
      case ExprOp::OR:
      case ExprOp::NOT:
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE:
      case ExprOp::TRUTH:
      case ExprOp::BOUNDED_LOOP:
      case ExprOp::LOOP_RESULT:
      case ExprOp::LOOP_CARRIED: break;
      default:
        return decline("the device may assume no operand or result is an infinity or NaN, so no float operation "
                       "keeps native's IEEE result for them");
    }
  }
  if (!environment.comparisonsPreserveSubnormals || !environment.preservesInfNan) {
    switch (node.op) {
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE:
      case ExprOp::TRUTH:
        if (!comparesOnBits)
          return decline("the device's comparisons are not IEEE-exact (subnormal flushing or NaN folding) and the "
                         "lane offers no BITCAST conversion lane to decide them on bit patterns "
                         "(KernelExprEmitter.h's LaneBitPredicates)");
        break;
      case ExprOp::MIN:
      case ExprOp::MAX:
        // composedBody expands every mapped MIN / MAX into SELECT over CMP on
        // this device; one left here sits beside a BOUNDED_LOOP the expansion
        // cannot re-compose, and the lane's primitive compares in the
        // device's flushing comparison.
        return decline("the device's comparisons flush subnormals and this MIN / MAX could not be expanded into "
                       "SELECT over bit-pattern comparisons");
      default: break;
    }
  }
  if (node.op == ExprOp::BITCAST && !storedFloatValue(nodes, node.a)) {
    if (!environment.arithmeticPreservesSubnormals)
      return decline("the device's arithmetic flushes subnormals, and the bit pattern of a computed float differs "
                     "from native's by a whole pattern, not by a value below the smallest normal");
    if (!environment.preservesSignedZero)
      return decline("the device may drop the sign of a zero, which the bit pattern of a computed float shows");
  }
  if (!environment.preservesSignedZero) {
    switch (node.op) {
      case ExprOp::DIV:
        if (literalNode(nodes, node.b) && nodes[static_cast<size_t>(node.b)].f != 0.0) break;
        return decline("the device may drop the sign of a zero divisor, and x / -0 is -inf where x / +0 is +inf");
      case ExprOp::POW: {
        if (literalNode(nodes, node.b)) {
          const double exponent = nodes[static_cast<size_t>(node.b)].f;
          const bool negativeOddInteger =
              exponent < 0.0 && std::floor(exponent) == exponent && std::fmod(exponent, 2.0) != 0.0;
          if (!negativeOddInteger) break;
        }
        return decline("the device may drop the sign of a zero base, and pow(-0, y) is -inf where pow(+0, y) is "
                       "+inf for a negative odd integer y");
      }
      case ExprOp::ATAN2:
        return decline("the device may drop the sign of a zero operand, and atan2(+0, -0) is pi where atan2(+0, +0) "
                       "is 0");
      default: break;
    }
  }
  return "";
}

ExprWalkPlan planExprWalk(const ExprGraph& graph) {
  ExprWalkPlan plan;
  plan.error = graph.validate();
  if (!plan.ok()) {
    plan.error = "invalid KernelExpr: " + plan.error;
    return plan;
  }

  const auto& nodes = graph.nodes();
  plan.reachable.assign(nodes.size(), 0);
  plan.booleanValue.assign(nodes.size(), 0);
  plan.positionValue.assign(nodes.size(), 0);
  plan.nodeType.assign(nodes.size(), DataType::UNKNOWN);
  for (int32_t k = 0; k < graph.outputCount(); ++k) plan.reachable[static_cast<size_t>(graph.outputIndex(k))] = 1;
  // Children have smaller indices than their parents, so one descending pass
  // marks everything the outputs read.
  for (size_t i = nodes.size(); i-- > 0;) {
    if (!plan.reachable[i]) continue;
    const ExprNode& node = nodes[i];
    for (int32_t child : {node.a, node.b, node.c})
      if (child >= 0) plan.reachable[static_cast<size_t>(child)] = 1;
    // BOUNDED_LOOP is leaf-like (arity 0: no ordinary a/b/c children), but
    // its ExprLoopBody::initialValues are genuine outer-graph dependencies
    // (the values fed into the loop on iteration 0) -- without this, a
    // reachable BOUNDED_LOOP node would leave them unmarked, and emitExpr
    // would read an unevaluated values[srcIndex] when seeding the loop.
    if (node.op == ExprOp::BOUNDED_LOOP) {
      for (int32_t srcIndex : graph.loopBody(static_cast<int32_t>(i)).initialValues)
        if (srcIndex >= 0) plan.reachable[static_cast<size_t>(srcIndex)] = 1;
    }
    // INPUT_GATHER is likewise leaf-like: its ExprGather::axisValues are
    // genuine outer-graph dependencies (the coordinates read before the
    // gather itself), same reasoning as BOUNDED_LOOP::initialValues above --
    // without this, a reachable INPUT_GATHER node would leave its own axis
    // coordinates unmarked, and emitExpr would read an unevaluated
    // values[srcIndex] when building gatherCoords.
    if (node.op == ExprOp::INPUT_GATHER) {
      for (int32_t srcIndex : graph.gatherInfo(static_cast<int32_t>(i)).axisValues)
        if (srcIndex >= 0) plan.reachable[static_cast<size_t>(srcIndex)] = 1;
    }
  }

  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i]) continue;
    const ExprNode& node = nodes[i];
    auto isBoolean = [&](int32_t child) { return plan.booleanValue[static_cast<size_t>(child)] != 0; };
    switch (node.op) {
      case ExprOp::INPUT:
      case ExprOp::SCALAR_PARAM:
      case ExprOp::CONST_F:
        break;
      case ExprOp::NOT:
        if (!isBoolean(node.a)) {
          plan.error = nodeError(i, node.op, "requires a boolean operand");
          return plan;
        }
        plan.booleanValue[i] = 1;
        break;
      case ExprOp::AND:
      case ExprOp::OR:
        if (!isBoolean(node.a) || !isBoolean(node.b)) {
          plan.error = nodeError(i, node.op, "requires boolean operands");
          return plan;
        }
        plan.booleanValue[i] = 1;
        break;
      case ExprOp::SELECT:
        if (!isBoolean(node.a)) {
          plan.error = nodeError(i, node.op, "requires a boolean condition");
          return plan;
        }
        if (isBoolean(node.b) != isBoolean(node.c)) {
          plan.error = nodeError(i, node.op, "has one boolean and one numeric branch");
          return plan;
        }
        plan.booleanValue[i] = isBoolean(node.b) ? 1 : 0;
        break;
      case ExprOp::LOOP_CARRIED:
        // This graph's own loopCarried(slot, isBoolean) declaration -- see
        // KernelExpr.h's ExprGraph::loopCarried doc comment for why a body
        // graph cannot infer this any other way.
        plan.booleanValue[i] = graph.loopCarriedIsBoolean(node.index) ? 1 : 0;
        break;
      case ExprOp::BOUNDED_LOOP:
        // Never read directly (LOOP_RESULT indexes graph.loopBody(node.a),
        // not values[i]); numeric is an arbitrary but harmless default.
        plan.booleanValue[i] = 0;
        break;
      case ExprOp::LOOP_RESULT: {
        const ExprLoopBody& loopDef = graph.loopBody(node.a);
        plan.booleanValue[i] = loopDef.body.loopCarriedIsBoolean(node.index) ? 1 : 0;
        break;
      }
      case ExprOp::CONVERT:
        // Unlike every other ExprOp, whether a CONVERT node is
        // boolean-producing depends on its own target dtype
        // (exprConvertTarget), not on the op alone -- exprOpIsBooleanProducing
        // cannot answer this, so it is decided here directly rather than
        // through that op-only function.
        if (node.a >= 0 && isBoolean(node.a)) {
          plan.error = nodeError(i, node.op, "requires a numeric operand");
          return plan;
        }
        plan.booleanValue[i] = exprConvertTarget(node) == DataType::BOOL ? 1 : 0;
        break;
      default:
        // Every other op, comparisons included, reads numeric operands.
        for (int32_t child : {node.a, node.b, node.c}) {
          if (child >= 0 && isBoolean(child)) {
            plan.error = nodeError(i, node.op, "requires numeric operands");
            return plan;
          }
        }
        // Comparisons and TRUTH (a numeric operand's truth value).
        plan.booleanValue[i] = exprOpIsComparison(node.op) || node.op == ExprOp::TRUTH ? 1 : 0;
        break;
    }
  }
  propagateExprPositions(graph, plan, false);
  return plan;
}

void propagateExprPositions(const ExprGraph& graph, ExprWalkPlan& plan, bool integralCoordinates) {
  const auto& nodes = graph.nodes();
  plan.positionValue.assign(nodes.size(), 0);
  plan.nodeType.assign(nodes.size(), DataType::UNKNOWN);
  // Positions: REDUCE_POSITION's value and a positionCarrierConst literal (both always INT64,
  // ADR-0154), an INTEGRAL walk's OUTPUT_COORD / OUTPUT_EXTENT (`integralCoordinates`: native
  // coordinate arithmetic runs in INT64, never in a narrow storage type), and every numeric node or
  // SELECT whose operands include one. A boolean node is never a position; its operands' positions
  // stay readable through isPosition.
  auto isPosition = [&](int32_t child) { return child >= 0 && plan.positionValue[static_cast<size_t>(child)] != 0; };
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i]) continue;
    if (plan.booleanValue[i] != 0) continue;
    const ExprNode& node = nodes[i];
    switch (node.op) {
      case ExprOp::REDUCE_POSITION:
        plan.positionValue[i] = 1;
        break;
      case ExprOp::OUTPUT_COORD:
      case ExprOp::OUTPUT_EXTENT:
      // The call's runtime integral scalars (KernelExpr.h), and the leaves the restatement turns into them: an INT64
      // position under an INTEGRAL walk. Under a float walk no position (it promotes nothing beside it); the typed plan
      // still holds it as the exact INT64 (nodeType below, KernelExprTyping.cpp), which each consumer converts.
      case ExprOp::SCALAR_INTEGRAL:
      case ExprOp::INPUT_EXTENT:
      case ExprOp::ARG_PARAM:
        plan.positionValue[i] = integralCoordinates ? 1 : 0;
        break;
      case ExprOp::CONST_F:
        plan.positionValue[i] = node.positionCarrierConst ? 1 : 0;
        break;
      case ExprOp::SELECT:
        plan.positionValue[i] = isPosition(node.b) || isPosition(node.c) ? 1 : 0;
        break;
      case ExprOp::INPUT:
      case ExprOp::SCALAR_PARAM:
      case ExprOp::LOOP_CARRIED:
      case ExprOp::BOUNDED_LOOP:
      case ExprOp::LOOP_RESULT:
      case ExprOp::INPUT_GATHER:
        break;
      default:
        plan.positionValue[i] = isPosition(node.a) || isPosition(node.b) || isPosition(node.c) ? 1 : 0;
        break;
    }
  }
  // Each node's own type, where the graph decides it (ExprWalkPlan::nodeType).
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i]) continue;
    if (plan.booleanValue[i] != 0)
      plan.nodeType[i] = DataType::BOOL;
    else if (plan.positionValue[i] != 0 || exprOpIsIntegralCallValue(nodes[i].op))
      plan.nodeType[i] = DataType::INT64;
    else
      plan.nodeType[i] = nodes[i].computeType;
  }
}

DataType exprConvertSource(const ExprGraph& graph, const ExprNode& convert, DataType boundCompute) {
  const DataType scoped = exprConvertScopedSource(graph.nodes()[static_cast<size_t>(convert.a)]);
  if (scoped != DataType::UNKNOWN) return scoped;
  const ExprWalkPlan plan = planExprWalk(graph);
  return plan.ok() && plan.positionValue[static_cast<size_t>(convert.a)] != 0 ? DataType::INT64 : boundCompute;
}

uint32_t kernelDTypeBit(DataType type) {
  switch (type) {
    case FLOAT32: return KDT_F32;
    case HALF: return KDT_F16;
    case BFLOAT16: return KDT_BF16;
    case DOUBLE: return KDT_F64;
    case INT32: return KDT_I32;
    case INT64: return KDT_I64;
    case INT8: return KDT_I8;
    case BOOL: return KDT_BOOL;
    case INT16: return KDT_I16;
    case UINT8: return KDT_U8;
    case UINT16: return KDT_U16;
    case UINT32: return KDT_U32;
    case UINT64: return KDT_U64;
    case FLOAT8: return KDT_F8;
    case FLOAT8_E5M2: return KDT_F8_E5M2;
    default: return 0;
  }
}

double roundToStorage(double value, DataType storage) {
  switch (storage) {
    case HALF: return static_cast<double>(static_cast<float>(static_cast<float16>(value)));
    case BFLOAT16: return static_cast<double>(static_cast<float>(static_cast<bfloat16>(value)));
    case FLOAT32: return static_cast<double>(static_cast<float>(value));
    case FLOAT8: return static_cast<double>(static_cast<float>(static_cast<float8_e4m3>(value)));
    case FLOAT8_E5M2: return static_cast<double>(static_cast<float>(static_cast<float8_e5m2>(value)));
    case BOOL: return value != 0.0 ? 1.0 : 0.0;
    default:
      // An integer storage type holds the value truncated toward zero.
      return DataTypeUtils::isZ(storage) ? std::trunc(value) : value;
  }
}

const KernelSpec* resolveKernelSpec(LongType descriptorHash, int legacyFamily, int legacyOpNum) {
  registerBuiltinKernelSpecs();
  const auto& registry = KernelSpecRegistry::getInstance();
  if (legacyFamily != graph::LEGACY_NOT_SET) {
    // A legacy (family, opNum) tuple's sole identity: findLegacy() resolves
    // both an explicit legacy row and a tuple aliased to a canonical op's
    // kernel (addLegacyDescriptorAlias registers the alias in the same
    // legacyToName index an owned row would use, e.g. legacy Sum/REDUCE_SAME
    // aliases "reduce_sum"). Every caller -- eager admission here, and the
    // MLIR-side kernelExprSpecFor() reconstruction -- resolves a legacy tuple
    // through this one call, so the two can never independently disagree
    // about whether a tuple is covered.
    return registry.findLegacy(legacyFamily, legacyOpNum);
  }
  const KernelSpec* canonical = registry.find(descriptorHash);
  if (canonical != nullptr) return canonical;
  // A transient, unregistered row (TransientElementwiseRow.h) stamped onto a
  // plain graph::NativeSlot by its own synthetic descriptorHash resolves
  // here, through the SAME canonical opHash path a registered op uses --
  // compileSegment's internal metaOpRow() lookup, TpuEagerExecutor-style
  // descriptorHash callers, and every other resolveKernelSpec() caller all
  // see it with zero further changes, never a second row-identity mechanism.
  // KernelSpecRegistry::find() above already answered nullptr for this exact
  // hash, so this never shadows a real registered row.
  return resolvedRowByHash(descriptorHash);
}

namespace {

// Variadic same-position fold resolution (structuralStencilVariadic / ADR-0141
// Sec.1): a variadicFold() template row declares a minimum arity, a family of
// per-arity signature builders and a per-(arity, computeType) body builder,
// but carries no fixed-arity numInputs/signatures/body itself -- those stay
// at the template's defaults (an empty ExprGraph, numInputs unused). The
// FIRST time a given (template row, wired arity, resolved compute dtype) is
// seen, this resolves and caches a concrete, ordinary fixed-arity KernelSpec
// (numInputs == wired arity, signatures built from variadicSignatures(arity),
// body built from variadicBody(arity, computeType)) and returns it in place
// of the template. Every downstream consumer -- the rest of admitKernelExpr,
// alignKernelExprOperands, planKernelExprMap, every lane -- then sees an
// ordinary fixed-arity spec with zero further changes anywhere else.
//
// The resolved objects are cached for the process lifetime (never erased):
// the key space is bounded by the number of distinct (op, wired arity,
// compute dtype) combinations an op is ever actually called with, exactly
// the same "small, bounded, process-lifetime" cache shape as
// KernelSpecRegistry::Impl's own std::map<std::string, KernelSpec> -- whose
// std::map backing is relied on elsewhere in this codebase specifically for
// pointer stability across inserts, the same property this cache needs.
struct VariadicResolutionKey {
  const KernelSpec* templateSpec;
  int32_t arity;
  DataType computeType;
  bool operator<(const VariadicResolutionKey& o) const {
    if (templateSpec != o.templateSpec) return templateSpec < o.templateSpec;
    if (arity != o.arity) return arity < o.arity;
    return computeType < o.computeType;
  }
};

// Admission runs on every thread that compiles a plan (and on the census'
// probe threads), so the map is read and grown concurrently: every access
// holds variadicResolutionMutex(). The resolved row is built outside it (its
// variadicBody builds an ExprGraph) and published under it; the first row
// published for a key is the one every caller gets.
std::map<VariadicResolutionKey, KernelSpec*>& variadicResolutionCache() {
  static std::map<VariadicResolutionKey, KernelSpec*> cache;
  return cache;
}

std::mutex& variadicResolutionMutex() {
  static std::mutex mutex;
  return mutex;
}

// Resolves the compute dtype for `match` through the single shared RowTyping resolver
// (ADR-0200 Decision 7 / WU-0.2): identical to admitKernelExpr below, eliminating the
// former local switch duplication and INTEGRAL_ACCUMULATE divergence.
DataType resolveVariadicComputeType(const KernelTypeSignature& match, const std::vector<DataType>& inputTypes,
                                     DataType outputType, DataType valueStorage) {
  return resolveKernelComputeType(match.compute, inputTypes, outputType, valueStorage);
}

// Returns nullptr when the wired arity is below the row's declared minimum,
// or when no variadicSignature family covers the wired (inputTypes,
// outputType) -- both are ordinary declines, reported by the caller exactly
// like any other admission rejection. No lane truncates to admit a call the
// row's own minimum/signatures do not cover.
const KernelSpec* resolveVariadicKernelSpec(const KernelSpec* templateSpec, const std::vector<DataType>& inputTypes,
                                             DataType outputType) {
  const auto arity = static_cast<int32_t>(inputTypes.size());
  if (arity < templateSpec->minVariadicInputs) return nullptr;

  std::vector<KernelTypeSignature> aritySignatures;
  aritySignatures.reserve(templateSpec->variadicSignatures.size());
  for (const auto& sig : templateSpec->variadicSignatures) aritySignatures.push_back(sig(arity));

  const KernelTypeSignature* match = nullptr;
  for (const auto& signature : aritySignatures) {
    if (signatureCovers(signature, inputTypes, outputType)) {
      match = &signature;
      break;
    }
  }
  if (match == nullptr || !match->bodyDescribes) return nullptr;

  DataType valueStorage = outputType;
  if (match->independentOutputType) {
    size_t valueIndex = 0;
    while (valueIndex < inputTypes.size() && (match->predicateInputs & (1u << valueIndex)) != 0) ++valueIndex;
    valueStorage = valueIndex < inputTypes.size() ? inputTypes[valueIndex] : outputType;
  }
  const DataType computeType = resolveVariadicComputeType(*match, inputTypes, outputType, valueStorage);

  const VariadicResolutionKey key{templateSpec, arity, computeType};
  auto& cache = variadicResolutionCache();
  {
    std::lock_guard<std::mutex> lock(variadicResolutionMutex());
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }

  KernelSpec* resolved = new KernelSpec(*templateSpec);
  // Until the cache owns it, `resolved` is this call's alone: a throw from the
  // template's variadicBody (or from the publish) deletes it on the way out.
  try {
    resolved->numInputs = arity;
    resolved->signatures = std::move(aritySignatures);
    // A variadic fold combines its inputs at the SAME position (KernelSpec.h's
    // variadicFold contract), so every input has the output's shape: the native
    // merge ops reject any other (DeclarableOp::validateInputDimensionsMatch),
    // and the template's empty alignments would otherwise default each input to
    // a TRAILING broadcast native never performs.
    if (resolved->alignments.empty())
      resolved->alignments.assign(static_cast<size_t>(arity), KernelOperandAlignment::SAME_SHAPE);
    // The resolved row is an ordinary fixed-arity body-bearing row from here:
    // every downstream consumer (including a second call into this same
    // resolver, which must not recurse) sees variadicFold == false.
    resolved->variadicFold = false;
    resolved->variadicSignatures.clear();
    resolved->variadicBody = nullptr;
    resolved->body = ExprGraph();
    Expr root = templateSpec->variadicBody(resolved->body, arity, computeType);
    resolved->body.setRoot(root);
    // ADR-0194 section 6d (R-1): the resolved row keeps its template's name, so it is named by the template and the
    // cache key it is published under.
    const std::string identity = programIdentityName(templateSpec) + "|variadic:" + std::to_string(arity) + ":" +
                                 std::to_string(static_cast<int>(computeType));
    std::lock_guard<std::mutex> lock(variadicResolutionMutex());
    const auto published = cache.emplace(key, resolved);
    // Another thread published this key while the row was built: its row is the
    // one already handed out, and this one was never seen by anyone.
    if (!published.second) {
      delete resolved;
      return published.first->second;
    }
    // Named inside the publishing lock, so no caller sees the row before it has its name. A failed registration
    // unpublishes the row before the catch below deletes it.
    try {
      registerProgramIdentity(resolved, identity);
    } catch (...) {
      cache.erase(published.first);
      throw;
    }
    return resolved;
  } catch (...) {
    delete resolved;
    throw;
  }
}

}  // namespace

// The first concrete DataType whose single KernelDTypeMask bit is set in
// `mask`, in kernelDTypeBit's own enumeration order. Used only to synthesize
// one representative per-position dtype for kernelExprEffectiveRow's
// dtype-free resolution below -- never for an actual typed admission, which
// always receives its dtypes from the real call site, not a guess.
namespace {
DataType firstDTypeInMask(uint32_t mask) {
  static const DataType candidates[] = {FLOAT32, HALF,  BFLOAT16, DOUBLE, INT32,  INT64,  INT8,  BOOL,
                                        INT16,   UINT8, UINT16,   UINT32, UINT64, FLOAT8, FLOAT8_E5M2};
  for (DataType candidate : candidates) {
    if ((mask & kernelDTypeBit(candidate)) != 0) return candidate;
  }
  return UNKNOWN;
}
}  // namespace

const KernelSpec* kernelExprEffectiveRow(const KernelSpec* row, int32_t arity) {
  if (row == nullptr || !row->variadicFold) return row;
  for (const auto& signatureAt : row->variadicSignatures) {
    const KernelTypeSignature signature = signatureAt(arity);
    if (!signature.bodyDescribes || static_cast<int32_t>(signature.inputs.size()) != arity) continue;
    std::vector<DataType> inputTypes(static_cast<size_t>(arity));
    bool resolvable = true;
    for (int32_t i = 0; i < arity; ++i) {
      const DataType dt = firstDTypeInMask(signature.inputs[static_cast<size_t>(i)]);
      if (dt == UNKNOWN) {
        resolvable = false;
        break;
      }
      inputTypes[static_cast<size_t>(i)] = dt;
    }
    if (!resolvable) continue;
    DataType outputType;
    if (signature.outputRule == KernelOutputRule::SAME_AS_INPUT0) {
      outputType = inputTypes[0];
    } else {
      outputType = firstDTypeInMask(signature.output);
      if (outputType == UNKNOWN) continue;
    }
    // The chosen (inputTypes, outputType) pair is constructed directly from
    // this family's own masks, so resolveVariadicKernelSpec's signatureCovers
    // scan is guaranteed to match at least this family (it may instead match
    // an earlier-declared family that also covers the same pair -- harmless,
    // since variadicBody ignores which family supplied the arity/computeType
    // it receives for every current variadicFold row).
    if (const KernelSpec* resolved = resolveVariadicKernelSpec(row, inputTypes, outputType)) return resolved;
  }
  return nullptr;
}

namespace {
// Rounds `value` to the nearest representable `storage` value, then nudges
// one representable step toward -infinity if that nearest value overshot
// (floorToStorage) or toward +infinity if it undershot (ceilToStorage).
// Unlike roundToStorage's plain round-to-nearest, this is the one rounding
// that keeps "x > t"/"x <= t" (floorToStorage) or "x >= t"/"x < t"
// (ceilToStorage) exact for every x representable in `storage`, for a
// scalar t that is not itself exactly representable there -- see
// ScalarParamSpec::exactCompare's doc comment for why, and
// resolveExactCompareDirection below for which one a given comparison
// needs. NaN returns unchanged (the overshoot/undershoot check is false
// whenever either side is NaN). +-infinity nudges to the adjacent
// max-finite value exactly when `value` itself does not also reach
// +-infinity (e.g. floorToStorage(1e10, HALF): the nearest HALF is +inf,
// which overshoots the finite 1e10, so this steps down to 65504; ceilToStorage
// leaves it at +inf, which does not undershoot).
// The one floor_T / ceil_T definition is clip_bound_words.h's, which native
// clip_by_value's compare words use too.
double floorToStorage(double value, DataType storage) {
  using ops::helpers::clip_bound_words::asDouble;
  using ops::helpers::clip_bound_words::floorToFloat;
  switch (storage) {
    case HALF: return asDouble(floorToFloat<float16>(value));
    case BFLOAT16: return asDouble(floorToFloat<bfloat16>(value));
    case FLOAT32: return asDouble(floorToFloat<float>(value));
    default:
      // DOUBLE has no narrower grid to round onto, and no other storage
      // reaches here: exactCompare is only ever declared on a float-storage
      // comparison row (validated by resolveExactCompareDirection's own
      // caller before either rounding function is invoked).
      return value;
  }
}

double ceilToStorage(double value, DataType storage) {
  using ops::helpers::clip_bound_words::asDouble;
  using ops::helpers::clip_bound_words::ceilToFloat;
  switch (storage) {
    case HALF: return asDouble(ceilToFloat<float16>(value));
    case BFLOAT16: return asDouble(ceilToFloat<bfloat16>(value));
    case FLOAT32: return asDouble(ceilToFloat<float>(value));
    default:
      return value;
  }
}

// `value` truncated and saturated into the integer storage type, as
// ExtraArguments converts a legacy row's floating extraParam
// (clip_bound_words.h's saturateIntegral, the one definition).
double saturateToIntegerStorage(double value, DataType storage) {
  using ops::helpers::clip_bound_words::saturateIntegral;
  const double integral = std::trunc(value);
  switch (storage) {
    case INT8: return static_cast<double>(saturateIntegral<int8_t>(integral));
    case INT16: return static_cast<double>(saturateIntegral<int16_t>(integral));
    case INT32: return static_cast<double>(saturateIntegral<int32_t>(integral));
    case INT64: return static_cast<double>(saturateIntegral<LongType>(integral));
    case UINT8: return static_cast<double>(saturateIntegral<uint8_t>(integral));
    case UINT16: return static_cast<double>(saturateIntegral<uint16_t>(integral));
    case UINT32: return static_cast<double>(saturateIntegral<uint32_t>(integral));
    case UINT64: return static_cast<double>(saturateIntegral<uint64_t>(integral));
    default: return roundToStorage(value, storage);
  }
}

// For an exactCompare scalar (ScalarParamSpec::exactCompare) at ordinal
// `scalarIndex`, finds the one (operand storage type, round-toward-ceiling?)
// every comparison against scalarParam(scalarIndex) in `spec`'s body agrees
// on, writing it to `towardCeiling`/`operandStorage`. Scans every CMP_LT/
// CMP_LE/CMP_GT/CMP_GE node with scalarParam(scalarIndex) on either side,
// requiring the other side to be a plain INPUT leaf (the operand whose
// storage grid the rounding targets), and canonicalizes to "x OP t" (t =
// the scalar): a node built as "t OP x" (the scalar on the left) is the
// mirrored relation (t > x is x < t, etc.), so it flips to the opposite
// bucket of the two below.
//
//   floor_S(t) keeps x > t and x <= t exact for every x in S: no x in S sits
//   strictly between floor_S(t) and t (by construction), so x > floor_S(t)
//   agrees with x > t for every x in S, and x <= t is just its negation.
//
//   ceil_S(t) keeps x >= t and x < t exact for every x in S by the same
//   argument on the other side of t.
//
// Returns a non-empty rejection reason when no such comparison exists, two
// disagree on (direction, storage), or one is CMP_EQ/CMP_NE (no directed
// rounding makes a stored equality agree with an un-rounded compare for
// every x).
std::string resolveExactCompareDirection(const KernelSpec& spec, int32_t scalarIndex,
                                         const std::vector<DataType>& inputTypes, bool& towardCeiling,
                                         DataType& operandStorage) {
  bool found = false;
  const std::vector<ExprNode>& nodes = spec.body.nodes();
  for (const ExprNode& node : nodes) {
    if (!exprOpIsComparison(node.op)) continue;
    if (node.a < 0 || node.b < 0 || static_cast<size_t>(node.a) >= nodes.size() ||
        static_cast<size_t>(node.b) >= nodes.size())
      continue;
    const ExprNode& lhs = nodes[static_cast<size_t>(node.a)];
    const ExprNode& rhs = nodes[static_cast<size_t>(node.b)];
    const bool scalarOnLeft = lhs.op == ExprOp::SCALAR_PARAM && lhs.index == scalarIndex;
    const bool scalarOnRight = rhs.op == ExprOp::SCALAR_PARAM && rhs.index == scalarIndex;
    if (!scalarOnLeft && !scalarOnRight) continue;
    if (scalarOnLeft && scalarOnRight) return spec.name + " compares its exactCompare scalar against itself";
    if (node.op == ExprOp::CMP_EQ || node.op == ExprOp::CMP_NE)
      return spec.name + " uses its exactCompare scalar in an equality comparison, which has no exact directed round";
    const ExprNode& other = scalarOnLeft ? rhs : lhs;
    if (other.op != ExprOp::INPUT || other.index < 0 || static_cast<size_t>(other.index) >= inputTypes.size())
      return spec.name + " compares its exactCompare scalar against something other than a plain input";
    bool thisCeiling;
    switch (node.op) {
      case ExprOp::CMP_GT: thisCeiling = scalarOnLeft; break;   // x>t: floor | t>x (==x<t): ceil
      case ExprOp::CMP_LE: thisCeiling = scalarOnLeft; break;   // x<=t: floor | t<=x (==x>=t): ceil
      case ExprOp::CMP_GE: thisCeiling = !scalarOnLeft; break;  // x>=t: ceil | t>=x (==x<=t): floor
      case ExprOp::CMP_LT: thisCeiling = !scalarOnLeft; break;  // x<t: ceil | t<x (==x>t): floor
      default: return spec.name + " exactCompare scalar used in a non-comparison op";  // unreachable: gated above
    }
    const DataType thisStorage = inputTypes[static_cast<size_t>(other.index)];
    if (found && (thisCeiling != towardCeiling || thisStorage != operandStorage))
      return spec.name + " exactCompare scalar has conflicting comparison directions or operand storage types";
    towardCeiling = thisCeiling;
    operandStorage = thisStorage;
    found = true;
  }
  if (!found) return spec.name + " declares an exactCompare scalar never compared against a plain input";
  return "";
}

// True when the subtree rooted at `index` reads an INPUT/INPUT_SHIFTED/
// INPUT_GATHER leaf anywhere in it -- i.e. its result depends on a tensor
// operand's actual stored value, not just output coordinates/constants/
// scalars. Used only to gate a SELECT's own condition in
// valueIsGatherTransparent below: a condition built purely from output
// coordinates and constants (describeBlockRearrange's space_to_batch* zero-
// fill "within" test, RowDispatchSelect.cpp) never depends on which dtype is
// admitted, so it stays correct verbatim at any dtype; a condition that
// itself read a gathered value would not, so it is never treated as
// transparent by the walk below. INPUT_GATHER is itself a zero-arity leaf
// (exprOpArity): its own coordinate arguments live in ExprGraph::gathers_,
// never in this node's a/b/c, so this walk (which only follows a/b/c) can
// never see them -- by construction, coordinate arithmetic feeding a gather
// is invisible here, exactly like it is invisible to every other consumer
// that walks the body via exprOpArity.
bool subtreeReadsTensorValue(const std::vector<ExprNode>& nodes, int32_t index) {
  if (index < 0 || static_cast<size_t>(index) >= nodes.size()) return false;
  const ExprNode& node = nodes[static_cast<size_t>(index)];
  switch (node.op) {
    case ExprOp::INPUT:
    case ExprOp::INPUT_SHIFTED:
    case ExprOp::INPUT_GATHER:
      return true;
    default:
      break;
  }
  const int arity = exprOpArity(node.op);
  if (arity >= 1 && subtreeReadsTensorValue(nodes, node.a)) return true;
  if (arity >= 2 && subtreeReadsTensorValue(nodes, node.b)) return true;
  if (arity >= 3 && subtreeReadsTensorValue(nodes, node.c)) return true;
  return false;
}

// True when node `index`'s value is read unchanged from a tensor operand or a
// literal -- never the result of arithmetic performed on one. INPUT/
// INPUT_SHIFTED/INPUT_GATHER are leaves whose own value is this; CONST_F is a
// leaf literal, always exactly representable at any admitted dtype the
// row's own mask lists (every describeBlockRearrange/describeColorSpace
// literal is a small integer radix/zero-fill value, never a fractional
// constant that could lose precision). SELECT and BITCAST move such a value
// without computing on it (SELECT's own condition, `node.a`, is allowed
// arbitrary coordinate arithmetic -- gated separately by
// subtreeReadsTensorValue above, not by this recursion). Any other node
// (arithmetic, comparisons, transcendental, ...) is not transparent: this
// walk is deliberately narrow (Family 3, /tmp/no-program-rows-
// classification.md) and only ever used to recognize a pure coordinate
// gather, never to admit a row that performs real arithmetic on a value in
// one promoted type and stores it back to a different, unproven one.
bool valueIsGatherTransparent(const std::vector<ExprNode>& nodes, int32_t index) {
  if (index < 0 || static_cast<size_t>(index) >= nodes.size()) return false;
  const ExprNode& node = nodes[static_cast<size_t>(index)];
  switch (node.op) {
    case ExprOp::INPUT:
    case ExprOp::INPUT_SHIFTED:
    case ExprOp::INPUT_GATHER:
    case ExprOp::CONST_F:
      return true;
    case ExprOp::BITCAST:
      return valueIsGatherTransparent(nodes, node.a);
    case ExprOp::SELECT:
      return !subtreeReadsTensorValue(nodes, node.a) && valueIsGatherTransparent(nodes, node.b) &&
             valueIsGatherTransparent(nodes, node.c);
    default:
      return false;
  }
}

// True when `body`'s entire root value is dtype-transparent per
// valueIsGatherTransparent above: a pure coordinate gather/select, with no
// arithmetic ever performed on a tensor operand's stored value. Every one of
// describeBlockRearrange's six block-rearrange rows (batch_to_space[_nd],
// space_to_batch[_nd], depth_to_space, space_to_depth) builds exactly this
// shape (RowDispatchSelect.cpp): either a bare INPUT_GATHER root, or
// select(within-bounds, gathered, zero-fill) where `within` reads only
// output coordinates. Used only by admitKernelExpr's no-explicit-signature
// fallback below, to admit every dtype the row's own `.dtypes()` mask
// already lists for such a body instead of hard-coding float-only -- the
// program never interprets the gathered bits as a float, integer or bool
// value at all, so it is correct verbatim at any dtype representable in
// that many bits.
bool exprBodyIsGatherOnly(const ExprGraph& body) {
  const int32_t root = body.rootIndex();
  return root >= 0 && valueIsGatherTransparent(body.nodes(), root);
}

}  // namespace

static KernelExprInvocation admitKernelExprWithCall(const KernelSpec* spec, const std::vector<DataType>& inputTypes,
                                                     DataType outputType, const double* tArgs, int numTArgs,
                                                     uint8_t fp8CallMode, const std::vector<DataType>& tensorTypes,
                                                     const std::vector<DataType>& outputTypes,
                                                     const std::vector<uint8_t>& bArgs) {
  // Synthetic expression operands are not native inputs and cannot influence
  // the guard's staging decision. Keep their bound types in the signature tuple.
  const auto carry = [&](const KernelSpec& row, std::vector<DataType>& operands, std::vector<DataType>& outputs,
                         std::string& reason) {
    if (!fp8CarriedTuple(row, tensorTypes, outputTypes, fp8CallMode, bArgs, operands, outputs, reason)) return false;
    for (size_t i = tensorTypes.size(); i < inputTypes.size(); ++i)
      operands.push_back(isFp8StorageType(inputTypes[i]) ? DataType::FLOAT32 : inputTypes[i]);
    return true;
  };
  KernelExprInvocation invocation;
  invocation.storage = outputType;
  invocation.inputs = inputTypes;
  invocation.outputs.push_back(outputType);
  auto reject = [&](std::string reason) {
    invocation.rejection = std::move(reason);
    return invocation;
  };

  if (spec == nullptr) {
    invocation.spec = spec;
    return reject("no KernelSpec describes the op");
  }
  if (!spec->hasBody) {
    invocation.spec = spec;
    return reject(spec->name + " has no elementwise body");
  }
  if (spec->variadicFold) {
    // Admission keys on the slot's actual wired arity: resolve (and cache) a
    // concrete fixed-arity spec for exactly that arity/dtype, then fall
    // through the rest of this function as an ordinary fixed-arity row.
    const KernelSpec* resolved = resolveVariadicKernelSpec(spec, inputTypes, outputType);
    if (resolved == nullptr) {
      // A call native runs through its FP8 legalization resolves its arity on the carried tuple (Fp8LegalizedCall.h);
      // the resolved fixed-arity row then matches its signature on that same tuple below.
      std::vector<DataType> carriedInputs;
      std::vector<DataType> carriedOutputs;
      std::string carryReason;
      if (carry(*spec, carriedInputs, carriedOutputs, carryReason))
        resolved = resolveVariadicKernelSpec(spec, carriedInputs, carriedOutputs.front());
    }
    if (resolved == nullptr) {
      invocation.spec = spec;
      return reject(spec->name + " declines " + std::to_string(inputTypes.size()) +
                    " input(s) at dtype " + dtypeTuple(inputTypes, outputType) + " (minimum " +
                    std::to_string(spec->minVariadicInputs) + ", or no variadic signature covers it)");
    }
    spec = resolved;
  }
  invocation.spec = spec;
  if (static_cast<int>(inputTypes.size()) != spec->numInputs)
    return reject(spec->name + " takes " + std::to_string(spec->numInputs) + " inputs, the invocation binds " +
                  std::to_string(inputTypes.size()));

  KernelComputeType rule = KernelComputeType::NATIVE_FLOAT;
  // The storage type the body's values live in: the output's, except when the
  // matched signature pins `output` independently of the value type
  // (KernelTypeSignature::independentOutputType) -- a predicate (BOOL output)
  // or an index-producing fold (mergemaxindex) reads its inputs' shared type
  // instead, and the final root is cast to `output` only at the store.
  DataType valueStorage = outputType;
  // Resolved below (signature match, or left null on the v1 mask path); read
  // once the multi-output storage loop needs it, after matching -- see that
  // loop's own comment for why output k's dtype cannot be decided before a
  // signature is matched.
  const KernelTypeSignature* match = nullptr;
  // The tuple the signature is matched on, and the body's value and compute types resolve from: the call's own,
  // except for a call native runs through its FP8 legalization (Fp8LegalizedCall.h). FP8 is a storage type with no
  // arithmetic kernel (types.h SD_FP8_TYPES_L), so native runs such a call on carriers -- each FP8 operand converted
  // exactly to FLOAT32 (a VALUE input to its valueInputComputeType), the op at the carrier type, each FP8 output
  // rounded into its array once -- and the row's signature for the CARRIED tuple is that call's equation.
  // invocation.inputs / outputs / storage keep the FP8 storage types: a lane reads FP8 and converts at the read, and
  // narrows once at the store, through the same central conversion it uses for every storage type.
  std::vector<DataType> matchInputs = inputTypes;
  DataType matchOutput = outputType;
  if (!spec->signatures.empty()) {
    for (const auto& signature : spec->signatures) {
      if (signatureCovers(signature, inputTypes, outputType)) {
        match = &signature;
        break;
      }
    }
    if (match == nullptr) {
      std::string carryReason;
      std::vector<DataType> carriedOutputs;
      if (carry(*spec, matchInputs, carriedOutputs, carryReason)) {
        matchOutput = carriedOutputs.front();
        for (const auto& signature : spec->signatures) {
          if (signatureCovers(signature, matchInputs, matchOutput)) {
            match = &signature;
            break;
          }
        }
        if (match == nullptr)
          carryReason = "native's FP8 legalization carries it to " + dtypeTuple(matchInputs, matchOutput) +
                        ", which no signature declares either";
        else {
          invocation.fp8BodyInputs = matchInputs;
          invocation.fp8BodyOutputs = std::move(carriedOutputs);
        }
      }
      if (match == nullptr)
        return reject(spec->name + " declares no signature for " + dtypeTuple(inputTypes, outputType) +
                      (carryReason.empty() ? std::string() : " (" + carryReason + ")"));
      valueStorage = matchOutput;
    }
    if (!match->bodyDescribes)
      return reject(spec->name + " body does not describe " + dtypeTuple(inputTypes, outputType) +
                    (match->note.empty() ? std::string() : ": " + match->note));
    invocation.signature = match;
    rule = match->compute;
    if (match->independentOutputType) {
      // The body's shared value type is its first non-predicate-marked
      // input's type (KernelTypeSignature::predicateInputs -- a declared
      // predicate input is read in its own storage type and never computed
      // on, see KernelSpec.cpp's bodyDescribes/predicateInputs check). A
      // genuine predicate (comparisons, AND/OR/NOT) marks no input as a
      // predicate, so this is inputTypes[0] exactly as before. A selection's
      // BOOL-value row (selectionSignature's predicateInputs = 1u << 0)
      // marks only its condition that way, so this skips it and reads the
      // shared value type its x/y inputs actually carry instead. An
      // index-producing fold (mergemaxindex's mergeMaxIndexFloatSignature /
      // mergeMaxIndexIntegerSignature) marks no input as a predicate either,
      // so this is inputTypes[0] -- the compared value's own type -- exactly
      // as the BOOL case resolves it.
      size_t valueIndex = 0;
      while (valueIndex < matchInputs.size() && (match->predicateInputs & (1u << valueIndex)) != 0) ++valueIndex;
      valueStorage = valueIndex < matchInputs.size() ? matchInputs[valueIndex] : matchOutput;
    }
    if (isWidenedScalarSignature(*spec, *match)) {
      // A legacy scalar op's bool/integer x against a wider scalar runs the
      // functor in the compute type ADR-0140 derives for exactly this tuple, not
      // in x's or z's storage type: that type is the body's value storage (the
      // type its scalar params and every value live in), and x and z only
      // convert at the read and the one narrowing store. The signature
      // declares DOUBLE; a tuple the rule derives anything else for is not the
      // one it states.
      valueStorage = widenedScalarComputeType(spec->legacyFamily, matchInputs[0], matchInputs[1], matchOutput);
      if (valueStorage != DOUBLE)
        return reject(spec->name + " widens " + dtypeTuple(inputTypes, outputType) + " to " +
                      DataTypeUtils::asString(valueStorage) + ", the signature states DOUBLE");
    }
    // A float kernel over integral storage (IntegralFloatBodySignature.h): the
    // body's values and its scalar params live in the signature's float type
    // (FLOAT32 for NATIVE_FLOAT, DOUBLE for DOUBLE), which the compute type
    // below resolves from; the inputs and the output only convert at the read
    // and the one store.
    if (isIntegralFloatBodySignature(*match)) valueStorage = integralFloatBodyValueType(match->compute);
    // A condition op's compare / eps / mode over BOOL storage live in FLOAT32 --
    // the rule every native route applies (graph::legacyParamStorage: the
    // Legacy*Op wrappers, ops.h conditionParam / conditionHoldsAt, Java's
    // BaseOp.extraArgsDataBuff), never narrowed to BOOL. The comparison runs in
    // FLOAT32 on x's 0 / 1, read-converted like any NATIVE_FLOAT body over BOOL;
    // the condition bodies hold no STORAGE_ROUND (a BOOL-output predicate has no
    // op storage to round to), so nothing in them narrows back to BOOL.
    const DataType conditionStorage = graph::legacyParamStorage(spec->legacyFamily, spec->legacyOpNum, valueStorage);
    if (conditionStorage != valueStorage) {
      valueStorage = conditionStorage;
      rule = KernelComputeType::NATIVE_FLOAT;
    }
  } else {
    const uint32_t outputBit = kernelDTypeBit(outputType);
    const uint32_t admitted = effectiveKernelSpecDtypes(spec);
    if ((admitted & outputBit) == 0)
      return reject(spec->name + " dtype mask does not admit " + dtypeTuple(inputTypes, outputType));
    for (DataType input : inputTypes)
      if (input != outputType)
        return reject(spec->name + " dtype mask requires one shared type, not " +
                      dtypeTuple(inputTypes, outputType));
    // No signature was ever registered for this row at all (not even a
    // float one -- see KernelSpecOpTable.cpp's withBlockRearrangeExpansion/
    // withColorSpaceExpansion/withCropAndResize call sites). The only body
    // shape this branch has ever been proven correct for outside a float
    // output is a pure coordinate gather (Family 3, /tmp/no-program-rows-
    // classification.md): every value in it is read unchanged from a tensor
    // operand or a literal (exprBodyIsGatherOnly), so it is correct verbatim
    // at any dtype the row's own mask already admits. A row
    // whose body performs real arithmetic (adjust_hue/adjust_saturation/
    // rgb_to_grs/crop_and_resize's own int/bool widening) is NOT admitted
    // here: it was never proven bit-exact outside a float storage type
    // without an explicit, registered signature, so it keeps the original
    // float-only rule unchanged.
    if ((outputBit & KDT_FLOAT_TYPES) == 0 && !exprBodyIsGatherOnly(spec->body))
      return reject(spec->name + " dtype mask does not admit " + dtypeTuple(inputTypes, outputType) +
                    " without an explicit signature (body is not a pure coordinate gather)");
    // The body never computes on the gathered value, but a MAP body presents
    // it in the compute type like any other input, and NATIVE_FLOAT's FLOAT32
    // does not hold every 32- or 64-bit integer. Measured on batch_to_space at
    // INT32: native=-146854680, compiled=-146854688. Those four storage types
    // compute in themselves (INTEGRAL's resolution for them). The body's
    // coordinates are computed in that type too: they are counts within the
    // operand's extents, and describeBlockRearrange keeps every intermediate
    // of them non-negative, so the unsigned types hold them. Narrower integers
    // and BOOL stay on FLOAT32, which holds each of their values.
    if (outputType == INT32 || outputType == UINT32 || outputType == INT64 || outputType == UINT64)
      rule = KernelComputeType::INTEGRAL;
  }

  // Output k (k >= 1) of a multi-output body: its likeInput's own type, same
  // as output 0 would get under SAME_AS_INPUT0 (every input shares one type
  // there, so likeInput's type already equals output 0's) -- UNLESS the
  // matched signature's outputRule is ANY_IN_MASK with compute == OUTPUT, the
  // declared "every output shares one independent type, unrelated to any
  // input's own storage" contract (KernelSpec.h's KernelOutputRule /
  // KernelComputeType::OUTPUT doc comments; validateSignature and
  // KernelSpec::validate's multi-output block enforce that no other shape is
  // ever registered). There, output 0 above already receives `outputType`
  // unconditionally, so output k must match it exactly rather than reading
  // likeInput's pre-conversion storage -- e.g. add_bp/subtract_bp/
  // multiply_bp's HALF/BFLOAT16 signature: native force-promotes BOTH
  // gradients to FLOAT32 regardless of which input (x, y, or gradO) each one
  // is "like" (add.cpp's addBpGradientType and its subtract/multiply twins).
  // This is the one place every lane's output dtype (KernelExprInvocation::
  // outputs, read verbatim by planKernelExprMap's KernelExprMapOutput::
  // storage and from there by every CPU/GPU/Vulkan/OneDnnGraph lane) is
  // decided; no lane re-derives it from likeInput independently.
  const bool independentMultiOutputType = match != nullptr && match->outputRule == KernelOutputRule::ANY_IN_MASK;
  if (!invocation.fp8BodyOutputs.empty() && outputTypes.size() > 1 && outputTypes.size() != spec->outputs.size())
    return reject(spec->name + " carries an output tuple of the wrong arity");
  for (size_t k = 1; k < spec->outputs.size(); ++k) {
    const size_t like = static_cast<size_t>(spec->outputs[k].likeInput);
    const DataType stored = independentMultiOutputType ? outputType : inputTypes[like];
    if (invocation.fp8BodyOutputs.empty() || k >= invocation.fp8BodyOutputs.size()) {
      invocation.outputs.push_back(stored);
      continue;
    }
    const DataType bodyType = invocation.fp8BodyOutputs[k];
    const bool described = independentMultiOutputType ? (match->output & kernelDTypeBit(bodyType)) != 0
                                                      : bodyType == matchInputs[like];
    if (!described)
      return reject(spec->name + " output " + std::to_string(k) + " carries to " + DataTypeUtils::asString(bodyType) +
                    ", which the matched signature does not describe for that output");
    invocation.outputs.push_back(outputTypes[k]);
  }
  // The single-output query overload has no secondary slot types to stage.
  // Keep its original inferred output contract for those positions.
  if (!invocation.fp8BodyOutputs.empty())
    for (size_t k = invocation.fp8BodyOutputs.size(); k < invocation.outputs.size(); ++k)
      invocation.fp8BodyOutputs.push_back(invocation.outputs[k]);

  invocation.valueStorage = valueStorage;

  if (rule == KernelComputeType::INTEGRAL_ACCUMULATE) {
    // A body-less CONVOLUTION row's int32-accumulated contraction
    // (QuantizedConvolutionContract.h), which no KernelExpr body describes.
    return reject(spec->name + " accumulates in int32 through its convolution contract, not a KernelExpr body");
  }
  // Single merged compute-type resolver (ADR-0200 WU-0.2, RowTyping.h).
  invocation.compute = resolveKernelComputeType(rule, matchInputs, matchOutput, valueStorage);
  // OUTPUT converts the inputs to the output's storage first. A carried FP8 output's storage is not the type native
  // computes in: its inputs convert to the carrier, which is the compute type the read already converts them to.
  if (rule == KernelComputeType::OUTPUT && invocation.fp8BodyInputs.empty()) {
    invocation.convertInputsToOutput = true;
  }

  invocation.scalars.reserve(spec->scalars.size());
  for (size_t s = 0; s < spec->scalars.size(); ++s) {
    const ScalarParamSpec& scalar = spec->scalars[s];
    double value = 0.0;
    std::string unbound;
    if (!resolveScalarParam(scalar, tArgs, numTArgs, value, unbound)) return reject(spec->name + " " + unbound);
    if (scalar.exactCompare) {
      // Never rounded to invocation.compute or valueStorage: native compares
      // this scalar, un-rounded, against a tensor operand in double (e.g.
      // thresholdedrelu_bp's theta), so the only round that keeps every
      // lane's own comparison exact is a directed one onto that operand's
      // own storage grid -- see resolveExactCompareDirection and
      // ScalarParamSpec::exactCompare's doc comment.
      bool towardCeiling = false;
      DataType operandStorage = valueStorage;
      const std::string exactReason =
          resolveExactCompareDirection(*spec, static_cast<int32_t>(s), matchInputs, towardCeiling, operandStorage);
      if (!exactReason.empty()) return reject(exactReason);
      invocation.scalars.push_back(towardCeiling ? ceilToStorage(value, operandStorage)
                                                  : floorToStorage(value, operandStorage));
      continue;
    }
    // A value whose truncation the integer storage type does not hold: a
    // legacy row's scalar is an extraParam, which ExtraArguments truncates and
    // saturates into T (clip_bound_words.h), so the lane holds that same
    // saturated value. Any other row's native code converts the scalar itself,
    // which is undefined there.
    if (rule == KernelComputeType::INTEGRAL && !scalar_operands::holdsExactly(valueStorage, std::trunc(value))) {
      if (spec->legacyFamily == graph::LEGACY_NOT_SET)
        return reject(spec->name + " scalar " + scalar.name + " = " + std::to_string(value) + " is outside " +
                      DataTypeUtils::asString(valueStorage));
      invocation.scalars.push_back(saturateToIntegerStorage(value, valueStorage));
      continue;
    }
    invocation.scalars.push_back(roundToStorage(value, valueStorage));
  }
  // A row's compare words (scalarBoundCompareInputs) are body inputs after the wired ones, each held in its bound's
  // type: the plan appends them in that order (planKernelExprMap).
  if (!spec->scalarBoundCompareInputs.empty())
    for (int ordinal : spec->scalarBoundInputs) {
      if (ordinal < 0 || static_cast<size_t>(ordinal) >= inputTypes.size())
        return reject(spec->name + " compares a scalar bound it does not bind");
      const auto type = inputTypes[static_cast<size_t>(ordinal)];
      invocation.inputs.push_back(type);
      if (!invocation.fp8BodyInputs.empty()) invocation.fp8BodyInputs.push_back(type);
    }
  return invocation;
}

KernelExprInvocation admitKernelExpr(const KernelSpec* spec, const std::vector<DataType>& inputTypes,
                                     DataType outputType, const double* tArgs, int numTArgs, uint8_t fp8CallMode) {
  return admitKernelExprWithCall(spec, inputTypes, outputType, tArgs, numTArgs, fp8CallMode, inputTypes, {outputType}, {});
}

namespace {

std::string shapeName(const std::vector<LongType>& shape) {
  std::string name = "[";
  for (size_t i = 0; i < shape.size(); ++i) name += (i > 0 ? ", " : "") + std::to_string(shape[i]);
  return name + "]";
}

LongType shapeLength(const std::vector<LongType>& shape) {
  LongType length = 1;
  for (LongType dim : shape) length *= dim;
  return length;
}

// numpy broadcasting of `shape` into `space`, read from the right.
bool broadcastsInto(const std::vector<LongType>& shape, const std::vector<LongType>& space) {
  if (shape.size() > space.size()) return false;
  const size_t pad = space.size() - shape.size();
  for (size_t i = 0; i < shape.size(); ++i)
    if (shape[i] != 1 && shape[i] != space[pad + i]) return false;
  return true;
}

// One value per dim-0 slice of `space`: [length, 1, ...] in its rank, {} for a
// rank-0 space, which is one slice.
bool leadingShape(LongType length, const std::vector<LongType>& space, std::vector<LongType>& shape) {
  if (length != (space.empty() ? 1 : space[0])) return false;
  shape.assign(space.size(), 1);
  if (!space.empty()) shape[0] = length;
  return true;
}

// One value per ROW of `space` (KernelOperandAlignment::PER_ROW): [d0, ..., d(n-2), 1] in its rank, the rows being the
// C-order enumeration of every axis but the last -- one row for a rank-1 or rank-0 space, so [1] and {} hold the lone
// value. An operand of exactly one element is one value for every row: [1, ..., 1]. The same placement LEADING states
// at rank 2 (a dim-0 slice there is a row), extended to every rank.
bool perRowShape(LongType length, const std::vector<LongType>& space, std::vector<LongType>& shape) {
  shape.assign(space.size(), 1);
  if (length == 1) return true;
  LongType rows = 1;
  for (size_t axis = 0; axis + 1 < space.size(); ++axis) rows *= space[axis];
  if (length != rows) return false;
  for (size_t axis = 0; axis + 1 < space.size(); ++axis) shape[axis] = space[axis];
  return true;
}

// Empty when every INPUT_GATHER of operand `ordinal` in `graph` -- and in every BOUNDED_LOOP body nested in
// it -- names one coordinate per axis of the operand's own real rank (ExprGather::axisValues), otherwise the
// first one that does not. A body authored for another rank than the call's operand computes its
// coordinates for one shape and reads through the strides of another: an element no lane can tell is the
// wrong one, so the call declines here with the mismatch named instead of misreading.
std::string gatherArityMismatch(const ExprGraph& graph, int32_t ordinal, size_t rank) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  for (size_t n = 0; n < nodes.size(); ++n) {
    if (nodes[n].op == ExprOp::BOUNDED_LOOP) {
      std::string inner = gatherArityMismatch(graph.loopBody(static_cast<int32_t>(n)).body, ordinal, rank);
      if (!inner.empty()) return inner;
      continue;
    }
    if (nodes[n].op != ExprOp::INPUT_GATHER) continue;
    const ExprGather& gather = graph.gatherInfo(static_cast<int32_t>(n));
    if (gather.inputOrdinal == ordinal && gather.axisValues.size() != rank)
      return "node " + std::to_string(n) + " reads it through INPUT_GATHER at " +
             std::to_string(gather.axisValues.size()) + " coordinates but its own rank is " +
             std::to_string(rank);
  }
  return "";
}

// Empty when every OUTPUT_COORD and OUTPUT_EXTENT of `graph` -- and of every BOUNDED_LOOP body nested in it --
// names an axis of an output of `rank` axes (exprOutputCoordAxis), otherwise the first one that does not. An axis
// counted from the end has nothing to count from under a rank-0 output, and an absolute one at or past the rank
// names no extent a lane can unravel a position against or read as a value: the call declines here with the
// axis named instead of a lane throwing in the middle of emission.
std::string outputCoordRankMismatch(const ExprGraph& graph, size_t rank) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  for (size_t n = 0; n < nodes.size(); ++n) {
    if (nodes[n].op == ExprOp::BOUNDED_LOOP) {
      std::string inner = outputCoordRankMismatch(graph.loopBody(static_cast<int32_t>(n)).body, rank);
      if (!inner.empty()) return inner;
      continue;
    }
    if ((nodes[n].op != ExprOp::OUTPUT_COORD && nodes[n].op != ExprOp::OUTPUT_EXTENT) ||
        exprOutputCoordAxis(nodes[n].index, rank) >= 0)
      continue;
    return "node " + std::to_string(n) + (nodes[n].op == ExprOp::OUTPUT_EXTENT ? " reads the extent of output axis "
                                                                              : " reads output axis ") +
           std::to_string(nodes[n].index) + (nodes[n].index < 0 ? " (counted from the end)" : "");
  }
  return "";
}

// Strides of `shape` laid out densely in `order`.
std::vector<LongType> denseStrides(const std::vector<LongType>& shape, char order) {
  std::vector<LongType> strides(shape.size(), 1);
  LongType stride = 1;
  if (order == 'f') {
    for (size_t d = 0; d < shape.size(); ++d) {
      strides[d] = stride;
      stride *= shape[d];
    }
  } else {
    for (size_t d = shape.size(); d-- > 0;) {
      strides[d] = stride;
      stride *= shape[d];
    }
  }
  return strides;
}

// Empty when `strides` lay `shape` out densely in C order -- the stride of axis a is the product of the extents after
// it, so the element at C-order stream position p sits at buffer offset p -- otherwise why not. That is the one layout
// whose raw buffer IS the C-order stream (KernelOperandAlignment::GATHERED_FLAT): a native op that takes the operand as
// a flat buffer reads the stream a body names positions in only then. An axis of extent 1 states no stride
// (stridedElementOffset never reads one), and an operand with no element has no stream to differ from. A call that
// supplies no strides, or too few, cannot show its layout and does not qualify.
std::string denseCStreamMismatch(const std::vector<LongType>& shape, const std::vector<LongType>* strides) {
  if (strides == nullptr || strides->size() != shape.size())
    return "the call supplies no strides for it, so its layout cannot be shown";
  if (shapeLength(shape) == 0) return "";
  LongType expected = 1;
  for (size_t axis = shape.size(); axis-- > 0;) {
    if (shape[axis] != 1 && (*strides)[axis] != expected)
      return "axis " + std::to_string(axis) + " has stride " + std::to_string((*strides)[axis]) +
             " where a dense C-order layout has " + std::to_string(expected);
    expected *= shape[axis];
  }
  return "";
}

// Empty when the stream the native op reads for a GATHERED_FLAT operand is that operand's C-order stream, otherwise
// why not. `read` is the row's declaration of how native reads it (KernelSpec::operandReads) and `strides` the
// operand's own.
//   * Its own buffer (OWN_BUFFER): the operand's real strides must be dense in C order.
//   * LOGICAL_STREAM: native addresses the operand through its own shape and strides, element by element in logical C
//     order, so every layout is the stream (resolveFlatGathers restates the leaves through the real strides).
std::string flatStreamMismatch(const KernelOperandRead& read, const std::vector<LongType>& shape,
                               const std::vector<LongType>* strides) {
  if (read.mode == KernelOperandReadMode::LOGICAL_STREAM) return "";
  return denseCStreamMismatch(shape, strides);
}

}  // namespace

std::string alignKernelExprOperands(const KernelSpec& spec, const std::vector<std::vector<LongType>>& inputShapes,
                                    const std::vector<char>& inputOrders, const std::vector<LongType>& space,
                                    const LongType* iArgs, int numIArgs, const bool* bArgs, int numBArgs,
                                    const double* tArgs, int numTArgs,
                                    std::vector<KernelExprAlignedOperand>& aligned,
                                    const std::vector<std::vector<LongType>>* inputStrides) {
  if (static_cast<int>(inputShapes.size()) != spec.numInputs || inputOrders.size() != inputShapes.size())
    return spec.name + " aligns " + std::to_string(spec.numInputs) + " inputs, the invocation binds " +
           std::to_string(inputShapes.size()) + " shapes and " + std::to_string(inputOrders.size()) + " orders";
  if (spec.requiredOutputRank >= 0 && static_cast<int32_t>(space.size()) != spec.requiredOutputRank)
    return spec.name + "'s body was authored for output rank " + std::to_string(spec.requiredOutputRank) +
           ", this call's output is rank " + std::to_string(space.size()) + " (" + shapeName(space) + ")";
  const std::string coordinateMismatch = outputCoordRankMismatch(spec.body, space.size());
  if (!coordinateMismatch.empty())
    return spec.name + "'s body " + coordinateMismatch + ", this call's output is rank " +
           std::to_string(space.size()) + " (" + shapeName(space) + ")";
  for (const auto& required : spec.requiredIArgs) {
    // An omitted trailing IArg (required.first >= numIArgs) reads as 0 here, matching every current
    // caller's own fallback when it is not passed (affine_grid/grid_sample's INT_ARG(..) != 0 : false
    // branches) -- a row registering requiredIArg for an op whose own omitted-IArg fallback is nonzero
    // would need its own path, not this generic one.
    const int64_t actual = required.first >= 0 && required.first < numIArgs ? iArgs[required.first] : 0;
    if (actual != required.second)
      return spec.name + "'s body was authored for IArg " + std::to_string(required.first) + " = " +
             std::to_string(required.second) + ", this call passes " + std::to_string(actual);
  }
  // The extent native REQUIREs of an operand no placement rule bounds -- a GATHERED one, which the body reads at
  // coordinates it computes (KernelSpec::operandExtent, OperandExtent.h). A call short of it declines with the
  // rule's reason and native runs it and raises its own error, instead of a lane computing where native raises.
  if (spec.operandExtent != nullptr) {
    OperandExtentCall extentCall{inputShapes, space, iArgs, numIArgs};
    extentCall.inputOrders = &inputOrders;
    extentCall.tArgs = tArgs;
    extentCall.numTArgs = numTArgs;
    std::vector<uint8_t> bArgBytes;
    if (bArgs != nullptr && numBArgs > 0) {
      bArgBytes.resize(static_cast<size_t>(numBArgs));
      for (int b = 0; b < numBArgs; ++b) bArgBytes[static_cast<size_t>(b)] = bArgs[b] ? 1 : 0;
      extentCall.bArgs = bArgBytes.data();
      extentCall.numBArgs = numBArgs;
    }
    const std::string extent = spec.operandExtent(extentCall);
    if (!extent.empty()) return spec.name + "'s operands: " + extent;
  }
  aligned.assign(inputShapes.size(), KernelExprAlignedOperand());
  for (size_t i = 0; i < inputShapes.size(); ++i) {
    const std::vector<LongType>& own = inputShapes[i];
    const KernelOperandAlignment rule =
        spec.alignments.empty() ? KernelOperandAlignment::TRAILING : spec.alignments[i];
    KernelExprAlignedOperand& operand = aligned[i];
    const std::string where = spec.name + " input " + std::to_string(i) + " " + shapeName(own) + " (" +
                              kernelOperandAlignmentName(rule) + ")";
    // Along-dimension legacy scalar ops pass one scalar per TAD viewed at x's
    // rank (unit extents on TAD axes, x's extents elsewhere). Those multi-element
    // scalar operands broadcast via TRAILING alignment rather than reading index 0.
    const bool legacyScalarAlongDim =
        spec.identity == KernelIdentityKind::LEGACY &&
        (spec.legacyFamily == graph::LEGACY_SCALAR || spec.legacyFamily == graph::LEGACY_SCALAR_BOOL ||
         spec.legacyFamily == graph::LEGACY_SCALAR_INT) &&
        i == 1 && shapeLength(own) > 1;
    if ((rule == KernelOperandAlignment::FIRST_ELEMENT && !legacyScalarAlongDim) ||
        (shapeLength(own) <= 1 &&
         std::find(spec.scalarBoundInputs.begin(), spec.scalarBoundInputs.end(), static_cast<int>(i)) !=
             spec.scalarBoundInputs.end())) {
      // The native op reads element 0 of a one-value operand or of a bound
      // wired as a tensor.
      if (shapeLength(own) < 1) return where + " is a one-value operand with no element";
      operand.firstElement = true;
      operand.reshapeOrder = 'c';
      continue;
    }
    // A SCALAR_OR_* operand that is native's isScalar() -- rank 0, never a
    // rank-n one-element array -- is read everywhere, as native broadcasts it.
    if ((rule == KernelOperandAlignment::SCALAR_OR_SAME_SHAPE || rule == KernelOperandAlignment::SCALAR_OR_LENGTH) &&
        own.empty()) {
      operand.firstElement = true;
      operand.reshapeOrder = 'c';
      continue;
    }
    operand.shape = own;
    operand.reshapeOrder = inputOrders[i];
    switch (legacyScalarAlongDim ? KernelOperandAlignment::TRAILING : rule) {
      case KernelOperandAlignment::TRAILING:
        break;
      case KernelOperandAlignment::SCALAR_OR_SAME_SHAPE:
        if (own != space) return where + " is neither a scalar nor of the output's shape " + shapeName(space);
        break;
      case KernelOperandAlignment::SCALAR_OR_LENGTH:
        // Element k of the operand, in C order, pairs with output element k:
        // kernelExprRead over the index space in C order is kernelExprCopyRead's
        // forwarding read.
        if (shapeLength(own) != shapeLength(space))
          return where + " is neither a scalar nor of the output's length " + shapeName(space);
        operand.shape = space;
        operand.reshapeOrder = 'c';
        break;
      case KernelOperandAlignment::AXIS_TAD: {
        // The TAD over the sorted iArg dimensions: the operand's C-order
        // element k pairs with the TAD's C-order element k, so it reads as the
        // index space with every other axis 1. Only explicit non-negative
        // dimensions are placed: an empty list or a lone -1 is native's
        // whole-array sentinel, which this rule does not state.
        const LongType rank = static_cast<LongType>(space.size());
        if (iArgs == nullptr || numIArgs <= 0) return where + " names no broadcast dimensions";
        operand.shape.assign(space.size(), 1);
        std::vector<bool> named(space.size(), false);
        for (int a = 0; a < numIArgs; ++a) {
          LongType d = iArgs[a];
          if (d < 0) d += rank;
          if (d < 0 || d >= rank)
            return where + ": broadcast dimension " + std::to_string(iArgs[a]) + " is not an axis of rank " +
                   std::to_string(rank);
          const size_t axis = static_cast<size_t>(d);
          if (named[axis]) return where + ": broadcast dimension " + std::to_string(iArgs[a]) + " is repeated";
          named[axis] = true;
          operand.shape[axis] = space[axis];
        }
        if (shapeLength(own) != shapeLength(operand.shape))
          return where + " is not of the length of the TAD " + shapeName(operand.shape);
        operand.reshapeOrder = 'c';
        break;
      }
      case KernelOperandAlignment::GATHERED:
        // The body reads this operand only through INPUT_GATHER leaves at
        // coordinates the body computes: the gather arithmetic is the
        // placement, so there is no reshape over the index space and the
        // placement check below does not apply. The own shape stays so the
        // plan records the true stream shape. Each gather names one coordinate
        // per axis of the operand's own real rank, so a body authored for
        // another rank declines here (gatherArityMismatch).
        operand.gathered = true;
        {
          const std::string arity = gatherArityMismatch(spec.body, static_cast<int32_t>(i), own.size());
          if (!arity.empty()) return where + ": " + arity;
        }
        break;
      case KernelOperandAlignment::GATHERED_FLAT: {
        // The body reads this operand through INPUT_GATHER leaves that each name ONE position, the element's place in
        // the operand's own C-order stream, whatever its rank: the arity it states is that stream's (one), not the
        // operand's own, and the operand is presented as that stream. How native reads the operand the row declares
        // (KernelSpec::operandReads, flatStreamMismatch): its own buffer, which is the stream the body names only when
        // it is dense in C order (a strided, F-order or otherwise non-dense operand declines and native runs it), or
        // its logical C-order stream (LOGICAL_STREAM: quantize's float input, kv_cache_dequantize's INT4 codes), which
        // every layout is. Like GATHERED the placement is the body's own
        // arithmetic, so the placement check below does not apply; the dispatcher restates each leaf over the
        // operand's own axes before any lane runs (resolveFlatGathers), since a lane addresses a gather through the
        // operand's real shape and strides.
        operand.gathered = true;
        const std::string arity = gatherArityMismatch(spec.body, static_cast<int32_t>(i), 1);
        if (!arity.empty()) return where + ": " + arity;
        const KernelOperandRead read = i < spec.operandReads.size() ? spec.operandReads[i] : KernelOperandRead();
        const std::string layout = flatStreamMismatch(
            read, own, inputStrides != nullptr && i < inputStrides->size() ? &(*inputStrides)[i] : nullptr);
        if (!layout.empty()) return where + " is not a dense C-order stream: " + layout;
        operand.shape.assign(1, shapeLength(own));
        break;
      }
      case KernelOperandAlignment::SAME_SHAPE:
        if (own != space) return where + " does not have the output's shape " + shapeName(space);
        break;
      case KernelOperandAlignment::LEADING:
        if (own == space) break;
        operand.reshapeOrder = 'c';
        if (!leadingShape(shapeLength(own), space, operand.shape))
          return where + " neither has the output's shape " + shapeName(space) +
                 " nor holds one value per dim-0 slice";
        break;
      case KernelOperandAlignment::PER_ROW:
        // The operand's logical C-order element k pairs with row k of the index space (every axis but the last,
        // enumerated in C order): it is reshaped over the leading axes in its own C order whatever its rank and
        // layout, and a one-element operand is read by every row.
        operand.reshapeOrder = 'c';
        if (!perRowShape(shapeLength(own), space, operand.shape))
          return where + " is neither one value nor one value per row of " + shapeName(space);
        break;
      case KernelOperandAlignment::TRAILING_ELSE_LEADING:
        if (broadcastsInto(own, space)) break;
        operand.reshapeOrder = 'c';
        if (own.size() != 1 || !leadingShape(own[0], space, operand.shape))
          return where + " neither broadcasts into " + shapeName(space) +
                 " nor is a rank-1 input of one value per dim-0 slice";
        break;
      case KernelOperandAlignment::CHANNEL: {
        const LongType rank = static_cast<LongType>(space.size());
        const LongType channel = numBArgs > 0 && bArgs != nullptr && bArgs[0] ? 1 : rank - 1;
        if (own.size() != 1 || channel < 0 || channel >= rank || own[0] != space[static_cast<size_t>(channel)])
          return where + " is not a rank-1 input along dimension " + std::to_string(channel) + " of " +
                 shapeName(space);
        operand.shape.assign(space.size(), 1);
        operand.shape[static_cast<size_t>(channel)] = own[0];
        break;
      }
      case KernelOperandAlignment::SHARED_AXES: {
        std::vector<LongType> sharedAxes;
        if (iArgs != nullptr && numIArgs > 0) sharedAxes.assign(iArgs, iArgs + numIArgs);
        std::vector<LongType> shape;
        const std::string error = ops::helpers::preluAlphaShape(inputShapes[0], sharedAxes, shapeLength(own), shape);
        if (!error.empty()) return where + ": " + error;
        operand.shape = shape;
        break;
      }
      case KernelOperandAlignment::REDUCED_AXES: {
        // reduce_sum_bp/reduce_mean_bp/reduce_norm1_bp: a kept or one-element
        // gradO broadcasts as it is; a squeezed one is reshaped in its own
        // ordering to the keepDims shape (ShapeUtils::evalReduceShapeInfo).
        const bool keepDims = numBArgs > 0 && bArgs != nullptr ? bArgs[0]
                                                               : numTArgs > 0 && tArgs != nullptr && tArgs[0] != 0.0;
        if (keepDims || shapeLength(own) == 1) break;
        const LongType rank = static_cast<LongType>(space.size());
        const int numAxes = iArgs != nullptr ? numIArgs : 0;
        if (numAxes > rank)
          return where + ": " + std::to_string(numAxes) + " reduced axes exceed rank " + std::to_string(rank);
        operand.shape = space;
        if (numAxes == 0) operand.shape.assign(space.size(), 1);
        for (int a = 0; a < numAxes; ++a) {
          if (iArgs[a] < -rank || iArgs[a] >= rank)
            return where + ": reduced axis " + std::to_string(iArgs[a]) + " is outside rank " + std::to_string(rank);
          operand.shape[static_cast<size_t>(iArgs[a] < 0 ? iArgs[a] + rank : iArgs[a])] = 1;
        }
        if (shapeLength(own) != shapeLength(operand.shape))
          return where + " is not " + shapeName(space) + " reduced to " + shapeName(operand.shape);
        break;
      }
    }
    if (rule != KernelOperandAlignment::GATHERED && rule != KernelOperandAlignment::GATHERED_FLAT &&
        !broadcastsInto(operand.shape, space))
      return where + " read as " + shapeName(operand.shape) + " does not broadcast into " + shapeName(space);
  }
  return "";
}

namespace {

std::vector<LongType> nonUnitDims(const std::vector<LongType>& shape) {
  std::vector<LongType> dims;
  for (LongType dim : shape)
    if (dim != 1) dims.push_back(dim);
  return dims;
}

}  // namespace

KernelExprRead kernelExprRead(const std::vector<LongType>& own, const KernelExprAlignedOperand& aligned,
                              const std::vector<LongType>& space) {
  KernelExprRead read;
  read.scales.assign(space.size(), 0);
  // A scalar bound and a GATHERED operand are never read positionally: the
  // former is its element 0, the latter only through the body's INPUT_GATHER
  // leaves. Both state an all-zero-scale read -- every axis broadcast -- which
  // no INPUT leaf of this operand would ever take.
  if (aligned.firstElement) return read;
  if (aligned.gathered) return read;
  // The input's position in the reshape order is the same over its aligned
  // shape and its own. A reshape that only inserts or drops unit dimensions
  // keeps the positions of either order, so only a regrouping one reads in
  // its own order.
  read.order = nonUnitDims(own) == nonUnitDims(aligned.shape) ? 'c' : aligned.reshapeOrder;
  const std::vector<LongType> strides = denseStrides(aligned.shape, read.order);
  const size_t pad = space.size() - std::min(aligned.shape.size(), space.size());
  for (size_t a = 0; a < aligned.shape.size(); ++a)
    if (aligned.shape[a] != 1) read.scales[pad + a] = strides[a];
  return read;
}

bool kernelExprReadAxes(const std::vector<LongType>& own, const KernelExprRead& read,
                        const std::vector<LongType>& space, std::vector<int>& axes) {
  axes.assign(space.size(), -1);
  if (read.scales.size() != space.size()) return false;
  // kernelExprRead reads a regrouping reshape in its own order: its positions follow no axis of `own`.
  if (read.order != 'c' && nonUnitDims(own).size() > 1) return false;
  // kernelExprRead puts each non-unit axis of `own`, in axis order, on the space axis its aligned shape places it
  // at, scaled by its dense stride, and gives every other space axis scale 0. Walking the scales in axis order meets
  // those axes of `own` in axis order; a scale that is not the next one's stride, or an extent other than the space
  // axis it sits on, is a read no per-axis map states.
  const std::vector<LongType> strides = denseStrides(own, 'c');
  size_t next = 0;
  for (size_t d = 0; d < space.size(); ++d) {
    if (read.scales[d] == 0) continue;
    while (next < own.size() && own[next] == 1) ++next;
    if (next >= own.size() || own[next] != space[d] || read.scales[d] != strides[next]) return false;
    axes[d] = static_cast<int>(next++);
  }
  // Every non-unit axis of `own` is placed: one left at scale 0 is a first-element or gathered read.
  for (; next < own.size(); ++next)
    if (own[next] != 1) return false;
  return true;
}

std::string kernelExprCopyRead(const std::vector<LongType>& own, const std::vector<LongType>& space,
                               KernelExprRead& read) {
  read = KernelExprRead();
  read.scales.assign(space.size(), 0);
  const LongType length = shapeLength(own);
  if (length == 1) return "";
  if (length != shapeLength(space))
    return "an operand of " + shapeName(own) + " is neither one element nor of the length of " + shapeName(space);
  read.scales = denseStrides(space, 'c');
  return "";
}

bool kernelExprReadIsIndex(const std::vector<LongType>& own, const KernelExprRead& read,
                           const std::vector<LongType>& space) {
  if (read.scales.size() != space.size()) return false;
  const std::vector<LongType> strides = denseStrides(space, 'c');
  for (size_t d = 0; d < space.size(); ++d)
    if (space[d] != 1 && read.scales[d] != strides[d]) return false;
  // Both orders enumerate an input with at most one non-unit dimension alike.
  return read.order == 'c' || nonUnitDims(own).size() <= 1;
}

KernelExprPosition kernelExprPosition(const std::vector<LongType>& space, const std::vector<LongType>& scales) {
  KernelExprPosition position;
  const std::vector<LongType> strides = denseStrides(space, 'c');
  // An empty or all-unit-extent space has no varying axis: its folded position
  // is always 0 (never the caller's lane/row index). Treating scales.size() ==
  // space.size() == 0 (or all space[d] == 1) as atIndex causes OFFSET({}, {}, b)
  // and broadcast scalar READs to return lane.index + b instead of b.
  bool hasVaryingAxis = false;
  for (LongType extent : space) {
    if (extent > 1) {
      hasVaryingAxis = true;
      break;
    }
  }
  position.atIndex = hasVaryingAxis && scales.size() == space.size();
  for (size_t d = 0; position.atIndex && d < space.size(); ++d)
    position.atIndex = space[d] == 1 || scales[d] == strides[d];
  if (position.atIndex) return position;
  for (size_t d = 0; d < space.size() && d < scales.size(); ++d) {
    if (space[d] <= 1 || scales[d] == 0) continue;
    position.terms.push_back({strides[d], space[d], scales[d]});
  }
  return position;
}

std::vector<int> kernelExprBroadcastAxes(const std::vector<LongType>& aligned, const std::vector<LongType>& space) {
  std::vector<int> axes;
  const size_t pad = space.size() - std::min(aligned.size(), space.size());
  for (size_t d = 0; d < space.size(); ++d) {
    const LongType own = d < pad ? 1 : aligned[d - pad];
    if (own == 1 && space[d] != 1) axes.push_back(static_cast<int>(d));
  }
  return axes;
}

// A row with scalarBoundInputs (clipbyvalue's dynamic bounds, ADR-0141 M5) binds
// all of its trailing bound inputs from tArgs, in order, when none of them is
// given as a tensor -- the tArg-bound calling convention (1 real input, 2
// tArgs) and the dynamic-bounds convention (3 real inputs) are the same spec,
// read through the same body (clip_by_value.cpp's own
// `block.width() < 3 && tArgs.size() > 0` branch vs. its else branch). The
// native tArg branch also runs for 2 tensors, reading both bounds from tArgs
// and ignoring tensor 1: nothing is bound for that form, and
// kernelExprTArgInputRejection says why. A bound with a non-NaN
// scalarBoundInputDefaults entry (axpy's alpha = 1.0) is bound from its tArg
// when the call has one at that position, else from the default.
namespace {
bool scalarBoundHasDefault(const KernelSpec& spec, int k) {
  return static_cast<size_t>(k) < spec.scalarBoundInputDefaults.size() &&
         !std::isnan(spec.scalarBoundInputDefaults[static_cast<size_t>(k)]);
}

// Bound k's value: tArg k when the call has it, else the row's default (callers
// have checked kernelExprTArgInputCount, so a missing tArg has a default).
double scalarBoundValue(const KernelSpec& spec, int k, const double* tArgs, int numTArgs) {
  return k < numTArgs && tArgs != nullptr ? tArgs[k] : spec.scalarBoundInputDefaults[static_cast<size_t>(k)];
}

// A value's storage bits, value-encoded into the low sizeof(T) bytes (independent of host byte order).
template <typename T>
uint64_t storageBitsOf(T value) {
  if constexpr (sizeof(T) == 1) {
    uint8_t bits = 0;
    std::memcpy(&bits, &value, 1);
    return bits;
  } else if constexpr (sizeof(T) == 2) {
    uint16_t bits = 0;
    std::memcpy(&bits, &value, 2);
    return bits;
  } else if constexpr (sizeof(T) == 4) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    return bits;
  } else {
    static_assert(sizeof(T) == 8, "a bound word is 1, 2, 4 or 8 bytes");
    uint64_t bits = 0;
    std::memcpy(&bits, &value, 8);
    return bits;
  }
}

template <typename T>
double wordAsDouble(T value) {
  if constexpr (std::is_same<T, float16>::value || std::is_same<T, bfloat16>::value)
    return static_cast<double>(static_cast<float>(value));
  else
    return static_cast<double>(value);
}

// Word `word` of clip_bound_words.h's words for [low, high] in T: bits (asBits) or value.
template <typename T>
void boundWordOf(double low, double high, int word, uint64_t& bits, double& value) {
  const auto words = ops::helpers::clipBoundWordsFromDoubles<T>(low, high);
  const T all[] = {words.valueLow, words.valueHigh, words.compareLow, words.compareHigh};
  bits = storageBitsOf<T>(all[word]);
  value = wordAsDouble<T>(all[word]);
}

void scalarBoundWord(const KernelSpec* spec, DataType storage, const double* tArgs, int numTArgs, int word,
                     uint64_t& bits, double& value) {
  if (word < 0 || word >= scalarBoundWordCount(spec))
    THROW_EXCEPTION("scalarBoundWord: the row declares no such bound word");
  const double low = scalarBoundValue(*spec, 0, tArgs, numTArgs);
  const double high = scalarBoundValue(*spec, 1, tArgs, numTArgs);
  switch (storage) {
    case HALF: return boundWordOf<float16>(low, high, word, bits, value);
    case BFLOAT16: return boundWordOf<bfloat16>(low, high, word, bits, value);
    case FLOAT32: return boundWordOf<float>(low, high, word, bits, value);
    case DOUBLE: return boundWordOf<double>(low, high, word, bits, value);
    case INT8: return boundWordOf<int8_t>(low, high, word, bits, value);
    case INT16: return boundWordOf<int16_t>(low, high, word, bits, value);
    case INT32: return boundWordOf<int32_t>(low, high, word, bits, value);
    case INT64: return boundWordOf<LongType>(low, high, word, bits, value);
    case UINT8: return boundWordOf<uint8_t>(low, high, word, bits, value);
    case UINT16: return boundWordOf<uint16_t>(low, high, word, bits, value);
    case UINT32: return boundWordOf<uint32_t>(low, high, word, bits, value);
    case UINT64: return boundWordOf<uint64_t>(low, high, word, bits, value);
    case BOOL: return boundWordOf<bool>(low, high, word, bits, value);
    default: {
      const std::string message =
          "scalarBoundWord: no bound word in storage " + DataTypeUtils::asString(storage);
      THROW_EXCEPTION(message.c_str());
    }
  }
}
}  // namespace

int scalarBoundWordCount(const KernelSpec* spec) {
  return spec == nullptr || spec->scalarBoundCompareInputs.empty()
             ? 0
             : static_cast<int>(spec->scalarBoundInputs.size() + spec->scalarBoundCompareInputs.size());
}

uint64_t scalarBoundWordBits(const KernelSpec* spec, DataType storage, const double* tArgs, int numTArgs, int word) {
  uint64_t bits = 0;
  double value = 0.0;
  scalarBoundWord(spec, storage, tArgs, numTArgs, word, bits, value);
  return bits;
}

double scalarBoundWordValue(const KernelSpec* spec, DataType storage, const double* tArgs, int numTArgs, int word) {
  uint64_t bits = 0;
  double value = 0.0;
  scalarBoundWord(spec, storage, tArgs, numTArgs, word, bits, value);
  return value;
}

int kernelExprTArgInputCount(const KernelSpec* spec, int tensorInputs, int numTArgs) {
  if (spec == nullptr) return 0;
  if (!spec->scalarBoundInputs.empty()) {
    const int bounds = static_cast<int>(spec->scalarBoundInputs.size());
    if (tensorInputs != spec->numInputs - bounds) return 0;
    for (int k = numTArgs < 0 ? 0 : numTArgs; k < bounds; ++k)
      if (!scalarBoundHasDefault(*spec, k)) return 0;
    return bounds;
  }
  if (spec->legacyFamily != graph::LEGACY_SCALAR && spec->legacyFamily != graph::LEGACY_SCALAR_BOOL) return 0;
  return spec->numInputs == 2 && tensorInputs == 1 && numTArgs >= 1 ? 1 : 0;
}

std::string kernelExprTArgInputRejection(const KernelSpec* spec, int tensorInputs, const double* tArgs,
                                         int numTArgs) {
  if (spec == nullptr || spec->scalarBoundInputs.empty()) return "";
  // With every input a tensor, or without tArgs, the native op reads its bounds
  // from the tensors; a missing tensor is an arity mismatch.
  if (tensorInputs >= spec->numInputs || numTArgs <= 0) return "";
  const int bounds = static_cast<int>(spec->scalarBoundInputs.size());
  if (tensorInputs != spec->numInputs - bounds)
    return spec->name + " given " + std::to_string(tensorInputs) + " tensors and tArgs reads every bound from tArgs and " +
           "ignores the bound tensors";
  if (tArgs == nullptr)
    return spec->name + " reads its bounds from tArgs, the slot has " + std::to_string(numTArgs) +
           " but no tArg values";
  for (int k = numTArgs; k < bounds; ++k)
    if (!scalarBoundHasDefault(*spec, k))
      return spec->name + " reads " + std::to_string(bounds) + " bounds from tArgs, the slot has " +
             std::to_string(numTArgs);
  if (spec->tArgBoundsAscending) {
    for (int k = 1; k < bounds; ++k) {
      // The native op compares the raw tArgs as doubles (clip_by_value.cpp: left <= right); a NaN bound fails too.
      const double low = scalarBoundValue(*spec, k - 1, tArgs, numTArgs);
      const double high = scalarBoundValue(*spec, k, tArgs, numTArgs);
      if (!(low <= high))
        return spec->name + " requires non-descending tArg bounds, given " + std::to_string(low) + " > " +
               std::to_string(high);
    }
  }
  return "";
}

// LegacyScalarOp / LegacyScalarBoolOp::validateAndExecute: the value type is
// x's type when x is floating or holds tArg 0 exactly, otherwise DOUBLE; the
// scalar NDArray is created in scalarOpComputeType(x, value type, z), or for a
// comparison in scalarBoolOpComputeType(x, value type), the type it compares in.
KernelExprTArgInputs bindKernelExprTArgInputs(const KernelSpec* spec, const std::vector<DataType>& tensorInputTypes,
                                              DataType outputType, const double* tArgs, int numTArgs) {
  KernelExprTArgInputs bound;
  // Every bound input takes its type from tensor input 0.
  if (tensorInputTypes.empty()) return bound;
  const int count = kernelExprTArgInputCount(spec, static_cast<int>(tensorInputTypes.size()), numTArgs);
  if (count == 0) return bound;
  if (!spec->scalarBoundInputs.empty()) {
    // clipbyvalue / axpy (and any future scalarBoundInputs row): each missing
    // trailing input is cast to input 0's own storage type, exactly as the
    // native op's static_cast<T>(tArg) in its tArg-bound branch (axpy's
    // argumentsAsT<Z>, including its 1.0 default), with no
    // LegacyScalarOp-style value-type promotion (there is no legacy wrapper
    // on this path). A positional tArg the slot claims but does not carry
    // binds nothing, as before.
    if (tArgs == nullptr && numTArgs > 0) return bound;
    const DataType scalarType = tensorInputTypes[0];
    // A compare row's values and compares are its BOUND_WORDS (clip_bound_words.h): the saturated value native
    // returns, and the T value its exact compare uses.
    const int words = scalarBoundWordCount(spec);
    for (int k = 0; k < count; ++k) {
      bound.types.push_back(scalarType);
      bound.values.push_back(words > 0 ? scalarBoundWordValue(spec, scalarType, tArgs, numTArgs, k)
                                       : roundToStorage(scalarBoundValue(*spec, k, tArgs, numTArgs), scalarType));
      if (words > 0) bound.compares.push_back(scalarBoundWordValue(spec, scalarType, tArgs, numTArgs, count + k));
    }
    return bound;
  }
  if (tArgs == nullptr) return bound;
  const DataType x = tensorInputTypes[0];
  const double value = tArgs[0];
  const DataType valueType =
      DataTypeUtils::isR(x) || scalar_operands::holdsExactly(x, value) ? x : DOUBLE;
  const DataType scalarType = spec->legacyFamily == graph::LEGACY_SCALAR_BOOL
                                  ? scalar_operands::scalarBoolOpComputeType(x, valueType)
                                  : scalar_operands::scalarOpComputeType(x, valueType, outputType);
  bound.types.push_back(scalarType);
  bound.values.push_back(roundToStorage(value, scalarType));
  return bound;
}

KernelExprInvocation admitKernelExprUniform(const KernelSpec* spec, int tensorInputs, DataType storage,
                                            const double* tArgs, int numTArgs, uint8_t fp8CallMode) {
  // The tensor inputs are held in `storage`. The output is too, unless the body's root is a
  // predicate: KernelSpec validation requires such a body's every signature to output BOOL
  // whatever its inputs hold, so binding it in `storage` would reject every comparison and
  // logical row on every lane's shape-free dry run.
  DataType outputType = storage;
  if (spec != nullptr && spec->hasBody) {
    const ExprWalkPlan walk = planExprWalk(spec->body);
    if (walk.ok() && walk.booleanValue[static_cast<size_t>(spec->body.rootIndex())] != 0) outputType = DataType::BOOL;
  }
  const std::vector<DataType> inputTypes(static_cast<size_t>(tensorInputs > 0 ? tensorInputs : 0), storage);
  return admitKernelExprForTensors(spec, inputTypes, outputType, tArgs, numTArgs, fp8CallMode);
}

static KernelExprInvocation admitKernelExprForCall(const KernelSpec* spec, const std::vector<DataType>& tensorTypes,
                                                    const std::vector<DataType>& outputTypes, const double* tArgs,
                                                    int numTArgs, uint8_t fp8CallMode,
                                                    const std::vector<uint8_t>& bArgs) {
  const DataType outputType = outputTypes.front();
  const std::string tArgRejection =
      kernelExprTArgInputRejection(spec, static_cast<int>(tensorTypes.size()), tArgs, numTArgs);
  if (!tArgRejection.empty()) {
    KernelExprInvocation rejected;
    rejected.spec = spec;
    rejected.rejection = tArgRejection;
    return rejected;
  }
  const KernelExprTArgInputs bound = bindKernelExprTArgInputs(spec, tensorTypes, outputType, tArgs, numTArgs);
  std::vector<DataType> inputTypes = tensorTypes;
  inputTypes.insert(inputTypes.end(), bound.types.begin(), bound.types.end());
  const int boundTArgs = static_cast<int>(bound.values.size());
  return admitKernelExprWithCall(spec, inputTypes, outputType, tArgs == nullptr ? nullptr : tArgs + boundTArgs,
                                 numTArgs - boundTArgs, fp8CallMode, tensorTypes, outputTypes, bArgs);
}

KernelExprInvocation admitKernelExprForTensors(const KernelSpec* spec, const std::vector<DataType>& tensorTypes,
                                               DataType outputType, const double* tArgs, int numTArgs,
                                               uint8_t fp8CallMode) {
  return admitKernelExprForCall(spec, tensorTypes, {outputType}, tArgs, numTArgs, fp8CallMode, {});
}

bool kernelExprReadsByIndex(const KernelSpec* spec) {
  return spec != nullptr && spec->sourceCoordKind == SourceCoordKind::INDIRECT &&
         spec->indexMovement.direction == IndexDirection::GATHER;
}

namespace {

// An index read's signature: its ids and positions are integers, and its
// program (KernelExprIndexRead) is the row's exact equation.
const KernelTypeSignature& indexReadSignature() {
  static const KernelTypeSignature signature = [] {
    KernelTypeSignature s;
    s.compute = KernelComputeType::INTEGRAL;
    s.bodyDescribes = true;
    s.note = "index read: integral addressing (ADR-0128)";
    return s;
  }();
  return signature;
}

// Whether every value of storage `type` fits a signed 32-bit integer.
bool idsFitInt32(DataType type) {
  switch (type) {
    case INT8:
    case INT16:
    case INT32:
    case UINT8:
    case UINT16:
      return true;
    default:
      return false;
  }
}

// The KernelExprIndexRead of an INDIRECT GATHER row (KernelExprEmitter.h):
// IndexReadProgram decodes the slot's operands and arguments, and this places
// the program over the output's index space.
KernelExprMapPlan planKernelExprIndexRead(const KernelSpec* spec, const std::vector<DataType>& tensorTypes,
                                          const std::vector<std::vector<LongType>>& tensorShapes,
                                          const std::vector<DataType>& outputTypes,
                                          const std::vector<std::vector<LongType>>& outputShapes,
                                          const LongType* iArgs, int numIArgs, const bool* bArgs, int numBArgs,
                                          std::optional<LongType> shapeAxis) {
  KernelExprMapPlan plan;
  auto reject = [&](std::string reason) {
    plan.rejection = spec->name + ": " + reason;
    return plan;
  };
  if (outputTypes.size() != 1) return reject("an index read writes one output, the slot holds " +
                                             std::to_string(outputTypes.size()));
  const IndexReadProgram p = describeIndexReadProgram(
      spec, tensorShapes, tensorTypes, outputShapes[0], outputTypes[0], iArgs, numIArgs,
      indexReadHasAxisTensor(spec, static_cast<int>(tensorTypes.size())), shapeAxis);
  if (!p.supported()) return reject(p.reason);

  KernelExprIndexRead& r = plan.indexRead;
  r.present = true;
  r.clamp = p.clampOutOfRange;
  r.tableStreams = p.binding.dataInputs;
  r.tableStorage = tensorTypes[static_cast<size_t>(r.tableStreams[0])];
  r.idStream = p.literalIndicesPresent ? -1 : p.binding.movement.indexOperand;
  r.idStorage = r.idStream >= 0 ? tensorTypes[static_cast<size_t>(r.idStream)] : INT64;
  // A read that checks its ids (checkIndices) records the first one its kernel refuses. Literal ids are host
  // constants the host guard reads, so they record nothing.
  if (r.idStream >= 0 && indexReadChecksIndices(p, numBArgs > 0, numBArgs > 0 && bArgs != nullptr && bArgs[0]))
    r.statusCode = p.tupleDepth > 0 ? KERNEL_STATUS_GATHER_ND_INDEX : KERNEL_STATUS_GATHER_INDEX;
  plan.space = outputShapes[0];

  // The compute type holds every id the slot can give and every position it
  // addresses. An unsigned 64-bit id wraps negative in it: out of range, as
  // the id is, unless the row clamps it, toward 0 instead of the last slice.
  const LongType tableLength = shapeLength(tensorShapes[static_cast<size_t>(r.tableStreams[0])]);
  const LongType stackedLength = tableLength * static_cast<LongType>(r.tableStreams.size());
  const LongType idLength = r.idStream >= 0 ? shapeLength(tensorShapes[static_cast<size_t>(r.idStream)]) : 0;
  bool narrowIds = r.idStream >= 0 ? idsFitInt32(r.idStorage) : true;
  for (LongType id : p.literalIndices)
    narrowIds = narrowIds && id >= std::numeric_limits<int32_t>::min() && id <= std::numeric_limits<int32_t>::max();
  if (r.clamp && r.idStorage == UINT64) return reject("a clamped index read takes no UINT64 ids");
  constexpr LongType kInt32Max = std::numeric_limits<int32_t>::max();
  const bool narrow = narrowIds && stackedLength <= kInt32Max && idLength <= kInt32Max &&
                      shapeLength(plan.space) <= kInt32Max;
  const DataType compute = narrow ? INT32 : INT64;

  KernelExprInvocation& invocation = plan.invocation;
  invocation.spec = spec;
  invocation.signature = &indexReadSignature();
  invocation.storage = r.tableStorage;
  invocation.compute = compute;
  invocation.inputs = tensorTypes;
  invocation.outputs = {r.tableStorage};
  for (size_t i = 0; i < tensorTypes.size(); ++i) {
    KernelExprMapInput input;
    input.storage = tensorTypes[i];
    input.stream = static_cast<int>(i);
    plan.inputs.push_back(input);
  }
  KernelExprMapOutput output;
  output.storage = outputTypes[0];
  output.shape = plan.space;
  plan.outputs.push_back(output);

  const size_t components = p.tupleDepth > 0 ? static_cast<size_t>(p.tupleDepth) : 1;
  auto tableAxisOf = [&](size_t j) { return p.tupleDepth > 0 ? static_cast<int>(j) : p.axis; };
  bool emptyAxis = false;
  for (size_t j = 0; j < components; ++j) emptyAxis = emptyAxis || p.tableShape[tableAxisOf(j)] == 0;
  r.allZero = emptyAxis || shapeLength(plan.space) == 0;
  // An empty output presents no position, so no kernel reads an id to refuse (native's device path launches none
  // either). A checked read over an empty table axis refuses every id: it still reads them and records, and writes
  // the zero FILL.
  if (shapeLength(plan.space) == 0) r.statusCode = 0;
  if (r.allZero && r.statusCode == 0) return plan;

  // Scales over the space. Axis form: the ids span space axes [axis, axis +
  // index rank), the table's other axes the rest. Tuple form: the ids span the
  // leading index-prefix axes, each component j one position further along the
  // index operand's last axis; the table's trailing axes span the rest.
  const size_t rank = plan.space.size();
  const std::vector<LongType> tableStrides = denseStrides(p.tableShape, 'c');
  const std::vector<LongType> idStrides = denseStrides(p.indexShape, 'c');
  r.baseScales.assign(rank, 0);
  if (p.tupleDepth > 0) {
    const size_t prefix = p.indexShape.size() - 1;
    std::vector<LongType> scales(rank, 0);
    for (size_t d = 0; d < prefix; ++d) scales[d] = idStrides[d];
    for (size_t j = 0; j < components; ++j) {
      r.idScales.push_back(scales);
      r.idBounds.push_back(static_cast<LongType>(j));
    }
    for (size_t d = prefix; d < rank; ++d) r.baseScales[d] = tableStrides[static_cast<size_t>(p.tupleDepth) + d - prefix];
  } else {
    const size_t axis = static_cast<size_t>(p.axis);
    const size_t indexRank = p.indexShape.size();
    std::vector<LongType> scales(rank, 0);
    for (size_t k = 0; k < indexRank; ++k) scales[axis + k] = idStrides[k];
    r.idScales.push_back(scales);
    r.idBounds.push_back(0);
    for (size_t d = 0; d < axis; ++d) r.baseScales[d] = tableStrides[d];
    for (size_t d = axis + indexRank; d < rank; ++d) r.baseScales[d] = tableStrides[d - indexRank + 1];
  }

  // The address: each id clamped into its table axis adds its stride to the
  // base; the unclamped range test is the zero-fill condition. Stacked tables
  // address one virtual [tables, ...] table, split back into a stream and a
  // position within it.
  ExprGraph& g = r.address;
  std::vector<Expr> ids;
  if (r.idStream < 0) {
    // CONST_F carries a double, not a full-width integer. Two exact words
    // reconstruct every LongType in the invocation's integral compute type;
    // neither LongType extremum passes through a rounded double literal.
    const auto literal = [&](LongType value) {
      constexpr LongType wordBase = LongType(1) << 32;
      if (value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max())
        return g.c(static_cast<double>(value));
      return g.c(static_cast<double>(value / wordBase)) * g.c(static_cast<double>(wordBase)) +
             g.c(static_cast<double>(value % wordBase));
    };
    const Expr at = g.input(0);
    Expr id = literal(p.literalIndices.back());
    for (size_t k = p.literalIndices.size() - 1; k-- > 0;)
      id = select(eq(at, g.c(static_cast<double>(k))), literal(p.literalIndices[k]), id);
    ids.push_back(id);
  } else {
    for (size_t j = 0; j < components; ++j) ids.push_back(g.input(static_cast<int32_t>(j)));
  }
  Expr position = g.input(static_cast<int32_t>(components));
  Expr inRange;
  std::vector<Expr> inAxes;
  for (size_t j = 0; j < components; ++j) {
    const int tableAxis = tableAxisOf(j);
    const LongType extent = p.tableShape[static_cast<size_t>(tableAxis)];
    const LongType stride = tableStrides[static_cast<size_t>(tableAxis)];
    const Expr safe = min(max(ids[j], 0.0), static_cast<double>(extent - 1));
    position = position + (stride == 1 ? safe : safe * static_cast<double>(stride));
    const Expr inAxis = logicalAnd(ids[j] >= 0.0, ids[j] < static_cast<double>(extent));
    inAxes.push_back(inAxis);
    inRange = inRange.valid() ? logicalAnd(inRange, inAxis) : inAxis;
  }
  std::vector<Expr> selectors;
  if (p.binding.stackData) {
    const Expr stream = position / static_cast<double>(tableLength);
    position = position - stream * static_cast<double>(tableLength);
    for (size_t k = 0; k + 1 < r.tableStreams.size(); ++k) selectors.push_back(eq(stream, g.c(static_cast<double>(k))));
  }
  g.setRoot(position);
  for (const Expr& selector : selectors) g.addOutput(selector);
  if (!r.clamp) g.addOutput(inRange);
  // The kernel status record's three values (a checked read never clamps): refuse, then the first refusing
  // component's id and that component's extent, the record's position and limit.
  if (r.statusCode != 0) {
    const size_t last = components - 1;
    Expr refusedId = ids[last];
    Expr refusedLimit = g.c(static_cast<double>(p.tableShape[static_cast<size_t>(tableAxisOf(last))]));
    for (size_t j = last; j-- > 0;) {
      refusedId = select(inAxes[j], refusedId, ids[j]);
      refusedLimit = select(inAxes[j], refusedLimit,
                            g.c(static_cast<double>(p.tableShape[static_cast<size_t>(tableAxisOf(j))])));
    }
    g.addOutput(logicalNot(inRange));
    g.addOutput(refusedId);
    g.addOutput(refusedLimit);
  }
  const std::string invalid = g.validate();
  if (!invalid.empty()) return reject("its address graph is invalid: " + invalid);
  return plan;
}

}  // namespace

// Empty when every SCALAR_INTEGRAL of `graph` (and of every bounded loop body under it) names one of the `bound`
// runtime integral scalars the plan holds and no INPUT_EXTENT / ARG_PARAM is left for a lane to walk; otherwise why
// the body cannot plan here. Only describeMap's resolveCallScalars binds those values (RowDispatchSelect.cpp), so a
// planner that does not run it declines such a body instead of walking it.
static std::string callScalarPlanRejection(const ExprGraph& graph, size_t bound) {
  const auto& nodes = graph.nodes();
  for (size_t n = 0; n < nodes.size(); ++n) {
    const ExprNode& node = nodes[n];
    if (node.op == ExprOp::INPUT_EXTENT || node.op == ExprOp::ARG_PARAM)
      return "node " + std::to_string(n) + " (" + exprOpName(node.op) +
             ") is a value of the call that only describeMap's restatement (RowDispatchSelect.cpp resolveCallScalars) "
             "binds, and this planner does not run it";
    if (node.op == ExprOp::SCALAR_INTEGRAL && (node.index < 0 || static_cast<size_t>(node.index) >= bound))
      return "node " + std::to_string(n) + " reads runtime integral scalar " + std::to_string(node.index) +
             " but the call binds " + std::to_string(bound);
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const std::string why = callScalarPlanRejection(graph.loopBody(static_cast<int32_t>(n)).body, bound);
      if (!why.empty()) return why;
    }
  }
  return "";
}

KernelExprMapPlan planKernelExprMap(const KernelSpec* spec, const std::vector<DataType>& tensorTypes,
                                    const std::vector<std::vector<LongType>>& tensorShapes,
                                    const std::vector<char>& tensorOrders, const std::vector<DataType>& outputTypes,
                                    const std::vector<std::vector<LongType>>& outputShapes, const double* tArgs,
                                    int numTArgs, const LongType* iArgs, int numIArgs, const bool* bArgs,
                                    int numBArgs, uint8_t fp8CallMode, std::optional<LongType> shapeAxis,
                                    const std::vector<std::vector<LongType>>* tensorStrides,
                                    const std::vector<LongType>* integralScalars) {
  KernelExprMapPlan plan;
  auto reject = [&](std::string reason) {
    plan.rejection = std::move(reason);
    return plan;
  };
  if (spec == nullptr) return reject("no KernelSpec describes the op");
  if (tensorShapes.size() != tensorTypes.size() || tensorOrders.size() != tensorTypes.size())
    return reject(spec->name + " is given " + std::to_string(tensorTypes.size()) + " input types, " +
                  std::to_string(tensorShapes.size()) + " shapes and " + std::to_string(tensorOrders.size()) +
                  " orders");
  if (tensorStrides != nullptr && tensorStrides->size() != tensorShapes.size())
    return reject(spec->name + " is given " + std::to_string(tensorShapes.size()) + " input shapes and " +
                  std::to_string(tensorStrides->size()) + " strides");
  if (outputTypes.empty() || outputShapes.size() != outputTypes.size())
    return reject(spec->name + " is given " + std::to_string(outputTypes.size()) + " output types and " +
                  std::to_string(outputShapes.size()) + " shapes");
  // An index read has no body: its program is the shared KernelExprIndexRead.
  // Each input is read through its own layout at the positions the program
  // computes, so the inputs' orders do not enter it.
  if (kernelExprReadsByIndex(spec))
    return planKernelExprIndexRead(spec, tensorTypes, tensorShapes, outputTypes, outputShapes, iArgs, numIArgs,
                                   bArgs, numBArgs, shapeAxis);
  const DataType outputType = outputTypes[0];

  // Admission is the shared sequence every partition-time check also runs
  // (admitKernelExprForTensors): spec inputs the slot binds from tArgs follow
  // its tensor inputs, and the op's extra params are the tArgs after them.
  std::vector<uint8_t> boolArgs;
  if (bArgs != nullptr)
    for (int i = 0; i < numBArgs; ++i) boolArgs.push_back(bArgs[i] ? 1 : 0);
  plan.invocation = admitKernelExprForCall(spec, tensorTypes, outputTypes, tArgs, numTArgs, fp8CallMode, boolArgs);
  if (!plan.invocation.admitted()) return reject(plan.invocation.rejection);
  // Operand placement below binds the same tArg-bound inputs admission appended.
  const KernelExprTArgInputs bound = bindKernelExprTArgInputs(spec, tensorTypes, outputType, tArgs, numTArgs);
  std::vector<DataType> inputTypes = tensorTypes;
  inputTypes.insert(inputTypes.end(), bound.types.begin(), bound.types.end());
  // Everything past admission reads the admitted row: a variadicFold template
  // resolves to a fixed-arity row at the slot's wired arity, and only that row
  // states the operand count, scalars and index space this invocation binds.
  const KernelSpec& admittedSpec = *plan.invocation.spec;
  // The call's exact INT64 values beside the doubles: SCALAR_INTEGRAL reads them unrounded (KernelExpr.h).
  plan.invocation.integralScalars = integralScalars != nullptr ? *integralScalars : std::vector<LongType>();
  {
    const std::string why = callScalarPlanRejection(admittedSpec.body, plan.invocation.integralScalars.size());
    if (!why.empty()) return reject(admittedSpec.name + ": " + why);
  }
  // A length-ratio scalar (ScalarParamSpec::lengthRatioNumeratorInput/
  // lengthRatioDenominatorInput) is not tArgs-backed: admitKernelExpr above
  // resolved it to its shape-free defaultValue because it runs before real
  // shapes are available. Override it now with the real ratio (e.g.
  // reduce_mean_bp's 1/dimLength = gradO.length / input0.length, clamped to
  // >= 1 on both sides exactly as native does), rounded the same way
  // admitKernelExpr rounds an ordinary scalar (to the output's storage type;
  // no length-ratio row has a BOOL output today, and none declares
  // exactCompare either -- that is a comparison-scalar concept, not a
  // length-ratio one).
  for (size_t s = 0; s < admittedSpec.scalars.size() && s < plan.invocation.scalars.size(); ++s) {
    const ScalarParamSpec& param = admittedSpec.scalars[s];
    if (param.lengthRatioNumeratorInput < 0) continue;
    // Denominator -1: one element, so the value is the numerator's own length (simpo_loss_bp's batch).
    const bool unitDenominator = param.lengthRatioDenominatorInput < 0;
    if (static_cast<size_t>(param.lengthRatioNumeratorInput) >= tensorShapes.size() ||
        (!unitDenominator && static_cast<size_t>(param.lengthRatioDenominatorInput) >= tensorShapes.size()))
      return reject(spec->name + " scalar " + param.name + " names a length-ratio input out of range");
    const LongType numeratorLength = std::max<LongType>(
        1, shapeLength(tensorShapes[static_cast<size_t>(param.lengthRatioNumeratorInput)]));
    const LongType denominatorLength =
        unitDenominator ? 1
                        : std::max<LongType>(
                              1, shapeLength(tensorShapes[static_cast<size_t>(param.lengthRatioDenominatorInput)]));
    const double ratio = static_cast<double>(numeratorLength) / static_cast<double>(denominatorLength);
    plan.invocation.scalars[s] = roundToStorage(ratio, outputType);
  }
  const KernelExprInvocation& invocation = plan.invocation;
  const ExprGraph& body = invocation.spec->body;
  if (outputTypes.size() != invocation.outputs.size() ||
      static_cast<size_t>(body.outputCount()) != invocation.outputs.size())
    return reject(spec->name + " writes " + std::to_string(invocation.outputs.size()) + " outputs, its body " +
                  std::to_string(body.outputCount()) + " and the slot holds " + std::to_string(outputTypes.size()));
  const ExprWalkPlan walk = planExprWalk(body);
  if (!walk.ok()) return reject(walk.error);

  // The default domain is output 0. A multi-output gradient MAP instead
  // names gradO's input domain, independently of either gradient's shape.
  if (admittedSpec.indexSpaceInput >= static_cast<int>(tensorShapes.size()))
    return reject(spec->name + " has no tensor for its MAP index-space input");
  plan.space = admittedSpec.indexSpaceInput < 0 ? outputShapes[0] : tensorShapes[admittedSpec.indexSpaceInput];
  std::vector<std::vector<LongType>> inputShapes = tensorShapes;
  std::vector<char> inputOrders = tensorOrders;
  inputShapes.resize(inputTypes.size());
  inputOrders.resize(inputTypes.size(), 'c');
  // The tensors' strides in the same order; a bound tArg input is a rank-0 scalar and has none.
  std::vector<std::vector<LongType>> inputStrides;
  if (tensorStrides != nullptr) {
    inputStrides = *tensorStrides;
    inputStrides.resize(inputTypes.size());
  }
  std::vector<KernelExprAlignedOperand> aligned;
  std::string misaligned =
      alignKernelExprOperands(admittedSpec, inputShapes, inputOrders, plan.space, iArgs, numIArgs, bArgs, numBArgs,
                              tArgs, numTArgs, aligned, tensorStrides != nullptr ? &inputStrides : nullptr);
  if (!misaligned.empty()) return reject(std::move(misaligned));
  // A GATHERED operand carries an all-zero-scale read (kernelExprRead): a
  // positional INPUT leaf over it would read element 0 at every position.
  for (const ExprNode& node : body.nodes()) {
    if (node.op != ExprOp::INPUT && node.op != ExprOp::INPUT_SHIFTED) continue;
    if (node.index >= 0 && static_cast<size_t>(node.index) < aligned.size() &&
        aligned[static_cast<size_t>(node.index)].gathered)
      return reject(spec->name + " input " + std::to_string(node.index) +
                    " is placed GATHERED but the body reads it positionally");
  }
  for (size_t i = 0; i < inputTypes.size(); ++i) {
    KernelExprMapInput input;
    input.storage = inputTypes[i];
    input.viaOutput = invocation.convertInputsToOutput && inputTypes[i] != outputType;
    // A declared predicate (KernelTypeSignature::predicateInputs, set by
    // selectionSignature for a selection's condition) is tested for
    // truthiness in its own storage type by the body's truthy() (ExprOp::TRUTH) --
    // see MapTemplates.h's rawTruthiness branch.
    input.rawTruthiness = invocation.signature != nullptr && i < 32 &&
                          (invocation.signature->predicateInputs & (1u << i)) != 0;
    if (i < tensorTypes.size()) {
      input.stream = static_cast<int>(i);
      input.read = kernelExprRead(inputShapes[i], aligned[i], plan.space);
      input.shape = inputShapes[i];
      input.shapeKnown = true;
      input.gathered = aligned[i].gathered;
      // admittedSpec is the arity-resolved row (variadicFold's fixed-arity
      // target), so its ordinals line up with this loop's tensor-typed `i`
      // directly -- the same assumption EagerTranslation.cpp's own
      // scalarBoundInputs reader (binding.row->scalarBoundInputs) makes.
      for (int ord : admittedSpec.scalarBoundInputs) {
        if (ord == static_cast<int>(i)) { input.valueBaked = true; break; }
      }
    } else {
      // The value the bound input's scalar NDArray holds.
      input.bound = true;
      const double value = bound.values[i - tensorTypes.size()];
      input.constant = input.viaOutput ? roundToStorage(value, outputType) : value;
      // ADR-0194 BOUND_WORDS: a compare row's tArg bound is read from its runtime word, a one-element stream
      // read as element 0 everywhere (describeRuntimeState assigns the stream), never filled as a literal.
      if (!admittedSpec.scalarBoundCompareInputs.empty()) {
        input.boundWord = static_cast<int>(i - tensorTypes.size());
        input.read = kernelExprRead(inputShapes[i], aligned[i], plan.space);
        input.shape = {1};
        input.shapeKnown = true;
        input.stream = -1;
      }
    }
    plan.inputs.push_back(input);
  }
  // A compare row's compare words (KernelSpec::scalarBoundCompareInputs), after every wired and tArg-bound input:
  // the tensor form compares against the bound tensor itself (the same stream and read: compare = value), the
  // tArg form against its bound's compare word (BOUND_WORDS word bounds + k).
  for (size_t k = 0; k < admittedSpec.scalarBoundCompareInputs.size(); ++k) {
    const size_t boundOrdinal = static_cast<size_t>(admittedSpec.scalarBoundInputs[k]);
    if (boundOrdinal >= plan.inputs.size()) return reject(spec->name + " compares a scalar bound it does not bind");
    KernelExprMapInput compare = plan.inputs[boundOrdinal];
    if (compare.bound) {
      if (k >= bound.compares.size()) return reject(spec->name + " binds no compare word for bound " + std::to_string(k));
      compare.constant = bound.compares[k];
      compare.boundWord = static_cast<int>(admittedSpec.scalarBoundInputs.size() + k);
    }
    plan.inputs.push_back(compare);
  }

  // Output k spans the index space, or with sumsBroadcastAxes its likeInput's
  // own shape, which the sum over the axes that input broadcasts along leaves.
  for (size_t k = 0; k < invocation.outputs.size(); ++k) {
    KernelExprMapOutput output;
    const std::string which = spec->name + " output " + std::to_string(k);
    output.storage = invocation.outputs[k];
    if (outputTypes[k] != output.storage)
      return reject(which + " stores " + DataTypeUtils::asString(output.storage) + ", the slot's output holds " +
                    DataTypeUtils::asString(outputTypes[k]));
    output.boolean = walk.booleanValue[static_cast<size_t>(body.outputIndex(static_cast<int32_t>(k)))] != 0;
    // A computed predicate (output.boolean, e.g. a comparison or AND/OR/NOT
    // root) can only ever be stored as BOOL -- there is no other direction
    // to enforce. A numeric/value-routing body (output.boolean false, see
    // planExprWalk: INPUT nodes are never boolean) binding its output's
    // storage to BOOL is a value route, not a predicate -- a selection's x/y
    // inputs carried unchanged into z (KernelSpecOpTable.cpp's
    // selectionSignature), identical in shape to that same body binding its
    // output to KDT_INTEGER_TYPES or KDT_FLOAT_TYPES for its other described
    // signatures. It reaches the ordinary NARROW path below, exactly like
    // any other integral-compute value output.
    if (output.boolean && output.storage != BOOL)
      return reject(which + " is boolean, but its storage is not BOOL");
    output.shape = plan.space;
    output.summed = !admittedSpec.outputs.empty() && admittedSpec.outputs[k].sumsBroadcastAxes;
    if (output.summed) {
      const size_t like = static_cast<size_t>(admittedSpec.outputs[k].likeInput);
      // The sum is left in the input's aligned shape; RESHAPE lays its
      // elements out in C order, the order that input was read in unless a
      // regrouping reshape read it in F order.
      if (plan.inputs[like].read.order != 'c')
        return reject(which + " sums into input " + std::to_string(like) + ", read by an F-order regrouping of " +
                      shapeName(inputShapes[like]) + ": RESHAPE lays elements out in C order");
      output.shape = inputShapes[like];
      output.sumAxes = kernelExprBroadcastAxes(aligned[like].shape, plan.space);
      // Equal-shape gradients are ordinary multi-output MAPs. Do not demand
      // a whole-domain reduction lane when no axis or reshape is involved.
      output.summed = !output.sumAxes.empty() || output.shape != plan.space;
    }
    if (outputShapes[k] != output.shape)
      return reject(which + " has shape " + shapeName(outputShapes[k]) + ", the body writes " +
                    shapeName(output.shape));
    plan.outputs.push_back(output);
  }
  return plan;
}

}  // namespace kernelspec
}  // namespace sd
