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

#ifndef LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_WALK_H
#define LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_WALK_H

#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/RowGraph.h>

namespace sd {
namespace kernelspec {

// One RowGraph node's arguments, resolved from its bindings against the
// composite call's own arguments (its SlotDescriptor's, ADR-0156).
struct RowGraphNodeArgs {
  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<bool> bArgs;
  // ADR-0204 (f): per tArg, the real input an ArgBinding::INPUT_SCALAR tArg reads at RUN time, -1 for every other
  // tArg; empty when the node binds none. tArgs[k] then holds what the policy's tArgInput hook resolved (the reference
  // reads the element; a lowering states a placeholder and reads the element on the device itself).
  std::vector<int> tArgInputs;
  int tArgInput(size_t k) const { return k < tArgInputs.size() ? tArgInputs[k] : -1; }
  bool readsTArgInput() const {
    for (const int input : tArgInputs)
      if (input >= 0) return true;
    return false;
  }
};

// The outcome of walkRowGraph: `reason` empty when every node ran and every
// real output was written once; `nodeFailed` when the reason is a node's own
// failure (an unresolved operand or binding, or the policy's call), as
// opposed to a graph whose nodes all ran but left a real output unwritten.
struct RowGraphWalkResult {
  std::string reason;
  bool nodeFailed = false;
  bool ok() const { return reason.empty(); }
};

// Walks `graph` in declared order: the one place a RowGraph's operands,
// argument bindings and real outputs are resolved. Every CALL node is a call
// of its own row; `policy` supplies only what its consumer does with that
// call:
//   using Value = ...;  // a copyable handle; Value{} is "absent"
//   bool input(int index, bool liftRank, Value& out, std::string& why);
//   bool shapeOf(const Value& value, std::vector<LongType>& shape, std::string& why);
//   bool outputShape(int output, std::vector<LongType>& shape, std::string& why);
//   bool call(size_t node, const RowGraphNode& n, const std::vector<Value>& operands,
//             const RowGraphNodeArgs& args, int realOutput, Value& result, std::string& why);
// `input`'s `liftRank` is the operand's own RowValue::liftRank (RowGraph.h):
// true when that INPUT may arrive one rank below the graph's own declared
// rank. The walker only forwards the flag; what (if anything) a policy does
// with it is the policy's own contract -- describeRowGraph's lowering policy
// and the reference harness's NativeReplayPolicy both resolve the value
// unchanged (native never reshapes the raw operand either; a graph that
// declares a liftable input also declares its own "reshape" node to
// normalize it, RowGraph.h's RowValue::liftRank doc).
// `realOutput` is the real output index the node writes, -1 for an intermediate.
// On success `outputs` holds every real output.
//
// ── The three ADR-0184 building blocks (U7 rowgraph-loop) ──
// LOOP / STORE_AT / KEYED_FOLD nodes route to OPTIONAL policy hooks; the walk
// itself resolves only what is plan-time DATA (bindings, shapes, the trip
// count's binding arity). A policy that does not define a hook fails CLOSED
// naming the missing primitive (ADR-0184 decision 4), never silently runs
// the node as a CALL or supplies native:
//   bool loop(size_t node, const RowGraphNode& n, const RowGraph& body, const SlotDescriptor& call,
//             const std::vector<Value>& operands, int carriedInputs, int carriedOutputs,
//             int ordinalInput, LongType trips, LongType maxTrips, Value& result, std::string& why);
//   bool storeAt(size_t node, const RowGraphNode& n, const Value& value,
//                const std::vector<LongType>& coords, int realOutput, Value& written, std::string& why);
//     `written` is the real output the store wrote into: the walk records it as real output `realOutput` and as
//     the node's own value, as it records a CALL's result.
//   bool keyedFold(size_t node, const RowGraphNode& n, const std::vector<Value>& operands,
//                  const RowGraphNodeArgs& args, Value& result, std::string& why);
//   bool scalarInput(int index, LongType& value, std::string& why);   // INPUT_SCALAR resolution
//   bool tArgInput(int index, double& value, std::string& why);       // a CALL node's INPUT_SCALAR tArg (ADR-0204)
// `loop` receives the PARENT `call` because the body's own PARENT_IARG/
// TARG/BARG bindings resolve against them (a body node may read the caller's
// blank index, exactly as a parent node does); `operands` = the node's
// operands = the carried seeds ([0, carriedInputs)) followed by the
// PARENT-PASSED values the body reads as its remaining real inputs. A body
// is self-contained: its RowValues name only ITS OWN inputs, nodes and
// outputs (RowGraph.h's LOOP doc) -- no parent NODE references, which a
// nested walk could not resolve.
// `loop`'s reference implementation calls walkRowGraph(body, ...) PER ORDINAL
// (this template is reentrant: that is what keeps the reference harness
// self-proving); a lowering policy lowers the body once and wraps it in the
// lane's LOOP token. `maxTrips` is the iArgs[1] SHAPE binding's resolved
// value when present, else trips (a data-dependent count is bounded by a
// declared extent, never masked, ADR-0168). The hooks are detected with the
// same has_* trait pattern the C++ codebase already uses for HasOutputRead
// (CarriedStageHooks.h): a policy without the hook fails closed.
template <typename Policy, typename = void>
struct HasLoopHook : std::false_type {};
template <typename Policy>
struct HasLoopHook<Policy, std::void_t<decltype(std::declval<Policy&>().loop(
                                size_t{}, std::declval<const RowGraphNode&>(), std::declval<const RowGraph&>(),
                                std::declval<const SlotDescriptor&>(),
                                std::declval<const std::vector<typename Policy::Value>&>(), int{}, int{}, int{},
                                LongType{}, LongType{}, std::declval<typename Policy::Value&>(),
                                std::declval<std::string&>()))>> : std::true_type {};
template <typename Policy, typename = void>
struct HasStoreAtHook : std::false_type {};
template <typename Policy>
struct HasStoreAtHook<Policy, std::void_t<decltype(std::declval<Policy&>().storeAt(
                                  size_t{}, std::declval<const RowGraphNode&>(),
                                  std::declval<const typename Policy::Value&>(),
                                  std::declval<const std::vector<LongType>&>(), int{},
                                  std::declval<typename Policy::Value&>(),
                                  std::declval<std::string&>()))>> : std::true_type {};
template <typename Policy, typename = void>
struct HasRoundOrdinalHook : std::false_type {};
template <typename Policy>
struct HasRoundOrdinalHook<Policy, std::void_t<decltype(std::declval<Policy&>().roundOrdinal(
                                       std::declval<LongType&>(), std::declval<std::string&>()))>>
    : std::true_type {};
template <typename Policy, typename = void>
struct HasSliceStoreAtHook : std::false_type {};
template <typename Policy>
struct HasSliceStoreAtHook<Policy, std::void_t<decltype(std::declval<Policy&>().storeSliceAt(
                                       size_t{}, std::declval<const RowGraphNode&>(),
                                       std::declval<const typename Policy::Value&>(),
                                       std::declval<const std::vector<LongType>&>(), int{}, int{},
                                       std::declval<typename Policy::Value&>(),
                                       std::declval<std::string&>()))>> : std::true_type {};
template <typename Policy, typename = void>
struct HasParentSliceOutputHook : std::false_type {};
template <typename Policy>
struct HasParentSliceOutputHook<Policy, std::void_t<decltype(std::declval<Policy&>().parentSliceOutput(
                                            int{}, std::declval<typename Policy::Value&>(),
                                            std::declval<std::string&>()))>> : std::true_type {};
// ADR-0204 (f): a CALL node's tArg bound to ArgBinding::inputScalar -- element 0 of a real input, read at RUN time
// (batched_gemm_bp's alpha, its GEMM nodes' tArg 0). It routes to the OPTIONAL hook
//   bool tArgInput(int index, double& value, std::string& why);
// which resolves the value the node's call carries: the reference reads the element, a lowering returns the
// placeholder its device program replaces (RowGraphNodeArgs::tArgInputs names the input either way). A policy
// without the hook fails closed: resolveDouble has no plan-time value for the kind.
template <typename Policy, typename = void>
struct HasTArgInputHook : std::false_type {};
template <typename Policy>
struct HasTArgInputHook<Policy, std::void_t<decltype(std::declval<Policy&>().tArgInput(
                                    int{}, std::declval<double&>(), std::declval<std::string&>()))>>
    : std::true_type {};

inline bool rowGraphBindingUsesRoundOrdinal(const ArgBinding& b) {
  if (b.kind == ArgBinding::Kind::ROUND_ORDINAL) return true;
  for (const ArgBinding& term : b.arithTerms)
    if (rowGraphBindingUsesRoundOrdinal(term)) return true;
  return false;
}

inline bool rowGraphSliceMatchesOutput(const std::vector<LongType>& sliceShape,
                                       const std::vector<LongType>& outputShape, int sliceAxis) {
  if (sliceAxis < 0 || static_cast<size_t>(sliceAxis) >= outputShape.size()) return false;
  if (sliceShape.size() == outputShape.size()) {
    for (size_t a = 0; a < outputShape.size(); ++a) {
      const LongType expected = static_cast<int>(a) == sliceAxis ? LongType{1} : outputShape[a];
      if (sliceShape[a] != expected) return false;
    }
    return true;
  }
  if (sliceShape.size() + 1 == outputShape.size()) {
    size_t s = 0;
    for (size_t a = 0; a < outputShape.size(); ++a) {
      if (static_cast<int>(a) == sliceAxis) continue;
      if (sliceShape[s++] != outputShape[a]) return false;
    }
    return true;
  }
  return false;
}

inline void collectLoopBodyParentSliceOutputs(const RowGraph& body, std::vector<int>& out) {
  for (const RowGraphNode& n : body.nodes) {
    if (n.nodeKind == RowGraphNode::Kind::STORE_AT && n.result.kind == RowValue::Kind::OUTPUT &&
        !n.storeCoords.empty()) {
      bool usesOrdinal = false;
      for (const ArgBinding& c : n.storeCoords) usesOrdinal = usesOrdinal || rowGraphBindingUsesRoundOrdinal(c);
      if (usesOrdinal) out.push_back(n.result.index);
    } else if (n.nodeKind == RowGraphNode::Kind::LOOP && !n.loopBodies.empty()) {
      collectLoopBodyParentSliceOutputs(n.loopBodies.front(), out);
    }
  }
}
template <typename Policy, typename = void>
struct HasKeyedFoldHook : std::false_type {};
template <typename Policy>
struct HasKeyedFoldHook<Policy, std::void_t<decltype(std::declval<Policy&>().keyedFold(
                                    size_t{}, std::declval<const RowGraphNode&>(),
                                    std::declval<const std::vector<typename Policy::Value>&>(),
                                    std::declval<const RowGraphNodeArgs&>(),
                                    std::declval<typename Policy::Value&>(), std::declval<std::string&>()))>>
    : std::true_type {};
template <typename Policy, typename = void>
struct HasScalarInputHook : std::false_type {};
// scalarInput takes (index, out, why); the trait names the out param by its
// own type LongType& through declval, so a policy signature drift is a hard
// trait miss, not a silent accept.
template <typename Policy>
struct HasScalarInputHook<Policy, std::void_t<decltype(std::declval<Policy&>().scalarInput(
                                      int{}, std::declval<LongType&>(), std::declval<std::string&>()))>>
    : std::true_type {};
// ── ADR-0184 D2: the multi-result node ──
// A CALL node with moreResults (RowGraph.h) is ONE call of a row returning
// 1 + moreResults.size() results: result 0 is the node's `result`, result k
// its moreResults[k - 1]. It routes to the OPTIONAL hook
//   bool callResults(size_t node, const RowGraphNode& n, const std::vector<Value>& operands,
//                    const RowGraphNodeArgs& args, const std::vector<int>& realOutputs,
//                    std::vector<Value>& results, std::string& why);
// `realOutputs[k]` is the real output result k writes, -1 for an
// intermediate; on success `results` holds one value per result, result 0
// first. A later node reads result k through RowValue::nodeResult. A policy
// without the hook fails closed naming the missing primitive (ADR-0184
// decision 4) -- never a single-result call that drops the rest.
template <typename Policy, typename = void>
struct HasCallResultsHook : std::false_type {};
template <typename Policy>
struct HasCallResultsHook<Policy, std::void_t<decltype(std::declval<Policy&>().callResults(
                                      size_t{}, std::declval<const RowGraphNode&>(),
                                      std::declval<const std::vector<typename Policy::Value>&>(),
                                      std::declval<const RowGraphNodeArgs&>(), std::declval<const std::vector<int>&>(),
                                      std::declval<std::vector<typename Policy::Value>&>(),
                                      std::declval<std::string&>()))>> : std::true_type {};
template <typename Policy>
RowGraphWalkResult walkRowGraph(const RowGraph& graph, const SlotDescriptor& call, Policy& policy,
                                std::vector<typename Policy::Value>& outputs) {
  using Value = typename Policy::Value;
  RowGraphWalkResult result;
  const size_t count = graph.nodes.size();
  std::vector<Value> nodes(count);
  std::vector<bool> nodeWritten(count, false);
  // ADR-0184 D2: each multi-result node's results 1..R-1 (empty for a single-result node).
  std::vector<std::vector<Value>> moreValues(count);
  outputs.assign(static_cast<size_t>(graph.realOutputs), Value{});
  std::vector<bool> outputWritten(outputs.size(), false);
  const auto fail = [&](size_t i, const RowGraphNode& node, const std::string& why) {
    result.reason = "node " + std::to_string(i) + " (" + node.rowName + "): " + why;
    result.nodeFailed = true;
    return result;
  };
  // A value an operand or SHAPE binding names: a real input, a real output an
  // earlier node wrote, or an earlier node's result.
  const auto valueOf = [&](const RowValue& v, Value& out, std::string& why) -> bool {
    // Only a NODE value names a result past 0 (RowValue::result, ADR-0184 D2).
    if (v.kind != RowValue::Kind::NODE && v.result != 0) {
      why = "a real input or output value names a result past 0";
      return false;
    }
    switch (v.kind) {
      case RowValue::Kind::INPUT:
        return policy.input(v.resolveInputIndex(call), v.liftRank, out, why);
      case RowValue::Kind::OUTPUT:
        if (v.index < 0 || static_cast<size_t>(v.index) >= outputs.size() || !outputWritten[static_cast<size_t>(v.index)]) {
          why = "an operand has no value yet";
          return false;
        }
        out = outputs[static_cast<size_t>(v.index)];
        return true;
      case RowValue::Kind::NODE: {
        // resolveInputIndex is already Kind-agnostic (a plain int selector
        // keyed on guardArgIndex/guardNegate/guardAltIndex, RowGraph.h):
        // reusing it here, instead of writing a second guard-resolution
        // copy, is what lets RowValue::nodeGuarded (lora_matmul_bp's folded
        // dLdWeight GEMM, whose left/right operand swaps between two FOLDED
        // intermediates, not raw real inputs) share the identical mechanism
        // inputGuarded already uses for INPUT. Every pre-existing NODE
        // operand has guardArgIndex==-1 (the default, since only
        // inputGuarded/nodeGuarded ever set it), so resolveInputIndex
        // returns v.index unchanged for every one of them -- this is a pure
        // generalization, not a behavior change for any existing graph.
        const int idx = v.resolveInputIndex(call);
        if (idx < 0 || static_cast<size_t>(idx) >= count || !nodeWritten[static_cast<size_t>(idx)]) {
          why = "an operand has no value yet";
          return false;
        }
        if (v.result == 0) {
          out = nodes[static_cast<size_t>(idx)];
          return true;
        }
        // ADR-0184 D2: result k >= 1 of a multi-result node.
        const std::vector<Value>& more = moreValues[static_cast<size_t>(idx)];
        if (v.result < 0 || static_cast<size_t>(v.result) > more.size()) {
          why = "an operand names result " + std::to_string(v.result) + " of a node that returns " +
                std::to_string(more.size() + 1);
          return false;
        }
        out = more[static_cast<size_t>(v.result) - 1];
        return true;
      }
      default:
        // RowValue::Kind is closed to {INPUT, OUTPUT, NODE}; fail closed rather
        // than silently treating a future kind as a node index.
        why = "an operand names an unknown value kind";
        return false;
    }
  };
  for (size_t i = 0; i < count; ++i) {
    const RowGraphNode& node = graph.nodes[i];
    std::string why;
    std::vector<Value> operands;
    for (const RowValue& operand : node.operands) {
      Value value{};
      if (!valueOf(operand, value, why)) return fail(i, node, why);
      operands.push_back(value);
    }
    RowGraphNodeArgs resolved;
    // A DTYPE binding reaches the walk only when rowGraphBindOperandTypes (RowGraph.h) could not bind it -- it names an
    // operand the call does not wire, or one of unknown type -- or was never run on this graph. Either way the dtype is
    // unknown, and a node never reads one nothing bound (resolveInt/resolveDouble/resolveBool know no such kind).
    const auto namesUnboundDtype = [](const std::vector<ArgBinding>& bindings) {
      for (const ArgBinding& b : bindings)
        if (b.kind == ArgBinding::Kind::DTYPE) return true;
      return false;
    };
    if (namesUnboundDtype(node.iArgs) || namesUnboundDtype(node.tArgs) || namesUnboundDtype(node.bArgs))
      return fail(i, node, "an argument names a dtype of the call that no operand type binds (ArgBinding::Kind::DTYPE)");
    // The shape a SHAPE binding names: a real output's declared shape, a real input's or an earlier node's.
    const auto shapeNamed = [&](const ArgBinding& b, std::vector<LongType>& shape, std::string& whyNot) -> bool {
      if (b.shapeValueOutput >= 0) return policy.outputShape(b.shapeValueOutput, shape, whyNot);
      Value source{};
      const RowValue named =
          b.shapeValueInput >= 0 ? RowValue::input(b.shapeValueInput) : RowValue::node(b.shapeValueNode);
      return valueOf(named, source, whyNot) && policy.shapeOf(source, shape, whyNot);
    };
    // One INT64 value of a shape-arithmetic term (ArgBinding::Kind::ARITH, ADR-0184 P3): a literal or parent argument
    // through resolveInt, a single-extent SHAPE through the call's real shapes, an ARITH through its own terms.
    const auto scalarOf = [&](const auto& self, const ArgBinding& b, LongType& out, std::string& whyNot) -> bool {
      switch (b.kind) {
        case ArgBinding::Kind::ARITH: {
          std::vector<LongType> terms;
          terms.reserve(b.arithTerms.size());
          for (const ArgBinding& term : b.arithTerms) {
            LongType v = 0;
            if (!self(self, term, v, whyNot)) return false;
            terms.push_back(v);
          }
          return rowArithCombine(b, terms, out, whyNot);
        }
        case ArgBinding::Kind::SHAPE: {
          if (b.allDims) {
            whyNot = "a shape-arithmetic term names a whole shape, not one extent";
            return false;
          }
          std::vector<LongType> shape;
          if (!shapeNamed(b, shape, whyNot)) {
            whyNot = "a shape-arithmetic term names no known shape";
            return false;
          }
          if (b.leadingProduct || b.trailingDim) {
            if (shape.empty()) {
              whyNot = "a shape-arithmetic term's leading-product or trailing-dim binding names a rank-0 shape";
              return false;
            }
            if (b.trailingDim) {
              out = shape.back();
              return true;
            }
          }
          const int lo = b.leadingProduct ? 0 : b.loAxis;
          const int hi = b.leadingProduct ? static_cast<int>(shape.size()) - 1 : b.hiAxis;
          if (lo < 0 || hi > static_cast<int>(shape.size()) || lo > hi) {
            whyNot = "a shape-arithmetic term names axes outside its shape";
            return false;
          }
          LongType extent = 1;
          for (int axis = lo; axis < hi; ++axis) {
            const LongType dim = shape[static_cast<size_t>(axis)];
            if (dim != 0 && extent > std::numeric_limits<LongType>::max() / dim) {
              whyNot = "a shape-arithmetic term's extent product overflows INT64";
              return false;
            }
            extent *= dim;
          }
          out = extent;
          return true;
        }
        case ArgBinding::Kind::LITERAL:
        case ArgBinding::Kind::PARENT_IARG:
        case ArgBinding::Kind::PARENT_BARG:
          out = b.resolveInt(call);
          return true;
        case ArgBinding::Kind::ROUND_ORDINAL:
          if constexpr (!HasRoundOrdinalHook<Policy>::value) {
            whyNot = "a shape-arithmetic term names ROUND_ORDINAL, which this policy does not evaluate at run time";
            return false;
          } else {
            return policy.roundOrdinal(out, whyNot);
          }
        default:
          whyNot = "a shape-arithmetic term is neither a literal, a parent iArg or bArg, an extent nor arithmetic";
          return false;
      }
    };
    for (const ArgBinding& b : node.iArgs) {
      if (b.kind == ArgBinding::Kind::AXIS_SET) {
        // AXIS_SET (RowGraph.h): the call's axis set, resolved against the named real input's ACTUAL rank and shape
        // and expanded into its form's iArgs. An axis list native rejects declines the call with a typed reason.
        Value source{};
        std::vector<LongType> shape;
        if (!valueOf(RowValue::input(b.axisShapeInput), source, why) || !policy.shapeOf(source, shape, why))
          return fail(i, node, "an axis-set iArg names no known shape");
        std::vector<int> axes;
        std::string axisWhy;
        if (!resolveAxisSet(b.axisSource, call, static_cast<int>(shape.size()), axes, axisWhy) ||
            !axisSetFormValues(b.axisForm, axes, shape, resolved.iArgs, axisWhy))
          return fail(i, node, "an axis-set iArg declines: " + axisWhy);
        continue;
      }
      if (b.kind == ArgBinding::Kind::ARITH) {
        LongType value = 0;
        std::string arithWhy;
        if (!scalarOf(scalarOf, b, value, arithWhy)) return fail(i, node, "a shape-arithmetic iArg declines: " + arithWhy);
        resolved.iArgs.push_back(value);
        continue;
      }
      if (b.kind != ArgBinding::Kind::SHAPE) {
        resolved.iArgs.push_back(b.resolveInt(call));
        continue;
      }
      // SHAPE: either a real output's whole declared shape (b.shapeValueOutput
      // >= 0, ArgBinding::dimsOfOutput), or the named value's dims in
      // [loAxis, hiAxis) -- their product, unless `allDims` pushes every dim.
      std::vector<LongType> shape;
      if (b.shapeValueOutput >= 0) {
        if (!policy.outputShape(b.shapeValueOutput, shape, why)) return fail(i, node, "an iArg names no known shape");
      } else {
        Value source{};
        const RowValue named =
            b.shapeValueInput >= 0 ? RowValue::input(b.shapeValueInput) : RowValue::node(b.shapeValueNode);
        if (!valueOf(named, source, why) || !policy.shapeOf(source, shape, why))
          return fail(i, node, "an iArg names no known shape");
      }
      if (b.allDims) {
        for (LongType dim : shape) resolved.iArgs.push_back(dim);
        continue;
      }
      if (b.leadingProduct) {
        if (shape.empty()) return fail(i, node, "an iArg's leading-product binding names a rank-0 shape");
        LongType extent = 1;
        for (size_t axis = 0; axis + 1 < shape.size(); ++axis) extent *= shape[axis];
        resolved.iArgs.push_back(extent);
        continue;
      }
      if (b.trailingDim) {
        if (shape.empty()) return fail(i, node, "an iArg's trailing-dim binding names a rank-0 shape");
        resolved.iArgs.push_back(shape.back());
        continue;
      }
      if (b.loAxis < 0 || b.hiAxis > static_cast<int>(shape.size())) return fail(i, node, "an iArg names no known shape");
      LongType extent = 1;
      for (int axis = b.loAxis; axis < b.hiAxis; ++axis) extent *= shape[static_cast<size_t>(axis)];
      resolved.iArgs.push_back(extent);
    }
    for (const ArgBinding& b : node.tArgs) {
      if (b.kind != ArgBinding::Kind::INPUT_SCALAR) {
        resolved.tArgs.push_back(b.resolveDouble(call));
        continue;
      }
      // ADR-0204 (f): a run-time input scalar, a single-result CALL node's only (KernelSpecConsistency.cpp's
      // ROW_GRAPH_INPUT_SCALAR_TARG rule), resolved through the policy's hook alone.
      if (node.nodeKind != RowGraphNode::Kind::CALL || !node.moreResults.empty())
        return fail(i, node, "only a single-result CALL node's tArg reads a run-time input scalar (ADR-0204)");
      double value = 0.0;
      if constexpr (!HasTArgInputHook<Policy>::value) {
        return fail(i, node, "a tArg is a run-time input scalar, which this policy does not read");
      } else {
        if (!policy.tArgInput(b.parentIndex, value, why)) return fail(i, node, why);
      }
      resolved.tArgInputs.resize(resolved.tArgs.size(), -1);
      resolved.tArgInputs.push_back(b.parentIndex);
      resolved.tArgs.push_back(value);
    }
    if (!resolved.tArgInputs.empty()) resolved.tArgInputs.resize(resolved.tArgs.size(), -1);
    for (const ArgBinding& b : node.bArgs) resolved.bArgs.push_back(b.resolveBool(call));
    int realOutput = -1;
    bool isRuntimeSliceStore = false;
    if (node.nodeKind == RowGraphNode::Kind::STORE_AT) {
      for (const ArgBinding& coord : node.storeCoords)
        if (rowGraphBindingUsesRoundOrdinal(coord)) {
          isRuntimeSliceStore = true;
          break;
        }
    }
    if (node.result.kind == RowValue::Kind::OUTPUT) {
      if (!isRuntimeSliceStore &&
          (node.result.index < 0 || static_cast<size_t>(node.result.index) >= outputs.size()))
        return fail(i, node, "names a real output the graph does not declare");
      // The once-only rule is a CALL node's: a LOOP body legitimately rewrites
      // the real output it owns every round, and a LOOP body's STORE_AT into
      // a parent real output is a slice store into that parent output
      // (RowGraph.h:683-690; ADR-0205), so only the CALL path below enforces
      // "an earlier node already wrote" (the single write a pure data-flow
      // graph guarantees, ADR-0156 v3).
      realOutput = node.result.index;
    }
    if (!node.moreResults.empty() && node.nodeKind != RowGraphNode::Kind::CALL)
      return fail(i, node, "only a CALL node returns more than one result (ADR-0184 D2)");
    Value value{};
    // ── The three building blocks (U7 rowgraph-loop): plan-time data resolved
    // here, execution in the policy's hook, fail closed when absent ──
    if (node.nodeKind == RowGraphNode::Kind::LOOP) {
      if (node.loopBodies.size() != 1) return fail(i, node, "a LOOP node must hold exactly one body");
      if (node.iArgs.empty()) return fail(i, node, "a LOOP node states no trip count");
      // Trip count: LITERAL/PARENT_IARG resolve through resolveInt; SHAPE
      // through the shape resolution above (already in resolved.iArgs[0]);
      // INPUT_SCALAR through the policy's scalarInput hook only.
      LongType trips = -1;
      const ArgBinding& tripsBinding = node.iArgs[0];
      if (tripsBinding.kind == ArgBinding::Kind::INPUT_SCALAR) {
        if constexpr (!HasScalarInputHook<Policy>::value)
          return fail(i, node, "a LOOP node's trip count is a data-dependent input scalar, which this policy does not read");
        else if (!policy.scalarInput(tripsBinding.parentIndex, trips, why))
          return fail(i, node, why);
      } else {
        trips = resolved.iArgs.empty() ? -1 : resolved.iArgs[0];
      }
      if (trips < 0) return fail(i, node, "a LOOP node's trip count resolved to no value");
      LongType maxTrips = trips;
      if (node.iArgs.size() > 1 && node.iArgs[1].kind == ArgBinding::Kind::SHAPE) {
        if (resolved.iArgs.size() < 2) return fail(i, node, "a LOOP node's max-trip extent resolved to no value");
        maxTrips = resolved.iArgs[1];
        if (trips > maxTrips)
          return fail(i, node, "a LOOP node's trip count exceeds its declared max-trip extent");
      }
      if (node.carriedInputs < 0 || static_cast<size_t>(node.carriedInputs) > operands.size())
        return fail(i, node, "a LOOP node names more carried inputs than it has operands");
      if (node.ordinalInput >= 0 && node.ordinalInput < node.carriedInputs)
        return fail(i, node, "a LOOP node's ordinal input overlaps a carried input");
      if constexpr (!HasLoopHook<Policy>::value)
        return fail(i, node, "a LOOP node reached a policy that lowers no loops (the missing primitive is LOOP)");
      else if (!policy.loop(i, node, node.loopBodies[0], call, operands, node.carriedInputs, node.carriedOutputs,
                            node.ordinalInput, trips, maxTrips, value, why))
        return fail(i, node, why);
      // A LOOP node's result is its final carried state (NODE) or a stored
      // output its body wrote every round; the body's own writes are the
      // policy's to record, but a LOOP node whose result IS a real output
      // marks it written here once, on the node's behalf.
      if (realOutput >= 0) {
        outputs[static_cast<size_t>(realOutput)] = value;
        outputWritten[static_cast<size_t>(realOutput)] = true;
      }
      std::vector<int> parentSlices;
      collectLoopBodyParentSliceOutputs(node.loopBodies[0], parentSlices);
      for (int parentOut : parentSlices) {
        if (parentOut < 0 || static_cast<size_t>(parentOut) >= outputs.size()) continue;
        if constexpr (HasParentSliceOutputHook<Policy>::value) {
          if (!policy.parentSliceOutput(parentOut, outputs[static_cast<size_t>(parentOut)], why))
            return fail(i, node, why);
        }
        outputWritten[static_cast<size_t>(parentOut)] = true;
      }
      nodes[i] = value;
      nodeWritten[i] = true;
      continue;
    }
    if (node.nodeKind == RowGraphNode::Kind::STORE_AT) {
      if (realOutput < 0) return fail(i, node, "a STORE_AT node must write a real output");
      if (operands.size() != 1) return fail(i, node, "a STORE_AT node takes exactly one value operand");
      int sliceAxis = -1;
      int ordinalAxes = 0;
      for (size_t c = 0; c < node.storeCoords.size(); ++c) {
        if (rowGraphBindingUsesRoundOrdinal(node.storeCoords[c])) {
          sliceAxis = static_cast<int>(c);
          ++ordinalAxes;
        }
      }
      if (ordinalAxes > 1)
        return fail(i, node, "a STORE_AT node may reference ROUND_ORDINAL on at most one axis");
      const auto resolveCoordShape = [&](const ArgBinding& coord, LongType& out) -> bool {
        if (coord.allDims) {
          why = "a STORE_AT coordinate names a whole shape, not one extent";
          return false;
        }
        std::vector<LongType> shape;
        if (!shapeNamed(coord, shape, why)) return false;
        if (coord.trailingDim) {
          if (shape.empty()) {
            why = "a STORE_AT trailing-dim coordinate names a rank-0 shape";
            return false;
          }
          out = shape.back();
          return true;
        }
        const int lo = coord.leadingProduct ? 0 : coord.loAxis;
        const int hi = coord.leadingProduct ? static_cast<int>(shape.size()) - 1 : coord.hiAxis;
        if (lo < 0 || hi > static_cast<int>(shape.size()) || lo > hi) {
          why = "a STORE_AT coordinate names axes outside its shape";
          return false;
        }
        LongType extent = 1;
        for (int axis = lo; axis < hi; ++axis) extent *= shape[static_cast<size_t>(axis)];
        out = extent;
        return true;
      };
      if (isRuntimeSliceStore && !HasRoundOrdinalHook<Policy>::value) {
        if constexpr (!HasSliceStoreAtHook<Policy>::value) {
          return fail(i, node,
                      "a STORE_AT node with ROUND_ORDINAL reached a policy that lowers no slice stores (the missing "
                      "primitive is STORE_AT)");
        } else {
          const auto staticSliceOffset = [&](const auto& self, const ArgBinding& b, LongType& offset,
                                             int& ordinalCount) -> bool {
            if (b.kind == ArgBinding::Kind::ROUND_ORDINAL) {
              ++ordinalCount;
              offset = 0;
              return true;
            }
            if (b.kind == ArgBinding::Kind::ARITH) {
              if (b.arithForm != ArgBinding::ArithForm::AFFINE) {
                why = "a STORE_AT ROUND_ORDINAL coordinate supports only additive affine offsets";
                return false;
              }
              LongType sum = b.arithConstant;
              for (size_t t = 0; t < b.arithTerms.size(); ++t) {
                const int before = ordinalCount;
                LongType termVal = 0;
                if (!self(self, b.arithTerms[t], termVal, ordinalCount)) return false;
                if (ordinalCount > before && b.arithCoefficients[t] != 1) {
                  why = "a STORE_AT ROUND_ORDINAL term must have coefficient 1";
                  return false;
                }
                sum += b.arithCoefficients[t] * termVal;
              }
              offset = sum;
              return true;
            }
            if (b.kind == ArgBinding::Kind::SHAPE) return resolveCoordShape(b, offset);
            if (b.kind == ArgBinding::Kind::INPUT_SCALAR) {
              if constexpr (!HasScalarInputHook<Policy>::value) {
                why = "a STORE_AT coordinate is a data-dependent input scalar, which this policy does not read";
                return false;
              } else {
                return policy.scalarInput(b.parentIndex, offset, why);
              }
            }
            offset = b.resolveInt(call);
            return true;
          };
          std::vector<LongType> coords;
          coords.reserve(node.storeCoords.size());
          for (size_t c = 0; c < node.storeCoords.size(); ++c) {
            const ArgBinding& coord = node.storeCoords[c];
            LongType val = 0;
            if (static_cast<int>(c) == sliceAxis) {
              int ordCount = 0;
              if (!staticSliceOffset(staticSliceOffset, coord, val, ordCount)) return fail(i, node, why);
              if (ordCount != 1)
                return fail(i, node, "a STORE_AT slice axis must reference ROUND_ORDINAL exactly once");
            } else if (coord.kind == ArgBinding::Kind::INPUT_SCALAR) {
              if constexpr (!HasScalarInputHook<Policy>::value)
                return fail(i, node, "a STORE_AT coordinate is a data-dependent input scalar, which this policy does not read");
              else if (!policy.scalarInput(coord.parentIndex, val, why)) return fail(i, node, why);
            } else if (coord.kind == ArgBinding::Kind::ARITH) {
              std::string arithWhy;
              if (!scalarOf(scalarOf, coord, val, arithWhy))
                return fail(i, node, "a STORE_AT shape-arithmetic coordinate declines: " + arithWhy);
            } else if (coord.kind == ArgBinding::Kind::SHAPE) {
              if (!resolveCoordShape(coord, val)) return fail(i, node, why);
            } else {
              val = coord.resolveInt(call);
            }
            coords.push_back(val);
          }
          if (!policy.storeSliceAt(i, node, operands[0], coords, sliceAxis, realOutput, value, why))
            return fail(i, node, why);
          nodes[i] = value;
          nodeWritten[i] = true;
          continue;
        }
      }
      // Coordinates: LITERAL/PARENT_IARG resolve directly; SHAPE resolves
      // through shapeNamed; ROUND_ORDINAL through roundOrdinal; INPUT_SCALAR through scalarInput.
      std::vector<LongType> coords;
      coords.reserve(node.storeCoords.size());
      for (size_t c = 0; c < node.storeCoords.size(); ++c) {
        const ArgBinding& coord = node.storeCoords[c];
        if (coord.kind == ArgBinding::Kind::INPUT_SCALAR) {
          LongType scalar = 0;
          if constexpr (!HasScalarInputHook<Policy>::value)
            return fail(i, node, "a STORE_AT coordinate is a data-dependent input scalar, which this policy does not read");
          else if (!policy.scalarInput(coord.parentIndex, scalar, why)) return fail(i, node, why);
          coords.push_back(scalar);
        } else if (coord.kind == ArgBinding::Kind::ROUND_ORDINAL) {
          LongType ordinal = 0;
          if constexpr (!HasRoundOrdinalHook<Policy>::value)
            return fail(i, node, "a STORE_AT coordinate names ROUND_ORDINAL, which this policy does not evaluate at run time");
          else if (!policy.roundOrdinal(ordinal, why)) return fail(i, node, why);
          coords.push_back(ordinal);
        } else if (coord.kind == ArgBinding::Kind::ARITH) {
          LongType arithVal = 0;
          std::string arithWhy;
          if (!scalarOf(scalarOf, coord, arithVal, arithWhy))
            return fail(i, node, "a STORE_AT shape-arithmetic coordinate declines: " + arithWhy);
          coords.push_back(arithVal);
        } else if (coord.kind == ArgBinding::Kind::SHAPE) {
          LongType dim = -1;
          if (!resolveCoordShape(coord, dim) || dim < 0)
            return fail(i, node, "a STORE_AT coordinate's extent resolved to no value");
          coords.push_back(dim);
        } else {
          coords.push_back(coord.resolveInt(call));
        }
      }
      if constexpr (!HasStoreAtHook<Policy>::value)
        return fail(i, node, "a STORE_AT node reached a policy that writes no computed-index stores (the missing primitive is STORE_AT)");
      // The policy names the output it wrote (`value`): a default Value{} here recorded no real output at all.
      else if (!policy.storeAt(i, node, operands[0], coords, realOutput, value, why)) return fail(i, node, why);
      if (!isRuntimeSliceStore) {
        outputs[static_cast<size_t>(realOutput)] = value;
        outputWritten[static_cast<size_t>(realOutput)] = true;
      }
      nodes[i] = value;
      nodeWritten[i] = true;
      continue;
    }
    if (node.nodeKind == RowGraphNode::Kind::KEYED_FOLD) {
      if constexpr (!HasKeyedFoldHook<Policy>::value)
        return fail(i, node, "a KEYED_FOLD node reached a policy that folds no keyed domains (the missing primitive is KEYED_FOLD)");
      else if (!policy.keyedFold(i, node, operands, resolved, value, why)) return fail(i, node, why);
      if (realOutput >= 0) {
        outputs[static_cast<size_t>(realOutput)] = value;
        outputWritten[static_cast<size_t>(realOutput)] = true;
      }
      nodes[i] = value;
      nodeWritten[i] = true;
      continue;
    }
    // ── ADR-0184 D2: a multi-result CALL node, one call whose results 1..R-1 are its moreResults ──
    if (!node.moreResults.empty()) {
      std::vector<int> realOutputs{realOutput};
      for (const RowValue& extra : node.moreResults) {
        if (extra.kind == RowValue::Kind::OUTPUT) {
          if (extra.index < 0 || static_cast<size_t>(extra.index) >= outputs.size())
            return fail(i, node, "names a real output the graph does not declare");
          realOutputs.push_back(extra.index);
        } else if (extra.kind == RowValue::Kind::NODE) {
          realOutputs.push_back(-1);
        } else {
          return fail(i, node, "a result names a real input");
        }
      }
      for (size_t k = 0; k < realOutputs.size(); ++k) {
        const int written = realOutputs[k];
        if (written < 0) continue;
        if (outputWritten[static_cast<size_t>(written)])
          return fail(i, node, "writes a real output an earlier node already wrote");
        for (size_t j = 0; j < k; ++j)
          if (realOutputs[j] == written) return fail(i, node, "writes one real output through two of its results");
      }
      if constexpr (!HasCallResultsHook<Policy>::value) {
        return fail(i, node,
                    "a multi-result node reached a policy that lowers no multi-result calls (the missing primitive is "
                    "the multi-result node)");
      } else {
        std::vector<Value> results;
        if (!policy.callResults(i, node, operands, resolved, realOutputs, results, why)) return fail(i, node, why);
        if (results.size() != realOutputs.size())
          return fail(i, node, "the call returned " + std::to_string(results.size()) + " results, the node declares " +
                                   std::to_string(realOutputs.size()));
        for (size_t k = 0; k < realOutputs.size(); ++k) {
          if (realOutputs[k] < 0) continue;
          outputs[static_cast<size_t>(realOutputs[k])] = results[k];
          outputWritten[static_cast<size_t>(realOutputs[k])] = true;
        }
        nodes[i] = results[0];
        moreValues[i].assign(results.begin() + 1, results.end());
        nodeWritten[i] = true;
        continue;
      }
    }
    if (realOutput >= 0 && outputWritten[static_cast<size_t>(realOutput)])
      return fail(i, node, "writes a real output an earlier node already wrote");
    if (!policy.call(i, node, operands, resolved, realOutput, value, why)) return fail(i, node, why);
    if (realOutput >= 0) {
      outputs[static_cast<size_t>(realOutput)] = value;
      outputWritten[static_cast<size_t>(realOutput)] = true;
    }
    // Recorded unconditionally, even when realOutput >= 0: RowGraph.h's
    // RowValue::Kind::NODE doc is "an earlier node's own (single) result",
    // full stop -- a later node's NODE operand names THIS node, never
    // whether its result also happens to satisfy a real output (ADR-0156
    // v3). `value` is the SAME Value either way (the lowering policy's own
    // `finish()` populates it for a real-output node too, as a read of that
    // output at its own declared type), so the later node and the real
    // output observe identical data.
    nodes[i] = value;
    nodeWritten[i] = true;
  }
  for (size_t k = 0; k < outputs.size(); ++k)
    if (!outputWritten[k] && !slotOutputElided(call, k)) {
      result.reason = "no node writes real output " + std::to_string(k);
      return result;
    }
  return result;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_WALK_H
