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

#ifndef LIBND4J_KERNELSPEC_NODEPOLICYTEMPLATES_H
#define LIBND4J_KERNELSPEC_NODEPOLICYTEMPLATES_H

#include <graph/kernelspec/KernelExprEmitter.h>

#include <optional>
#include <string>
#include <utility>

// The compute-type node policy (ExprLaneTable::nodePolicy), written once
// (ADR-0154). A node annotated with computeType (a native double reflection
// inside a float row, a FloorDiv quotient) or noContraction runs its
// statement on a copy of the lane rescoped to that precision. The policy
// realizes the typed plan (ADR-0161; ExprStatementArgs::heldTypeOf,
// operandTypeOf and held): operand k reaches the statement in the type the plan
// reads it in, converted exactly where the child holds another type (a raw
// predicate never: rawTruthinessOf; a type the plan states none for is left as
// it is), and the result is handed back through the Scope only where the lane's
// own value does not already hold the plan's type (LaneHeldValueTypes,
// KernelExprEmitter.h). The skeleton is shared by every lane that registers
// the policy: which operand is a raw predicate is decided here, once, and the
// statement args are copied whole with only a / b / c replaced, so the fields
// the walk adds (raw truthiness, the loop fields) reach every statement.
//
// A lane supplies only its Scope, a struct of static hooks; derive it from
// DefaultComputeScope<Lane> and override what the lane needs:
//
//   // Empty, or why the lane cannot run `node`'s annotated precision (the
//   // walk's admission answer; return the full sentence).
//   static RouteVerdict admit(const Lane& lane, const ExprNode& node);
//   // True when `node` runs unscoped, on the outer lane, with its args as
//   // they are (e.g. every node of an INTEGRAL walk).
//   static bool passThrough(const Lane& lane, const ExprNode& node);
//   // Rescope the copy's compute fields to `node`'s precision (computeType,
//   // noContraction).
//   static void scope(Lane& scoped, const Lane& outer, const ExprNode& node);
//   // The same rescoping for admission, where the lane holds its bound types
//   // but no IR objects (a builder, a module): only the fields the lane's
//   // admissions read. Default: none (admission reads no scoped field).
//   static void scopeAdmission(Lane& scoped, const Lane& outer, const ExprNode& node);
//   // Operand `child` (a node index of the walk's graph) converted into the
//   // type the plan reads it in (args.operandTypeOf, the scoped compute type
//   // of a scoped node). Called only where the child holds another type
//   // (args.heldTypeOf(child)); never for a raw predicate.
//   static Value operand(Lane& scoped, const Lane& outer, const Args& args, int32_t child, const Value& v);
//   // The statement's result as the lane keeps it (e.g. cast back, recorded,
//   // let-bound, wrapped in an optimization barrier). Called for every result
//   // of a lane that cannot report the type its value holds, and for the
//   // results that hold a type other than the plan's (args.held) on a lane
//   // that can (`exprValueType`, compared by exprValueHoldsType).
//   static Value result(Lane& scoped, const Lane& outer, const Args& args, Value r);
//   // State the statement advanced on the copy, written back to the outer
//   // lane (an SSA counter, a value-type map).
//   static void commit(Lane& outer, Lane& scoped);
//
// Register with scopedComputeNodePolicy<Lane, Scope>(table, everyNode).

namespace sd {
namespace kernelspec {

template <typename Lane>
struct DefaultComputeScope {
  using Value = typename Lane::Value;
  using Args = ExprStatementArgs<Value>;

  static RouteVerdict admit(const Lane&, const ExprNode&) { return RouteVerdict(); }
  static bool passThrough(const Lane&, const ExprNode&) { return false; }
  static void scope(Lane&, const Lane&, const ExprNode&) {}
  static void scopeAdmission(Lane&, const Lane&, const ExprNode&) {}
  static Value operand(Lane&, const Lane&, const Args&, int32_t, const Value& v) { return v; }
  static Value result(Lane&, const Lane&, const Args&, Value r) { return r; }
  static void commit(Lane&, Lane&) {}
};

template <typename Lane, typename Scope>
struct ScopedComputeNodePolicy {
  using Value = typename Lane::Value;
  using Args = ExprStatementArgs<Value>;
  using Table = ExprLaneTable<Lane>;

  static RouteVerdict admitNode(const Lane& lane, const ExprNode& node, typename Table::Admission original) {
    RouteVerdict reason = Scope::admit(lane, node);
    if (!reason.empty()) return reason;
    if (original == nullptr) return RouteVerdict();
    // An explicit CONVERT reads its operand in the outer walk's type (KernelExprTyping.cpp); Scope::admit
    // above already checked any computeType capability, so do not overwrite lane.boundCompute() before
    // CONVERT's own admission calls exprConvertSource.
    if (node.op == ExprOp::CONVERT || Scope::passThrough(lane, node)) return original(lane, node);
    Lane scoped = lane;
    Scope::scopeAdmission(scoped, lane, node);
    return original(scoped, node);
  }

  // Whether the statement's result goes through Scope::result: always on a lane that cannot say what type its
  // value holds, and otherwise only a value that does not hold the type the plan holds the node in.
  static bool resultNeedsScope(const Lane& scoped, const Args& args, const Value& value) {
    if constexpr (detail::LaneHeldValueTypes<Lane>::value) {
      if (args.held == DataType::UNKNOWN) return true;
      const DataType actual = scoped.exprValueType(value);
      return actual == DataType::UNKNOWN || !detail::laneValueHoldsType(scoped, actual, args.held);
    } else {
      (void)scoped;
      (void)args;
      (void)value;
      return true;
    }
  }

  static Value emitNode(Lane& lane, const Args& args, typename Table::Statement original) {
    if (Scope::passThrough(lane, args.node)) {
      // An unscoped node still reads each operand in the type the typed plan states (args.operandTypeOf): INT64
      // beside a position (KernelExprTyping.cpp), in an INTEGRAL walk as in a float one. No scope applies, so the
      // conversion is the outer lane's own (it is passed as both lanes), and the result is the statement's: the
      // walk's cross-check (requireHeldValueType) judges it. A node whose operands already hold their planned types
      // runs exactly as before.
      std::optional<Value> a, b, c;
      bool converted = false;
      auto plannedOperand = [&](const Value* value, int slot, int32_t child, std::optional<Value>& out) -> const Value* {
        if (value == nullptr) return nullptr;
        if (args.rawTruthinessOf(child) != DataType::UNKNOWN) return value;  // a raw predicate stays in its storage
        const DataType from = args.heldTypeOf(child);
        const DataType to = args.operandTypeOf(slot);
        if (from == DataType::UNKNOWN || to == DataType::UNKNOWN || from == to) return value;
        out.emplace(Scope::operand(lane, lane, args, child, *value));
        converted = true;
        return &*out;
      };
      Args planned = args;
      planned.a = plannedOperand(args.a, 0, args.node.a, a);
      planned.b = plannedOperand(args.b, 1, args.node.b, b);
      planned.c = plannedOperand(args.c, 2, args.node.c, c);
      return converted ? original(lane, planned) : original(lane, args);
    }
    Lane scoped = lane;
    Scope::scope(scoped, lane, args.node);
    // Value need not be default-constructible (MLX's array is not).
    std::optional<Value> a, b, c;
    // Operand `slot` (child node `child`) in the type the plan reads it in: converted exactly where the child
    // holds another type. A raw predicate stays in its storage; a type the plan states none for is left as it is.
    auto convert = [&](const Value* value, int slot, int32_t child, std::optional<Value>& out) -> const Value* {
      if (value == nullptr) return nullptr;
      if (args.rawTruthinessOf(child) != DataType::UNKNOWN) return value;  // a raw predicate stays in its storage
      const DataType from = args.heldTypeOf(child);
      const DataType to = args.operandTypeOf(slot);
      if (from == DataType::UNKNOWN || to == DataType::UNKNOWN || from == to) return value;
      out.emplace(Scope::operand(scoped, lane, args, child, *value));
      return &*out;
    };
    Args typed = args;  // keeps booleanResult, values, raw truthiness and the loop fields
    typed.a = convert(args.a, 0, args.node.a, a);
    typed.b = convert(args.b, 1, args.node.b, b);
    typed.c = convert(args.c, 2, args.node.c, c);
    Value produced = original(scoped, typed);
    if (!resultNeedsScope(scoped, args, produced)) {
      Scope::commit(lane, scoped);
      return produced;
    }
    Value result = Scope::result(scoped, lane, args, std::move(produced));
    Scope::commit(lane, scoped);
    return result;
  }
};

// Registers the compute-width node policy `Scope` describes on `table`
// (ExprLaneTable::nodePolicy). `everyNode` applies it to unannotated nodes
// too, for a lane whose every statement needs its operands normalized.
template <typename Lane, typename Scope>
ExprLaneTable<Lane>& scopedComputeNodePolicy(ExprLaneTable<Lane>& table, bool everyNode = false) {
  return table.nodePolicy(&ScopedComputeNodePolicy<Lane, Scope>::emitNode,
                          &ScopedComputeNodePolicy<Lane, Scope>::admitNode, everyNode);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NODEPOLICYTEMPLATES_H
