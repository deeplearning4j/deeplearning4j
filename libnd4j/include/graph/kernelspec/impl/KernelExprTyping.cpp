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

#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelExprEmitter.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// The typed walk (ADR-0161): the second phase of the walk plan. planExprWalk (KernelExprEmitter.cpp) decides,
// without a lane, which nodes are booleans, positions and precision scopes. This file adds what depends on the
// lane's compute binding: the type each reachable node's value is held in (ExprWalkPlan::heldType), the type each
// operand holds when its statement reads it (operandType), and whether the graph itself decides the type
// (heldDecided), in one ascending pass over the composed body a lane walks.
//
// It models the shared promotions exactly and invents none (NodePolicyTemplates.h's ScopedComputeNodePolicy):
//  - a node with a computeType scope converts its numeric operands into that scope, except a raw predicate, which
//    stays in its storage type;
//  - a position is INT64 and promotes the operands beside it (planExprWalk's position rule);
//  - an unscoped node of an INTEGRAL walk converts nothing;
//  - an unscoped STORAGE_ROUND of a float walk reads its operand in the type the operand holds and holds the
//    walk's compute type, whatever the operand holds (KernelExpr.h: round to the op's storage dtype, then return
//    to compute dtype): a 64-bit scope's value leaving through the barrier rounds once from that type and comes
//    back in the compute type;
//  - every other node holds the common type of its operands when they agree, else the walk's compute type, the
//    operands converting to it.
// An explicit CONVERT is consumed as its target; this pass never inserts one.
//
// A held type is DECIDED when the graph or the caller states it: a boolean, a position, a scope, a CONVERT's
// target, a BITCAST or SELECT over decided values, a loop slot whose initial value is decided, and an INPUT or
// gathered value whose type the caller declared (ExprTypeBinding::inputHeld, the gather sources). An INPUT the
// caller states nothing about, and a literal, hold the walk's compute type by assumption, so they are not
// decided. The verifier below reads decided types only: a call site may bind an input in another domain than
// the walk computes in, and a program is never rejected over a type it may bind differently. Admission and
// emission are given the same declarations (checkExprLane and emitExpr take the same rawInputs and
// inputTypes), so they reach the same verdict.
namespace sd {
namespace kernelspec {

namespace {

const std::array<DataType, 3> kTypedPlanNoOperands{{DataType::UNKNOWN, DataType::UNKNOWN, DataType::UNKNOWN}};

std::string typedPlanTypeName(DataType type) { return elementTypeInfo(type).name; }

const char* typedPlanOperandName(int slot) { return slot == 0 ? "a" : slot == 1 ? "b" : "c"; }

class TypedPlanWalker {
 public:
  TypedPlanWalker(const ExprGraph& graph, ExprWalkPlan& plan, const ExprTypeBinding& binding)
      : graph_(graph), nodes_(graph.nodes()), plan_(plan), binding_(binding) {}

  void run() {
    const size_t count = nodes_.size();
    plan_.typed = true;
    plan_.errorNode = -1;
    // The positions under this binding: an INTEGRAL walk also holds its OUTPUT_COORD / OUTPUT_EXTENT (and every value
    // computed from one) as INT64 positions, as native coordinate arithmetic does. planExprWalk sees no binding, so
    // it is decided here, before any node is typed; re-running it under any binding resets it to that binding's truth.
    propagateExprPositions(graph_, plan_, binding_.integral());
    plan_.heldType.assign(count, DataType::UNKNOWN);
    plan_.operandType.assign(count, kTypedPlanNoOperands);
    plan_.heldDecided.assign(count, static_cast<uint8_t>(0));
    raw_.assign(count, DataType::UNKNOWN);
    carriedRead_.assign(binding_.loopSlots.size(), static_cast<uint8_t>(0));
    for (size_t i = 0; i < count; ++i) {
      if (plan_.reachable[i] == 0) continue;
      if (!typeNode(i)) return;
    }
    checkLoopSlots();
  }

 private:
  const ExprGraph& graph_;
  const std::vector<ExprNode>& nodes_;
  ExprWalkPlan& plan_;
  const ExprTypeBinding& binding_;
  // Per node: the storage type of an INPUT the caller holds as a raw predicate, UNKNOWN for every other node.
  std::vector<DataType> raw_;
  // Per loop slot: 1 once a reachable LOOP_CARRIED leaf of the body reads it. The body declares a slot's
  // booleanness on that leaf (ExprGraph::loopCarried), so a slot no leaf reads declares nothing.
  std::vector<uint8_t> carriedRead_;

  DataType heldOf(int32_t node) const { return plan_.heldType[static_cast<size_t>(node)]; }
  bool isDecided(int32_t node) const { return plan_.heldDecided[static_cast<size_t>(node)] != 0; }
  bool isRaw(int32_t node) const { return raw_[static_cast<size_t>(node)] != DataType::UNKNOWN; }
  bool isPosition(int32_t node) const {
    return node >= 0 && plan_.positionValue[static_cast<size_t>(node)] != 0;
  }
  // A runtime integral value of the call (exprOpIsIntegralCallValue): the exact INT64 its consumer reads in its own
  // type, as native converts an extent or an iArg where it uses one. Outside an INTEGRAL walk it is no position, so it
  // decides no common type and promotes nothing beside it.
  bool isIntegralCallValue(int32_t node) const {
    return node >= 0 && exprOpIsIntegralCallValue(nodes_[static_cast<size_t>(node)].op);
  }

  bool reject(size_t index, const std::string& problem) {
    plan_.errorNode = static_cast<int32_t>(index);
    plan_.error = "the typed expression plan rejects node " + std::to_string(index) + " (" +
                  exprOpName(nodes_[index].op) + "): " + problem;
    return false;
  }

  void store(size_t index, DataType type, bool decided, const std::array<DataType, 3>& operands) {
    plan_.heldType[index] = type;
    plan_.heldDecided[index] = decided ? 1 : 0;
    plan_.operandType[index] = operands;
  }

  // The children whose values the node's statement reads as numbers: every operand but a boolean op's
  // (its operands are truth values) and a SELECT's condition, and none for a leaf. A BOUNDED_LOOP and a
  // LOOP_RESULT name a loop, not a value; an INPUT_GATHER's coordinates are the gather's own, and so is an
  // INPUT_LAST_AXIS_AT's (its one child is the coordinate it reads at, an INT64 value of its own scope).
  static std::array<int32_t, 3> valueOperands(const ExprNode& node) {
    switch (node.op) {
      case ExprOp::INPUT:
      case ExprOp::SCALAR_PARAM:
      case ExprOp::CONST_F:
      case ExprOp::POSITION_WORD:
      case ExprOp::OUTPUT_COORD:
      case ExprOp::OUTPUT_EXTENT:
      case ExprOp::INPUT_SHIFTED:
      case ExprOp::INPUT_GATHER:
      case ExprOp::INPUT_LAST_AXIS_AT:
      case ExprOp::INPUT_EXTENT:
      case ExprOp::ARG_PARAM:
      case ExprOp::SCALAR_INTEGRAL:
      case ExprOp::REDUCE_POSITION:
      case ExprOp::BOUNDED_LOOP:
      case ExprOp::LOOP_RESULT:
      case ExprOp::LOOP_CARRIED:
      case ExprOp::NOT:
      case ExprOp::AND:
      case ExprOp::OR:
        return {{-1, -1, -1}};
      case ExprOp::SELECT:
        return {{-1, node.b, node.c}};
      default:
        return {{node.a, node.b, node.c}};
    }
  }

  // The type the caller declares for INPUT ordinal `ordinal` (ExprTypeBinding::inputHeld), UNKNOWN when it
  // states none.
  DataType declaredInput(int32_t ordinal) const {
    return ordinal >= 0 && static_cast<size_t>(ordinal) < binding_.inputHeld.size()
               ? binding_.inputHeld[static_cast<size_t>(ordinal)]
               : DataType::UNKNOWN;
  }

  // Whether the caller declares INPUT ordinal `ordinal` a raw predicate: held in its storage type, which no
  // promotion converts.
  bool declaredRaw(int32_t ordinal) const {
    return ordinal >= 0 && static_cast<size_t>(ordinal) < binding_.inputRaw.size() &&
           binding_.inputRaw[static_cast<size_t>(ordinal)] != 0;
  }

  // The type a gathered INPUT_GATHER value is held in, and whether that type is decided. An ordinal the caller
  // declares holds the declared type: a MAP row converts a gathered value by its plan's own per-input
  // conversion whatever the stored type. Otherwise the gather sources decide it -- the compute type when the
  // walk widens the stored value into it (ExprGatherSources::gatherWidening), the stored type when it does
  // not -- and a gathered value with no declared source is assumed held in the compute type.
  DataType gatheredType(size_t index, bool& decided) const {
    return gatheredTypeOf(graph_.gatherInfo(static_cast<int32_t>(index)).inputOrdinal, decided);
  }

  // The same answer for the operand `ordinal` itself: what an INPUT_LAST_AXIS_AT, which names its operand directly
  // instead of through a gather-table entry, reads.
  DataType gatheredTypeOf(int32_t ordinal, bool& decided) const {
    const DataType declared = declaredInput(ordinal);
    if (declared != DataType::UNKNOWN) {
      decided = true;
      return declared;
    }
    const ExprGatherSources* sources = binding_.gather;
    if (sources == nullptr) return binding_.compute;
    const DataType stored = sources->of(ordinal);
    if (stored == DataType::UNKNOWN) return binding_.compute;
    decided = true;
    return sources->gatherWidening(ordinal, binding_.integerWidth, binding_.compute) != DataType::UNKNOWN
               ? binding_.compute
               : stored;
  }

  // Rejects the first pair of value operands of node `index` that are both decided, not raw, and hold
  // different types (`because` ends the message). An operand a computeType scope produced (`skipScoped`) holds
  // its scope's precision by design: its consumer converts it into its own, so it never names a pair. Neither
  // does a runtime integral value of the call under `skipScoped` (isIntegralCallValue): its consumer converts it.
  bool requireEqualOperands(size_t index, const std::array<int32_t, 3>& children, bool skipScoped,
                            const char* because) {
    for (int lhsSlot = 0; lhsSlot < 3; ++lhsSlot) {
      const int32_t lhs = children[static_cast<size_t>(lhsSlot)];
      if (lhs < 0 || isRaw(lhs) || !isDecided(lhs)) continue;
      if (skipScoped && (nodes_[static_cast<size_t>(lhs)].computeType != DataType::UNKNOWN || isIntegralCallValue(lhs)))
        continue;
      for (int rhsSlot = lhsSlot + 1; rhsSlot < 3; ++rhsSlot) {
        const int32_t rhs = children[static_cast<size_t>(rhsSlot)];
        if (rhs < 0 || isRaw(rhs) || !isDecided(rhs) || heldOf(lhs) == heldOf(rhs)) continue;
        if (skipScoped && (nodes_[static_cast<size_t>(rhs)].computeType != DataType::UNKNOWN || isIntegralCallValue(rhs)))
          continue;
        return reject(index, std::string("operand ") + typedPlanOperandName(lhsSlot) + " holds " +
                                 typedPlanTypeName(heldOf(lhs)) + " but operand " + typedPlanOperandName(rhsSlot) +
                                 " holds " + typedPlanTypeName(heldOf(rhs)) + "; " + because);
      }
    }
    return true;
  }

  // Operand `slot` (child node `child`) of node `index`, read as `to`: records the type it holds when read
  // and rejects a conversion no rule defines (conversionRuleOf UNDEFINED) when the child's type is decided.
  // A raw predicate stays in its storage type; an unknown target states nothing.
  bool promote(size_t index, int slot, int32_t child, DataType to, std::array<DataType, 3>& operands) {
    if (child < 0) return true;
    const DataType from = heldOf(child);
    if (isRaw(child) || to == DataType::UNKNOWN) {
      operands[static_cast<size_t>(slot)] = from;
      return true;
    }
    operands[static_cast<size_t>(slot)] = to;
    if (from == to || !isDecided(child)) return true;
    if (conversionRuleOf(from, to) != ConversionRule::UNDEFINED) return true;
    return reject(index, "no conversion is defined from " + typedPlanTypeName(from) + " to " +
                             typedPlanTypeName(to) + ", the type operand " + typedPlanOperandName(slot) +
                             " is read in");
  }

  bool typeNode(size_t index) {
    const ExprNode& node = nodes_[index];
    const bool boolean = plan_.booleanValue[index] != 0;
    const bool position = !boolean && plan_.positionValue[index] != 0;
    const bool hasScope = node.computeType != DataType::UNKNOWN;
    const std::array<int32_t, 3> children = valueOperands(node);

    // The type the graph decides for the node's own value: a boolean, a position, a scope. Everything else
    // holds the walk's compute type until an op below says otherwise.
    DataType type = binding_.compute;
    bool decided = false;
    if (boolean) {
      type = DataType::BOOL;
      decided = true;
    } else if (position) {
      type = DataType::INT64;
      decided = true;
    } else if (hasScope) {
      type = node.computeType;
      decided = true;
    }
    std::array<DataType, 3> operands = kTypedPlanNoOperands;

    switch (node.op) {
      case ExprOp::INPUT: {
        // A type the caller declares is decided: the caller states it, and the verifier reads it. A raw
        // predicate additionally stays in its storage type through every promotion, a computeType scope
        // included (a scope converts numeric operands, never a raw predicate): rotationProgramIn scopes every
        // node of rotationElement, INPUT(4) too, while emitRotation binds that INPUT a raw BOOL. A declared
        // non-raw type still yields to the node's scope.
        const DataType declared = declaredInput(node.index);
        if (declared != DataType::UNKNOWN && declaredRaw(node.index)) {
          type = declared;
          decided = true;
          raw_[index] = type;
        } else if (!hasScope && declared != DataType::UNKNOWN) {
          type = declared;
          decided = true;
        }
        break;
      }
      case ExprOp::SCALAR_INTEGRAL:
      case ExprOp::INPUT_EXTENT:
      case ExprOp::ARG_PARAM:
        // The exact INT64 the call binds, whatever the walk computes in (an INTEGRAL walk's position already is): never
        // rounded into the compute type at the leaf. A consumer reads it in its own type (the promotion below).
        if (!boolean) {
          type = DataType::INT64;
          decided = true;
        }
        break;
      case ExprOp::INPUT_GATHER:
        if (!hasScope) type = gatheredType(index, decided);
        break;
      case ExprOp::INPUT_LAST_AXIS_AT:
        // Reads the stored value of its operand like a gather, at the coordinate its child names.
        if (!hasScope) type = gatheredTypeOf(node.index, decided);
        break;
      case ExprOp::LOOP_CARRIED: {
        const size_t slot = static_cast<size_t>(node.index);
        if (node.index >= 0 && slot < carriedRead_.size()) carriedRead_[slot] = 1;
        if (!boolean && node.index >= 0 && slot < binding_.loopSlots.size()) {
          type = binding_.loopSlots[slot];
          decided = slot < binding_.loopSlotDecided.size() && binding_.loopSlotDecided[slot] != 0;
        }
        break;
      }
      case ExprOp::LOOP_RESULT: {
        const ExprLoopBody& loop = graph_.loopBody(node.a);
        const size_t slot = static_cast<size_t>(node.index);
        if (!boolean && node.index >= 0 && slot < loop.initialValues.size() && loop.initialValues[slot] >= 0) {
          type = heldOf(loop.initialValues[slot]);
          decided = isDecided(loop.initialValues[slot]);
        }
        break;
      }
      case ExprOp::NOT:
      case ExprOp::AND:
      case ExprOp::OR:
        // Truth values in, a truth value out.
        {
          const std::array<int32_t, 3> truthOperands{{node.a, node.b, node.c}};
          for (size_t slot = 0; slot < truthOperands.size(); ++slot)
            if (truthOperands[slot] >= 0) operands[slot] = DataType::BOOL;
        }
        break;
      case ExprOp::TRUTH:
        // Native truthiness is read in the operand's own type: a raw predicate's storage included.
        if (node.a >= 0) operands[0] = heldOf(node.a);
        break;
      case ExprOp::CONVERT: {
        // An explicit conversion, consumed as written: the target is the node's type whatever the position and
        // scope facts say, and the operand is read in its own held type.
        const DataType target = exprConvertTarget(node);
        type = target;
        decided = true;
        if (node.a >= 0) {
          const DataType source = heldOf(node.a);
          operands[0] = source;
          if (isDecided(node.a) && conversionRuleOf(source, target) == ConversionRule::UNDEFINED)
            return reject(index, "no conversion is defined from " + typedPlanTypeName(source) + " to " +
                                     typedPlanTypeName(target));
        }
        break;
      }
      case ExprOp::BITCAST: {
        // A reinterpretation: the same-width value of the opposite kind of the operand's held type. A scope
        // converts the operand into the scope first, like any scoped node.
        if (node.a < 0) break;
        DataType operand = heldOf(node.a);
        bool operandDecided = isDecided(node.a);
        if (hasScope) {
          if (!promote(index, 0, node.a, node.computeType, operands)) return false;
          operand = operands[0];
          operandDecided = !isRaw(node.a);
        } else {
          operands[0] = operand;
        }
        type = kspecBitcastResultType(operand);
        decided = operandDecided;
        if (decided && type == DataType::UNKNOWN)
          return reject(index, "operand holds " + typedPlanTypeName(operand) +
                                   ", which has no same-width pattern of the opposite kind (16, 32 and 64-bit "
                                   "numbers only), so the result has no type");
        break;
      }
      default: {
        // Every other node reads its numeric operands (a SELECT its arms, beside a BOOL condition).
        bool anyPosition = false;
        for (const int32_t child : children) anyPosition = anyPosition || isPosition(child);
        const bool promoting = position || (boolean && anyPosition) || hasScope;

        // The type the operands are read in: INT64 beside a position, the scope under a scope, else the
        // common type of the (non-raw) operands when they agree, else the walk's compute.
        DataType target = binding_.compute;
        bool targetDecided = false;
        if (position || (boolean && anyPosition)) {
          target = DataType::INT64;
          targetDecided = true;
        } else if (hasScope) {
          target = node.computeType;
          targetDecided = true;
        } else {
          bool first = true;
          bool agree = true;
          bool allDecided = true;
          DataType common = DataType::UNKNOWN;
          for (const int32_t child : children) {
            // A runtime integral value of the call decides no common type: it is read in the consumer's, the walk's
            // compute when nothing else decides one, and converted there (promote below).
            if (child < 0 || isRaw(child) || isIntegralCallValue(child)) continue;
            if (first)
              common = heldOf(child);
            else if (heldOf(child) != common)
              agree = false;
            first = false;
            allDecided = allDecided && isDecided(child);
          }
          if (!first && agree && common != DataType::UNKNOWN) {
            target = common;
            targetDecided = allDecided;
          }
        }

        if (node.op == ExprOp::SELECT) operands[0] = DataType::BOOL;
        for (int slot = 0; slot < 3; ++slot)
          if (!promote(index, slot, children[static_cast<size_t>(slot)], target, operands)) return false;
        if (!boolean && !position && !hasScope) {
          type = target;
          decided = targetDecided;
          // STORAGE_ROUND of a float walk: the promotion above recorded the operand in its own held type (the
          // common type of a single operand), and the node holds the walk's compute type, which the op's own
          // definition fixes, so that type is decided. The unscoped node of an INTEGRAL or BOOL walk is the
          // identity (ExprLaneTable::integralStorageRound returns its operand) and keeps the type above; a raw
          // predicate is no value to round.
          if (node.op == ExprOp::STORAGE_ROUND && node.a >= 0 && !isRaw(node.a) && !binding_.integral() &&
              binding_.compute != DataType::BOOL && binding_.compute != DataType::UNKNOWN) {
            if (isDecided(node.a) && conversionRuleOf(heldOf(node.a), binding_.compute) == ConversionRule::UNDEFINED)
              return reject(index, "no conversion is defined from " + typedPlanTypeName(heldOf(node.a)) + " to " +
                                       typedPlanTypeName(binding_.compute) + ", the type the rounded value is held in");
            type = binding_.compute;
            decided = true;
          }
        }

        // An unscoped node of an INTEGRAL walk converts nothing, so the types its decided operands already
        // hold must agree (a SELECT's arms, a comparison's operands, a shift count and the value it shifts).
        if (binding_.integral() && !promoting &&
            !requireEqualOperands(index, children, false, "an INTEGRAL walk converts no operand implicitly"))
          return false;
        // A SELECT's arms and a comparison's operands in a FLOAT walk are one type as well, once the caller has
        // declared them: unequal decided types reconcile only through an explicit CONVERT, or through the
        // promotion a computeType scope or a position records (the `promoting` nodes, whose operands the plan
        // reads in the scope's or INT64's type), never through whichever promotion a lane would apply to an
        // unscoped node. An operand a scope produced is exempt: its consumer converts it into its own precision.
        if (!binding_.integral() && !promoting && (node.op == ExprOp::SELECT || exprOpIsComparison(node.op)) &&
            !requireEqualOperands(index, children, true,
                                  "a SELECT's arms and a comparison's operands are one type in a float walk, "
                                  "so only an explicit CONVERT reconciles them"))
          return false;
        // An integer-only op reads integers: no float and no truth value.
        if (exprOpIsIntegralOnly(node.op) && !promoting) {
          for (int slot = 0; slot < 3; ++slot) {
            const int32_t child = children[static_cast<size_t>(slot)];
            if (child < 0 || isRaw(child) || !isDecided(child) || elementTypeInfo(heldOf(child)).isInteger())
              continue;
            return reject(index, std::string("operand ") + typedPlanOperandName(slot) + " holds " +
                                     typedPlanTypeName(heldOf(child)) + ", but " + exprOpName(node.op) +
                                     " reads integers only; the node holds " + typedPlanTypeName(type));
          }
        }
        break;
      }
    }
    store(index, type, decided, operands);
    return true;
  }

  // A BOUNDED_LOOP body returns, for each carried slot k, the slot's next value: it must hold the type of the
  // slot's initial value (the carried register keeps one type across iterations) and agree with it on
  // booleanness. Both sides are decided types; the slot's own type is the initial value's, handed in by
  // loopBodyTypeBinding.
  void checkLoopSlots() {
    const size_t slots = binding_.loopSlots.size();
    for (size_t k = 0; k < slots; ++k) {
      if (static_cast<int32_t>(k) >= graph_.outputCount()) return;
      if (k >= binding_.loopSlotDecided.size() || binding_.loopSlotDecided[k] == 0) continue;
      const int32_t out = graph_.outputIndex(static_cast<int32_t>(k));
      if (out < 0 || plan_.reachable[static_cast<size_t>(out)] == 0) continue;
      const DataType slotType = binding_.loopSlots[k];
      const bool declaredBoolean = graph_.loopCarriedIsBoolean(static_cast<int32_t>(k));
      if (carriedRead_[k] != 0 && (slotType == DataType::BOOL) != declaredBoolean) {
        reject(static_cast<size_t>(out),
               "loop slot " + std::to_string(k) + " starts as " + typedPlanTypeName(slotType) +
                   " but the body declares it " + (declaredBoolean ? "boolean" : "numeric"));
        return;
      }
      if (isDecided(out) && heldOf(out) != slotType) {
        reject(static_cast<size_t>(out),
               "loop slot " + std::to_string(k) + " starts as " + typedPlanTypeName(slotType) +
                   " but the body returns " + typedPlanTypeName(heldOf(out)));
        return;
      }
    }
  }
};

}  // namespace

void typeExprWalk(const ExprGraph& body, ExprWalkPlan& plan, const ExprTypeBinding& binding) {
  if (!plan.ok()) return;
  TypedPlanWalker(body, plan, binding).run();
}

ExprTypeBinding loopBodyTypeBinding(const ExprTypeBinding& outer, const ExprGraph& graph, const ExprWalkPlan& plan,
                                    int32_t loopNode) {
  const ExprNode& node = graph.nodes()[static_cast<size_t>(loopNode)];
  const ExprLoopBody& loop = graph.loopBody(loopNode);
  ExprTypeBinding inner;
  inner.compute = outer.compute;
  inner.integerWidth = outer.integerWidth;
  // The lane runs the loop under the node's own scope (a statement forces it around loopStep), so the body
  // computes in that type, integrally when the scope is an integer or a truth value.
  if (node.computeType != DataType::UNKNOWN) {
    const ElementTypeInfo& scope = elementTypeInfo(node.computeType);
    inner.compute = node.computeType;
    inner.integerWidth = scope.isInteger() || scope.isBool() ? static_cast<int>(scope.valueBits) : 0;
  }
  inner.gather = outer.gather;
  inner.loopSlots.reserve(loop.initialValues.size());
  inner.loopSlotDecided.reserve(loop.initialValues.size());
  for (const int32_t initial : loop.initialValues) {
    inner.loopSlots.push_back(plan.heldTypeOf(initial));
    inner.loopSlotDecided.push_back(plan.heldIsDecided(initial) ? 1 : 0);
  }
  return inner;
}

}  // namespace kernelspec
}  // namespace sd
