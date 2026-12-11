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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_OPTIMIZERUPDATERTEMPLATES_H
#define LIBND4J_KERNELSPEC_OPTIMIZERUPDATERTEMPLATES_H

#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/OptimizerUpdaterContract.h>

#include <string>
#include <vector>

// Every optimizer updater row (OptimizerUpdaterKind) as ONE central ExprGraph.
//
// The graph is not written here. It is what emitOptimizerUpdaterProgram
// (OptimizerUpdaterContract.h) states when its primitive tokens build graph
// nodes: the same role reads, coefficient convention, storage rounding,
// native double-literal steps and materialized two-product sums the native
// helpers (helpers/cpu|cuda/updater*.cpp|cu) evaluate. The tokens map one to
// one onto ExprOps:
//   cast to storage (HALF/BFLOAT16)      STORAGE_ROUND
//   cast storage -> compute              no node (the rounded value is exact in compute)
//   cast compute -> DOUBLE               no node; the consuming node evaluates in 64 bits
//   cast DOUBLE -> FLOAT32               x * 1 evaluated in 32 bits (one rounding)
//   addMaterialized                      ADD with noContraction
// A graph with a native double step (optimizerUpdaterUsesDoubleSteps) states
// every node's precision (computeType FLOAT32 or DOUBLE), so a lane evaluates FLOAT32
// steps in FLOAT32 and the double steps in DOUBLE, exactly as native T=float
// arithmetic promotes `1.0 - x`, `T / double` and `T + 1e-32`.
//
// INPUT(role) is role `role`'s element (gradient/update first) in its storage
// type widened to compute; INPUT(operands + i) is tensor hyperparameter i, in
// compute (rounded once from its own type). SCALAR_PARAM(c) is coefficient c,
// computed on the host in the storage type (computeOptimizerUpdaterCoefficients)
// when the hyperparameters are plan constants. Output k is role k's new value,
// already rounded to storage.
namespace sd {
namespace kernelspec {

struct OptimizerUpdaterGraph {
  std::string error;
  ExprGraph graph;
  int inputs = 0;           // operands, plus the tensor hyperparameters
  int outputs = 0;          // operands
  bool doubleSteps = false;  // nodes carry an explicit FLOAT32 / DOUBLE compute type
  bool ok() const { return error.empty(); }
};

namespace optimizer_updater_graph {

// A value of the graph: its node and the type it currently represents.
struct Value {
  Expr e;
  DataType type = DataType::UNKNOWN;
};

// The primitive tokens emitOptimizerUpdaterProgram reaches, as graph nodes.
class Tokens {
 public:
  Tokens(ExprGraph& graph, DataType storage, bool scoped)
      : g_(graph), storage_(storage), compute_(optimizerUpdaterComputeType(storage)), scoped_(scoped) {}

  Value cast(Value x, DataType from, DataType to) {
    if (from == to) return x;
    if (to == storage_ && storage_ != compute_) {
      // Unscoped STORAGE_ROUND: reads x in its held type (DOUBLE for wide steps, compute_
      // otherwise), rounds once directly to storage_, and returns the value held in compute_
      // (KernelExprTyping.cpp). Scoping it to compute_ would promote a DOUBLE operand to
      // FLOAT32 first, double-rounding DOUBLE -> FLOAT32 -> HALF/BFLOAT16.
      return Value{storageRound(x.e), storage_};
    }
    if (to == DataType::DOUBLE) return Value{x.e, DataType::DOUBLE};
    if (from == DataType::DOUBLE) return scope(Value{g_.binary(ExprOp::MUL, x.e, g_.c(1.0)), compute_}, compute_);
    return Value{x.e, to};
  }
  // static_cast<T>(value) for the literal's own type.
  Value literal(DataType type, double value) {
    return Value{g_.c(roundToStorage(value, type)), type == storage_ ? storage_ : type};
  }
  Value add(Value x, Value y) { return binary(ExprOp::ADD, x, y); }
  Value sub(Value x, Value y) { return binary(ExprOp::SUB, x, y); }
  Value mul(Value x, Value y) { return binary(ExprOp::MUL, x, y); }
  Value div(Value x, Value y) { return binary(ExprOp::DIV, x, y); }
  Value pow(Value x, Value y) { return binary(ExprOp::POW, x, y); }
  Value sqrt(Value x) { return unary(ExprOp::SQRT, x); }
  Value abs(Value x) { return unary(ExprOp::ABS, x); }
  Value negate(Value x) { return unary(ExprOp::NEG, x); }
  Value greater(Value x, Value y) { return compare(ExprOp::CMP_GT, x, y); }
  Value equal(Value x, Value y) { return compare(ExprOp::CMP_EQ, x, y); }
  Value unordered(Value x, Value y) {
    const Value nanX = compare(ExprOp::CMP_NE, x, x);
    const Value nanY = compare(ExprOp::CMP_NE, y, y);
    return Value{logicalOr(nanX.e, nanY.e), DataType::BOOL};
  }
  Value any(Value x, Value y) { return Value{logicalOr(x.e, y.e), DataType::BOOL}; }
  Value select(Value condition, Value x, Value y) {
    const DataType type = merged(x, y);
    return scope(Value{g_.ternary(ExprOp::SELECT, condition.e, x.e, y.e), type}, type);
  }
  Value addMaterialized(Value x, Value y) {
    const DataType type = merged(x, y);
    const Expr node = g_.binary(ExprOp::ADD, x.e, y.e);
    g_.setNodePolicy(node, scoped_ ? type : DataType::UNKNOWN, true);
    return Value{node, type};
  }
  // Position arithmetic: the program is bound with no coordinates.
  Value indexConstant(LongType) { return noCoordinates(); }
  Value indexRem(Value, Value) { return noCoordinates(); }
  Value indexDiv(Value, Value) { return noCoordinates(); }
  Value indexAdd(Value, Value) { return noCoordinates(); }
  Value indexMul(Value, Value) { return noCoordinates(); }

 private:
  static Value noCoordinates() {
    THROW_EXCEPTION("optimizer updater graph: the graph is bound with no coordinates");
    return {};
  }
  // DOUBLE_OR_FLOAT32 over both operands and the lane's compute type.
  DataType merged(const Value& x, const Value& y) const {
    return doubleOrFloat32Accumulator({x.type, y.type, compute_});
  }
  Value scope(Value value, DataType type) {
    if (scoped_) g_.setNodePolicy(value.e, type);
    return value;
  }
  Value binary(ExprOp op, Value x, Value y) {
    const DataType type = merged(x, y);
    return scope(Value{g_.binary(op, x.e, y.e), type}, type);
  }
  Value unary(ExprOp op, Value x) {
    const DataType type = doubleOrFloat32Accumulator({x.type, compute_});
    return scope(Value{g_.unary(op, x.e), type}, type);
  }
  Value compare(ExprOp op, Value x, Value y) {
    const Expr node = g_.binary(op, x.e, y.e);
    if (scoped_) g_.setNodePolicy(node, merged(x, y));
    return Value{node, DataType::BOOL};
  }
  ExprGraph& g_;
  DataType storage_;
  DataType compute_;
  bool scoped_;
};

}  // namespace optimizer_updater_graph

// The graph of `kind` updating `storage` roles. `hyperTypes` are the tensor
// hyperparameters' own types (empty for plan-constant hyperparameters, whose
// coefficients the graph reads as SCALAR_PARAMs); `iterationNumber` is IArg(0)
// (0 when absent), which only the tensor form's bias correction reads.
inline OptimizerUpdaterGraph optimizerUpdaterGraphOf(OptimizerUpdaterKind kind, DataType storage,
                                                     const std::vector<DataType>& hyperTypes, int iterationNumber) {
  using optimizer_updater_graph::Tokens;
  using optimizer_updater_graph::Value;
  OptimizerUpdaterGraph result;
  const OptimizerUpdaterContract contract = describeOptimizerUpdater(kind);
  if (!contract.ok()) {
    result.error = "the row states no optimizer updater transition";
    return result;
  }
  if (!optimizerUpdaterStorageType(storage)) {
    result.error = "no native optimizer updater instantiates " + DataTypeUtils::asString(storage) + " storage";
    return result;
  }
  const bool tensorHyperparameters = !hyperTypes.empty();
  if (tensorHyperparameters && hyperTypes.size() != static_cast<size_t>(contract.tArgs)) {
    result.error = "the updater reads " + std::to_string(contract.tArgs) + " tensor hyperparameters, the slot binds " +
                   std::to_string(hyperTypes.size());
    return result;
  }
  for (size_t i = 0; i < hyperTypes.size(); ++i) {
    if (const char* why = optimizerUpdaterHyperparameterRejection(storage, hyperTypes[i])) {
      result.error = "hyperparameter " + std::to_string(i) + " " + why;
      return result;
    }
  }
  result.doubleSteps = optimizerUpdaterUsesDoubleSteps(kind, storage, tensorHyperparameters);
  result.inputs = contract.operands + static_cast<int>(hyperTypes.size());
  result.outputs = contract.operands;
  Tokens tokens(result.graph, storage, result.doubleSteps);
  std::vector<Expr> outputs(static_cast<size_t>(contract.operands));
  auto readRole = [&](int role, const std::vector<Value>&) { return Value{result.graph.input(role), storage}; };
  auto readHyper = [&](int i) { return Value{result.graph.input(contract.operands + i), hyperTypes.at(static_cast<size_t>(i))}; };
  auto hyperType = [&](int i) { return hyperTypes.at(static_cast<size_t>(i)); };
  auto readCoefficient = [&](int c) {
    return Value{result.graph.scalarParam(c), optimizerUpdaterComputeType(storage)};
  };
  auto writeRole = [&](int role, Value value, const std::vector<Value>&) {
    outputs[static_cast<size_t>(role)] = value.e;
  };
  emitOptimizerUpdaterProgram<Value>(kind, storage, {}, Value{}, tensorHyperparameters, iterationNumber, tokens,
                                     readRole, readHyper, hyperType, readCoefficient, writeRole);
  result.graph.setRoot(outputs.front());
  for (size_t k = 1; k < outputs.size(); ++k) result.graph.addOutput(outputs[k]);
  const std::string invalid = result.graph.validate();
  if (!invalid.empty()) result.error = "optimizer updater graph: " + invalid;
  return result;
}

// Empty when `lane` evaluates `program` on values it holds per position
// (`whole` false) or whole (`whole` true, tensor hyperparameters broadcast
// from their one element).
template <typename Lane>
RouteVerdict admitOptimizerUpdaterProgram(Lane& lane, const KernelLane<Lane>& tables, const OptimizerUpdaterGraph& program,
                                         DataType storage, const std::vector<DataType>& inputTypes, bool whole) {
  if (!program.ok()) return program.error;
  const DataType compute = optimizerUpdaterComputeType(storage);
  RouteVerdict illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN});
  if (!illegal.empty()) return illegal;
  bool narrows = storage != compute;
  for (DataType type : inputTypes) narrows = narrows || (type == DataType::DOUBLE && compute != DataType::DOUBLE);
  if (narrows) {
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::NARROW});
    if (!illegal.empty()) return illegal;
  }
  if (whole && program.inputs > program.outputs) {
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::RESHAPE, TensorOp::BROADCAST});
    if (!illegal.empty()) return illegal;
  }
  illegal = kernel_templates::admitGraph(lane, tables.exprs, program.graph, program.inputs);
  return illegal.empty() ? illegal : "optimizer updater: " + illegal;
}

// The new value of every role, in `storage`, from `inputs` (each in its own
// type, `inputTypes`): role elements first, then the tensor hyperparameters.
// `shape` is empty for a value held per position; for a whole-tensor value it
// is the roles' shape, and each hyperparameter is broadcast to it.
template <typename Lane>
std::vector<typename Lane::Value> emitOptimizerUpdaterValues(Lane& lane, const KernelLane<Lane>& tables,
                                                             const OptimizerUpdaterGraph& program, DataType storage,
                                                             const std::vector<typename Lane::Value>& inputs,
                                                             const std::vector<DataType>& inputTypes,
                                                             const std::vector<LongType>& shape) {
  using Value = typename Lane::Value;
  if (!program.ok()) THROW_EXCEPTION(program.error.c_str());
  if (inputs.size() != static_cast<size_t>(program.inputs) || inputTypes.size() != inputs.size())
    THROW_EXCEPTION("optimizer updater: the bound inputs differ from the graph's");
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const DataType compute = optimizerUpdaterComputeType(storage);
  std::vector<Value> values;
  values.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const DataType type = inputTypes[i];
    Value value = type == DataType::DOUBLE && compute != DataType::DOUBLE ? e.narrow(inputs[i], compute, type)
                                                                          : e.widen(inputs[i], type);
    if (!shape.empty() && static_cast<int>(i) >= program.outputs) value = e.broadcast(e.reshape(value, {}), shape);
    values.push_back(value);
  }
  std::vector<Value> outputs;
  if (shape.empty()) {
    lane.bind(program.graph, std::move(values));
    const auto emission = emitExpr(lane, tables.exprs, program.graph);
    if (!emission.success) {
      const std::string message = std::string(tables.exprs.laneName()) + " failed an admitted graph: " + emission.error;
      THROW_EXCEPTION(message.c_str());
    }
    outputs = emission.outputs;
  } else {
    std::vector<uint8_t> boolean;
    outputs = e.mapAll(program.graph, std::move(values), shape, boolean);
  }
  if (outputs.size() != static_cast<size_t>(program.outputs))
    THROW_EXCEPTION("optimizer updater: the graph produced another number of roles");
  if (storage != compute)
    for (Value& value : outputs) value = e.narrow(value, storage, compute);
  return outputs;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_OPTIMIZERUPDATERTEMPLATES_H
