/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_UPDATER_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_UPDATER_STAGE_HOOKS_H

#include <graph/kernelspec/OptimizerUpdaterContract.h>

// Included from FamilyStageHooks.h after the dispatcher types. The state
// transition remains emitOptimizerUpdaterProgram; this is its typed primitive
// and storage adapter, shared by every lane (not another updater formula).
namespace sd {
namespace kernelspec {

inline KernelStages familyStages(FamilyTag<RowProgramKind::OPTIMIZER_UPDATER>, const RowDispatch& d,
                                  const LaneTableTraits&) {
  return optimizerUpdaterStagesOf(d.slot.outputs.empty() ? -1 : d.slot.outputs[0].elements());
}

namespace updater_stage {

// The one-operation graph every arithmetic primitive of the updater program
// is admitted and emitted as: INPUT(0), then INPUT(1) when `binary`, the op,
// and, when `materialized`, the node policy that keeps the result a stored
// value (addMaterialized). Walk::binary and Walk::unary call it, and Walk is
// the single adapter admission (Emitting=false) and emission (Emitting=true)
// both instantiate, so a declared table can obtain the same graph without a
// Walk. The input() calls stay arguments of the one binary()/unary() call,
// exactly as the original inline code had them.
inline ExprGraph updaterPrimitiveGraph(ExprOp op, bool binary, bool materialized) {
  ExprGraph g;
  const Expr root = binary ? g.binary(op, g.input(0), g.input(1)) : g.unary(op, g.input(0));
  g.setRoot(root);
  if (materialized) g.setNodePolicy(root, DataType::UNKNOWN, true);
  return g;
}

template <typename T>
struct Value {
  T value{};
  DataType type = DataType::UNKNOWN;
};

// One expression ask the ADMITTING walk (Walk<Lane, false>::graph) makes of the lane's expression table, recorded in
// the order it makes it when an ask sink is set (Walk::recordAsksTo): the graph, its INPUT count, whether its root is
// the boolean `predicate` admitGraph is handed, and the `type` Walk::bind bound as BOTH the compute and the storage
// type (no row, no scalars) before asking. The list is the walk's own, so it states exactly what admission asks; a
// lane's refusal only gates the lane's answer, never the order or content of the asks. ProgramPrimitives.cpp
// (exprSourcesOfOptimizerUpdater) reads it for the program-primitive expression table.
struct ExprAsk {
  ExprGraph graph;
  int inputs = 0;
  bool predicate = false;
  DataType type = DataType::UNKNOWN;
};

template <typename Lane, bool Emitting>
class Walk {
 public:
  using V = Value<typename Lane::Value>;
  using Coordinates = std::vector<V>;
  Walk(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
       DispatchIO<Lane>* io)
      : lane_(lane), tables_(tables), d_(d), stage_(stage), io_(io), emitter_{lane, tables} {}

  const RouteVerdict& refusal() const { return refusal_; }
  // Appends every expression ask of an admitting walk to `sink` (nullptr: none), in ask order, before the lane sees
  // it. Only the admitting instantiation records.
  void recordAsksTo(std::vector<ExprAsk>* sink) { asks_ = sink; }
  void run(const std::function<void()>& epilogue = {}) {
    // Positions are addressing SSA; the program carries them as scalar
    // integral values through the lane's exact representation bridge
    // (RowDispatch.h LaneIndexBridge: identity on unified lanes).
    if constexpr (!LaneWholeSpace<Lane>::value && !LaneIndexBridge<Lane>::available) {
      refuse("optimizer updater's scalar program requires an exact scalar index/value bridge");
      return;
    } else {
      const auto& contract = d_.optimizerUpdater;
      const bool tensors = d_.slot.inputs.size() > static_cast<size_t>(contract.operands);
      const int iteration = d_.slot.iArgs.empty() ? 0 : static_cast<int>(d_.slot.iArgs[0]);
      OptimizerUpdaterCoefficients coefficients;
      if (!tensors && !computeOptimizerUpdaterCoefficients(contract.kind, d_.storage, d_.slot.tArgs.data(),
                                                            iteration, coefficients)) {
        refuse("optimizer updater coefficient projection rejected its central contract");
        return;
      }
      V position = indexConstant(0);
      std::vector<LongType> shape;
      if constexpr (!LaneWholeSpace<Lane>::value) {
        shape = d_.slot.outputs[0].shape;
        if constexpr (Emitting) position.value = LaneIndexBridge<Lane>::value(lane_, io_->row());
      }
      std::vector<std::pair<Coordinates, V>> stores(static_cast<size_t>(contract.operands));
      emitOptimizerUpdaterProgram<V>(contract.kind, d_.storage, shape, position, tensors, iteration, *this,
          [&](int role, const Coordinates& at) { return read(role, at); },
          [&](int hyper) {
            const int input = contract.operands + hyper;
            Coordinates zero(d_.slot.inputs[static_cast<size_t>(input)].shape.size(), indexConstant(0));
            V v = read(input, zero);
            if constexpr (Emitting && LaneWholeSpace<Lane>::value) {
              bind(optimizerUpdaterComputeType(v.type), v.type);
              token(TensorOp::BROADCAST);
              v.value = emitter_.broadcast(v.value, presented());
            } else if constexpr (!Emitting && LaneWholeSpace<Lane>::value) token(TensorOp::BROADCAST);
            return v;
          },
          [&](int hyper) { return d_.slot.inputs[static_cast<size_t>(contract.operands + hyper)].type; },
          [&](int coefficient) {
            // The host projection already rounded to native storage. Widen it
            // once to the program's compute type, never reinterpret its bits.
            return cast(literal(d_.storage, coefficients.values[coefficient]), d_.storage, d_.compute);
          },
          [&](int role, V v, const Coordinates& at) { stores[static_cast<size_t>(role)] = {at, v}; });
      if constexpr (Emitting) {
        row_dispatch::storeMemberRegion(stage_, *io_, [&]() {
          for (size_t role = 0; role < stores.size(); ++role)
            io_->write(static_cast<int>(role), coordinates(stores[role].first), stores[role].second.value);
        }, epilogue);
      }
      const RouteVerdict why = bindLaneTypes(lane_, dispatchLaneTypes(d_, stage_));
      if (!why.empty()) refuse(why);
    }
  }

  V literal(DataType type, double value) {
    const DataType compute = optimizerUpdaterComputeType(type);
    bind(compute, type);
    token(TensorOp::FILL);
    V result{{}, type};
    if constexpr (Emitting) result.value = emitter_.fill(presented(), value);
    if (compute != type) {
      token(TensorOp::NARROW);
      if constexpr (Emitting) result.value = emitter_.narrow(result.value, type, compute);
    }
    return result;
  }
  V cast(V value, DataType from, DataType to) {
    if (from == to) return value;
    // Converting two low-precision storage formats goes through FLOAT32,
    // which represents either source exactly. Storage conversion must not
    // require HALF/BFLOAT16 arithmetic from a device that computes in FLOAT32.
    const bool fromLow = elementTypeInfo(from).isNarrowFloat();
    const bool toLow = elementTypeInfo(to).isNarrowFloat();
    if (fromLow || DataTypeUtils::sizeOfElement(to) > DataTypeUtils::sizeOfElement(from)) {
      const DataType compute = toLow ? DataType::FLOAT32 : to;
      bind(compute, to);
      token(TensorOp::WIDEN);
      if constexpr (!Emitting)
        if (!tables_.tensors.coversType(TensorOp::WIDEN, from)) {
          const std::string reason = tables_.tensors.uncoveredReason(TensorOp::WIDEN, from);
          refuse("optimizer updater WIDEN does not translate " + DataTypeUtils::asString(from) + " storage" +
                 (reason.empty() ? std::string() : ": " + reason));
        }
      if constexpr (Emitting) value.value = emitter_.widen(value.value, from);
      if (toLow) {
        token(TensorOp::NARROW);
        if constexpr (Emitting) value.value = emitter_.narrow(value.value, to, compute);
      }
    } else {
      bind(from, to);
      token(TensorOp::NARROW);
      if constexpr (Emitting) value.value = emitter_.narrow(value.value, to, from);
    }
    value.type = to;
    return value;
  }
  V add(V a, V b) { return binary(ExprOp::ADD, a, b); }
  V sub(V a, V b) { return binary(ExprOp::SUB, a, b); }
  V mul(V a, V b) { return binary(ExprOp::MUL, a, b); }
  V div(V a, V b) { return binary(ExprOp::DIV, a, b); }
  V pow(V a, V b) { return binary(ExprOp::POW, a, b); }
  V greater(V a, V b) { return binary(ExprOp::CMP_GT, a, b, true); }
  V equal(V a, V b) { return binary(ExprOp::CMP_EQ, a, b, true); }
  V unordered(V a, V b) {
    return any(binary(ExprOp::CMP_NE, a, a, true), binary(ExprOp::CMP_NE, b, b, true));
  }
  V any(V a, V b) {
    token(TensorOp::SELECT);
    V result{{}, DataType::BOOL};
    if constexpr (Emitting) result.value = emitter_.select(a.value, a.value, b.value);
    return result;
  }
  V addMaterialized(V a, V b) { return binary(ExprOp::ADD, a, b, false, true); }
  V sqrt(V a) { return unary(ExprOp::SQRT, a); }
  V abs(V a) { return unary(ExprOp::ABS, a); }
  V negate(V a) { return unary(ExprOp::NEG, a); }
  V select(V condition, V a, V b) {
    bind(a.type);
    token(TensorOp::SELECT);
    if constexpr (Emitting) a.value = emitter_.select(condition.value, a.value, b.value);
    return a;
  }
  V indexConstant(LongType value) {
    V result{{}, DataType::INT64};
    if constexpr (Emitting && !LaneWholeSpace<Lane>::value && LaneIndexBridge<Lane>::available)
      result.value = LaneIndexBridge<Lane>::value(lane_, io_->constant(value));
    return result;
  }
  V indexRem(V a, V b) {
    if constexpr (Emitting && !LaneWholeSpace<Lane>::value && LaneIndexBridge<Lane>::available)
      a.value = LaneIndexBridge<Lane>::value(lane_, io_->remainder(LaneIndexBridge<Lane>::index(lane_, a.value),
                                                                   LaneIndexBridge<Lane>::index(lane_, b.value)));
    return a;
  }
  V indexDiv(V a, V b) {
    if constexpr (Emitting && !LaneWholeSpace<Lane>::value && LaneIndexBridge<Lane>::available)
      a.value = LaneIndexBridge<Lane>::value(lane_, io_->divide(LaneIndexBridge<Lane>::index(lane_, a.value),
                                                                LaneIndexBridge<Lane>::index(lane_, b.value)));
    return a;
  }

 private:
  Lane& lane_;
  const KernelLane<Lane>& tables_;
  const RowDispatch& d_;
  const KernelStage& stage_;
  DispatchIO<Lane>* io_;
  kernel_templates::Emitter<Lane> emitter_;
  RouteVerdict refusal_;
  std::vector<ExprAsk>* asks_ = nullptr;

  void refuse(const RouteVerdict& why) {
    if constexpr (Emitting) THROW_EXCEPTION(why.c_str());
    if (refusal_.empty()) refusal_ = why;
  }
  void bind(DataType type, DataType storage = DataType::UNKNOWN) {
    if constexpr (!Emitting) {
      if (!row_dispatch::admissionDevice(d_).computesIn(type))
        refuse("optimizer updater device lacks compute type " + DataTypeUtils::asString(type));
    }
    LaneTypes types = dispatchLaneTypes(d_, stage_);
    types.row = nullptr;
    types.compute = type;
    types.storage = storage == DataType::UNKNOWN ? type : storage;
    types.scalars.clear();
    const RouteVerdict why = bindLaneTypes(lane_, types);
    if (!why.empty()) refuse(why);
  }
  void token(TensorOp op) {
    if constexpr (!Emitting) {
      const RouteVerdict why = kernel_templates::requireTokens(tables_.tensors, {op});
      if (!why.empty()) refuse(why);
    }
  }
  std::vector<LongType> presented() const {
    if constexpr (LaneWholeSpace<Lane>::value) return d_.slot.outputs[0].shape;
    else return {};
  }
  std::vector<typename Lane::Index> coordinates(const Coordinates& at) {
    std::vector<typename Lane::Index> result;
    if constexpr (!LaneWholeSpace<Lane>::value && LaneIndexBridge<Lane>::available)
      for (const V& value : at) result.push_back(LaneIndexBridge<Lane>::index(lane_, value.value));
    return result;
  }
  V read(int input, const Coordinates& at) {
    V value{{}, d_.slot.inputs[static_cast<size_t>(input)].type};
    if constexpr (Emitting) value.value = io_->read(input, coordinates(at));
    return value;
  }
  V graph(const ExprGraph& graph, const std::vector<V>& inputs, DataType type, bool predicate) {
    bind(type);
    V result{{}, predicate ? DataType::BOOL : type};
    if constexpr (Emitting) {
      std::vector<typename Lane::Value> values;
      for (const V& input : inputs) values.push_back(input.value);
      result.value = emitter_.map(graph, values, presented());
    } else {
      if (asks_ != nullptr) asks_->push_back(ExprAsk{graph, static_cast<int>(inputs.size()), predicate, type});
      const RouteVerdict why = kernel_templates::admitGraph(lane_, tables_.exprs, graph,
                                                          static_cast<int>(inputs.size()), predicate);
      if (!why.empty()) refuse(why);
    }
    return result;
  }
  V binary(ExprOp op, V a, V b, bool predicate = false, bool materialized = false) {
    const ExprGraph g = updaterPrimitiveGraph(op, true, materialized);
    return graph(g, {a, b}, a.type, predicate);
  }
  V unary(ExprOp op, V a) {
    const ExprGraph g = updaterPrimitiveGraph(op, false, false);
    return graph(g, {a}, a.type, false);
  }
};
}  // namespace updater_stage

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::OPTIMIZER_UPDATER>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  updater_stage::Walk<Lane, false> walk(lane, tables, d, stages.stages.at(s), nullptr);
  walk.run();
  return walk.refusal();
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::OPTIMIZER_UPDATER>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  updater_stage::Walk<Lane, true> walk(lane, tables, d, stages.stages.at(s), &io);
  walk.run(epilogue);
}

}  // namespace kernelspec
}  // namespace sd
#endif
