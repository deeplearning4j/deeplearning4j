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

#ifndef LIBND4J_KERNELSPEC_MAPTEMPLATES_H
#define LIBND4J_KERNELSPEC_MAPTEMPLATES_H

#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <system/common.h>

#include <algorithm>
#include <string>
#include <vector>

// The one MAP program (ADR-0141): a spec's elementwise body over its index
// space, written once against the tensor tokens. planKernelExprMap decides
// every read and store; this template is the only place that turns a plan
// into a backend program, so no lane places operands, converts them or
// rounds outputs on its own.
//   1. A tensor input is READ over the space in its storage type and WIDENed
//      to the compute type. Under the OUTPUT compute rule (viaOutput) it
//      first takes the value the output storage holds: NARROW from its
//      storage, then WIDEN from the output's. A bound input is a FILL of its
//      constant.
//   2. The body maps them (Emitter::mapAll); every output spans the space.
//   3. A summed output REDUCEs (SUM) over its sumAxes in the compute type and
//      is RESHAPEd to its shape.
//   4. Each numeric output NARROWs once to its storage; a boolean output is
//      the lane's boolean value.
// The lane's driver configures its compute type, storage and scalars before
// admitting, binds tensor input i as READ stream i, and stores the values the
// template returns. `wholeSpace` says whether the lane holds each value over
// the whole space (an array, a tile covering it); a lane that holds one
// position per invocation or loop iteration cannot sum an output, so
// emitKernelExprMap rejects a summed one there and the lane runs the programs
// below instead.
//
// An index read (plan.indexRead, KernelExprEmitter.h) has no body; its program
// is KernelExprIndexRead's, run here through OFFSET, TAKE and the address
// graph in the invocation's integral compute type. Its value is TAKEn in the
// table's storage, which is the output's, so it is stored as it is.
//
// A lane that holds one position at a time runs a MAP with summed outputs as
// several stages (kernelExprMapStagesOf, KernelTemplates.h's KernelStages).
// The positions program (emitKernelExprMapPositions) stores every output but
// the folds -- the summed outputs with axes to sum (kernelExprMapFolds). Each
// fold is a streamed SUM of its own (emitKernelExprMapFold), one slice per
// element of its output, over the index-space positions that element's input
// broadcasts along (kernelExprMapFoldCount of them, C order over the summed
// axes) in native's order (nativeKernelExprMapFoldOrder). Its terms are the
// output's body value at those positions, steps 1 and 2 over its inputs'
// CHUNKs (kernelExprMapFoldReads says where each input's elements are), and
// its sum takes step 4. A lane binds input i as stream i and stores what the
// template returns; it places, orders, sums and rounds nothing of a fold.

namespace sd {
namespace kernelspec {

// Output `output` is a fold: summed over at least one index-space axis. A
// summed output with no axis to sum only reshapes, which a position holds as
// it is.
inline bool kernelExprMapFolds(const KernelExprMapOutput& output) {
  return output.summed && !output.sumAxes.empty();
}

// The positions one element of fold `k` sums: the product of its summed axes.
inline LongType kernelExprMapFoldCount(const KernelExprMapPlan& plan, size_t k) {
  LongType count = 1;
  for (int axis : plan.outputs.at(k).sumAxes) count *= plan.space.at(static_cast<size_t>(axis));
  return count;
}

// The order fold `k` sums its slices in (fills `order`; otherwise why none
// does). Native sums every gradient through NDArray::reduceAlongDimension(
// reduce::Sum) over ShapeUtils::evalBroadcastBackwardAxis -- each leading axis
// the input lacks and each it holds at another extent; biasadd_bp's every axis
// but the channel -- in reduceKernelBlock's block, across its grid when those
// axes are every axis (the scalar kernel; reduceNumber, a rank-0 input's sum,
// is that kernel too).
inline std::string nativeKernelExprMapFoldOrder(const KernelExprMapPlan& plan, size_t k, ReduceOrder& order) {
  const KernelSpec& row = *plan.invocation.spec;
  const std::string which = row.name + " output " + std::to_string(k);
  if (k >= plan.outputs.size() || !kernelExprMapFolds(plan.outputs[k])) return which + " is not a fold";
  const KernelExprMapOutput& output = plan.outputs[k];
  const size_t like = row.outputs.size() > k ? static_cast<size_t>(row.outputs[k].likeInput) : 0;
  bool everyAxis = !(like < row.alignments.size() && row.alignments[like] == KernelOperandAlignment::CHANNEL);
  const size_t pad = plan.space.size() - std::min(output.shape.size(), plan.space.size());
  for (size_t d = pad; everyAxis && d < plan.space.size(); ++d) everyAxis = output.shape[d - pad] != plan.space[d];
  const LongType count = kernelExprMapFoldCount(plan, k);
  const ReduceBlock block =
      resolveReduceBlock(reduceKernelBlock(), count, everyAxis ? ReduceLaunch::GRID : ReduceLaunch::BLOCK);
  if (block.lanes == 0)
    return which + " sums in a block of " + std::to_string(block.threads) +
           " threads, which is not a power of two and does not cover the " + std::to_string(count) +
           "-element slice";
  order = ReduceOrder{block.lanes, block.group, block.blocks};
  return "";
}

// Where fold k's terms read each input (ChunkRead, in plan.inputs order): over
// the index space with the axes the fold keeps first and the axes it sums
// last, each group in C order, so element r of output k -- C order over the
// kept axes, which is its own C order -- folds positions r · count ..
// (r + 1) · count - 1 of it, count = kernelExprMapFoldCount.
inline std::vector<ChunkRead> kernelExprMapFoldReads(const KernelExprMapPlan& plan, size_t k) {
  std::vector<int> summed = plan.outputs.at(k).sumAxes;
  std::sort(summed.begin(), summed.end());
  std::vector<int> axes;
  for (int d = 0; d < static_cast<int>(plan.space.size()); ++d)
    if (!std::binary_search(summed.begin(), summed.end(), d)) axes.push_back(d);
  axes.insert(axes.end(), summed.begin(), summed.end());
  std::vector<LongType> space;
  for (int axis : axes) space.push_back(plan.space.at(static_cast<size_t>(axis)));
  const LongType count = kernelExprMapFoldCount(plan, k);
  std::vector<ChunkRead> reads;
  for (const KernelExprMapInput& input : plan.inputs) {
    ChunkRead read{space, {}, input.read.order, count};
    for (int axis : axes)
      read.scales.push_back(static_cast<size_t>(axis) < input.read.scales.size()
                                ? input.read.scales[static_cast<size_t>(axis)]
                                : 0);
    reads.push_back(std::move(read));
  }
  return reads;
}

// The stages a lane holding one position at a time runs `plan` in: each fold
// over its output's elements in its order (a GRID fold's blocks, then its
// merge), then the positions program over the space when another output is
// left. Staged when anything folds; otherwise the one positions dispatch.
inline KernelStages kernelExprMapStagesOf(const KernelExprMapPlan& plan) {
  KernelStages stages;
  bool positions = plan.outputs.empty();
  for (size_t k = 0; k < plan.outputs.size(); ++k) {
    if (!kernelExprMapFolds(plan.outputs[k])) {
      positions = true;
      continue;
    }
    ReduceOrder order;
    stages.rejection = nativeKernelExprMapFoldOrder(plan, k, order);
    if (!stages.ok()) return stages;
    stages.staged = true;
    kernel_templates::appendFoldStages(stages, static_cast<int>(k),
                                       kernel_templates::elementsOf(plan.outputs[k].shape), order,
                                       {kernel_templates::termSumPass()}, plan.invocation.compute);
  }
  if (positions) stages.stages.push_back(KernelStage{-1, -1, kernel_templates::elementsOf(plan.space), 0, {}});
  return stages;
}

namespace map_templates {

template <typename Lane>
RouteVerdict admitIndexRead(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan) {
  const KernelExprIndexRead& read = plan.indexRead;
  // A checked read over an empty axis still reads its ids to record them (emitIndexRead), so it is admitted as a
  // full read below.
  if (read.allZero && read.statusCode == 0)
    return kernel_templates::requireTokens(tables.tensors, {TensorOp::FILL, TensorOp::NARROW});
  RouteVerdict illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::OFFSET, TensorOp::TAKE,
                                                                        TensorOp::BROADCAST});
  if (illegal.empty() && read.idStream >= 0)
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN});
  if (illegal.empty() && (read.tableStreams.size() > 1 || !read.clamp))
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::SELECT});
  if (illegal.empty() && !read.clamp)
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::FILL, TensorOp::NARROW});
  // Every OFFSET the program builds (emitIndexRead), through the one central
  // admission an expanded OFFSET's emission agrees with.
  for (size_t j = 0; illegal.empty() && j < read.idScales.size(); ++j)
    illegal = kernel_templates::admitOffset(lane, tables, plan.space, read.idScales[j], read.idBounds[j],
                                            plan.invocation.compute);
  if (illegal.empty())
    illegal = kernel_templates::admitOffset(lane, tables, plan.space, read.baseScales, 0, plan.invocation.compute);
  if (!illegal.empty()) return illegal;
  lane.bind(read.address, std::vector<typename Lane::Value>(read.idScales.size() + 1));
  // The statusCode outputs (refuse / id / extent) are part of read.address, so this one check covers the NOT and
  // SELECTs they add.
  return checkExprLane(lane, tables.exprs, read.address);
}

// The read's kernel status record (KernelExprIndexRead::statusCode): every
// position whose id is refused claims it with that id and its axis extent.
// Only a DEVICE-memory lane's dispatch keeps the code
// (dispatchRecordsKernelStatus), and every DEVICE lane implements the
// statement (the catalog gate's KERNEL_STATUS_GAP), so reaching the throw is
// a registration defect the gate already reports.
template <typename Lane>
void recordIndexReadRefusal(const kernel_templates::Emitter<Lane>& e, const KernelExprIndexRead& read,
                            const std::vector<typename Lane::Value>& address, size_t refuseAt) {
  if constexpr (LaneKernelStatus<Lane>::available) {
    if (e.enter) e.enter();
    e.lane.recordKernelStatus(address.at(refuseAt), read.statusCode, address.at(refuseAt + 1),
                              address.at(refuseAt + 2));
  } else {
    THROW_EXCEPTION("index read: a lane without recordKernelStatus reached a checked read on device memory "
                    "(KERNEL_STATUS_GAP)");
  }
}

template <typename Lane>
typename Lane::Value emitIndexRead(const kernel_templates::Emitter<Lane>& e, const KernelExprMapPlan& plan) {
  using Value = typename Lane::Value;
  const KernelExprIndexRead& read = plan.indexRead;
  // A zero is FILLed in the integral compute type, so its NARROW states it.
  const DataType compute = plan.invocation.compute;
  if (read.allZero && read.statusCode == 0) return e.narrow(e.fill(plan.space, 0.0), read.tableStorage, compute);
  std::vector<Value> inputs;
  for (size_t j = 0; j < read.idScales.size(); ++j) {
    const Value at = e.offset(plan.space, read.idScales[j], read.idBounds[j]);
    inputs.push_back(read.idStream < 0 ? at : e.widen(e.take(read.idStream, at, plan.space, read.idStorage), read.idStorage));
  }
  inputs.push_back(e.offset(plan.space, read.baseScales, 0));
  std::vector<uint8_t> boolean;
  const std::vector<Value> address = e.mapAll(read.address, std::move(inputs), plan.space, boolean);
  const size_t tables = read.tableStreams.size();
  // A checked read over an empty axis: every id is refused (each axis test fails against extent 0), so it
  // records and writes zeros, reading no table element.
  if (read.allZero) {
    recordIndexReadRefusal(e, read, address, tables + 1);
    return e.narrow(e.fill(plan.space, 0.0), read.tableStorage, compute);
  }
  Value value = e.take(read.tableStreams[tables - 1], address[0], plan.space, read.tableStorage);
  for (size_t k = tables - 1; k-- > 0;)
    value = e.select(address[1 + k], e.take(read.tableStreams[k], address[0], plan.space, read.tableStorage), value);
  // address: the position, the tables - 1 stream selectors, then (unless clamped) inRange, then the record's
  // three values when the read checks its ids.
  const size_t inRangeAt = tables;
  if (!read.clamp)
    value = e.select(address.at(inRangeAt), value, e.narrow(e.fill(plan.space, 0.0), read.tableStorage, compute));
  if (read.statusCode != 0) recordIndexReadRefusal(e, read, address, inRangeAt + 1);
  return e.broadcast(value, plan.space);
}

// The type output k's value holds where step 4 narrows it to storage: the body
// root's own type as this lane walks it (exprOutputValueType -- a composed
// LGAMMA's root is DOUBLE, rounded once at this narrow like native's return),
// else UNKNOWN (NARROW's own default: the lane's bound compute type). An
// epilogue's root, or a fold's sum in the compute type, is what narrows for
// those outputs.
template <typename Lane>
DataType mapOutputNarrowsFrom(const Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan,
                              size_t k) {
  const auto& outputs = plan.invocation.spec->outputs;
  if (plan.outputs[k].summed || (k < outputs.size() && outputs[k].epilogue.outputCount() != 0))
    return DataType::UNKNOWN;
  return exprOutputValueType(lane, tables.exprs, plan.invocation.spec->body, static_cast<int>(k));
}

// Empty when every output of `only` (-1: of every output) whose body root the typed plan holds in a decided type
// reaches storage through a NARROW that converts from that type: the type its path reads is
// mapOutputNarrowsFrom, else the compute type. An output held in another type is declined centrally
// (CENTRAL_COMPUTE_TYPE) before any lane emits it. `rawInputs` / `inputTypes` are the declarations the body is
// emitted under (bodyValues).
template <typename Lane>
RouteVerdict admitOutputHeldTypes(const Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan,
                                  int only, const ExprRawInputs& rawInputs, const ExprInputTypes& inputTypes) {
  const auto& outputs = plan.invocation.spec->outputs;
  for (size_t k = 0; k < plan.outputs.size(); ++k) {
    if (only >= 0 && static_cast<size_t>(only) != k) continue;
    if (plan.outputs[k].boolean || plan.outputs[k].summed) continue;
    if (k < outputs.size() && outputs[k].epilogue.outputCount() != 0) continue;
    ExprOp root = ExprOp::INPUT;
    const DataType held = exprOutputDecidedType(lane, tables.exprs, plan.invocation.spec->body, static_cast<int>(k),
                                                &rawInputs, &inputTypes, root);
    if (held == DataType::UNKNOWN) continue;
    const DataType from = mapOutputNarrowsFrom(lane, tables, plan, k);
    const DataType read = from != DataType::UNKNOWN ? from : lane.boundCompute();
    if (held == read) continue;
    return RouteVerdict::decline(RouteCause::CENTRAL_COMPUTE_TYPE, routeExprPrimitive(root),
                                 std::string(kCentralComputeTypePrefix) + "the typed expression plan holds output " +
                                     std::to_string(k) + " of " + plan.invocation.spec->name + " in " +
                                     elementTypeInfo(held).name + ", but the path that stores it narrows from " +
                                     elementTypeInfo(read).name);
  }
  return RouteVerdict();
}

// Whether `input` is a GATHERED operand (KernelOperandAlignment::GATHERED) with a zero extent. A gathered input is
// read only through the body's INPUT_GATHER leaves, which load the kernel input itself, so its bound value is a
// placeholder nothing reads; every other gathered input binds it as the all-zero-scale read of one position. An
// operand of no element has no position to read even for that (a slice gradient whose dL/dz is empty, whose program
// is the constant 0), so bodyValues binds it as the FILL a bound input takes, and admitBody admits it as one.
inline bool kernelExprMapGathersNothing(const KernelExprMapInput& input) {
  if (!input.gathered || !input.shapeKnown) return false;
  for (LongType extent : input.shape)
    if (extent == 0) return true;
  return false;
}

struct MapBodyInputUsage {
  std::vector<char> widensToCompute;
  std::vector<std::vector<DataType>> scopedGatherTargets;
};

inline void collectMapGraphInputUsage(const ExprGraph& graph, const ExprWalkPlan& plan, DataType compute,
                                      MapBodyInputUsage& usage) {
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i]) continue;
    const ExprNode& node = nodes[i];
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const ExprGraph& loop = graph.loopBody(static_cast<int32_t>(i)).body;
      collectMapGraphInputUsage(loop, planExprWalk(loop), compute, usage);
      continue;
    }
    int32_t ordinal = -1;
    bool scoped = false;
    DataType target = DataType::UNKNOWN;
    if (node.op == ExprOp::INPUT || node.op == ExprOp::INPUT_LAST_AXIS_AT) {
      ordinal = node.index;
    } else if (node.op == ExprOp::INPUT_GATHER) {
      ordinal = graph.gatherInfo(static_cast<int32_t>(i)).inputOrdinal;
      scoped = node.computeType != DataType::UNKNOWN && node.computeType != compute;
      target = node.computeType;
    } else {
      continue;
    }
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= usage.widensToCompute.size()) continue;
    if (!scoped) {
      usage.widensToCompute[static_cast<size_t>(ordinal)] = 1;
    } else {
      auto& targets = usage.scopedGatherTargets[static_cast<size_t>(ordinal)];
      if (std::find(targets.begin(), targets.end(), target) == targets.end()) targets.push_back(target);
    }
  }
}

// Empty when `lane` reads its inputs through `reads` (READ over the space, or
// a fold's CHUNK), widens and maps them through `plan`'s body, and takes the
// epilogue of output `only` (-1: of every output) and its storage (steps 1, 2
// and 4), otherwise why not.
inline DataType mapInputStorageForBody(const KernelExprMapPlan& plan, size_t index) {
  const auto& input = plan.inputs[index];
  if (input.viaOutput) return plan.invocation.storage;
  if (!plan.invocation.fp8BodyInputs.empty()) return plan.invocation.fp8BodyInputs.at(index);
  return input.storage;
}

inline bool mapInputNeedsIntermediateConversion(const KernelExprMapPlan& plan, size_t index, DataType compute) {
  const auto& input = plan.inputs[index];
  const DataType bodyStorage = mapInputStorageForBody(plan, index);
  return input.viaOutput || (bodyStorage != input.storage && bodyStorage != compute);
}

inline std::vector<ExprBound> mapStorageInputBounds(const KernelExprMapPlan& plan) {
  std::vector<ExprBound> bounds;
  if (plan.inputs.empty()) return bounds;
  bounds.reserve(plan.inputs.size());
  const ExprBound full64{-std::ldexp(1.0, 63), std::ldexp(1.0, 64) - 1.0};
  for (const auto& input : plan.inputs) {
    switch (input.storage) {
      case DataType::BOOL: bounds.push_back({0.0, 1.0}); break;
      case DataType::INT8: bounds.push_back({-128.0, 127.0}); break;
      case DataType::UINT8: bounds.push_back({0.0, 255.0}); break;
      case DataType::INT16: bounds.push_back({-32768.0, 32767.0}); break;
      case DataType::UINT16: bounds.push_back({0.0, 65535.0}); break;
      case DataType::INT32: bounds.push_back({-2147483648.0, 2147483647.0}); break;
      case DataType::UINT32: bounds.push_back({0.0, 4294967295.0}); break;
      default: bounds.push_back(full64); break;
    }
  }
  return bounds;
}

template <typename Lane>
RouteVerdict admitBody(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan, TensorOp reads,
                      int only = -1) {
  const DataType compute = lane.boundCompute();
  const ExprGraph& body = plan.invocation.spec->body;
  const ExprWalkPlan bodyWalk = planExprWalk(body);
  MapBodyInputUsage inputUsage;
  inputUsage.widensToCompute.assign(plan.inputs.size(), 0);
  inputUsage.scopedGatherTargets.resize(plan.inputs.size());
  collectMapGraphInputUsage(body, bodyWalk, compute, inputUsage);
  bool fills = false;
  bool narrows = false;
  for (size_t i = 0; i < plan.inputs.size(); ++i) {
    const auto& input = plan.inputs[i];
    fills = fills || kernelExprMapFills(input) || kernelExprMapGathersNothing(input);
    narrows = narrows || mapInputNeedsIntermediateConversion(plan, i, compute);
    if (!kernelExprMapFills(input) && !kernelExprMapGathersNothing(input) && !input.rawTruthiness) {
      for (DataType target : inputUsage.scopedGatherTargets[i])
        if (input.storage != target) narrows = true;
    }
  }
  for (size_t k = 0; k < plan.outputs.size(); ++k)
    narrows = narrows || ((only < 0 || static_cast<size_t>(only) == k) && !plan.outputs[k].boolean);
  RouteVerdict illegal = kernel_templates::requireTokens(tables.tensors, {reads, TensorOp::WIDEN, TensorOp::BROADCAST});
  if (illegal.empty() && fills) illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::FILL});
  if (illegal.empty() && narrows) illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::NARROW});
  // An expanded READ takes the first Π kept of each input's elements, in the
  // read's order: it is admitted only within the input, and a strict prefix
  // only on a lane whose PREFIX windows it -- on a boxPrefixOnly lane, only a
  // prefix that is a box of the input (TensorLaneTable::prefixRejection) --
  // the same answer the expansion would give at emission. A GATHERED input's READ states every
  // axis broadcast (all-zero scales), but its loader binds the operand's own
  // whole self on the whole-space lanes this prefix rule exists for, so its
  // kept shape is the input itself, never a strict prefix of it. A gathered
  // input of no element is not read at all (kernelExprMapGathersNothing).
  for (size_t i = 0; illegal.empty() && reads == TensorOp::READ && i < plan.inputs.size(); ++i) {
    const KernelExprMapInput& input = plan.inputs[i];
    if (kernelExprMapFills(input) || kernelExprMapGathersNothing(input) || !input.shapeKnown) continue;
    LongType count = 1;
    if (input.gathered) {
      for (LongType extent : input.shape) count *= extent;
    } else {
      for (LongType extent : readKept(plan.space, input.read.scales)) count *= extent;
    }
    illegal = tables.tensors.prefixRejection(count, input.shape, input.read.order, /*known=*/true);
  }
  // Every storage conversion emitKernelExprMap runs (step 1's WIDEN, or
  // NARROW then WIDEN under the OUTPUT compute rule; step 4's NARROW), as the
  // lane's conversion pairs (TensorLaneTable::conversionRejection). Emission
  // converts into and out of the compute the lane is bound to (WIDEN's target,
  // NARROW's default source), which is the dispatch's d.compute. That is not
  // always plan.invocation.compute: RowDispatchSelect's bindTypes widens a
  // HALF/BFLOAT16 invocation compute (an INTEGRAL or STORAGE compute over F16
  // storage) to FLOAT32. Admission checks the same pairs emission converts.
  for (size_t i = 0; illegal.empty() && i < plan.inputs.size(); ++i) {
    const KernelExprMapInput& input = plan.inputs[i];
    if (kernelExprMapFills(input) || kernelExprMapGathersNothing(input) || input.rawTruthiness) continue;
    const DataType bodyStorage = mapInputStorageForBody(plan, i);
    if (mapInputNeedsIntermediateConversion(plan, i, compute)) {
      illegal = tables.tensors.conversionRejection(TensorOp::NARROW, input.storage, bodyStorage);
      if (illegal.empty()) illegal = tables.tensors.conversionRejection(TensorOp::WIDEN, bodyStorage, compute);
    } else if (inputUsage.widensToCompute[i] != 0 || inputUsage.scopedGatherTargets[i].empty()) {
      illegal = tables.tensors.conversionRejection(TensorOp::WIDEN, input.storage, compute);
    }
    for (DataType target : inputUsage.scopedGatherTargets[i]) {
      if (!illegal.empty()) break;
      illegal = tables.tensors.conversionRejection(TensorOp::NARROW, input.storage, target);
    }
  }
  for (size_t k = 0; illegal.empty() && k < plan.outputs.size(); ++k)
    if ((only < 0 || static_cast<size_t>(only) == k) && !plan.outputs[k].boolean) {
      const DataType from = mapOutputNarrowsFrom(lane, tables, plan, k);
      DataType source = from != DataType::UNKNOWN ? from : compute;
      if (!plan.invocation.fp8BodyOutputs.empty()) {
        const DataType stage = plan.invocation.fp8BodyOutputs[k];
        if (stage != plan.outputs[k].storage && stage != source) {
          illegal = tables.tensors.conversionRejection(TensorOp::NARROW, source, stage);
          source = stage;
        }
      }
      if (illegal.empty())
        illegal = tables.tensors.conversionRejection(TensorOp::NARROW, source, plan.outputs[k].storage);
    }
  if (!illegal.empty()) return illegal;

  lane.bind(body, std::vector<typename Lane::Value>(plan.inputs.size()));
  // The inputs as bodyValues declares them to the emission: admission types the body under the same declarations,
  // so it reaches the verdict the emission reaches.
  const ExprRawInputs rawInputs = kernelExprRawInputs(plan);
  const ExprInputTypes inputTypes = kernelExprInputTypes(plan, compute);
  const std::vector<ExprBound> storageInputBounds = mapStorageInputBounds(plan);
  illegal = checkExprLane(lane, tables.exprs, body, bodyWalk,
                          storageInputBounds.empty() ? nullptr : &storageInputBounds,
                          nullptr, &rawInputs, &inputTypes);
  if (!illegal.empty()) return illegal;
  illegal = admitOutputHeldTypes(lane, tables, plan, only, rawInputs, inputTypes);
  if (!illegal.empty()) return illegal;
  const auto& outputs = plan.invocation.spec->outputs;
  for (size_t k = 0; k < outputs.size(); ++k) {
    if ((only >= 0 && static_cast<size_t>(only) != k) || outputs[k].epilogue.outputCount() == 0) continue;
    lane.bind(outputs[k].epilogue, std::vector<typename Lane::Value>(1));
    illegal = checkExprLane(lane, tables.exprs, outputs[k].epilogue);
    if (!illegal.empty()) return illegal;
  }
  return "";
}

// Emitter::mapAll's walk with the plan's raw-truthiness inputs (ADR-0154):
// every output of `graph` over `inputs`, broadcast to `shape`, the walk
// passing each node's raw truthiness (ExprStatementArgs::rawTruthiness /
// rawValues) so no lane re-derives which operand is a raw predicate, and the
// type every other input is held in (`inputTypes`: kernelExprInputTypes), so
// the typed plan decides them and the emission checks the lane's values
// against them.
template <typename Lane>
std::vector<typename Lane::Value> mapAllWithRawInputs(const kernel_templates::Emitter<Lane>& e, const ExprGraph& graph,
                                                      std::vector<typename Lane::Value> inputs,
                                                      const std::vector<LongType>& shape, const ExprRawInputs& raw,
                                                      const ExprInputTypes& inputTypes,
                                                      const ExprGatherConversion<typename Lane::Value>& gathered,
                                                      const std::vector<ExprBound>* inputBounds = nullptr) {
  if (e.enter) e.enter();
  e.lane.bind(graph, std::move(inputs));
  const auto emission = emitExpr(e.lane, e.tables.exprs, graph, nullptr, &raw, inputBounds, &gathered, nullptr, &inputTypes);
  if (!emission.success) {
    const std::string message = std::string(e.tables.exprs.laneName()) + " failed an admitted graph: " + emission.error;
    THROW_EXCEPTION(message.c_str());
  }
  std::vector<typename Lane::Value> results;
  results.reserve(emission.outputs.size());
  for (const auto& value : emission.outputs) results.push_back(e.broadcast(value, shape));
  return results;
}

// Input `input`'s stored elements `read` as the body computes on them (step
// 1): every positional read and every INPUT_GATHER of the input alike.
template <typename Lane>
typename Lane::Value bodyInputValue(const kernel_templates::Emitter<Lane>& e, const KernelExprMapPlan& plan,
                                    size_t index, const typename Lane::Value& read) {
  const auto& input = plan.inputs[index];
  // A selection's condition tests truthiness in its own native storage type
  // (truthy() / ExprOp::TRUTH, KernelSpecOpTable.cpp) -- WIDEN never runs on
  // it, matching native Where/select's `cond != C(0)` in C.
  if (input.rawTruthiness) return read;
  const DataType bodyStorage = mapInputStorageForBody(plan, index);
  if (!mapInputNeedsIntermediateConversion(plan, index, e.lane.boundCompute())) return e.widen(read, input.storage);
  return e.widen(e.narrow(read, bodyStorage, input.storage), bodyStorage);
}

// Every output's body value over `shape` in the compute type (steps 1 and 2),
// input i's storage elements given by read(i).
template <typename Lane, typename Read>
std::vector<typename Lane::Value> bodyValues(const kernel_templates::Emitter<Lane>& e, const KernelExprMapPlan& plan,
                                             const std::vector<LongType>& shape, const Read& readInput) {
  using Value = typename Lane::Value;
  const KernelExprInvocation& invocation = plan.invocation;
  std::vector<Value> inputs;
  inputs.reserve(plan.inputs.size());
  for (size_t i = 0; i < plan.inputs.size(); ++i) {
    const KernelExprMapInput& input = plan.inputs[i];
    // A BOUND_WORDS word (input.boundWord) is read like a tensor stream below, never filled.
    if (kernelExprMapFills(input)) {
      // `input.bound` is set only for an invocation-level T-Arg scalar
      // (KernelExprEmitter.cpp's `input.constant = bound.values[...]`) --
      // exactly ExprOp::SCALAR_PARAM's own definition, a compile-time host
      // double. The body never walks a literal node for it (it is bound as
      // an already-materialized Value below, never dispatched through
      // emitExpr's per-node walk), so nothing else here ever tags the
      // semantic op this branch realizes.
      noteEmittedExprOp(ExprOp::SCALAR_PARAM, false);
      inputs.push_back(e.fill(shape, input.constant));
      continue;
    }
    // A gathered operand of no element: no position to read, and its INPUT_GATHER leaves (which load the kernel
    // input itself) are unreachable, so it binds the constant nothing reads (kernelExprMapGathersNothing).
    if (kernelExprMapGathersNothing(input)) {
      inputs.push_back(e.fill(shape, 0.0));
      continue;
    }
    inputs.push_back(bodyInputValue(e, plan, i, readInput(i)));
  }
  // A gathered input's elements are stored values like a positional read's
  // (ExprGatherSources), so they take the same conversion; admitBody admits it
  // for every input, gathered ones included. A bound input has no operand to
  // gather from.
  const ExprGatherConversion<Value> gathered = [&](int32_t ordinal, const Value& stored, DataType target) {
    const KernelExprMapInput& input = plan.inputs.at(static_cast<size_t>(ordinal));
    if (input.bound) THROW_EXCEPTION("kernelspec: a MAP body gathers from a bound input");
    // (A BOUND_WORDS word is bound too: one element, no operand a body gathers from.)
    if (target != DataType::UNKNOWN && target != e.lane.boundCompute()) {
      if (input.storage == target) return stored;
      return e.narrow(stored, target, input.storage);
    }
    return bodyInputValue(e, plan, static_cast<size_t>(ordinal), stored);
  };
  const std::vector<ExprBound> storageInputBounds = mapStorageInputBounds(plan);
  return mapAllWithRawInputs(e, invocation.spec->body, std::move(inputs), shape, kernelExprRawInputs(plan),
                             kernelExprInputTypes(plan, e.lane.boundCompute()), gathered,
                             storageInputBounds.empty() ? nullptr : &storageInputBounds);
}

// Every output's body value over the space, each input READ over it. A
// GATHERED input (KernelOperandAlignment::GATHERED) states an all-zero-scale
// read -- every axis broadcast -- because the body consumes it only through
// INPUT_GATHER leaves, never positionally over the index space: a whole-space
// lane's loader ignores the position and binds the operand itself (the gather
// statement's source), a positions lane binds one in-range element its body
// never reads (its gather statement reads the kernel argument instead). A
// gathered operand of no element has no in-range element: it is never read
// (bodyValues binds it as a FILL, kernelExprMapGathersNothing).
template <typename Lane>
std::vector<typename Lane::Value> bodyValues(const kernel_templates::Emitter<Lane>& e, const KernelExprMapPlan& plan) {
  return bodyValues(e, plan, plan.space, [&](size_t i) {
    const KernelExprMapInput& input = plan.inputs[i];
    return e.read(input.stream, plan.space, input.read.scales, input.read.order, input.storage,
                  input.shapeKnown ? &input.shape : nullptr);
  });
}

// Output k's value from its compute-form `value` held in `shape`: its
// epilogue, then its storage (step 4).
template <typename Lane>
typename Lane::Value storedValue(const kernel_templates::Emitter<Lane>& e, const KernelExprMapPlan& plan, size_t k,
                                 typename Lane::Value value, const std::vector<LongType>& shape) {
  const KernelExprMapOutput& output = plan.outputs[k];
  if (!plan.invocation.spec->outputs.empty()) {
    const auto& epilogue = plan.invocation.spec->outputs[k].epilogue;
    if (epilogue.outputCount() != 0) value = e.map(epilogue, {value}, shape);
  }
  if (output.boolean) return value;
  DataType from = mapOutputNarrowsFrom(e.lane, e.tables, plan, k);
  if (!plan.invocation.fp8BodyOutputs.empty()) {
    const DataType stage = plan.invocation.fp8BodyOutputs[k];
    if (stage != output.storage && stage != (from != DataType::UNKNOWN ? from : e.lane.boundCompute())) {
      value = e.narrow(value, stage, from);
      from = stage;
    }
  }
  return e.narrow(value, output.storage, from);
}

inline void throwUnadmitted(const char* program, const RouteVerdict& illegal) {
  const std::string message = std::string("an unadmitted ") + program + " reached its template: " + illegal.text();
  THROW_EXCEPTION(message.c_str());
}

}  // namespace map_templates

// Empty when `tables` hold every tensor token an index read reaches, otherwise
// why not. An index read's program exists only over its operands' shapes, so
// a lane's shape-free pre-filter asks this; admitKernelExprMap admits the
// planned program itself once they are bound.
template <typename Lane>
RouteVerdict admitIndexReadTokens(const KernelLane<Lane>& tables) {
  return kernel_templates::requireTokens(tables.tensors, {TensorOp::OFFSET, TensorOp::TAKE, TensorOp::BROADCAST,
                                                          TensorOp::WIDEN, TensorOp::SELECT, TensorOp::FILL,
                                                          TensorOp::NARROW});
}

// Empty when `lane` can run `plan`, otherwise why not.
template <typename Lane>
RouteVerdict admitKernelExprMap(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan,
                               bool wholeSpace, const std::vector<ReduceOrder>* foldOrders = nullptr) {
  if (!plan.invocation.admitted()) return plan.invocation.rejection;
  if (!plan.rejection.empty()) return plan.rejection;
  if (plan.indexRead.present) return map_templates::admitIndexRead(lane, tables, plan);
  RouteVerdict illegal = map_templates::admitBody(lane, tables, plan, TensorOp::READ);
  if (!illegal.empty()) return illegal;

  for (size_t k = 0; k < plan.outputs.size(); ++k) {
    const KernelExprMapOutput& output = plan.outputs[k];
    if (!output.summed) continue;
    const std::string which = plan.invocation.spec->name + " output " + std::to_string(k);
    if (!wholeSpace)
      return std::string(tables.tensors.laneName()) + " holds one position at a time, and " + which +
             " sums over the axes its input broadcasts along";
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::RESHAPE});
    if (illegal.empty() && !output.sumAxes.empty()) {
      // `foldOrders[k]`: this output's own centrally dispatched ReduceOrder (RowDispatchTemplates.h),
      // when the caller has one. admitPresentedFold decides this fold on both branches: it asks
      // legality(REDUCE, SUM, accumulator) first, so a lane that supplies, or does not cover, a SUM
      // over its bound accumulator is supplied or declined here and never reaches the library
      // REDUCE emitKernelExprMap's Emitter::reduce would emit. It then splits on reduceExpands, the
      // ONE predicate Emitter::reduce reads at emission below, so a lane without
      // kExpandsOrderedReduce (this reduces to the old raw mode == EXPAND test) or a caller with no
      // order takes the same branch at admission and at emission.
      const ReduceOrder* order = foldOrders != nullptr && k < foldOrders->size() ? &(*foldOrders)[k] : nullptr;
      kernel_templates::PresentedFold fold;
      illegal = kernel_templates::admitPresentedFold(lane, tables, plan.space, output.sumAxes, ReduceMonoid::SUM, fold,
                                                      order);
    }
    if (!illegal.empty()) return which + ": " + illegal;
  }
  return "";
}

// Output k's value, in its storage (or the lane's boolean), in plan.outputs[k]
// order. Throws when `plan` is not admitted: a driver admits first.
template <typename Lane>
std::vector<typename Lane::Value> emitKernelExprMap(Lane& lane, const KernelLane<Lane>& tables,
                                                    const KernelExprMapPlan& plan, bool wholeSpace,
                                                    const std::vector<ReduceOrder>* foldOrders = nullptr) {
  const RouteVerdict illegal = admitKernelExprMap(lane, tables, plan, wholeSpace, foldOrders);
  if (!illegal.empty()) {
    map_templates::throwUnadmitted("MAP", illegal);
    return {};
  }
  const kernel_templates::Emitter<Lane> e{lane, tables};
  if (plan.indexRead.present) return {map_templates::emitIndexRead(e, plan)};
  auto values = map_templates::bodyValues(e, plan);
  for (size_t k = 0; k < plan.outputs.size(); ++k) {
    const KernelExprMapOutput& output = plan.outputs[k];
    if (output.summed) {
      if (!output.sumAxes.empty()) {
        const ReduceOrder* order = foldOrders != nullptr && k < foldOrders->size() ? &(*foldOrders)[k] : nullptr;
        values[k] = e.reduce(values[k], plan.space, output.sumAxes, ReduceMonoid::SUM, order);
      }
      values[k] = e.reshape(values[k], output.shape);
    }
    values[k] = map_templates::storedValue(e, plan, k, values[k], output.shape);
  }
  return values;
}

// ── a lane that holds one position at a time ────────────────────────────────

// Empty when `lane`, holding one position, runs `plan`'s positions program
// (emitKernelExprMapPositions), otherwise why not. Each fold is admitted on
// the streaming lane that runs it (admitKernelExprMapFold).
template <typename Lane>
RouteVerdict admitKernelExprMapPositions(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan) {
  if (!plan.invocation.admitted()) return plan.invocation.rejection;
  if (!plan.rejection.empty()) return plan.rejection;
  if (plan.indexRead.present) return map_templates::admitIndexRead(lane, tables, plan);
  return map_templates::admitBody(lane, tables, plan, TensorOp::READ);
}

// Output k's value at the lane's position, in its storage (or the lane's
// boolean), in plan.outputs[k] order; a fold's value is null, its own program
// stores it. A summed output with no axis to sum holds its position as it is:
// its elements are the space's, in the same C order.
template <typename Lane>
std::vector<typename Lane::Value> emitKernelExprMapPositions(Lane& lane, const KernelLane<Lane>& tables,
                                                             const KernelExprMapPlan& plan) {
  const RouteVerdict illegal = admitKernelExprMapPositions(lane, tables, plan);
  if (!illegal.empty()) {
    map_templates::throwUnadmitted("MAP", illegal);
    return {};
  }
  const kernel_templates::Emitter<Lane> e{lane, tables};
  if (plan.indexRead.present) return {map_templates::emitIndexRead(e, plan)};
  auto values = map_templates::bodyValues(e, plan);
  for (size_t k = 0; k < plan.outputs.size(); ++k)
    values[k] = kernelExprMapFolds(plan.outputs[k]) ? typename Lane::Value{}
                                                    : map_templates::storedValue(e, plan, k, values[k], plan.space);
  return values;
}

// Empty when the streaming `lane` runs fold k of `plan` in `order`
// (nativeKernelExprMapFoldOrder): its terms over its inputs' CHUNKs, their sum
// and output k's epilogue and storage, otherwise why not.
template <typename Lane>
RouteVerdict admitKernelExprMapFold(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan, size_t k,
                                   const ReduceOrder& order) {
  if (!plan.invocation.admitted()) return plan.invocation.rejection;
  if (!plan.rejection.empty()) return plan.rejection;
  const std::string which = plan.invocation.spec->name + " output " + std::to_string(k);
  if (plan.indexRead.present || k >= plan.outputs.size() || !kernelExprMapFolds(plan.outputs[k]))
    return which + " is not a fold";
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return std::string(tables.tensors.laneName()) + " streams " + which + "'s sum only through an expanded REDUCE";
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group) || order.blocks < 1)
    return std::string(tables.tensors.laneName()) + " streams " + which +
           "'s sum, and the invocation gives no power-of-two order";
  // The chunked association a host lane's order carries (hostMapOrder,
  // RowDispatchStages.cpp: threadRange's contiguous ranges, a LINEAR merge)
  // reaches this lane's emission through emitKernelExprMapFold's
  // runStreamedPasses -> contiguousChunkedPass -> chunkedFold, which THROWs if
  // the lane has neither a parallelChunks hook (LaneHasParallelChunks) nor
  // declares kFoldsChunksInProgram (LaneFoldsChunksInProgram). The fold is one
  // SUM pass, so a chunked order always takes that path.
  if (order.chunks > 1 && !kernel_templates::LaneChunkedFold<Lane>::value)
    return std::string(tables.tensors.laneName()) + " streams " + which + "'s sum, whose native order folds " +
           std::to_string(order.chunks) +
           " threadRange chunks merged linearly (hostMapOrder), and this lane has neither a "
           "parallelChunks hook nor declares kFoldsChunksInProgram to fold them in-program";
  RouteVerdict illegal = map_templates::admitBody(lane, tables, plan, TensorOp::CHUNK, static_cast<int>(k));
  if (illegal.empty())
    illegal = kernel_templates::admitPasses(lane, tables, {kernel_templates::termSumPass()}, /*numStreams=*/1);
  if (!illegal.empty()) return which + ": " + illegal;
  return kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
}

// Fold k's value over each slice of `lead` -- the lane's slices of output k's
// elements -- in output k's storage (or the lane's boolean): the sum, in
// `order`, of its terms, output k's body value (steps 1 and 2) over the input
// elements each slice position's CHUNK reads (kernelExprMapFoldReads), then
// its epilogue and storage (step 4). Throws when not admitted.
template <typename Lane>
typename Lane::Value emitKernelExprMapFold(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan,
                                           size_t k, const std::vector<LongType>& lead, const ReduceOrder& order) {
  using Value = typename Lane::Value;
  const RouteVerdict illegal = admitKernelExprMapFold(lane, tables, plan, k, order);
  if (!illegal.empty()) {
    map_templates::throwUnadmitted("MAP fold", illegal);
    return {};
  }
  // This streaming fold fulfills REDUCE (a sum/product over the stream) for
  // every row through it except a MATMUL-category row, where the same sum
  // fold is over a contracted axis. It requests that semantic op from
  // runStreamedPasses below -- REDUCE's own streamed composition (documented
  // there as "the streamed counterpart of runPasses", shared verbatim with
  // emitStreamedReduce/emitStreamedNormPasses) -- which witnesses the op at
  // its one dispatch point, instead of this call site tagging a result it
  // never asked that primitive's own path to produce.
  const bool contraction =
      plan.invocation.spec != nullptr && plan.invocation.spec->category == KernelCategory::MATMUL;
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const std::vector<ChunkRead> reads = kernelExprMapFoldReads(plan, k);
  const kernel_templates::StreamElements<Lane> terms = [&](const kernel_templates::Affine<Value>& start,
                                                           const std::vector<LongType>& shape) {
    return std::vector<Value>{map_templates::bodyValues(e, plan, shape, [&](size_t i) {
      return e.chunk(start, shape, plan.inputs[i].stream, reads[i]);
    })[k]};
  };
  const kernel_templates::PassGeometry geometry =
      kernel_templates::streamedGeometry(lead, kernelExprMapFoldCount(plan, k), order);
  // The terms are already in the compute type.
  const Value sum = kernel_templates::runStreamedPasses(e, {kernel_templates::termSumPass()}, geometry, order,
                                                        plan.invocation.compute, /*numStreams=*/1, &terms,
                                                        contraction ? TensorOp::CONTRACT : TensorOp::REDUCE)
                        .front();
  return map_templates::storedValue(e, plan, k, sum, geometry.kept);
}

// Bind INPUT_SHIFTED's reads once, before the expression walk. The program
// (which reads are needed and how bound inputs behave) is central; the lane
// supplies only a shifted READ and the storage of that read's SSA value.
template <typename Lane, typename ReadShifted, typename BindShifted>
void bindKernelExprMapShiftedReads(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan,
                                   const ReadShifted& readShifted, const BindShifted& bindShifted) {
  const kernel_templates::Emitter<Lane> e{lane, tables};
  for (const auto& use : collectInputShiftedUses(plan.invocation.spec->body)) {
    const KernelExprMapInput& input = plan.inputs.at(static_cast<size_t>(use.first));
    // Same bound-scalar realization as bodyValues above: a shifted read over
    // a position-independent T-Arg scalar is still ExprOp::SCALAR_PARAM's
    // compile-time host double, not a positional read.
    const bool fills = kernelExprMapFills(input);
    if (fills) noteEmittedExprOp(ExprOp::SCALAR_PARAM, false);
    bindShifted(use.first, use.second, fills ? e.fill(plan.space, input.constant) : readShifted(input, use.second));
  }
}

// The positional MAP driver. Dispatch is a launch-schedule primitive: it
// receives the central stage and scratch descriptions and invokes body(lead)
// with the lane bound to those slices/positions. In particular it binds the
// GRID phase and scratch to gridPrograms before body runs. Store is the
// storage-ABI primitive store(outputOrdinal, value). Neither callback chooses
// a stage, an output formula, a fold order, or an output conversion.
// Admission of every stage precedes dispatch of the first one. An emission
// failure after this point is an error, never permission to execute natively.
template <typename Lane, typename Dispatch, typename Store>
void emitKernelExprMapDriver(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan,
                              const Dispatch& dispatch, const Store& store) {
  RouteVerdict illegal = !plan.invocation.admitted() ? plan.invocation.rejection : plan.rejection;
  if (!illegal.empty()) {
    map_templates::throwUnadmitted("MAP driver", illegal);
    return;
  }
  const KernelStages stages = kernelExprMapStagesOf(plan);
  illegal = stages.rejection;
  for (const KernelStage& stage : stages.stages) {
    if (!illegal.empty()) break;
    if (stage.part < 0) {
      illegal = admitKernelExprMapPositions(lane, tables, plan);
    } else {
      ReduceOrder order;
      illegal = nativeKernelExprMapFoldOrder(plan, static_cast<size_t>(stage.part), order);
      if (illegal.empty())
        illegal = admitKernelExprMapFold(lane, tables, plan, static_cast<size_t>(stage.part), order);
    }
  }
  if (!illegal.empty()) {
    map_templates::throwUnadmitted("MAP driver", illegal);
    return;
  }
  for (const KernelStage& stage : stages.stages) {
    dispatch(stage, stages.scratch, [&](const std::vector<LongType>& lead) {
      if (stage.part < 0) {
        const auto values = emitKernelExprMapPositions(lane, tables, plan);
        for (size_t k = 0; k < values.size(); ++k)
          if (!kernelExprMapFolds(plan.outputs[k])) store(k, values[k]);
      } else {
        const size_t k = static_cast<size_t>(stage.part);
        ReduceOrder order;
        const std::string error = nativeKernelExprMapFoldOrder(plan, k, order);
        if (!error.empty()) {
          map_templates::throwUnadmitted("MAP driver fold", error);
          return;
        }
        const auto value = emitKernelExprMapFold(lane, tables, plan, k, lead, order);
        if (!stage.publishes()) store(k, value);
      }
    });
  }
}

// The output walk is part of MAP, not a lane's storage ABI. `store` handles
// exactly one storage-typed result; it neither selects outputs nor narrows.
// Kept separate so an opaque tensor lane can run its graph scheduling pass
// between value emission and storage without copying the MAP output program.
template <typename Value, typename Store>
auto storeKernelExprMapResults(std::vector<Value> values, const Store& store)
    -> std::vector<decltype(store(size_t{}, Value{}))> {
  std::vector<decltype(store(size_t{}, Value{}))> stored;
  stored.reserve(values.size());
  for (size_t k = 0; k < values.size(); ++k) stored.push_back(store(k, std::move(values[k])));
  return stored;
}

// A lane whose launch already holds the MAP domain (whole tensors or one
// position) instantiates this driver. The staged overload above is required
// for a positional fold: this overload deliberately retains the same exact
// admission as emitKernelExprMap, rather than admitting a fold that its
// enclosing launch cannot schedule. Storage binding is the only callback.
template <typename Lane, typename Store>
auto emitKernelExprMapDriver(Lane& lane, const KernelLane<Lane>& tables, const KernelExprMapPlan& plan,
                              bool wholeSpace, const Store& store)
    -> std::vector<decltype(store(size_t{}, typename Lane::Value{}))> {
  return storeKernelExprMapResults(emitKernelExprMap(lane, tables, plan, wholeSpace), store);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MAPTEMPLATES_H
