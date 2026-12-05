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

#ifndef LIBND4J_ONEDNN_GRAPH_KERNEL_EXPR_LANE_H
#define LIBND4J_ONEDNN_GRAPH_KERNEL_EXPR_LANE_H

#include <config.h>

#if HAVE_ONEDNN

#include <array/DataType.h>
#include <graph/BackendUnitSchedule.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/cpu/OneDnnBoundaryUnits.h>
#include <graph/kernelspec/FusionHazards.h>
#include <graph/kernelspec/RowDispatch.h>
#include <oneapi/dnnl/dnnl_graph.hpp>

#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

// oneDNN Graph delegation lane (dnnl::graph, aliased `dg` in the .cpp files).
//
// The lane is a DELEGATION lane (kernelspec::LaneKind::DELEGATION, ADR-0184):
// the list of ops oneDNN Graph implements plus the central automatic
// translation of a row's primitive program onto them. It composes nothing,
// carries no native region and no native callback, and re-implements no op the
// vendor lacks -- such an op is simply not on the list, and the central
// dispatcher runs it on another lane or as the native op.
//
// It is a pure consumer of the central KernelSpec core: every slot it
// generates arrives as a kernelspec::RowDispatch (kernelspec::dispatchSlot over
// the slot's bound IO), is admitted by kernelspec::admitDispatch against this
// lane's KernelLane (expression table, tensor table, ProgramApiMapping list)
// and is produced by kernelspec::emitDispatch. The lane states only vendor
// vocabulary: the dg::op/dg::logical_tensor statements realizing each central
// ExprOp/tensor token it lists (each named by its dnnl::graph::op::kind), and
// the TRANSLATE mappings ("onednn.static_view", "onednn.window") that map
// centrally resolved program regions onto oneDNN primitives. Vendor fusion
// (SOFTMAX, SDPA, MatMul/Convolution post-ops) is a lowering rule over the
// consecutive listed ops the translation emitted (oneDnnApplyFusionRules in the
// .cpp). Nothing here classifies an op by name or re-derives op math.
//
// A slot's emission may need more than one dg::op (a constant partition input
// plus its consumer, a reshape around a grouped convolution, ...). Every op is
// appended in dependency order to `emittedOps`; OneDnnGraphBackend.cpp add_op's
// them into the island's dg::graph, where the oneDNN partitioner forms the
// fused partitions. Values and ops are the vendor's own handle types, held by
// value (dnnl::graph::logical_tensor is a plain descriptor; dnnl::graph::op is
// a reference-counted vendor handle), so no ownership wrapper is needed.

// A literal value a generated slot's body needs but does not get from its
// own tensor inputs (NEG's -1.0 multiplier, CONST_F's literal, SCALAR_PARAM's
// resolved scalar, the central max-pool seed). oneDNN Graph has no
// Constant/Fill op::kind; the only way to bind literal data to the graph is a
// partition INPUT logical tensor carrying
// `dg::logical_tensor::property_type::constant`. `value` is that logical tensor
// (a true 0-d scalar); `data` is the literal FLOAT32 payload OneDnnGraphBackend.cpp
// allocates a host buffer for (owned by the compiled segment, see
// OneDnnGraphBackend.h's `CompiledSegment::constantBuffers`) and binds at execute
// time.
struct OneDnnKernelExprConstant {
  dnnl::graph::logical_tensor value;
  float data = 0.0f;
};

// A Maximum or Minimum op the lane emitted: an ordered pick
// (kernelspec/FusionHazards.h). oneDNN Graph evaluates both as
// `acc > rhs ? acc : rhs` (Minimum: `<`), returning its second slot on a NaN
// or a tie (kOneDnnOrderedPickContract). acc is src0 when the op anchors its
// partition, but the in-partition producer when the op fuses as a post-op
// (measured against this build's libdnnl.a: MatMul, MatMul->Add and Add
// anchors, both operand orders). `native` is the central pick rule of the
// emitted operand order (operand 0 = first, 1 = second).
// oneDnnOrderedPickRejection decides, through the central
// orderedPickBindingRejection, whether a binding is exact: admission
// (oneDnnOrderedOperandRejection) before the graph exists, and
// OneDnnGraphBackend.cpp against each partition's real input ports after
// get_partitions(), failing closed.
struct OneDnnKernelExprOrderedOp {
  size_t opId = 0;
  size_t firstOperandId = 0;
  size_t secondOperandId = 0;
  kernelspec::OrderedPick native;
};

// Empty when binding `op` to oneDNN's Maximum/Minimum returns native's
// operand on every NaN and tie. `secondIsAccumulator`: `secondOperandId` is
// produced inside the op's partition, so a post-op binds it to slot 0 and
// `firstOperandId` to slot 1; otherwise the operands keep slots 0 and 1.
// `constantValues` (tensor id -> literal) proves an operand never NaN or
// never a signed zero.
std::string oneDnnOrderedPickRejection(const OneDnnKernelExprOrderedOp& op, bool secondIsAccumulator,
                                       const std::unordered_map<size_t, float>& constantValues);

// The logical tensor type a partition holds operand `index` of `dispatch` at
// (an input, or an output when `output`), given the type the operand is READ
// at (`readType`: a storage view's type, else the array's own). That type
// mapped through oneDnnGraphDataType, except a forwarded INT32 (a CAST
// IDENTITY pair's source or output), which is carried as f32 bits when the
// f32 Reorder is measured bit-exact on this build. OneDnnGraphBackend's
// buildGraph and this lane's emission probe both type tensors with it.
dnnl::graph::logical_tensor::data_type oneDnnOperandHolding(const kernelspec::RowDispatch& dispatch, bool output,
                                                            size_t index, DataType readType);

// How many held elements carry one element of `readType` when the operand is
// held at `held`: 1 for every type held at its own width, and the element width
// in bytes for a forwarded value held as its u8 bytes (oneDnnOperandHolding's
// byte carrier). Such a tensor gains a trailing axis of that extent, its other
// strides scaled by it; buildGraph, the execute-time descriptor check and the
// emission probe all shape it from this one answer.
int64_t oneDnnHeldTrailingExtent(DataType readType, dnnl::graph::logical_tensor::data_type held);

// Typed admission and production use the same central program, table and IO.
// The reason an admitted-list decline carries is the text of the central
// RouteVerdict; empty when the slot is on this lane's op list.
std::string oneDnnDispatchRejection(const kernelspec::RowDispatch& dispatch);
// Emits the dg::op list of one admitted dispatch, in dependency order, with the
// vendor-fusion rules applied over the complete emission
// (oneDnnApplyFusionRules). `fusionRules`, when non-null, receives one
// "RULE:count" entry per rule that fired (SOFTMAX, SDPA, MATMUL_POST_OPS,
// CONV_POST_OPS). `boundary` receives the emission's tensor views and host
// passes (OneDnnBoundaryUnits.h), which the caller binds and schedules with the
// partitions; a view's id is never in `intermediates` and owns no storage.
std::vector<dnnl::graph::logical_tensor> emitOneDnnDispatch(
    const kernelspec::RowDispatch& dispatch, const std::vector<dnnl::graph::logical_tensor>& inputs,
    size_t& nextTensorId, std::vector<dnnl::graph::op>& emittedOps,
    std::vector<OneDnnKernelExprConstant>& constants, std::vector<dnnl::graph::logical_tensor>& intermediates,
    std::vector<OneDnnKernelExprOrderedOp>& orderedOps, std::vector<std::string>* fusionRules,
    OneDnnBoundaryUnits& boundary);

// The units one graph runs, from its partitions' units (port ids as the
// library reports them) and the emission's boundary units: a view counts as the
// tensor under it (a reader view consumes it, a writer view produces it), except
// a host pass's result view, which the pass produces; each host pass is one
// more unit at `passSlots[i]`, consuming every tensor it reads or writes.
// Partition units keep their indices; pass i is unit partitions.size() + i.
// buildGraph and the emission probe order with this one rule (scheduleUnits).
std::vector<ScheduledUnit> oneDnnBoundaryUnitSchedule(std::vector<ScheduledUnit> partitions,
                                                      const OneDnnBoundaryUnits& boundary,
                                                      const std::vector<int>& passSlots);

// The vendor operand-order contract of an admitted dispatch, read from the
// ops emitDispatch actually produces (a trial emission over placeholder
// logical tensors shaped like dispatch.slot's inputs), never from the row's
// name or body shape. Each emitted Maximum/Minimum is judged by
// oneDnnOrderedPickRejection. Returns a non-empty reason (the slot is not on
// this lane's op list) when a second operand computed inside the slot would,
// as a fused post-op's accumulator, return a different operand than native on
// a NaN or a tie. Otherwise returns "" and lists, in `orderedInputOperands`,
// every slot input ordinal consumed as such a second operand whose
// in-partition production would be inexact: that input is exact only while its
// producer stays outside the graph the slot is built in, which the backend
// guarantees by opening a new dg::graph island at such a slot.
std::string oneDnnOrderedOperandRejection(const kernelspec::RowDispatch& dispatch,
                                          std::vector<int>& orderedInputOperands);

// ADR-0159 consistency check. This lane's ProgramApiMapping list
// (oneDnnApiMappings(), TU-local to OneDnnGraphKernelExprLane.cpp) builds
// some rows (today: CONTRACT/1's matmul rows) by resolving them from the
// eager oneDNN backend's own table via
// kernelspec::delegationBackendMappings(ENGINE_ONEDNN) instead of a private
// second copy, and marks every row it still builds itself with
// kernelspec::kGraphPartitionRowDivergesBit -- a row that does neither is a
// silently reintroduced private duplicate. Returns one description per such
// row; empty when every row is accounted for. Called from
// KernelSpecConsistency.cpp's crossCheckKernelSpecCatalog().
std::vector<std::string> oneDnnGraphPartitionRowDivergenceIssues();

// ADR-0159 consistency check, companion to the one above: this lane's
// TensorLaneTable CONTRACT declaration (oneDnnTensorTable()'s
// .covers(TensorOp::CONTRACT, ...)/.contracts(...)) and its ProgramApiMapping
// CONTRACT/1 rows (appendOneDnnContractMappings) both derive their storage
// set from the same ISA gate (kernelspec::oneDnnIsaHalfTypes) at two separate
// call sites; this reports any storage one states that the other does not.
// Empty when they agree. Called from KernelSpecConsistency.cpp's
// crossCheckKernelSpecCatalog().
std::vector<std::string> oneDnnContractCoverageConsistencyIssues();

// ADR-0197 witness (cmake/patch_onednn.cmake): compiles a partition this oneDNN throws on twice under one partition
// key, then a valid partition under another key, and returns the inventory report's lines for what each compile
// delivered (ONEDNN_GRAPH_COMPILE_FAILURE_PROBE <partitions> <supported>, then ONEDNN_GRAPH_COMPILE_FAILURE
// FIRST|SAME_KEY|OTHER_KEY <message, or OK>). Read by OneDnnGraphCompileFailureDeliveryTest.
std::string oneDnnGraphCompileFailureDelivery();

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ONEDNN

#endif  // LIBND4J_ONEDNN_GRAPH_KERNEL_EXPR_LANE_H
