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

#ifndef LIBND4J_TRITON_KERNEL_EXPR_LANE_H
#define LIBND4J_TRITON_KERNEL_EXPR_LANE_H

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonIRBuilder_types.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/RowDispatch.h>
#include <system/common.h>

#include <string>
#include <vector>

// The Triton lane's whole public surface. Its tables (one ExprLaneTable and
// one TensorLaneTable) are registered once with the central dispatcher under
// kernelspec::kEngineTriton, so admission and coverage never come through
// here: GraphBackend's defaults reach them by engine name. What stays is the
// module driver the compile path calls once per admitted dispatch or chained
// range: the central dispatcher emits each of its stages through this lane's
// section-5 interface (TritonKernelExprLane.cpp) into one TTIR module.

namespace sd {
namespace graph {

// Every stage one dispatch (or chained range) runs as, in launch order: one
// TTIR module per stage, each owning its MLIRContext until the caller compiles
// it and releases it (releaseTritonIRModule), and the scratch the stages
// exchange through (TritonKernelArg::Kind::SCRATCH arguments index it).
struct TritonStagedDispatch {
  std::vector<TritonIRModule> stages;
  std::vector<kernelspec::KernelScratch> scratch;
  // The random draws one execution consumes (RowDispatch::randomDrawCount):
  // the runtime advances the RUNTIME_STATE generator by it once per execution.
  LongType randomDrawCount = 0;
  // The order the stage kernels launch in (kernelspec::stageLaunchOrder): each index into `stages`, a stage
  // loop's range repeated in place. One module per stage, however many times it launches.
  std::vector<size_t> launchOrder;
  // The planned DispatchKernel (carries shapeTableInput and memberArguments for
  // ADR-0194 R1 unified range SHAPE_TABLE binding).
  kernelspec::DispatchKernel rangeKernel;
};

// Empty iff the Triton tables translate every primitive `members` reach:
// admitDispatch for one member, admitDispatchRange (the range chains, and
// every member is translated) for more. Never builds IR.
SD_LIB_HIDDEN std::string tritonRangeRejection(const std::vector<kernelspec::RowDispatch>& members,
                                               const std::vector<LongType>& segmentOutputs);

// Fast variant for callers (TritonSegmentPlanner::planCompileSegment) where every
// member has already passed single-member Triton admission and `plan` was already
// produced by kernelspec::planDispatchRange(members, segmentOutputs). Performs the
// exact same range-level checks without repeating per-member admitDispatch or
// re-running planDispatchRange.
SD_LIB_HIDDEN std::string tritonAdmittedRangeRejection(const std::vector<kernelspec::RowDispatch>& members,
                                                       const std::vector<LongType>& segmentOutputs,
                                                       const kernelspec::DispatchRangePlan& plan);

// Emits every stage of `members` (one dispatch, or the chained range
// planDispatchRange plans) through kernelspec::emitDispatchStage /
// emitDispatchRangeStage. memberSlots[m] is member m's plan slot (the
// RUNTIME_STATE generator's owner); segmentOutputs as planDispatchRange takes
// them; kernelPrefix makes the kernel symbols unique. Empty, or why not.
SD_LIB_HIDDEN std::string emitTritonStages(const std::vector<kernelspec::RowDispatch>& members,
                                           const std::vector<int>& memberSlots,
                                           const std::vector<LongType>& segmentOutputs,
                                           const std::string& kernelPrefix, TritonStagedDispatch& out);

// Erases a stage's module and frees the MLIRContext that owns it.
SD_LIB_HIDDEN void releaseTritonIRModule(TritonIRModule& module);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON

#endif  // LIBND4J_TRITON_KERNEL_EXPR_LANE_H
