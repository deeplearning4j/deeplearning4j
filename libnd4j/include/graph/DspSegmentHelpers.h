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

#pragma once

// DspSegmentHelpers — small utility functions for DSP segment execution.
//
// These are used by NativeDynamicShapePlan_cudagraph.cu for execution count
// tracking and OOM retry scheduling. Separated from DspSegmentLifecycle.h
// to keep lifecycle state machine transitions distinct from counter helpers.

#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/DspDiagnostics.h>
#include <graph/PlanExecutionContext.h>

namespace sd {
namespace graph {

// The run one segment dispatch performed, classified from the segment state
// taken before the dispatch and the state after it. Segments dispatch one at a
// time within an execution, so the plan's replay counter delta belongs to the
// dispatch. A capture launches the graph it recorded and advances that counter
// too; the capture classification therefore precedes the replay one.
struct SegmentRunProbe {
  bool sealed;
  int invalidations;
  int replays;

  SegmentRunProbe(const GraphSegment& seg, int totalGraphReplays)
      : sealed(seg.exec.segPhase.isSealed()),
        invalidations(seg.exec.handleTracker.invalidateCount()),
        replays(totalGraphReplays) {}

  bool invalidated(const GraphSegment& seg) const {
    return seg.exec.handleTracker.invalidateCount() != invalidations;
  }

  PlanExecutionContext::SegmentRun classify(const GraphSegment& seg, int totalGraphReplays) const {
    using Run = PlanExecutionContext::SegmentRun;
    const bool sealedNow = seg.exec.segPhase.isSealed();
    if (seg.exec.outcome == SegmentExecOutcome::DIRECT_COMPILED) return Run::DIRECT;
    if (sealedNow && seg.exec.outcome == SegmentExecOutcome::GRAPH_REPLAY &&
        (!sealed || invalidated(seg))) {
      return Run::CAPTURED;
    }
    if (totalGraphReplays != replays) return Run::REPLAYED;
    // Still building toward a capture: the run populated shapes slot by slot.
    if (!sealedNow && seg.def.isCapturable &&
        seg.def.selectedBackend != SelectedBackend::SLOT_BY_SLOT) {
      return Run::WARMUP;
    }
    return Run::SLOT_BY_SLOT;
  }

  // Counts the dispatch as one run: FAILED unless it returned OK.
  void count(PlanExecutionContext* ctx, const GraphSegment& seg, int totalGraphReplays,
             Status status) const {
    if (ctx == nullptr) return;
    if (invalidated(seg)) ctx->segmentsInvalidated++;
    ctx->countSegmentRun(status == Status::OK ? classify(seg, totalGraphReplays)
                                              : PlanExecutionContext::SegmentRun::FAILED);
  }
};

// Increment the segment's execution count and log the event.
static inline void dspSegIncrementExecCount(GraphSegment& seg, const char* context) {
  seg.exec.executionCount++;
  DSP_DIAG(EXECUTE, "seg[%d-%d] execCount++ -> %d (%s)",
           seg.def.startSlot, seg.def.endSlot,
           seg.exec.executionCount, context);
}

// Schedule an OOM retry for the segment using the standard retry interval.
// Delegates to SegmentLifecycle::markOomDeferred with the retry-after threshold
// computed from the current execution count and the segment's retry interval.
static inline void dspSegScheduleOomRetry(GraphSegment& seg) {
  int retryAfter = seg.exec.executionCount + GraphSegment::retryInterval();
  SegmentLifecycle::markOomDeferred(seg.exec, retryAfter);
  DSP_DIAG(MEMORY, "seg[%d-%d] OOM retry scheduled: retryAfter=%d (current=%d, interval=%d, retries=%d/%d)",
           seg.def.startSlot, seg.def.endSlot,
           retryAfter, seg.exec.executionCount,
           GraphSegment::retryInterval(),
           seg.exec.captureOomRetries, GraphSegment::maxOomRetries());
}

}  // namespace graph
}  // namespace sd
