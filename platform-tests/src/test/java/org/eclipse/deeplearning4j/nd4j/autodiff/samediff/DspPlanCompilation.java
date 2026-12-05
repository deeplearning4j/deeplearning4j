/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.factory.Nd4j;

import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The single place a DSP test decides whether "the plan did not compile" is a failure or a
 * legitimate skip.
 *
 * <p>Every graph routed through DSP is executed by the native C++ plan executor, so the
 * question is not whether the backend has a capturing segment backend (CUDA graphs, Triton,
 * Vulkan compute, MLIR CPU JIT) but whether its binding implements native plan compilation
 * at all — {@link DynamicShapePlanExecutor#isNativePlanCompilationSupported()}. The CPU,
 * CUDA and Vulkan bindings all implement it ({@code legacy/cpu/NativeOps_dsp.cpp},
 * {@code legacy/cuda/NativeOps_dsp.cu}, {@code legacy/vulkan/NativeOps_dsp_plan.cpp}), so on
 * those backends an uncompiled plan after a DSP-routed {@code sd.output()} is a real failure
 * and must not be reported as skipped. Segment-backend availability (for example the MLIR CPU
 * JIT) is a separate, per-plan question answered by {@link DspHandle#availableBackends()}.
 *
 * <p>This class also owns the other half of that same question: once compiled, did a given
 * call's output actually come FROM the compiled lane, or only from the call that warmed it up?
 * See {@link #laneExecutedThisCall(boolean, boolean)} and {@link #executeUntilLaneExecuted}.
 */
public final class DspPlanCompilation {

    private DspPlanCompilation() {
    }

    /** Simple name of the active ND4J backend, for skip and failure messages. */
    public static String backendName() {
        return Nd4j.getBackend().getClass().getSimpleName();
    }

    /**
     * Skip only when the active backend has no native DSP plan compilation; otherwise fail
     * the test unless {@code handle} holds a compiled native plan.
     *
     * @param handle  handle obtained from {@code sd.dsp()} after the warm-up execution
     * @param context what the test was doing, included in the failure message
     */
    public static void requireCompiled(DspHandle handle, String context) {
        String backend = backendName();
        assumeTrue(DynamicShapePlanExecutor.isNativePlanCompilationSupported(),
                "Backend " + backend + " does not implement native DSP plan compilation "
                        + "(its binding inherits the NativeOps dispatchNativePlan default)");
        assertTrue(handle.isCompiled(),
                "DSP plan did not compile on " + backend + ", which implements native plan compilation ("
                        + context + "). DSP enabled=" + InferenceSession.isDynamicShapePlanEnabled()
                        + ". The warm-up output() either never routed through DSP or the native plan "
                        + "handle was dropped; this is a failure, not a missing capability.");
    }

    /**
     * Name {@code backend} in the plan's backend priority, then skip only when the build does
     * not provide it. The MLIR CPU backends are explicit-only: they enter a plan's segment
     * backend candidates only when its priority names them (NativeDynamicShapePlan_segments.cpp),
     * so checking {@link DspHandle#availableBackends()} without the request always skips. The
     * priority is set on the executor, so plans created later for other input layouts keep it.
     *
     * @param handle  handle of a compiled plan ({@link #requireCompiled})
     * @param backend segment backend name, for example "MLIR CPU JIT"
     */
    public static void requireSegmentBackend(DspHandle handle, String backend) {
        handle.setBackendPriority(backend);
        assumeTrue(handle.availableBackends().contains(backend),
                backend + " backend is not available on " + backendName() + ": " + handle.availableBackends());
    }

    /**
     * Default bound for {@link #executeUntilLaneExecuted}. Matches the longest lifecycle bound
     * already in use (RandomFamilyRawBitParityTest's {@code MAX_LIFECYCLE_EXECUTIONS}): plan
     * warm-up (slot-by-slot + compile), the resegmented segment's own warm-up for pointer
     * stability, and capture, all before steady-state replay begins.
     */
    public static final int DEFAULT_MAX_LANE_SETTLE_CALLS = 8;

    /**
     * Whether a DSP lane's compiled/replay artifact actually RAN during the call that just
     * finished, as opposed to only being warmed up or (re)compiled by it.
     *
     * <p>DSP applies a segment's effects exactly once per invocation
     * (NativeDynamicShapePlan_segments.cpp's {@code invocationSatisfiedByWarmup}): the call that
     * first warms up an uncompiled segment (or that hits a shape-drift recompile mid-lifecycle)
     * also compiles it and publishes its compiled-backend / replay-ready signal within that SAME
     * call, but defers actually dispatching the compiled artifact to the next call rather than
     * running it twice in one invocation. So a signal read only AFTER a call is not proof that
     * call's output came from the compiled lane -- it can already read {@code true} because that
     * call itself just finished warming up or recompiling. Proof requires the signal to ALREADY
     * be {@code true} BEFORE the call started (so the call entered already compiled, with no
     * same-call warmup-or-recompile possible); the signal read after the call then confirms the
     * lane was not invalidated out from under it.
     *
     * @param signalBeforeThisCall a compiled / replay-ready / exec-count-advanced style boolean
     *                             read immediately before the call under test
     * @param signalAfterThisCall  the matching signal read immediately after that same call
     * @return whether the call under test is proof the compiled lane actually executed, not just
     *         warmed up or recompiled
     */
    public static boolean laneExecutedThisCall(boolean signalBeforeThisCall, boolean signalAfterThisCall) {
        return signalBeforeThisCall && signalAfterThisCall;
    }

    /**
     * Repeat {@code callAndCapture} (each preceded by {@code beforeEachCall}, for resetting RNG
     * state so repeated calls draw comparably) until every segment's compiled lane has proven it
     * actually executed on that call -- not merely warmed up or recompiled -- then return that
     * call's captured result.
     *
     * <p>Per segment, a call counts as proof of real execution only when {@link
     * #laneExecutedThisCall(boolean, boolean)} is {@code true} for (a) whether the segment was
     * already compiled BEFORE the call, and (b) whether {@link DspHandle#segmentExecCount(int)}
     * advanced during the call. Both conditions are required: {@code segmentExecCount} advances
     * on every call including a warmup-only one, and "compiled" can itself first become visible
     * within the very call that only warmed up -- so neither signal alone proves real execution.
     *
     * <p>Never returns a result that has not cleared this bar: once {@code maxCalls} is
     * exhausted without every segment proving real execution, this fails the test naming the
     * stalled segment(s) and their compiled backend, rather than silently handing back a
     * warmup-only (or still-uncompiled) result.
     *
     * @param handle         handle for the plan under test ({@code sd.dsp()})
     * @param beforeEachCall run immediately before each {@code callAndCapture} invocation, e.g.
     *                       to reset shared RNG state; pass {@code () -> {}} when not needed
     * @param callAndCapture performs one {@code sd.output(...)} / {@code sd.outputSingle(...)}
     *                       call and returns the value to hand back once accepted
     * @param maxCalls       bound on the number of calls before failing closed
     * @param context        what the test was doing, included in the failure message
     * @return the first call's result that proved every segment's compiled lane actually ran
     */
    public static <T> T executeUntilLaneExecuted(DspHandle handle, Runnable beforeEachCall,
                                                  Supplier<T> callAndCapture, int maxCalls, String context) {
        T result = null;
        for (int call = 1; call <= maxCalls; call++) {
            // numSegments()/segmentExecCount() etc. all route through requireHandle(), which
            // throws if the native plan has never compiled -- isCompiled() is the safe precheck.
            int segments = handle.isCompiled() ? handle.numSegments() : 0;
            boolean[] compiledBefore = new boolean[segments];
            int[] execCountBefore = new int[segments];
            for (int i = 0; i < segments; i++) {
                String backend = handle.segmentCompiledBackend(i);
                compiledBefore[i] = backend != null && !backend.isEmpty();
                execCountBefore[i] = handle.segmentExecCount(i);
            }

            beforeEachCall.run();
            result = callAndCapture.get();

            boolean allExecuted = segments > 0;
            StringBuilder stalled = new StringBuilder();
            for (int i = 0; i < segments; i++) {
                boolean executedThisCall = laneExecutedThisCall(compiledBefore[i],
                        handle.segmentExecCount(i) > execCountBefore[i]);
                if (!executedThisCall) {
                    allExecuted = false;
                    stalled.append("segment ").append(i)
                            .append(" (backend=").append(handle.segmentCompiledBackend(i))
                            .append(", compiledBeforeThisCall=").append(compiledBefore[i])
                            .append(", execCount ").append(execCountBefore[i]).append("->")
                            .append(handle.segmentExecCount(i)).append("); ");
                }
            }

            if (allExecuted) {
                return result;
            }
            if (call == maxCalls) {
                fail(context + ": DSP lane never advanced past the warmup-only commit after "
                        + maxCalls + " call(s). " + (segments == 0
                        ? "Plan has no segments (never compiled)."
                        : "Stalled segments: " + stalled));
            }
        }
        return result;
    }

    /**
     * Repeat {@code call} until the plan compiled, froze its shapes and executed at least once after freezing
     * ({@link DspHandle#frozenExecCount()} &gt; 0): the state a declined row's proof reads
     * ({@code LaneUnderTest#assertNotCompiledInLane}). A single call only compiles the plan. Makes no call when the
     * plan is already there; fails naming the lifecycle state once {@link #DEFAULT_MAX_LANE_SETTLE_CALLS} calls pass
     * without it.
     */
    public static void executeUntilFrozenExecuted(DspHandle handle, Supplier<?> call, String context) {
        for (int calls = 0; !frozenExecuted(handle); calls++) {
            if (calls == DEFAULT_MAX_LANE_SETTLE_CALLS) {
                fail(context + ": the plan never executed after freezing in " + calls + " call(s) (compiled="
                        + handle.isCompiled() + (handle.isCompiled()
                        ? ", frozen=" + handle.lifecycleSnapshot().isShapesFrozenOrReplaying()
                          + ", frozenExecCount=" + handle.frozenExecCount() : "") + ")");
            }
            call.get();
        }
    }

    private static boolean frozenExecuted(DspHandle handle) {
        return handle.isCompiled() && handle.lifecycleSnapshot().isShapesFrozenOrReplaying()
                && handle.frozenExecCount() > 0;
    }

    /** {@link #executeUntilLaneExecuted(DspHandle, Runnable, Supplier, int, String)} with the
     *  default bound and no per-call reset hook (non-RNG lanes). */
    public static <T> T executeUntilLaneExecuted(DspHandle handle, Supplier<T> callAndCapture, String context) {
        return executeUntilLaneExecuted(handle, () -> { }, callAndCapture, DEFAULT_MAX_LANE_SETTLE_CALLS, context);
    }

    /** {@link #executeUntilLaneExecuted(DspHandle, Runnable, Supplier, int, String)} with no
     *  per-call reset hook (non-RNG lanes) and a caller-supplied bound. */
    public static <T> T executeUntilLaneExecuted(DspHandle handle, Supplier<T> callAndCapture,
                                                  int maxCalls, String context) {
        return executeUntilLaneExecuted(handle, () -> { }, callAndCapture, maxCalls, context);
    }

    /** {@link #executeUntilLaneExecuted(DspHandle, Runnable, Supplier, int, String)} with the
     *  default bound. */
    public static <T> T executeUntilLaneExecuted(DspHandle handle, Runnable beforeEachCall,
                                                  Supplier<T> callAndCapture, String context) {
        return executeUntilLaneExecuted(handle, beforeEachCall, callAndCapture,
                DEFAULT_MAX_LANE_SETTLE_CALLS, context);
    }
}
