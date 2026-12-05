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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression coverage for the plan-level segment backend override table
 * ({@code NativeDynamicShapePlan.h}'s {@code segmentBackendOverrides_}, keyed by
 * {@code nativeRangeKey(startSlot, endSlot)}; written/erased by
 * {@code NativeDynamicShapePlan::setSegmentBackendOverride()} and consulted by
 * {@code NativeDynamicShapePlan::buildSegments()} on every rebuild).
 *
 * <p>Two invariants are under test:</p>
 * <ul>
 *   <li>{@link #segmentOverrideSurvivesFreezeAndResegmentation()}: a backend pinned to a
 *       segment range is still reported for that range after the plan passes through
 *       {@code resegmentForFreeze()} ({@code segments_.clear()} + {@code buildSegments()}
 *       rebuild) at the SLOT_BY_SLOT -&gt; SHAPES_FROZEN transition. The override table, not
 *       the ephemeral {@code GraphSegment::def.backendOverride} field alone, is what must
 *       survive the rebuild.</li>
 *   <li>{@link #segmentOverridePinIsHonestAboutEveryAvailableBackend()}: for every backend
 *       this build advertises as a candidate of a compiled plan, pinning a segment to it
 *       either (a) succeeds, the next execution compiles the segment with exactly that backend
 *       and the outputs match the unpinned plan, or (b) is
 *       declined with that lane's own admission reason (never an unrelated reason) and the
 *       segment's backend is left exactly as it was before the attempt -- never a silent
 *       fallback to a different backend.</li>
 * </ul>
 */
public class DspSegmentBackendOverridePersistenceTest {

    // Small, fixed shapes for the lane-mismatch probe below -- large enough to exercise
    // GatedDeltaRuleWithPrefix's real kernel, small enough to compile fast.
    private static final int GDR_B = 2, GDR_H = 3, GDR_DK = 4, GDR_DV = 5, GDR_L = 17;

    // ------------------------------------------------------------------
    // (a) override survives freeze/resegmentation
    // ------------------------------------------------------------------

    @Test
    void segmentOverrideSurvivesFreezeAndResegmentation() {
        List<String> backends = discoverAvailableBackends();
        assertFalse(backends.isEmpty(),
                "no graph backend candidates were reported for an all-elementwise plan -- "
                        + "cannot parameterize the segment backend override survival check over available backends");

        StringBuilder failures = new StringBuilder();
        for (String backendName : backends) {
            try {
                checkOverrideSurvivesFreeze(backendName);
            } catch (AssertionError e) {
                failures.append(backendName).append(": ").append(e.getMessage()).append('\n');
            }
        }
        assertTrue(failures.length() == 0,
                "segment backend override did not survive freeze/resegmentation "
                        + "for one or more backends:\n" + failures);
    }

    private void checkOverrideSurvivesFreeze(String backendName) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try (SameDiff sd = SameDiff.create()) {
            try {
                InferenceSession.setDynamicShapePlanEnabled(true);
                Nd4j.getEnvironment().setTritonCompileAll(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                buildElementwiseChain(sd);

                try (INDArray x = Nd4j.rand(DataType.FLOAT, 4, 8);
                     INDArray y = Nd4j.rand(DataType.FLOAT, 4, 8)) {
                    Map<String, INDArray> inputs = Map.of("x", x, "y", y);

                    // Warm-up: compile the plan before pinning anything.
                    sd.output(inputs, "out");
                    DspHandle handle = sd.dsp();
                    DspPlanCompilation.requireCompiled(handle, backendName + ": warm-up before pinning");

                    int numSegments = handle.numSegments();
                    assertTrue(numSegments > 0, "compiled plan has no segments to pin");

                    try {
                        for (int i = 0; i < numSegments; i++) {
                            BackendPlanManager.setSegmentBackendOverride(
                                    handle.getNativePlanHandle(), i, backendName);
                        }
                    } catch (IllegalStateException declined) {
                        // This backend is advertised by the build but does not admit even a
                        // trivial all-elementwise plan -- nothing to prove survival for, and
                        // not a segment-backend-override-persistence regression (that is the
                        // admission-honesty contract
                        // covered by segmentOverridePinIsHonestAboutEveryAvailableBackend()).
                        return;
                    }

                    // A backend pin invalidates compilation, not merely capture.
                    assertFalse(handle.isCompilationSealed(),
                            "backend pin kept a stale plan compilation seal; the reset segment "
                                    + "would not be recompiled by its next execution");

                    // Drive the plan through resegmentForFreeze(): SLOT_BY_SLOT -> SHAPES_FROZEN.
                    boolean reachedFrozen = false;
                    for (int step = 0; step < 12 && !reachedFrozen; step++) {
                        sd.output(inputs, "out");
                        reachedFrozen = handle.planPhase() >= PlanPhase.SHAPES_FROZEN.getNativeCode();
                    }
                    assertTrue(reachedFrozen,
                            "plan never reached SHAPES_FROZEN within 12 steps -- resegmentForFreeze() "
                                    + "never ran, so this run cannot prove the override survives it");
                    // Freezing invalidates compilation; the rebuilt segments compile after the
                    // frozen warmup. A segment records the backend that compiled it when it first
                    // executes its compiled form (SegmentLifecycle), after the plan-level seal.
                    boolean dispatched = allSegmentsReportABackend(handle, numSegments);
                    for (int step = 0; step < 12 && !dispatched; step++) {
                        sd.output(inputs, "out");
                        dispatched = allSegmentsReportABackend(handle, numSegments);
                    }
                    assertTrue(dispatched,
                            "the frozen plan never executed a compiled segment within 12 steps, so no "
                                    + "segment reports the backend that compiled it");

                    assertEquals(numSegments, handle.numSegments(),
                            "segment count changed across freeze/resegmentation");
                    for (int i = 0; i < numSegments; i++) {
                        assertEquals(backendName,
                                BackendPlanManager.getSegmentBackendName(handle.getNativePlanHandle(), i),
                                "segment " + i + " lost its pinned backend across freeze/resegmentation "
                                        + "(segmentBackendOverrides_ was dropped or "
                                        + "ignored by buildSegments())");
                    }

                    // No silent fallback corrupted the result: (x + y) * x + y.
                    Map<String, INDArray> out = sd.output(inputs, "out");
                    try (INDArray ref = x.add(y).muli(x).addi(y)) {
                        assertTrue(ref.equalsWithEps(out.get("out"), 1e-3),
                                "pinned-backend output diverged from the eager reference after "
                                        + "freeze/resegmentation");
                    }
                }
            } finally {
                Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
    }

    private static boolean allSegmentsReportABackend(DspHandle handle, int numSegments) {
        if (handle.numSegments() != numSegments) return false;
        for (int i = 0; i < numSegments; i++) {
            String backend = BackendPlanManager.getSegmentBackendName(handle.getNativePlanHandle(), i);
            if (backend == null || backend.isEmpty()) return false;
        }
        return true;
    }

    private static void buildElementwiseChain(SameDiff sd) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 8);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 8);
        SDVariable out = x.add(y).mul(x).add(y);
        sd.updateVariableNameAndReference(out, "out");
    }

    private static List<String> discoverAvailableBackends() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().setTritonCompileAll(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            buildElementwiseChain(sd);
            try (INDArray x = Nd4j.rand(DataType.FLOAT, 4, 8);
                 INDArray y = Nd4j.rand(DataType.FLOAT, 4, 8)) {
                sd.output(Map.of("x", x, "y", y), "out");
            }

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "backend discovery warm-up");
            return planBackendNames(handle);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static List<String> planBackendNames(DspHandle handle) {
        List<String> names = new ArrayList<>();
        for (BackendPlanManager.BackendInfo info : BackendPlanManager.getAvailableBackends(
                handle.getNativePlanHandle())) {
            if (info.available && info.name != null) {
                names.add(info.name);
            }
        }
        return names;
    }

    // ------------------------------------------------------------------
    // (b) a declined pin must fail closed with the lane's own reason, and must never
    //     silently fall back to a different backend.
    // ------------------------------------------------------------------

    @Test
    void segmentOverridePinIsHonestAboutEveryAvailableBackend() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try (SameDiff sd = SameDiff.create()) {
            try {
                InferenceSession.setDynamicShapePlanEnabled(true);
                Nd4j.getEnvironment().setTritonCompileAll(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                buildGatedDeltaRuleWithPrefixLocal(sd);

                try (INDArray q = ramp(new long[]{GDR_B, GDR_L, GDR_H, GDR_DK}, -0.5, 0.013);
                     INDArray k = ramp(new long[]{GDR_B, GDR_L, GDR_H, GDR_DK}, 0.4, -0.011);
                     INDArray v = ramp(new long[]{GDR_B, GDR_L, GDR_H, GDR_DV}, -0.2, 0.017);
                     INDArray beta = ramp(new long[]{GDR_B, GDR_L, GDR_H}, 0.2, 0.01);
                     INDArray gate = ramp(new long[]{GDR_B, GDR_L, GDR_H}, -0.05, -0.002);
                     INDArray state = ramp(new long[]{GDR_B, GDR_H, GDR_DK, GDR_DV}, 0.05, 0.003);
                     INDArray len = Nd4j.scalar(DataType.INT64, (long) GDR_L)) {
                    Map<String, INDArray> inputs = Map.of(
                            "q", q, "k", k, "v", v, "beta", beta, "gate", gate,
                            "state_in", state, "actual_sequence_length", len);

                    Supplier<Map<String, INDArray>> execute = () -> sd.output(inputs, "y", "stateOut", "prefix");
                    Map<String, INDArray> reference = new HashMap<>();
                    execute.get().forEach((name, value) -> reference.put(name, value.dup()));
                    DspHandle handle = sd.dsp();
                    DspPlanCompilation.requireCompiled(handle, "gated_delta_rule_with_prefix warm-up");

                    int numSegments = handle.numSegments();
                    assertTrue(numSegments > 0, "compiled plan has no segments to probe");

                    List<String> backends = planBackendNames(handle);
                    assertFalse(backends.isEmpty(),
                            "no graph backend candidates were reported for this plan");

                    StringBuilder failures = new StringBuilder();
                    for (String backendName : backends) {
                        for (int i = 0; i < numSegments; i++) {
                            probeOnePin(handle, i, backendName, execute, reference, failures);
                        }
                    }
                    assertTrue(failures.length() == 0,
                            "segment backend override was not honest about admission for one or more "
                                    + "backends:\n" + failures);
                }
            } finally {
                Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
    }

    private static void probeOnePin(DspHandle handle, int segmentIndex, String backendName,
                                     Supplier<Map<String, INDArray>> execute,
                                     Map<String, INDArray> reference, StringBuilder failures) {
        String before = BackendPlanManager.getSegmentBackendName(handle.getNativePlanHandle(), segmentIndex);
        try {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segmentIndex, backendName);
            // An accepted pin invalidates the segment's compiled state, so the backend that owns it
            // is only observable once the plan runs again: that execution must be compiled by the
            // pinned backend and must not change the outputs. The call that first recompiles after
            // the pin only warms up and compiles the segment; it does not itself run the pinned
            // lane. Settle on a call proven to have actually executed it before comparing outputs.
            Map<String, INDArray> pinned = DspPlanCompilation.executeUntilLaneExecuted(handle, execute,
                    backendName + "/seg" + segmentIndex);
            String after = BackendPlanManager.getSegmentBackendName(handle.getNativePlanHandle(), segmentIndex);
            if (!backendName.equals(after)) {
                failures.append(backendName).append("/seg").append(segmentIndex)
                        .append(": pin reported success but the next execution compiled the segment with "
                                + "backend '")
                        .append(after).append("', not '").append(backendName).append("'\n");
            }
            for (Map.Entry<String, INDArray> expected : reference.entrySet()) {
                if (!expected.getValue().equals(pinned.get(expected.getKey()))) {
                    failures.append(backendName).append("/seg").append(segmentIndex)
                            .append(": output '").append(expected.getKey())
                            .append("' diverged from the unpinned plan after the pin\n");
                }
            }
        } catch (IllegalStateException declined) {
            String message = declined.getMessage() == null ? "" : declined.getMessage();
            boolean hasOwnReason = message.contains("does not admit the segment")
                    || message.contains("is not a graph backend candidate");
            if (!hasOwnReason) {
                failures.append(backendName).append("/seg").append(segmentIndex)
                        .append(": declined for a reason that is not this lane's own admission "
                                + "reason: ").append(message).append('\n');
            }
            // The decline must carry the lane's own words (GraphBackend::segmentRejection),
            // not just the plan's prefix.
            String rangePrefix = "does not admit the segment's slot range: ";
            int reasonAt = message.indexOf(rangePrefix);
            if (reasonAt >= 0 && message.substring(reasonAt + rangePrefix.length()).trim().isEmpty()) {
                failures.append(backendName).append("/seg").append(segmentIndex)
                        .append(": declined without the lane's admission reason: ")
                        .append(message).append('\n');
            }
            String after = BackendPlanManager.getSegmentBackendName(handle.getNativePlanHandle(), segmentIndex);
            if (!Objects.equals(before, after)) {
                failures.append(backendName).append("/seg").append(segmentIndex)
                        .append(": declined pin silently changed the segment's backend from '")
                        .append(before).append("' to '").append(after)
                        .append("' -- silent fallback is banned\n");
            }
        }
    }

    private static void buildGatedDeltaRuleWithPrefixLocal(SameDiff sd) {
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, GDR_B, GDR_L, GDR_H, GDR_DK);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, GDR_B, GDR_L, GDR_H, GDR_DK);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, GDR_B, GDR_L, GDR_H, GDR_DV);
        SDVariable beta = sd.placeHolder("beta", DataType.FLOAT, GDR_B, GDR_L, GDR_H);
        SDVariable gate = sd.placeHolder("gate", DataType.FLOAT, GDR_B, GDR_L, GDR_H);
        SDVariable state = sd.placeHolder("state_in", DataType.FLOAT, GDR_B, GDR_H, GDR_DK, GDR_DV);
        SDVariable len = sd.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable[] out = new GatedDeltaRuleWithPrefix(sd, q, k, v, beta, gate, state, len).outputVariables();
        sd.updateVariableNameAndReference(out[0], "y");
        sd.updateVariableNameAndReference(out[1], "stateOut");
        sd.updateVariableNameAndReference(out[2], "prefix");
    }

    private static INDArray ramp(long[] shape, double start, double step) {
        long len = 1;
        for (long d : shape) len *= d;
        double[] values = new double[(int) len];
        for (int i = 0; i < values.length; i++) values[i] = start + i * step;
        return Nd4j.createFromArray(values).castTo(DataType.FLOAT).reshape(shape);
    }
}
