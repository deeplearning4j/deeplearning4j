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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.random.impl.Choice;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Closure tests for the probe-fix-jit-simt-2 defect groups (ADR-0141 admission/emission
 * agreement) on the shared JIT SIMT lanes (NVRTC, PTX) and their Vulkan SPIR-V analogue.
 *
 * <p>G6 (WIDEN of float storage under INTEGRAL compute) and G7 (JIT SIMT index bridge) are the
 * two groups this round actually changed production code for ({@code JitSimtLane.h}'s
 * {@code indexFromValue}/{@code valueFromIndex}, and {@code SpirvSimtLane.h}'s {@code widenReg}
 * and index bridge) -- those get full dtype/row coverage here. G9 (REDUCE_POSITION) and G10
 * (STORAGE_ROUND) were re-verified correct with no code change; they get a regression guard so a
 * future admission/emission drift on these rows is caught. G4 (bitcast) was also re-verified
 * correct with no change and is already covered by the catalog-driven cases in
 * {@link KernelSpecLaneRowParityTest}, so it is not duplicated here.
 *
 * <p>Every case forces a specific lane via {@link LaneUnderTest#mode} and proves the lane
 * actually emitted and executed the op this invocation -- not merely compiled it, and not a
 * silent AUTO fallback -- via the same delivery-receipt contract
 * {@code DspHandle#segmentCompilationAudit} that {@code KernelSpecLaneRowParityTest} uses
 * ({@code backendExecutedThisInvocation}, {@code executedByBackend}, and the per-operation
 * {@code emittedExecutedThisInvocation} flag).
 */
public class JitSimtGroupClosureParityTest {

    private static boolean laneEmittedOpThisCall(SameDiff sd, LaneUnderTest lane, String opName) {
        if (!sd.dsp().isCompiled()) return false;
        String tag = lane == LaneUnderTest.VULKAN ? "vulkan" : lane.tag.toLowerCase();
        for (int segment = 0; segment < sd.dsp().numSegments(); ++segment) {
            JsonObject audit = new JsonParser().parse(sd.dsp().segmentCompilationAudit(segment)).getAsJsonObject();
            if (!audit.has("backendExecutedThisInvocation") || !audit.get("backendExecutedThisInvocation").getAsBoolean())
                continue;
            if (!audit.get("executedByBackend").getAsString().toLowerCase().contains(tag)) continue;
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                if (opName.equals(op.get("opName").getAsString())
                        && op.get("wasCompiled").getAsBoolean()
                        && !op.get("isNativeHandled").getAsBoolean()
                        && op.get("emittedExecutedThisInvocation").getAsBoolean()) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Every segment's compilation audit, so a lane-delivery failure names the lane's own decision. */
    private static String segmentAudits(SameDiff sd) {
        if (!sd.dsp().isCompiled()) return " (plan not compiled)";
        StringBuilder audits = new StringBuilder();
        for (int segment = 0; segment < sd.dsp().numSegments(); ++segment)
            audits.append("\n  segment ").append(segment).append(": ").append(sd.dsp().segmentCompilationAudit(segment));
        return audits.toString();
    }

    private static void forceLane(SameDiff sd, LaneUnderTest lane) {
        sd.setGraphExecutionMode(lane.mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
    }

    private static LaneUnderTest[] jitAndVulkanLanes() {
        return new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN};
    }

    // ── G6: WIDEN of float storage under INTEGRAL compute (reduce_long / countNonZero) ───────

    /**
     * {@code countNonZero} forces its reduce body's per-element predicate through
     * {@code ExprOp::WIDEN} into an INTEGRAL compute domain while storage stays the input's own
     * floating dtype. {@code SpirvSimtLane::widenReg} previously lowered this directly through
     * {@code FPToSI}/{@code FPToUI} (a numeric truncation: 0.5 -> 0), not a nonzero test, which
     * would silently undercount true fractional nonzero elements on Vulkan. BF16/F16/F32/F64 are
     * exactly the dtypes named in the G6 triage.
     */
    @Test
    void countNonZeroWidenFloatStorageUnderIntegralCompute() {
        DataType[] dtypes = {DataType.BFLOAT16, DataType.HALF, DataType.FLOAT, DataType.DOUBLE};
        double[] raw = {0.0, 0.5, -0.5, 0.0, 1.0, 1e-3, 0.0, -2.0};
        long expectedNonZero = 0;
        for (double v : raw) if (v != 0.0) expectedNonZero++;

        for (DataType dtype : dtypes) {
            for (LaneUnderTest lane : jitAndVulkanLanes()) {
                if (!lane.runnableHere()) continue;
                boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                try (SameDiff sd = SameDiff.create()) {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                    INDArray data = Nd4j.createFromArray(raw).castTo(dtype);
                    SDVariable in = sd.placeHolder("in", dtype, data.shape());
                    sd.math().countNonZero("out", in, new long[0]);
                    forceLane(sd, lane);

                    Map<String, INDArray> feeds = Collections.singletonMap("in", data);
                    INDArray actual = null;
                    for (int i = 0; i < 3; i++) actual = sd.output(feeds, "out").get("out");

                    assertEquals(expectedNonZero, actual.getLong(0),
                            "countNonZero mismatch lane=" + lane + " dtype=" + dtype);
                    assertTrue(laneEmittedOpThisCall(sd, lane, "countNonZero"),
                            "countNonZero did not actually execute through lane=" + lane + " dtype=" + dtype
                                    + " (compiled/replayed without a delivery receipt -- check for a silent AUTO fallback)"
                                    + segmentAudits(sd));
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            }
        }
    }

    // ── G7: JIT SIMT / Vulkan index bridge (width-N row-column token filters) ────────────────

    /**
     * {@code sampling_penalties} and {@code typical_p_filter} both drive their row-column
     * position through {@code LaneIndexBridge<Lane>::index}, which previously over-constrained
     * {@code JitSimtLane::indexFromValue} (and the Vulkan analogue in {@code SpirvSimtLane}) to
     * {@code value.width == 1}, even though {@code SimtTokens.h}'s own documented contract is
     * that {@code SimtValue::reg} always holds exactly one scalar per invocation -- {@code width}
     * is fold-tree bookkeeping, not packed-element count. A vocab wide enough that
     * {@code d.lanes > 1} (used here) previously threw {@code THROW_EXCEPTION("... requires a
     * scalar integral value")} during emission despite admission having accepted the row.
     */
    @Test
    void tokenFilterIndexBridgeWidthGreaterThanOne() {
        final int vocab = 64; // wide enough that d.lanes > 1 on every lane under test
        for (LaneUnderTest lane : jitAndVulkanLanes()) {
            if (!lane.runnableHere()) continue;
            boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                INDArray logits = Nd4j.linspace(DataType.FLOAT, 0.0, 1.0, vocab).reshape(1, vocab);
                INDArray inputIds = Nd4j.create(DataType.INT64, 1, 1);

                SDVariable logitsVar = sd.placeHolder("logits", DataType.FLOAT, 1, vocab);
                SDVariable idsVar = sd.placeHolder("ids", DataType.INT64, 1, 1);
                SDVariable penalized = new SamplingPenalties(sd, logitsVar, idsVar,
                        1.2, 0.1, 0.1, 0.0).outputVariable();
                SDVariable filtered = new TypicalPFilter(sd, penalized, 0.9).outputVariable();
                sd.setLossVariables(filtered.name());
                filtered.rename("out");
                forceLane(sd, lane);

                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("logits", logits);
                feeds.put("ids", inputIds);
                INDArray actual = null;
                for (int i = 0; i < 3; i++) actual = sd.output(feeds, "out").get("out");

                assertEquals(vocab, actual.length(),
                        "token-filter chain changed row width on lane=" + lane);
                assertTrue(laneEmittedOpThisCall(sd, lane, "typical_p_filter")
                                || laneEmittedOpThisCall(sd, lane, "sampling_penalties"),
                        "token-filter chain did not execute through lane=" + lane
                                + " (index bridge should no longer throw at width=" + vocab + ")" + segmentAudits(sd));
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
    }

    // ── G9 regression guard: REDUCE_POSITION (FirstIndex / LastIndex) ───────────────────────

    /**
     * Re-verified correct with no code change this round ({@code KernelTemplates.h:3419-3436},
     * the NVRTC/PTX/{@code SpirvSimtLane} {@code reduceFoldPosition} bindings already agree with
     * admission's {@code pass.needsReducePosition}). Kept here as the regression guard the task
     * asked for: a future admission/emission drift on an index-monoid row would show up as a
     * wrong first/last match position or a missing delivery receipt.
     */
    @Test
    void firstIndexLastIndexReducePosition() {
        double[] raw = {0.0, 0.0, 3.0, 0.0, 5.0, 0.0};
        long expectedFirst = 2; // first index where value > 0
        long expectedLast = 4;  // last index where value > 0

        for (LaneUnderTest lane : jitAndVulkanLanes()) {
            if (!lane.runnableHere()) continue;
            boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                INDArray data = Nd4j.createFromArray(raw).castTo(DataType.FLOAT);
                SDVariable in = sd.placeHolder("in", DataType.FLOAT, data.shape());
                sd.math().firstIndex("first", in, Conditions.greaterThan(0.0), 0L);
                sd.math().lastIndex("last", in, Conditions.greaterThan(0.0), 0L);
                forceLane(sd, lane);

                Map<String, INDArray> feeds = Collections.singletonMap("in", data);
                Map<String, INDArray> out = null;
                for (int i = 0; i < 3; i++) out = sd.output(feeds, "first", "last");

                assertEquals(expectedFirst, out.get("first").getLong(0), "firstIndex lane=" + lane);
                assertEquals(expectedLast, out.get("last").getLong(0), "lastIndex lane=" + lane);
                assertTrue(laneEmittedOpThisCall(sd, lane, "first_index"),
                        "first_index did not execute through lane=" + lane + segmentAudits(sd));
                assertTrue(laneEmittedOpThisCall(sd, lane, "last_index"),
                        "last_index did not execute through lane=" + lane + segmentAudits(sd));
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
    }

    // ── G10 regression guard: STORAGE_ROUND passthrough (Choice on BOOL/INT storage) ────────

    /**
     * Re-verified correct with no code change this round (NVRTC/PTX's {@code STORAGE_ROUND} is
     * already a passthrough for non-float storage; {@code SpirvSimtLane} has no separate
     * handler and defers to {@code SpirvExprLane}, which agrees). {@code choice} forced onto
     * BOOL and INT32 storage is the regression guard: every drawn element must come from the
     * source set, and the lane must actually have emitted {@code choice} rather than silently
     * falling back.
     */
    @Test
    void choiceStorageRoundOnBoolAndIntStorage() {
        for (DataType dtype : new DataType[]{DataType.BOOL, DataType.INT32}) {
            for (LaneUnderTest lane : jitAndVulkanLanes()) {
                if (!lane.runnableHere()) continue;
                boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                try (SameDiff sd = SameDiff.create()) {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                    INDArray source = dtype == DataType.BOOL
                            ? Nd4j.createFromArray(new boolean[]{true, false, true, false})
                            : Nd4j.createFromArray(new int[]{10, 20, 30, 40});
                    // Probabilities stay floating point -- choice draws source elements as
                    // weighted copies, so the weights must not be coerced into source's
                    // (possibly BOOL/INT) storage dtype.
                    INDArray probabilities = Nd4j.createFromArray(0.25, 0.25, 0.25, 0.25);

                    SDVariable sourceVar = sd.placeHolder("source", dtype, source.shape());
                    SDVariable probsVar = sd.placeHolder("probs", DataType.DOUBLE, probabilities.shape());
                    SDVariable choice = new Choice(sd, sourceVar, probsVar).outputVariable();
                    choice.rename("out");
                    forceLane(sd, lane);

                    Map<String, INDArray> feeds = new HashMap<>();
                    feeds.put("source", source);
                    feeds.put("probs", probabilities);
                    INDArray actual = null;
                    for (int i = 0; i < 3; i++) actual = sd.output(feeds, "out").get("out");

                    assertEquals(source.length(), actual.length(), "choice output length lane=" + lane + " dtype=" + dtype);
                    Set<Double> sourceValues = new HashSet<>();
                    for (long i = 0; i < source.length(); i++) sourceValues.add(source.getDouble(i));
                    for (long i = 0; i < actual.length(); i++) {
                        assertTrue(sourceValues.contains(actual.getDouble(i)),
                                "choice drew a value not in the source set lane=" + lane + " dtype=" + dtype
                                        + " value=" + actual.getDouble(i));
                    }
                    assertTrue(laneEmittedOpThisCall(sd, lane, "choice"),
                            "choice did not execute through lane=" + lane + " dtype=" + dtype + segmentAudits(sd));
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            }
        }
    }
}
