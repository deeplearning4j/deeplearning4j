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
package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression for a producer-epilogue chain member compiled by a graph lane while its producer
 * executed natively (2026-11-13, CPU TestNativeSpeculativeStateParity: logits {76,276} instead of
 * {76,176}; OpenVINO, oneDNN Graph and MLX doubled the bias the same way).
 *
 * <p>FusionPass forms a MATMUL_BIAS_ACTIVATION chain for {@code mmul(x, w).add(bias)}: the matmul
 * (producer) offers the bias to its vendor GEMM when it executes through the plan's
 * {@code executeSlot}, and the add (member) skips there ({@code EPILOGUE_ELIDED_SKIP}) only when that
 * offer was applied. A compiled member never reaches that skip, so offering while the add was
 * compiled applied the bias twice. The producer now withholds the offer unless every chain member
 * executes through executeSlot (NativeDynamicShapePlan_slotexec.cpp, epilogueMembersRunNatively);
 * a compiled member then applies the bias itself, exactly once.</p>
 *
 * <p>The first test gives the plan the artifact's Triton lane as its backend priority after the first
 * execution, so the matmul, the bias add and a trailing multiply share one Triton segment with the
 * matmul native and the add compiled. The priority is not a per-segment override: a pinned segment
 * lifts Triton's default compile scope (ADR-0167, "A pinned segment lifts the scope too") and
 * Triton then compiles the matmul as well, which removes the layout under test. The
 * second test splits the producer and member into separate segments with graph-lane routing rules
 * and probes every compiled-in lane. Every execution must produce exactly {@code 2 * (x @ w + bias)}.
 * </p>
 */
@Isolated("Sets the process-wide DSP graph-lane routing policy")
public class DspTritonEpilogueMemberPlacementTest {

    private static final float[] BIAS = {0.0f, 100.0f};
    private static final int EXECUTIONS = 12;

    private String previousDspOpBackendPriority;

    @BeforeEach
    void snapshot() {
        previousDspOpBackendPriority = Nd4j.getEnvironment().dspOpBackendPriority();
    }

    @AfterEach
    void restore() {
        Nd4j.getEnvironment().setDspOpBackendPriority(
                previousDspOpBackendPriority == null ? "" : previousDspOpBackendPriority);
    }

    private static SameDiff biasedMatmulGraph() {
        return biasedMatmulGraph(3, 1);
    }

    /** {@code (x[m,k] @ ones[k,2] + bias) * 2}: column c of row r is {@code 2 * (sum_j x[r,j] + bias[c])}. */
    private static SameDiff biasedMatmulGraph(int m, int k) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, m, k);
        SDVariable w = sd.constant("w", Nd4j.ones(DataType.FLOAT, k, 2));
        SDVariable bias = sd.constant("bias", Nd4j.createFromArray(BIAS));
        SDVariable two = sd.constant("two", Nd4j.createFromArray(2.0f, 2.0f));
        sd.mmul("y", x, w).add("biased", bias).mul("z", two);
        sd.setOutputs("z");
        return sd;
    }

    /**
     * Cross-segment form of the same hazard, for every compiled-in graph lane: graph-lane routing
     * rules split segments, so {@code matmul=native; add=<lane>} runs the matmul (the producer, which
     * offers its fused bias through executeSlot) in its own native segment and the bias add (the
     * member) in a segment the lane compiles. Each lane is probed exclusively ({@code add=<lane>}) and
     * preferred ({@code add=<lane>,native}); a probe may fail closed naming its rule (the lane cannot
     * realize the add), but any probe that executes must apply the bias exactly once.
     */
    @Test
    void biasMemberOnAnyLaneAppliesTheBiasOnceWhenItsProducerRunsNatively() {
        Environment env = Nd4j.getEnvironment();
        env.setDspOpBackendPriority("");
        String compiledIn = env.compiledInGraphBackends();
        Assumptions.assumeTrue(!compiledIn.isEmpty(), "no graph backend compiled into this artifact");

        List<String> wrong = new ArrayList<>();
        List<String> outcomes = new ArrayList<>();
        for (String lane : compiledIn.split(",")) {
            lane = lane.trim();
            if (lane.isEmpty()) continue;
            for (String choice : new String[]{lane, lane + ",native"}) {
                String rule = "declarable/matmul=native;declarable/add=" + choice;
                env.setDspOpBackendPriority(rule);
                SameDiff sd = biasedMatmulGraph();
                try {
                    String addLane = "?";
                    try {
                        for (int call = 0; call < EXECUTIONS; call++) executeAndCheck(sd, call);
                        addLane = segmentBackendHolding(sd.dsp(), "add");
                        outcomes.add(rule + " -> ok (add on " + addLane + ")");
                    } catch (AssertionError e) {
                        addLane = segmentBackendHolding(sd.dsp(), "add");
                        wrong.add(rule + " (add on " + addLane + "): " + e.getMessage());
                    } catch (RuntimeException e) {
                        String messages = causeChainMessages(e);
                        assertTrue(messages.contains("declarable/add=" + choice),
                                "rule '" + rule + "' failed with an error that does not name the rule: " + messages);
                        outcomes.add(rule + " -> failed closed");
                    }
                } finally {
                    sd.close();
                    env.setDspOpBackendPriority("");
                }
            }
        }
        assertTrue(wrong.isEmpty(), "bias applied wrongly with the producer native: " + wrong
                + "; all outcomes: " + outcomes);
        System.out.println("epilogue-member cross-segment outcomes: " + outcomes);
    }

    /** The compiled backend of the segment whose audit lists {@code opName}, or "none". */
    private static String segmentBackendHolding(DspHandle handle, String opName) {
        if (!handle.isCompiled()) return "uncompiled";
        for (int s = 0; s < handle.numSegments(); s++) {
            String json = Nd4j.getNativeOps().getPlanSegmentCompilationAudit(handle.getNativePlanHandle(), s);
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            int start = audit.get("startSlot").getAsInt();
            int end = audit.get("endSlot").getAsInt();
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                if (element.getAsJsonObject().get("opName").getAsString().equals(opName)) {
                    return audit.get("compiledByBackend").getAsString() + " seg[" + start + "-" + end + "] "
                            + element;
                }
            }
            // Slot 1 is the add in this three-op graph.
            if (start <= 1 && 1 <= end) return audit.get("compiledByBackend").getAsString() + " seg[" + start + "-" + end + "]";
        }
        return "none";
    }

    private static String causeChainMessages(Throwable t) {
        StringBuilder sb = new StringBuilder();
        for (Throwable c = t; c != null; c = c.getCause()) sb.append(c.getMessage()).append(" | ");
        return sb.toString();
    }

    @Test
    void biasMemberIsNotCompiledWhileItsProducerAppliesTheFusedEpilogue() {
        runPinnedToTriton(3, 1);
    }

    /**
     * The same layout with a GEMM the CUDA backend's vendor epilogue can actually claim. On CUDA a
     * K == 1 matmul takes the zero-seeded in-house kernel (MmulHelper needsZeroSeededOuterProduct)
     * and an M > 1 FLOAT matmul takes CUTLASS on SM80+, so neither ever reaches the cuBLASLt bias
     * claim (claimCublasLtEpilogue). A row-vector GEMM [1,4] x [4,2] does, when the matmul runs as a
     * composite-replay gap op, where cuBLASLt is enabled (dsp cublasLtGapEnabled). The bias add is
     * compiled by the Triton lane, so a claimed offer would add the bias twice.
     */
    @Test
    void biasMemberIsExactWhenTheVendorGemmCanClaimTheBias() {
        runPinnedToTriton(1, 4);
    }

    /**
     * The artifact's default plan, with no lane pin and no routing rule, run past warmup, freeze and
     * compilation for both GEMM shapes. Backends that register no graph-backend catalog row (Vulkan
     * compiles segments through its own program path) are exercised only here: the producer offers its
     * bias to the backend's vendor GEMM (Vulkan MmulHelper claims MATMUL epilogues too), so whatever
     * placement the default plan reaches, every execution must apply the bias exactly once.
     */
    @Test
    void biasMemberIsExactUnderTheDefaultPlan() {
        Nd4j.getEnvironment().setDspOpBackendPriority("");
        List<String> placements = new ArrayList<>();
        for (int[] shape : new int[][]{{3, 1}, {1, 4}}) {
            int m = shape[0];
            int k = shape[1];
            SameDiff sd = biasedMatmulGraph(m, k);
            try {
                for (int call = 0; call < EXECUTIONS; call++) executeAndCheck(sd, call, m, k);
                placements.add("[" + m + "," + k + "] add on " + segmentBackendHolding(sd.dsp(), "add"));
            } finally {
                sd.close();
            }
        }
        System.out.println("epilogue-member default-plan placements: " + placements);
    }

    private static void runPinnedToTriton(int m, int k) {
        SameDiff sd = biasedMatmulGraph(m, k);
        try {
            executeAndCheck(sd, 0, m, k);
            DspHandle handle = sd.dsp();
            String triton = tritonLane(handle);
            Assumptions.assumeTrue(triton != null,
                    "no Triton lane among this plan's backends: " + handle.availableBackends());
            // Priority only: a per-segment override lifts the default scope that keeps MATMUL native.
            handle.setBackendPriority(triton);
            for (int s = 0; s < handle.numSegments(); s++) handle.invalidateSegmentCache(s);

            // Past warmup, shape freeze, segment compilation and composite replay; every execution
            // (slot-by-slot and compiled alike) must apply the bias exactly once.
            for (int call = 1; call < EXECUTIONS; call++) executeAndCheck(sd, call, m, k);

            assertAddPlacedWithItsProducer(handle, triton);
        } finally {
            sd.close();
        }
    }

    /** The Triton lane among the plan's available backends (a JSON array of names or objects). */
    private static String tritonLane(DspHandle handle) {
        for (JsonElement element : new JsonParser().parse(handle.availableBackends()).getAsJsonArray()) {
            String name = element.isJsonObject()
                    ? element.getAsJsonObject().get("name").getAsString()
                    : element.getAsString();
            if (name.startsWith("Triton")) return name;
        }
        return null;
    }

    private static void executeAndCheck(SameDiff sd, int call) {
        executeAndCheck(sd, call, 3, 1);
    }

    /** x[r][j] = call + r + j + 1 (small integers, so every sum below is exact in FLOAT). */
    private static void executeAndCheck(SameDiff sd, int call, int m, int k) {
        float[] values = new float[m * k];
        float[] rowSums = new float[m];
        for (int r = 0; r < m; r++) {
            for (int j = 0; j < k; j++) {
                values[r * k + j] = call + r + j + 1.0f;
                rowSums[r] += values[r * k + j];
            }
        }
        INDArray input = Nd4j.createFromArray(values).reshape(m, k);
        float[] actual = sd.output(Map.of("x", input), "z").get("z").dup().data().asFloat();
        float[] expected = new float[m * 2];
        for (int r = 0; r < m; r++) {
            for (int c = 0; c < 2; c++) expected[r * 2 + c] = 2.0f * (rowSums[r] + BIAS[c]);
        }
        assertArrayEquals(expected, actual, 0.0f,
                "call " + call + " [" + m + "," + k + "]: the bias must be applied exactly once (a doubled "
                        + "bias reads 2 * (rowSum + 2 * bias) in column 1)");
    }

    /**
     * The hazardous layout must actually have been exercised: a Triton segment compiled the bias add
     * while the matmul producer ran natively (Triton's default compile scope keeps MATMUL native).
     * The exact results checked on every execution then prove the producer withheld its fused bias.
     */
    private static void assertAddPlacedWithItsProducer(DspHandle handle, String triton) {
        int segments = handle.numSegments();
        List<String> audits = new ArrayList<>();
        boolean exercised = false;
        for (int s = 0; s < segments; s++) {
            String json = Nd4j.getNativeOps().getPlanSegmentCompilationAudit(handle.getNativePlanHandle(), s);
            audits.add(json);
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            if (!audit.get("compiledByBackend").getAsString().equals(triton)) continue;
            JsonObject add = null;
            JsonObject matmul = null;
            JsonArray operations = audit.getAsJsonArray("operations");
            for (JsonElement element : operations) {
                JsonObject op = element.getAsJsonObject();
                String name = op.get("opName").getAsString();
                if (name.equals("add")) add = op;
                if (name.equals("matmul")) matmul = op;
            }
            if (add == null) continue;
            boolean addCompiled = add.get("wasCompiled").getAsBoolean() && !add.get("isNativeHandled").getAsBoolean();
            boolean matmulCompiled = matmul != null && matmul.get("wasCompiled").getAsBoolean()
                    && !matmul.get("isNativeHandled").getAsBoolean();
            exercised |= addCompiled && !matmulCompiled;
        }
        assertTrue(exercised,
                "a " + triton + " segment must compile the bias add while its matmul producer runs natively, so "
                        + "the producer's offer decision is actually exercised; segment audits: " + audits);
    }
}
