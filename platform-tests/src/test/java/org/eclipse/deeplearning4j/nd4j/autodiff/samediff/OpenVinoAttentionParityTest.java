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
import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * OpenVINO lane ATTENTION lowering ({@code OpenVinoKernelExprLane.cpp}'s
 * {@code openVinoAttentionRejection} / {@code emitOpenVinoAttention}) against the native op.
 *
 * <p>The lowering reads every field from the one shared {@code AttentionContract}
 * ({@code AttentionContract.cpp describeAttentionContract}) and maps the admitted subset onto
 * {@code ov::op::v13::ScaledDotProductAttention}: FLOAT32 only, BSHD Q/K/V, no window, no additive
 * bias, no past-KV dual buffer, no GGUF cache, qHeads an exact multiple of kvHeads. Causal masking
 * is built as an explicit right-aligned additive band (row r sees keys up to
 * {@code r + max(seqK - seqQ, 0)}) rather than SDPA's own {@code causal} attribute, whose
 * reference semantics align row i with key i and so only match the contract when seqQ == seqK --
 * the cross-length causal case below is the one that proves the explicit band.
 *
 * <p>Admitted cases pin every segment to OpenVINO, assert the attention op itself compiled there
 * (no {@code "wasCompiled":false} audit entry) and compare to the eager native result by the one
 * contraction rule: SDPA's two contractions and its softmax sum keep OpenVINO's own order, not
 * FlashAttentionHelper's, so the result is held to {@link MatmulContractionBound#attentionBound}
 * over the operands the lane was fed (with the lane's declared share of {@code exp}), never to a
 * private epsilon.
 *
 * <p>The softmax {@code Exp} inside an admitted attention is the opset's own {@code ov::op::v0::Exp}, a JIT
 * polynomial emitter that is always on the lane's vendor op list; no ULP bound is declared yet for the plugin's
 * exponential ({@code MatmulContractionBound.vendorExpUlp} is 0 until one is). The bound the cases are held to therefore carries no vendor-exp share: a case whose softmax error
 * exceeds it fails, and the measurement ({@code OpenVinoTranscendentalUlpMeasurementTest}) that drives declaring a
 * bound is the remedy, never a private epsilon here.
 *
 * <p>ADR-0184: OpenVINO is a delegation lane, so attention is the one central composition of
 * whole tensors translated onto the opset's ops (admitDispatch), and SDPA is a lowering fusion
 * rule over that composition ({@code applyOpenVinoFusionRules}), not a second admission. The
 * admitted cases below are exactly the contracts the rule fuses (plain or causal, FLOAT32, BSHD,
 * no bias, no window): each asserts the rule fired for the op, through the {@code COMPILE}
 * diagnostics event it records, and that the fused result matches the native op.
 *
 * <p>A contract outside the rule (sliding window) keeps its composition: it either builds on
 * OpenVINO from the lane's own primitives (within the same attention bound, the fused op never emitted for it)
 * or is declined with the central reason and runs native. A DOUBLE attention is always declined
 * (the plugin has no exact f64 op): the pin either fails closed for the whole segment or the
 * attention slot is native-handled, and the result equals the eager native result bit for bit.
 *
 * <p>Run (CPU, nd4j-native):
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=OpenVinoAttentionParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/openvino-attention-parity.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("OpenVINO SDPA attention parity")
public class OpenVinoAttentionParityTest {

    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 5;
    private static final String OPENVINO = "OpenVINO";
    // The COMPILE diagnostics event OpenVinoKernelExprLane.cpp's applyOpenVinoFusionRules records when the
    // SDPA rule states an attention composition as the fused op: "... vendor fusion rule SDPA stated the
    // attention composition of <op> as ov::op::v13::ScaledDotProductAttention".
    private static final String SDPA_FUSION_EVENT_PREFIX = "vendor fusion rule SDPA stated the attention composition of ";
    private static final String SDPA_FUSION_EVENT_SUFFIX = " as ov::op::v13::ScaledDotProductAttention";

    private DataType savedDefaultType;
    private DataType savedDefaultFloatType;
    private DspDiagnostics.Scope diagnosticsScope;

    private static boolean isNativeBackend() {
        return Nd4j.getBackend().getClass().getName().toLowerCase().contains("native")
                || Nd4j.getBackend().getClass().getName().toLowerCase().contains("cpu");
    }

    @BeforeEach
    void setUp() {
        assumeTrue(isNativeBackend(), "OpenVINO tests require the CPU/native backend");
        // assertSdpaFusionFired reads the SDPA rule's COMPILE event from the ring. A system property would be read
        // only by the JVM's first DspDiagnostics.initialize(), so an earlier test's initialize left the ring empty;
        // the scope adds COMPILE to whatever mask is active and restores the operator's mask and level on close
        // (INC-c5fa1c56be30). The ring records at every level.
        diagnosticsScope = DspDiagnostics.scope(DspDiagnostics.COMPILE);
        savedDefaultType = Nd4j.dataType();
        savedDefaultFloatType = Nd4j.defaultFloatingPointType();
    }

    @AfterEach
    void tearDown() {
        if (diagnosticsScope != null) {
            diagnosticsScope.close();
            diagnosticsScope = null;
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
        if (savedDefaultType != null && savedDefaultFloatType != null) {
            Nd4j.setDefaultDataTypes(savedDefaultType, savedDefaultFloatType);
        }
    }

    // ── helpers (OpenVinoIntegerBoolReductionParityTest's established pattern) ──────────────

    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        // Restores the caller's mode: this helper's temporary SLOT_BY_SLOT override of the shared
        // SameDiff must not leak into the later DSP run on the same instance.
        GraphExecutionMode savedMode = sd.getGraphExecutionMode();
        boolean savedDsp = InferenceSession.isDynamicShapePlanEnabled();
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            Map<String, INDArray> result = new LinkedHashMap<>();
            for (Map.Entry<String, INDArray> e : sd.output(inputs, outputs).entrySet())
                result.put(e.getKey(), e.getValue().dup());
            return result;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(savedDsp);
            sd.setGraphExecutionMode(savedMode);
        }
    }

    private static Map<String, INDArray> firstDspRun(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
        return sd.output(inputs, outputs);
    }

    /** Pins every compiled segment to OpenVINO and runs WARMUP_ITERS + FROZEN_ITERS times. */
    private Map<String, INDArray> runDspAdmitted(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        Map<String, INDArray> result = firstDspRun(sd, inputs, outputs);
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "no DSP segment was compiled");
        handle.setBackendPriority(OPENVINO);
        assertTrue(handle.availableBackends().contains(OPENVINO),
                "OpenVINO lane unavailable: " + handle.availableBackends());
        // The diagnostics ring holds the events of the island builds below and nothing older.
        Nd4j.getNativeOps().dspDiagClear();
        for (int i = 0; i < handle.numSegments(); i++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
            handle.invalidateSegmentCache(i);
        }
        for (int i = 1; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return result;
    }

    /** The COMPILE diagnostics events of the island builds since the last {@code dspDiagClear}, as JSON. */
    private static String diagnosticsEvents(DspHandle handle) {
        String json = handle.nativeJsonReport();
        assertNotNull(json, "the native diagnostics report is null");
        return json;
    }

    /**
     * The SDPA fusion rule stated {@code opName}'s attention composition as the fused op:
     * applyOpenVinoFusionRules records one COMPILE event per island build it fires in. The rule is
     * a lowering rule over the central composition, so it fires only on an island OpenVINO built.
     */
    private static void assertSdpaFusionFired(String testName, DspHandle handle, String opName) {
        String events = diagnosticsEvents(handle);
        assertTrue(events.contains(SDPA_FUSION_EVENT_PREFIX + opName + SDPA_FUSION_EVENT_SUFFIX),
                testName + ": the SDPA fusion rule did not fire for '" + opName + "'. Diagnostics: " + events);
    }

    /** The fused op was never emitted for {@code opName}: its composition is what ran, or native did. */
    private static void assertSdpaFusionDidNotFire(String testName, DspHandle handle, String opName) {
        String events = diagnosticsEvents(handle);
        assertFalse(events.contains(SDPA_FUSION_EVENT_PREFIX + opName + SDPA_FUSION_EVENT_SUFFIX),
                testName + ": the SDPA fusion rule fired outside its contract for '" + opName + "'. Diagnostics: " + events);
    }

    /**
     * Whether {@code opName}'s audit entry says OpenVINO compiled it, null when no segment audited it (a
     * pin the whole segment refused). An uncompiled entry must be native-handled and say why.
     */
    private static Boolean auditedCompiled(String testName, DspHandle handle, String opName) {
        Boolean compiled = null;
        for (int i = 0; i < handle.numSegments(); i++) {
            String json = handle.segmentCompilationAudit(i);
            if (json == null || json.isEmpty()) continue;
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            for (JsonElement entry : audit.getAsJsonArray("operations")) {
                JsonObject op = entry.getAsJsonObject();
                if (!opName.equals(op.get("opName").getAsString())) continue;
                boolean wasCompiled = op.get("wasCompiled").getAsBoolean();
                if (!wasCompiled) {
                    assertTrue(op.get("isNativeHandled").getAsBoolean(),
                            testName + ": an uncompiled attention is not native-handled: " + json);
                    assertTrue(op.has("reason") && !op.get("reason").getAsString().isEmpty(),
                            testName + ": a native attention states no reason: " + json);
                }
                compiled = wasCompiled;
            }
        }
        return compiled;
    }

    /**
     * A declined attention op must never compile on OpenVINO. Either the pin fails closed for a
     * segment that holds no island, or the attention slot's audit entry is native-handled -- a
     * native range or an unadmitted slot, its reason the central admission's, which must name
     * {@code reasonFragment}.
     */
    private Map<String, INDArray> runDspDeclined(String testName, String reasonFragment, SameDiff sd,
                                                  Map<String, INDArray> inputs, String opName, String... outputs) {
        Map<String, INDArray> result = firstDspRun(sd, inputs, outputs);
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, testName + ": no DSP segment was compiled");
        handle.setBackendPriority(OPENVINO);
        assertTrue(handle.availableBackends().contains(OPENVINO),
                testName + ": OpenVINO lane unavailable: " + handle.availableBackends());
        boolean pinRefused = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
                handle.invalidateSegmentCache(i);
            } catch (IllegalStateException declined) {
                String message = String.valueOf(declined.getMessage());
                assertTrue(message.contains("does not admit the segment"),
                        testName + ": wrong pin refusal: " + message);
                assertFalse(message.contains("not worth compiling"),
                        testName + ": a pinned segment declined on profitability: " + message);
                pinRefused = true;
            }
        }
        for (int i = 1; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        boolean attentionAudited = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            String json = handle.segmentCompilationAudit(i);
            if (json == null || json.isEmpty()) continue;
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            for (JsonElement entry : audit.getAsJsonArray("operations")) {
                JsonObject op = entry.getAsJsonObject();
                if (!opName.equals(op.get("opName").getAsString())) continue;
                attentionAudited = true;
                assertFalse(op.get("wasCompiled").getAsBoolean(),
                        testName + ": a declined attention compiled on OpenVINO: " + json);
                if (pinRefused) continue;
                assertTrue(op.get("isNativeHandled").getAsBoolean(),
                        testName + ": declined attention is not native-handled: " + json);
                String reason = op.has("reason") ? op.get("reason").getAsString() : "";
                assertTrue(reason.contains(reasonFragment),
                        testName + ": native attention carries the wrong reason: " + reason);
            }
        }
        assertTrue(pinRefused || attentionAudited,
                testName + ": the declined attention has neither a pin refusal nor an audit entry");
        return result;
    }

    private void assertRanInOpenVino(String testName, DspHandle handle, String opName) {
        assertTrue(handle.numSegments() > 0, testName + ": no DSP segment was compiled");
        boolean compiledAttention = false;
        StringBuilder combinedAudit = new StringBuilder();
        for (int i = 0; i < handle.numSegments(); i++) {
            String json = handle.segmentCompilationAudit(i);
            if (json == null || json.isEmpty()) continue;
            combinedAudit.append(json).append('\n');
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            for (JsonElement entry : audit.getAsJsonArray("operations")) {
                JsonObject op = entry.getAsJsonObject();
                if (!opName.equals(op.get("opName").getAsString())) continue;
                assertTrue(handle.segmentCompiledBackend(i).contains(OPENVINO),
                        testName + ": OpenVINO must own the attention segment, got "
                                + handle.segmentCompiledBackend(i));
                assertTrue(op.get("wasCompiled").getAsBoolean(),
                        testName + ": the admitted attention did not lower to OpenVINO SDPA: " + json);
                compiledAttention = true;
            }
        }
        String audit = combinedAudit.toString();
        assertFalse(audit.isEmpty(), testName + ": no compilation audit was recorded for any segment");
        assertTrue(compiledAttention, testName + ": no audit entry for " + opName + ": " + audit);
        assertFalse(audit.contains("\"wasCompiled\":false"),
                testName + ": every op of this graph is inside the admitted contract, so a native "
                        + "fallback means the lowering became over-conservative. Audit: " + audit);
    }

    /**
     * An admitted attention output against native's. Attention is two contractions around a softmax, and the
     * vendor SDPA keeps its own K order and its own sum order, so the one special case applies: the central
     * attention bound over the operands the lane was fed ({@link MatmulContractionBound#attentionBound}; scale 0
     * is 1 / sqrt(headDim)), with this lane's declared share of {@code exp} ({@link
     * MatmulContractionBound#vendorExpUlp}). Q, K and V are BSHD; the bound takes them head-major.
     */
    private static void assertWithinAttentionBound(String testName, String row, Map<String, INDArray> inputs,
                                                   double scale, Map<String, INDArray> expected,
                                                   Map<String, INDArray> actual) {
        final INDArray q = inputs.get("q");
        final double applied = scale > 0.0 ? scale : 1.0 / Math.sqrt(q.size(3));
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            assertEquals(exp.dataType(), act.dataType(), testName + ": dtype of '" + key + "'");
            assertTrue(exp.equalShapes(act), String.format("%s output '%s': shape mismatch -- expected %s got %s",
                    testName, key, Arrays.toString(exp.shape()), Arrays.toString(act.shape())));
            INDArray bound = MatmulContractionBound.attentionBound(headMajor(q), headMajor(inputs.get("k")),
                    headMajor(inputs.get("v")), null, applied, MatmulContractionBound.unitRoundoff(q.dataType()),
                    MatmulContractionBound.vendorExpUlp(LaneUnderTest.OPENVINO, row, q.dataType()))
                    .permute(0, 2, 1, 3).dup('c');
            MatmulContractionBound.assertWithin(testName + " output '" + key + "'", exp, act, bound);
        }
    }

    /** {@code [B, S, H, D]} as {@code [B, H, S, D]} in DOUBLE, the layout of {@link MatmulContractionBound#attentionBound}. */
    private static INDArray headMajor(INDArray bshd) {
        return bshd.castTo(DataType.DOUBLE).permute(0, 2, 1, 3).dup('c');
    }

    /** Raw-bit equality: a declined op runs natively in both runs. */
    private static void assertExact(String testName, Map<String, INDArray> expected, Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            assertTrue(exp.equalShapes(act), testName + ": shape mismatch for '" + key + "'");
            INDArray expFlat = exp.dup().reshape(-1);
            INDArray actFlat = act.dup().reshape(-1);
            for (long j = 0; j < expFlat.length(); j++) {
                long expBits = Double.doubleToRawLongBits(expFlat.getDouble(j));
                long actBits = Double.doubleToRawLongBits(actFlat.getDouble(j));
                if (expBits != actBits) {
                    fail(String.format("%s output '%s' element %d: expected=%.20g actual=%.20g (raw bits differ)",
                            testName, key, j, expFlat.getDouble(j), actFlat.getDouble(j)));
                }
            }
        }
    }

    /** Deterministic values in [-1, 1), so every attention output is a bounded convex combination. */
    private static INDArray uniform(long seed, DataType type, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        double[] values = new double[(int) n];
        Random random = new Random(seed);
        for (int i = 0; i < values.length; i++) values[i] = random.nextDouble() * 2.0 - 1.0;
        try (INDArray wide = Nd4j.createFromArray(values)) {
            INDArray cast = wide.castTo(type);
            try {
                return cast.reshape(shape).dup();
            } finally {
                if (cast != wide) cast.close();
            }
        }
    }

    private static Map<String, INDArray> feed(DataType type, long[] qShape, long[] kvShape) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("q", uniform(11L, type, qShape));
        inputs.put("k", uniform(23L, type, kvShape));
        inputs.put("v", uniform(37L, type, kvShape));
        return inputs;
    }

    private void runAdmittedFlash(String testName, long[] qShape, long[] kvShape, double scale, boolean causal) {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, qShape);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, kvShape);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, kvShape);
        sd.nn().flashAttention("out", q, k, v, scale, causal, (int) qShape[2], (int) kvShape[2]);
        sd.setOutputs("out");

        Map<String, INDArray> inputs = feed(DataType.FLOAT, qShape, kvShape);
        Map<String, INDArray> expected = runEager(sd, inputs, "out");
        Map<String, INDArray> actual = runDspAdmitted(sd, inputs, "out");
        assertWithinAttentionBound(testName, "flash_attention", inputs, scale, expected, actual);
        assertRanInOpenVino(testName, sd.dsp(), "flash_attention");
        assertSdpaFusionFired(testName, sd.dsp(), "flash_attention");
    }

    // ── admitted: the AttentionContract subset OpenVINO SDPA realizes ───────────────────────────

    /** Causal self-attention, seqQ == seqK, default scale (tArg 0 => 1/sqrt(headDim)). */
    @Test
    void testCausalSelfAttentionDefaultScaleAdmitted() {
        runAdmittedFlash("testCausalSelfAttentionDefaultScaleAdmitted",
                new long[]{2, 6, 2, 8}, new long[]{2, 6, 2, 8}, 0.0, true);
    }

    /** Non-causal attention with an explicit scale: the mask is the scalar-zero no-op input. */
    @Test
    void testNonCausalExplicitScaleAdmitted() {
        runAdmittedFlash("testNonCausalExplicitScaleAdmitted",
                new long[]{1, 5, 2, 8}, new long[]{1, 5, 2, 8}, 0.3, false);
    }

    /**
     * Causal cross-length attention (seqQ = 3 query rows over seqK = 7 keys, the decode/prefill
     * shape): the explicit right-aligned band row r sees keys [0, r + 4]. SDPA's own causal
     * attribute would align row r with key r and mask the trailing keys -- this case is the one
     * that tells the two apart.
     */
    @Test
    void testCausalCrossLengthExplicitBandMaskAdmitted() {
        runAdmittedFlash("testCausalCrossLengthExplicitBandMaskAdmitted",
                new long[]{1, 3, 2, 8}, new long[]{1, 7, 2, 8}, 0.0, true);
    }

    /** Non-causal cross-length attention: every key visible to every row. */
    @Test
    void testNonCausalCrossLengthAdmitted() {
        runAdmittedFlash("testNonCausalCrossLengthAdmitted",
                new long[]{1, 4, 2, 8}, new long[]{1, 6, 2, 8}, 0.25, false);
    }

    /**
     * Grouped-query attention: 4 query heads over 2 KV heads (group 2), causal. The lowering
     * reshapes Q to [B, kvH, group, L, D] and K/V to [B, kvH, 1, S, D], so query head h reads
     * KV head h / group -- AttentionContract's mapping and FlashAttentionHelper's.
     */
    @Test
    void testGroupedQueryAttentionCausalAdmitted() {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        long[] qShape = {1, 5, 4, 8};
        long[] kvShape = {1, 5, 2, 8};
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, qShape);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, kvShape);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, kvShape);
        sd.nn().groupedQueryAttention("out", q, k, v, 0.0, true, 4, 2);
        sd.setOutputs("out");

        Map<String, INDArray> inputs = feed(DataType.FLOAT, qShape, kvShape);
        Map<String, INDArray> expected = runEager(sd, inputs, "out");
        Map<String, INDArray> actual = runDspAdmitted(sd, inputs, "out");
        assertWithinAttentionBound("testGroupedQueryAttentionCausalAdmitted", "grouped_query_attention", inputs, 0.0,
                expected, actual);
        assertRanInOpenVino("testGroupedQueryAttentionCausalAdmitted", sd.dsp(), "grouped_query_attention");
        assertSdpaFusionFired("testGroupedQueryAttentionCausalAdmitted", sd.dsp(), "grouped_query_attention");
    }

    /** GQA with a single KV head (multi-query attention, group = qHeads), non-causal, explicit scale. */
    @Test
    void testMultiQueryAttentionNonCausalAdmitted() {
        runAdmittedFlash("testMultiQueryAttentionNonCausalAdmitted",
                new long[]{2, 4, 4, 8}, new long[]{2, 4, 1, 8}, 0.2, false);
    }

    // ── outside the SDPA fusion rule: the composition, or native ────────────────────────────────

    /** Pins every compiled segment to OpenVINO, tolerating a segment the lane's admission declines, and runs. */
    private Map<String, INDArray> runDspPinnedAny(String testName, SameDiff sd, Map<String, INDArray> inputs,
                                                  String... outputs) {
        Map<String, INDArray> result = firstDspRun(sd, inputs, outputs);
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, testName + ": no DSP segment was compiled");
        handle.setBackendPriority(OPENVINO);
        assertTrue(handle.availableBackends().contains(OPENVINO),
                testName + ": OpenVINO lane unavailable: " + handle.availableBackends());
        Nd4j.getNativeOps().dspDiagClear();
        for (int i = 0; i < handle.numSegments(); i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
                handle.invalidateSegmentCache(i);
            } catch (IllegalStateException declined) {
                String message = String.valueOf(declined.getMessage());
                assertTrue(message.contains("does not admit the segment"), testName + ": wrong pin refusal: " + message);
                assertFalse(message.contains("not worth compiling"),
                        testName + ": a pinned segment declined on profitability: " + message);
            }
        }
        for (int i = 1; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return result;
    }

    /**
     * sliding_window_attention carries window = iArg 0, which the fused SDPA op does not take, so the
     * SDPA rule leaves it alone and the op keeps its central composition (the key-exclusion band is
     * part of that composition). Either OpenVINO builds the composition from the lane's own
     * primitives and the result is the native op's within the attention bound, or the central
     * admission declines it with a reason and the op runs native, bit for bit. The fused op is
     * never emitted for it.
     */
    @Test
    void testSlidingWindowKeepsItsCompositionAndMatchesNative() {
        final String name = "testSlidingWindowKeepsItsCompositionAndMatchesNative";
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        long[] shape = {1, 6, 2, 8};
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, shape);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, shape);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, shape);
        sd.nn().slidingWindowAttention("out", q, k, v, 2, 2, 2, 0.0);
        sd.setOutputs("out");

        Map<String, INDArray> inputs = feed(DataType.FLOAT, shape, shape);
        Map<String, INDArray> expected = runEager(sd, inputs, "out");
        Map<String, INDArray> actual = runDspPinnedAny(name, sd, inputs, "out");
        DspHandle handle = sd.dsp();
        Boolean compiled = auditedCompiled(name, handle, "sliding_window_attention");
        if (Boolean.TRUE.equals(compiled)) {
            assertWithinAttentionBound(name, "sliding_window_attention", inputs, 0.0, expected, actual);
        }
        else assertExact(name, expected, actual);
        assertSdpaFusionDidNotFire(name, handle, "sliding_window_attention");
    }

    /**
     * DOUBLE flash_attention: the plugin computes f64 in f32 and has no exact f64 op, so the lane
     * declines every node computed in DOUBLE ("OpenVINO's CPU plugin has no exact op for a node
     * computed in DOUBLE") and the op runs natively -- with the native result, exactly. The lane
     * supplies no native kernel inside the island to compute it.
     */
    @Test
    void testDoubleFlashAttentionDeclinedRunsNative() {
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        long[] shape = {1, 4, 2, 8};
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.DOUBLE, shape);
        SDVariable k = sd.placeHolder("k", DataType.DOUBLE, shape);
        SDVariable v = sd.placeHolder("v", DataType.DOUBLE, shape);
        sd.nn().flashAttention("out", q, k, v, 0.0, true, 2, 2);
        sd.setOutputs("out");

        Map<String, INDArray> inputs = feed(DataType.DOUBLE, shape, shape);
        Map<String, INDArray> expected = runEager(sd, inputs, "out");
        assertEquals(DataType.DOUBLE, expected.get("out").dataType());
        Map<String, INDArray> actual = runDspDeclined("testDoubleFlashAttentionDeclinedRunsNative",
                "DOUBLE", sd, inputs, "flash_attention", "out");
        assertExact("testDoubleFlashAttentionDeclinedRunsNative", expected, actual);
    }
}
