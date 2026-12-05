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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.tests.extensions.DiagnosticsProperties;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNormBp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Floating {@code reduce_sum} on the OpenVINO lane folds in native CPU's own association, bit for
 * bit. The CPU plugin's {@code ReduceSum} adds in an order of its own, which rounds differently, so
 * the lane lowers a floating SUM through {@code CumSum} instead (the lane table's
 * {@code foldsInNativeOrder(SUM)}): SUM's identity +0 in front, the plugin's forward
 * {@code CumSum} (a sequential add in the element type), and the last position. A whole-array sum
 * folds the same contiguous {@code threadRange} chunks native's threaded reduction uses and merges
 * them left to right ({@code nativeCpuReduceOrder}). HALF and BFLOAT16 fold in FLOAT32, native's
 * InterType for them, and narrow once at the end.
 *
 * <p>Run (CPU, nd4j-native):
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=OpenVinoFloatSumNativeOrderParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/openvino-float-sum.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("OpenVINO floating REDUCE_SUM native-order parity")
public class OpenVinoFloatSumNativeOrderParityTest {

    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 5;
    private static final String OPENVINO = "OpenVINO";

    private DataType savedDefaultType;
    private DataType savedDefaultFloatType;
    private DiagnosticsProperties diagnosticsProperties;

    private static boolean isNativeBackend() {
        String name = Nd4j.getBackend().getClass().getName().toLowerCase();
        return name.contains("native") || name.contains("cpu");
    }

    @BeforeEach
    void setUp() {
        assumeTrue(isNativeBackend(), "OpenVINO tests require the CPU/native backend");
        // Defaults only; tearDown clears only what this set, so an operator's value survives (INC-c5fa1c56be30).
        diagnosticsProperties = DiagnosticsProperties.defaults()
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS, "ALL")
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, "summary");
        savedDefaultType = Nd4j.dataType();
        savedDefaultFloatType = Nd4j.defaultFloatingPointType();
    }

    @AfterEach
    void tearDown() {
        if (diagnosticsProperties != null) {
            diagnosticsProperties.close();
            diagnosticsProperties = null;
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
        if (savedDefaultType != null && savedDefaultFloatType != null) {
            Nd4j.setDefaultDataTypes(savedDefaultType, savedDefaultFloatType);
        }
    }

    // ── helpers (OpenVinoIntegerBoolReductionParityTest's pattern) ───────────────────────────

    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        GraphExecutionMode savedMode = sd.getGraphExecutionMode();
        boolean savedDsp = InferenceSession.isDynamicShapePlanEnabled();
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputs);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(savedDsp);
            sd.setGraphExecutionMode(savedMode);
        }
    }

    /**
     * The refusal the last {@link #runDsp} pin was answered with: a segment that holds nothing the lane takes holds
     * no island, so its pin is refused ("does not admit the segment", never a profitability refusal) and the segment
     * keeps running wherever else it is admitted. {@code null} when every segment was pinned.
     */
    private String pinRefusal;

    /**
     * Pins every compiled segment to OpenVINO and runs WARMUP_ITERS + FROZEN_ITERS times. A segment the lane
     * declines whole is refused its pin; the refusal is recorded in {@link #pinRefusal}, never swallowed, and the
     * segment runs natively for the rest of the run.
     */
    private Map<String, INDArray> runDsp(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        pinRefusal = null;
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
        Map<String, INDArray> result = sd.output(inputs, outputs);
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "no DSP segment was compiled");
        handle.setBackendPriority(OPENVINO);
        assertTrue(handle.availableBackends().contains(OPENVINO),
                "OpenVINO lane unavailable: " + handle.availableBackends());
        for (int i = 0; i < handle.numSegments(); i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
                handle.invalidateSegmentCache(i);
            } catch (IllegalStateException declined) {
                String message = String.valueOf(declined.getMessage());
                assertTrue(message.contains("does not admit the segment"), "wrong pin refusal: " + message);
                assertFalse(message.contains("not worth compiling"),
                        "a pinned segment declined on profitability, not on what the opset lacks: " + message);
                if (pinRefusal == null) pinRefusal = message;
            }
        }
        for (int i = 1; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return result;
    }

    /** Raw-bit comparison; getDouble widens FLOAT32/HALF/BFLOAT16 losslessly. */
    private void assertOutputsExactFloating(String testName, Map<String, INDArray> expected,
                                             Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            assertEquals(exp.dataType(), act.dataType(), testName + " output '" + key + "': dtype");
            assertTrue(exp.equalShapes(act), String.format("%s output '%s': shape mismatch -- expected %s got %s",
                    testName, key, Arrays.toString(exp.shape()), Arrays.toString(act.shape())));
            INDArray expFlat = exp.dup().reshape(-1);
            INDArray actFlat = act.dup().reshape(-1);
            long n = expFlat.length();
            for (long j = 0; j < n; j++) {
                long expBits = Double.doubleToRawLongBits(expFlat.getDouble(j));
                long actBits = Double.doubleToRawLongBits(actFlat.getDouble(j));
                if (expBits != actBits) {
                    fail(String.format("%s output '%s' element %d: expected=%.20g actual=%.20g (raw bits differ)",
                            testName, key, j, expFlat.getDouble(j), actFlat.getDouble(j)));
                }
            }
        }
    }

    /** Each named operation was compiled into an island OpenVINO owns, none of it run natively. */
    private void assertCompiledInOpenVino(String testName, DspHandle handle, String... names) {
        for (String name : names) {
            boolean found = false;
            for (int i = 0; i < handle.numSegments(); i++) {
                String json = handle.segmentCompilationAudit(i);
                if (json == null || json.isEmpty()) continue;
                JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
                for (JsonElement entry : audit.getAsJsonArray("operations")) {
                    JsonObject op = entry.getAsJsonObject();
                    if (!name.equals(op.get("opName").getAsString())) continue;
                    assertTrue(handle.segmentCompiledBackend(i).contains(OPENVINO), testName + ": wrong owner: " + json);
                    assertTrue(op.get("wasCompiled").getAsBoolean(), testName + ": " + name + " was not compiled: " + json);
                    assertFalse(op.get("isNativeHandled").getAsBoolean(), testName + ": " + name + " ran natively: " + json);
                    found = true;
                }
            }
            assertTrue(found, testName + ": missing compilation audit for " + name);
        }
    }

    /**
     * Each named operation was declined by the lane (ADR-0184): the opset has no exact op for it, so it never compiles
     * into an OpenVINO graph and never runs as a native region of an island (the lane carries none). Either the
     * segment that holds nothing the lane takes was refused the pin ({@link #pinRefusal}), or the op's audit entry in
     * an OpenVINO-owned segment reports it handled natively outside every island
     * ({@code wasCompiled=false}, {@code isNativeHandled=true}) with the lane's stated reason. The caller asserts the
     * value, computed by the native op, is bit-exact with eager.
     */
    private void assertDeclinedByOpenVino(String testName, DspHandle handle, String... names) {
        for (String name : names) {
            boolean audited = false;
            for (int i = 0; i < handle.numSegments(); i++) {
                if (!handle.segmentCompiledBackend(i).contains(OPENVINO)) continue;
                String json = handle.segmentCompilationAudit(i);
                if (json == null || json.isEmpty()) continue;
                JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
                for (JsonElement entry : audit.getAsJsonArray("operations")) {
                    JsonObject op = entry.getAsJsonObject();
                    if (!name.equals(op.get("opName").getAsString())) continue;
                    audited = true;
                    assertFalse(op.get("wasCompiled").getAsBoolean(),
                            testName + ": the opset has no exact op for " + name + ", yet it compiled: " + json);
                    assertTrue(op.get("isNativeHandled").getAsBoolean(),
                            testName + ": the declined " + name + " does not run natively: " + json);
                    String reason = op.has("reason") ? op.get("reason").getAsString() : "";
                    assertFalse(reason.isEmpty(), testName + ": the declined " + name + " states no reason: " + json);
                    assertFalse(reason.contains("native slot region"),
                            testName + ": " + name + " is a native region of an island, which the lane carries none of: "
                                    + json);
                }
            }
            assertTrue(audited || pinRefusal != null,
                    testName + ": the declined " + name + " has neither a pin refusal nor an audit entry");
        }
    }

    /**
     * Values spread over ~12 binary orders of magnitude with mixed signs: any fold order other than
     * native's rounds at least one partial differently, so a reordered sum fails the raw-bit check.
     */
    private static INDArray spread(DataType type, long seed, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        double[] values = new double[(int) n];
        Random random = new Random(seed);
        for (int i = 0; i < values.length; i++) {
            double magnitude = Math.scalb(1.0 + random.nextDouble(), random.nextInt(12) - 6);
            values[i] = random.nextBoolean() ? magnitude : -magnitude;
        }
        try (INDArray wide = Nd4j.createFromArray(values)) {
            INDArray cast = wide.castTo(type);
            try {
                return cast.reshape(shape).dup();
            } finally {
                if (cast != wide) cast.close();
            }
        }
    }

    private void checkSum(String testName, INDArray x, boolean keepDims, long... dims) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("x", x.dataType(), x.shape());
        SDVariable sum = new Sum(sd, in, keepDims, dims).outputVariable();
        sum.rename("s");
        sd.setOutputs("s");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", x);
        Map<String, INDArray> expected = runEager(sd, inputs, "s");
        Map<String, INDArray> actual = runDsp(sd, inputs, "s");
        assertOutputsExactFloating(testName, expected, actual);
        assertCompiledInOpenVino(testName, sd.dsp(), "reduce_sum");
    }

    // ── cases ───────────────────────────────────────────────────────────────────────────────

    /** One sequential accumulator per output (a partial axis), long enough rows to reorder visibly. */
    @Test
    void testFloatPartialAxisSum() {
        checkSum("testFloatPartialAxisSum", spread(DataType.FLOAT, 11L, 64, 4097), false, 1);
    }

    /** Reduced axes {0, 2} visited in their C order, kept as size 1. */
    @Test
    void testFloatMultiAxisKeepDimsSum() {
        checkSum("testFloatMultiAxisKeepDimsSum", spread(DataType.FLOAT, 12L, 6, 5, 9), true, 0, 2);
    }

    /**
     * 2^20 elements over every axis: native threads the fold into contiguous threadRange chunks
     * (nativeCpuReduceOrder) and merges them left to right; the lane folds the same chunks.
     */
    @Test
    void testFloatWholeArrayChunkedSum() {
        checkSum("testFloatWholeArrayChunkedSum", spread(DataType.FLOAT, 13L, 1 << 20), false, 0);
    }

    /** HALF folds in FLOAT32 (native's InterType) and narrows once, partial axis and whole array. */
    @Test
    void testHalfSum() {
        checkSum("testHalfSum partial", spread(DataType.HALF, 14L, 32, 3001), false, 1);
        checkSum("testHalfSum whole", spread(DataType.HALF, 15L, 1 << 19), false, 0);
    }

    /** BFLOAT16, as HALF. */
    @Test
    void testBfloat16Sum() {
        checkSum("testBfloat16Sum partial", spread(DataType.BFLOAT16, 16L, 32, 3001), false, 1);
        checkSum("testBfloat16Sum whole", spread(DataType.BFLOAT16, 17L, 1 << 19), false, 0);
    }

    /**
     * Native starts every partial from +0 (foldStart; reduce_same's startingValue), so a row of -0.0
     * sums to +0.0, where a fold starting at x0 would give -0.0. The widths are exact multiples of
     * every power-of-two lane count up to them, so no padding is involved: the lane's own leading +0
     * element is the only thing that turns the sum positive. A whole-array fold covers the
     * threadRange chunk partials, and HALF / BFLOAT16 cover the widened fold.
     */
    @Test
    void testNegativeZeroRowSumsToPositiveZero() {
        checkSum("testNegativeZeroRowSumsToPositiveZero w16",
                Nd4j.valueArrayOf(new long[]{4, 16}, -0.0f, DataType.FLOAT), false, 1);
        checkSum("testNegativeZeroRowSumsToPositiveZero w4096",
                Nd4j.valueArrayOf(new long[]{4, 4096}, -0.0f, DataType.FLOAT), false, 1);
        checkSum("testNegativeZeroRowSumsToPositiveZero whole",
                Nd4j.valueArrayOf(new long[]{1 << 20}, -0.0f, DataType.FLOAT), false, 0);
        checkSum("testNegativeZeroRowSumsToPositiveZero half",
                Nd4j.valueArrayOf(new long[]{4, 256}, -0.0f, DataType.FLOAT).castTo(DataType.HALF), false, 1);
        checkSum("testNegativeZeroRowSumsToPositiveZero bf16",
                Nd4j.valueArrayOf(new long[]{4, 256}, -0.0f, DataType.FLOAT).castTo(DataType.BFLOAT16), false, 1);
    }

    /**
     * layer_norm has a native row kernel, so its mean sum folds in the row-block tree
     * (nativeCpuNormOrder -> nativeOrderOf): each lane partial starts from +0 and the partials merge
     * by halving. Width 256 is an exact multiple of the lane count, so no lane is padded.
     * - On an all -0.0 row, native's mean is +0 and x - mean = -0. Without a bias the output stays -0.
     *   A lane seeded with x0 instead would give mean -0 and output +0, which the raw-bit check catches.
     * - The spread rows check the tree association itself.
     */
    @Test
    void testLayerNormRowTreeNegativeZeroAndSpread() {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            INDArray x = spread(type, 18L, 4, 256);
            INDArray negativeZero = Nd4j.valueArrayOf(new long[]{256}, -0.0f, DataType.FLOAT).castTo(type);
            x.putRow(0, negativeZero);
            x.putRow(2, negativeZero);
            SameDiff sd = SameDiff.create();
            SDVariable in = sd.placeHolder("x", type, 4, 256);
            SDVariable gain = sd.constant("gain", Nd4j.ones(type, 256));
            SDVariable out = sd.nn().layerNorm(in, gain, true, 1);
            out.rename("y");
            sd.setOutputs("y");
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", x);
            String testName = "testLayerNormRowTreeNegativeZeroAndSpread " + type;
            Map<String, INDArray> expected = runEager(sd, inputs, "y");
            Map<String, INDArray> actual = runDsp(sd, inputs, "y");
            assertOutputsExactFloating(testName, expected, actual);
            assertCompiledInOpenVino(testName, sd.dsp(), "layer_norm");
        }
    }

    /** The four floating storage types layer_norm_bp is exercised in. */
    static Stream<DataType> layerNormBpTypes() {
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE);
    }

    /**
     * layer_norm_bp on the OpenVINO lane is DECLINED for every floating type (ADR-0184): the lane carries no native
     * region, so the slot runs native's own kernel outside any island and is never compiled into the plugin program.
     * Its contract is the reason (NormContract.cpp:221-225): the backward's stdev is a MOMENTS pass that
     * accumulates in DOUBLE, and the lane declares no coverage for the coupled MOMENTS fold
     * (TensorLaneTable::monoidTypeRejection), nor for a compute type other than FLOAT32
     * (OpenVinoKernelExprLane.cpp bindTypes). The plan holds the one op, so the segment is refused its pin.
     *
     * The raw-bit comparison pins three things:
     * - the declined op yields native's gradients exactly, including the gain and bias column sums;
     * - native folds those sums in kernelspec::layerNormParamChunks(rows) contiguous chunks
     *   (helpers/cpu/layer_norm.cpp columnFunc);
     * - 130 rows give more than one chunk, with a tail longer than the equal chunks.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("layerNormBpTypes")
    void testLayerNormBpChunkedParamGradients(DataType type) {
        final long rows = 130, width = 48;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, rows, width);
        SDVariable g = sd.placeHolder("gain", type, width);
        SDVariable b = sd.placeHolder("bias", type, width);
        SDVariable dy = sd.placeHolder("dy", type, rows, width);
        SDVariable[] grads = new LayerNormBp(sd, x, g, b, dy, false, 1).outputVariables();
        grads[0].rename("dLdx");
        grads[1].rename("dLdg");
        grads[2].rename("dLdb");
        sd.setOutputs("dLdx", "dLdg", "dLdb");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", spread(type, 21L, rows, width));
        inputs.put("gain", spread(type, 22L, width));
        inputs.put("bias", spread(type, 23L, width));
        inputs.put("dy", spread(type, 24L, rows, width));
        String testName = "testLayerNormBpChunkedParamGradients " + type;
        Map<String, INDArray> expected = runEager(sd, inputs, "dLdx", "dLdg", "dLdb");
        Map<String, INDArray> actual = runDsp(sd, inputs, "dLdx", "dLdg", "dLdb");
        assertOutputsExactFloating(testName, expected, actual);
        assertDeclinedByOpenVino(testName, sd.dsp(), "layer_norm_bp");
    }

    /**
     * fused_layer_norm_bp is the row-kernel sibling of layer_norm_bp: one row per normalized vector, last axis
     * only. Its passes are the shared moment passes plus two SUM passes with no DOUBLE accumulator
     * (NormContract.cpp fusedLayerNormBpProgram), so the compute is the per-dtype accumulator. Same 130x48
     * geometry as testLayerNormBpChunkedParamGradients.
     * - FLOAT / HALF / BFLOAT16: the OpenVINO lane must COMPILE it. A declined audit here is a coverage finding
     *   to report, never a reason to relax the assertion.
     * - DOUBLE: DECLINED, a device limit. The OpenVINO CPU plugin has no f64 arithmetic: its ConvertPrecision
     *   pass maps f64 to f32 unconditionally (openvino src/plugins/intel_cpu/src/transformations/
     *   transformation_pipeline.cpp:511-517), so the lane declines DOUBLE compute and the slot runs native's
     *   f64 kernel outside any island.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("layerNormBpTypes")
    void testFusedLayerNormBpCompiled(DataType type) {
        final long rows = 130, width = 48;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, rows, width);
        SDVariable g = sd.placeHolder("gain", type, width);
        SDVariable b = sd.placeHolder("bias", type, width);
        SDVariable dy = sd.placeHolder("dy", type, rows, width);
        SDVariable[] grads = new FusedLayerNormBp(sd, x, g, dy, b, 1e-5).outputVariables();
        grads[0].rename("dLdx");
        grads[1].rename("dLdg");
        grads[2].rename("dLdb");
        sd.setOutputs("dLdx", "dLdg", "dLdb");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", spread(type, 31L, rows, width));
        inputs.put("gain", spread(type, 32L, width));
        inputs.put("bias", spread(type, 33L, width));
        inputs.put("dy", spread(type, 34L, rows, width));
        String testName = "testFusedLayerNormBpCompiled " + type;
        Map<String, INDArray> expected = runEager(sd, inputs, "dLdx", "dLdg", "dLdb");
        Map<String, INDArray> actual = runDsp(sd, inputs, "dLdx", "dLdg", "dLdb");
        assertOutputsExactFloating(testName, expected, actual);
        if (type == DataType.DOUBLE) {
            // device limit: the CPU plugin computes f64 as f32 (transformation_pipeline.cpp:511-517)
            assertDeclinedByOpenVino(testName, sd.dsp(), "fused_layer_norm_bp");
        } else {
            assertCompiledInOpenVino(testName, sd.dsp(), "fused_layer_norm_bp");
        }
    }

    /** NaN, +Inf, -Inf and +Inf with -Inf rows propagate as native's sequential add does. */
    @Test
    void testNonFiniteRows() {
        float[] data = new float[4 * 8];
        Arrays.fill(data, 1.5f);
        data[3] = Float.NaN;
        data[8 + 2] = Float.POSITIVE_INFINITY;
        data[16 + 5] = Float.NEGATIVE_INFINITY;
        data[24 + 1] = Float.POSITIVE_INFINITY;
        data[24 + 6] = Float.NEGATIVE_INFINITY;
        INDArray x = Nd4j.createFromArray(data).reshape(4, 8);
        checkSum("testNonFiniteRows", x, false, 1);
    }
}
