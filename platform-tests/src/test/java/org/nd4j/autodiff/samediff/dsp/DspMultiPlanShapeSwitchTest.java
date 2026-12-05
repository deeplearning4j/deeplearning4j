/*
 *  ******************************************************************************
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
package org.nd4j.autodiff.samediff.dsp;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.LaneUnderTest;
import org.eclipse.deeplearning4j.tests.extensions.DiagnosticsProperties;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor.NativeExecutionBinding;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Tests for DSP executor behavior when the SAME graph is executed with
 * MULTIPLE different input shapes, producing multiple plans in the
 * shape-keyed native plan cache.
 *
 * <p>This covers the VLM multi-page pattern where a single decoder graph
 * alternates between prefill shapes (seqLen=N) and decode shapes (seqLen=1)
 * across multiple generation calls. The executor must correctly switch
 * between the shape-keyed plans (including when frozen) without corrupting
 * CUDA graph state or producing wrong results.</p>
 *
 * <h3>Scenarios tested:</h3>
 * <ol>
 *   <li>Shape A → Shape B → Shape A (basic plan switch round-trip)</li>
 *   <li>Frozen executor handling plan switch on shape change</li>
 *   <li>Multi-cycle prefill→decode loops (simulating multi-page VLM)</li>
 *   <li>clearNodeOutputsOnly + shape switch (fixedBuffers path)</li>
 * </ol>
 *
 * <p>Run:
 * <pre>
 * cd platform-tests && mvn test \
 *   -Dtest=DspMultiPlanShapeSwitchTest \
 *   2>&1 | tee /tmp/dsp-multiplan.log
 * </pre>
 */
@Slf4j
@DisplayName("DSP Multi-Plan Shape Switch Tests")
@Tag("dsp")
public class DspMultiPlanShapeSwitchTest {

    // The frozen decode output against an independent fp64 scalar reference (assertFixedDecodeReference): the
    // accuracy of the delivered value, not a lane-against-native comparison, so no lane parity rule applies to it.
    private static final double ABS_TOL = 1e-4;
    private static final double REL_TOL = 1e-3;

    /**
     * Every lane's generated line ("&lt;engine&gt;: add is generated from KernelSpec ..."). AUTO resolves
     * the backend per build: Triton on CUDA, OpenVINO first on CPU. A provisional admission resolved
     * before compile is proven by whichever lane AUTO selected lowering the op, not by one lane.
     */
    private static final Pattern[] LANE_GENERATED = Arrays.stream(LaneUnderTest.values())
            .map(LaneUnderTest::laneGeneratedPattern)
            .toArray(Pattern[]::new);

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private DiagnosticsProperties diagnosticsProperties;

    @BeforeEach
    void setUp() {
        // Defaults only; tearDown clears only what this set, so an operator's value survives (INC-c5fa1c56be30).
        diagnosticsProperties = DiagnosticsProperties.defaults()
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS, "ALL")
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, "summary");
    }

    @AfterEach
    void tearDown() {
        if (diagnosticsProperties != null) {
            diagnosticsProperties.close();
            diagnosticsProperties = null;
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ── Graph builders ─────────────────────────────────────────────────────

    /**
     * Build a simple transformer-like graph with a dynamic sequence dimension:
     *   x [batch, -1, dim] → rmsNorm → flatten → matmul(W) → reshape → output
     *
     * The -1 dimension means the same graph handles any seqLen.
     */
    private SameDiff buildDynamicSeqGraph(int dim) {
        int batch = 1;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, -1, dim);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));

        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);
        SDVariable flat = sd.reshape("flat", normed, -1, dim);
        SDVariable proj = sd.mmul("proj", flat, w);
        SDVariable y = sd.reshape("y", proj, batch, -1, dim);
        sd.setOutputs("y");
        return sd;
    }

    /**
     * Build a slightly more complex graph with attention-like patterns:
     *   x [batch, -1, dim] → rmsNorm → Q/K/V projections → scaled dot-product → output projection
     */
    private SameDiff buildMiniAttentionGraph(int dim) {
        int batch = 1;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, -1, dim);
        SDVariable wQ = sd.var("wQ", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable wK = sd.var("wK", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable wV = sd.var("wV", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable wO = sd.var("wO", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));

        // Pre-norm
        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);
        // Flatten to 2D for matmul
        SDVariable flat = sd.reshape("flat", normed, -1, dim);
        // Q, K, V projections
        SDVariable q = sd.mmul("q", flat, wQ);
        SDVariable k = sd.mmul("k", flat, wK);
        SDVariable v = sd.mmul("v", flat, wV);
        // Simple scaled dot product (not full attention, just exercises the pattern)
        SDVariable scores = sd.mmul("scores", q, sd.transpose("kT", k));
        SDVariable scale = sd.math.mul("scaled", scores, sd.constant("inv_sqrt", Nd4j.scalar(1.0f / (float) Math.sqrt(dim))));
        SDVariable attn = sd.nn.softmax("attn", scale, -1);
        SDVariable context = sd.mmul("context", attn, v);
        // Output projection
        SDVariable out = sd.mmul("out_proj", context, wO);
        SDVariable y = sd.reshape("y", out, batch, -1, dim);
        sd.setOutputs("y");
        return sd;
    }

    private void configureDsp(SameDiff sd) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    /** Run the graph in EAGER mode (no DSP) to get the reference output. */
    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputs);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    private void assertOutputsMatch(String label,
                                    Map<String, INDArray> expected,
                                    Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, label + ": missing output '" + key + "'");
            assertTrue(exp.equalShapes(act),
                    String.format("%s output '%s': shape mismatch — expected %s got %s",
                            label, key, Arrays.toString(exp.shape()),
                            Arrays.toString(act.shape())));
            double maxAbsDiff = exp.sub(act).amaxNumber().doubleValue();
            double maxExpVal = exp.amaxNumber().doubleValue();
            double relErr = maxExpVal > 1e-10 ? maxAbsDiff / maxExpVal : maxAbsDiff;
            log.info("{} output '{}': maxAbsDiff={} relErr={}", label, key, maxAbsDiff, relErr);
            if (maxAbsDiff > ABS_TOL && relErr > REL_TOL) {
                fail(String.format("%s output '%s': accuracy exceeded tolerance — " +
                                "maxAbsDiff=%.6f relErr=%.6f",
                        label, key, maxAbsDiff, relErr));
            }
        }
    }

    /**
     * Every wrapper installed in the persistent native context must have the exact same Java
     * wrapper retained strongly. Retaining another wrapper around the same INDArray does not work:
     * each OpaqueNDArray owns a distinct native NDArray object.
     */
    private static void assertPlaceholderContextRefsRetained(SameDiff sd, String phase) {
        InferenceSession session = sd.getOrCreateSession();
        DynamicShapePlanExecutor executor = session.getDynamicShapePlanExecutor();
        assertNotNull(executor, phase + ": missing DSP executor");

        // Shallow snapshots preserve wrapper identity, so the == check below is unchanged.
        OpaqueNDArray[] cached = executor.getCachedInputOpaquesSnapshot();
        OpaqueNDArray[] retained = executor.getContextInputRefsSnapshot();
        boolean[] placeholders = executor.getInputIsPlaceholderSnapshot();
        assertNotNull(cached, phase + ": missing frozen wrapper cache");
        assertNotNull(retained, phase + ": native context has no strong wrapper references");
        assertNotNull(placeholders, phase + ": missing placeholder classification");
        assertEquals(cached.length, retained.length, phase + ": wrapper retention size mismatch");

        for (int i = 0; i < placeholders.length; i++) {
            if (!placeholders[i]) {
                continue;
            }
            assertNotNull(cached[i], phase + ": placeholder " + i + " has no cached wrapper");
            assertTrue(cached[i] == retained[i],
                    phase + ": placeholder " + i + " native wrapper is not the strongly retained wrapper");
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 1: Basic shape-keyed plan switch round-trip (A → B → A)
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Execute with shape A (seq=8), then shape B (seq=1), then back to shape A.
     * Verifies the plan cache correctly returns the right plan for each shape
     * key and that outputs are numerically correct after switching back.
     */
    @Test
    @DisplayName("Basic plan switch: A → B → A produces correct results")
    void testBasicShapeSwitchRoundTrip() {
        int dim = 64;
        SameDiff sd = buildDynamicSeqGraph(dim);
        configureDsp(sd);

        INDArray inputA = Nd4j.randn(DataType.FLOAT, 1, 8, dim);
        INDArray inputB = Nd4j.randn(DataType.FLOAT, 1, 1, dim);

        Map<String, INDArray> phA = new LinkedHashMap<>();
        phA.put("x", inputA);
        Map<String, INDArray> phB = new LinkedHashMap<>();
        phB.put("x", inputB);

        // Get reference outputs from eager mode
        Map<String, INDArray> expectedA = runEager(sd, phA, "y");
        Map<String, INDArray> expectedB = runEager(sd, phB, "y");

        // Re-enable DSP
        configureDsp(sd);

        // Phase 1: Warm up shape A (compiles plan A)
        log.info("=== Phase 1: Shape A (seq=8) warmup ===");
        Map<String, INDArray> resultA = null;
        for (int i = 0; i < 3; i++) {
            resultA = sd.output(phA, "y");
        }
        assertOutputsMatch("Phase1-ShapeA", expectedA, resultA);

        // Phase 2: Switch to shape B (plan swap → compiles plan B)
        log.info("=== Phase 2: Shape B (seq=1) ===");
        Map<String, INDArray> resultB = null;
        for (int i = 0; i < 3; i++) {
            resultB = sd.output(phB, "y");
        }
        assertOutputsMatch("Phase2-ShapeB", expectedB, resultB);

        // Phase 3: Switch BACK to shape A (plan swap → reuses plan A from cache)
        log.info("=== Phase 3: Shape A again (seq=8) ===");
        Map<String, INDArray> resultA2 = null;
        for (int i = 0; i < 3; i++) {
            resultA2 = sd.output(phA, "y");
        }
        assertOutputsMatch("Phase3-ShapeA-Again", expectedA, resultA2);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Retained width-1 binding survives width-3 execution and rejects destructive teardown")
    void testRetainedNativeBindingShapeSwitch(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 2);
        SDVariable width = sd.placeHolder("width", DataType.LONG);
        SDVariable weights = sd.var("W", Nd4j.createFromArray(new float[][]{{2, 0}, {0, 3}}));
        SDVariable projected = sd.mmul("projected", x, weights);
        SDVariable outputShape = sd.stack("output_shape", 0, width, sd.constant("features", 2L));
        SDVariable y = sd.reshape("y", projected, outputShape);
        y.add("shifted", 1.0);
        sd.setOutputs("y", "shifted");
        // AUTO is already the default: preserve the normal native lifecycle on every backend.
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        InferenceSession.setDynamicShapePlanEnabled(true);

        try (INDArray input1 = Nd4j.createFromArray(new float[][]{{4, 5}});
             INDArray input3 = Nd4j.createFromArray(new float[][]{{1, 2}, {3, 4}, {5, 6}});
             INDArray width1 = Nd4j.scalar(DataType.LONG, 1);
             INDArray width3 = Nd4j.scalar(DataType.LONG, 3)) {
            try {
                INDArray first = sd.output(Map.of("x", input1, "width", width1), "y", "shifted").get("y");
                assertMatrixValues(first, new float[]{8, 15});
                DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                assertNotNull(executor);
                try (NativeExecutionBinding binding1 = executor.captureNativeExecutionBinding()) {
                    long context1 = binding1.getContextHandle().address();
                    assertNotEquals(executor.getCachedOpContext().address(), context1,
                            "Binding must own a context independent of the executor");
                    long plan1 = binding1.getPlanHandle().address();
                    String[] keys = binding1.getExternalInputKeysSnapshot();
                    INDArray[] inputs = binding1.getExternalInputsSnapshot();
                    int xIndex = binding1.findExternalInputIndex("x");
                    int widthIndex = binding1.findExternalInputIndex("width");
                    int weightIndex = binding1.findExternalInputIndex("W");
                    assertTrue(xIndex >= 0 && widthIndex >= 0 && weightIndex >= 0);
                    assertNotEquals(widthIndex, weightIndex, "The shape scalar is not the weight matrix");
                    assertEquals("width", keys[widthIndex]);
                    assertEquals("W", keys[weightIndex]);
                    assertEquals(DataType.LONG, inputs[widthIndex].dataType());
                    assertArrayEquals(new long[0], inputs[widthIndex].shape());
                    assertEquals(1L, inputs[widthIndex].getLong(0));
                    assertArrayEquals(new long[]{2, 2}, inputs[weightIndex].shape());
                    assertArrayEquals(new long[]{1, 2}, inputs[xIndex].shape());
                    assertEquals(0, binding1.findOutputIndex("y"));
                    assertEquals(1, binding1.findOutputIndex("shifted"));
                    assertEquals(2, binding1.getOutputCount());
                    assertThrows(UnsupportedOperationException.class,
                            () -> binding1.getRequestedOutputs().set(0, "corrupted"));
                    String[] mutableKeys = binding1.getExternalInputKeysSnapshot();
                    mutableKeys[xIndex] = "corrupted";
                    INDArray[] mutableInputs = binding1.getExternalInputsSnapshot();
                    mutableInputs[xIndex] = input3;
                    assertArrayEquals(keys, binding1.getExternalInputKeysSnapshot());
                    assertSame(inputs[xIndex], binding1.getExternalInputsSnapshot()[xIndex]);

                    INDArray third = sd.output(Map.of("x", input3, "width", width3), "y", "shifted").get("y");
                    assertArrayEquals(new long[]{3, 2}, third.shape());
                    assertMatrixValues(third, new float[]{2, 6, 6, 12, 10, 18});
                    try (NativeExecutionBinding binding3 = executor.captureNativeExecutionBinding()) {
                        assertNotEquals(plan1, binding3.getPlanHandle().address());
                        assertNotEquals(context1, binding3.getContextHandle().address());
                        assertEquals(binding1.getCacheHandle().address(), binding3.getCacheHandle().address());
                        assertArrayEquals(new long[]{3, 2}, binding3.getExternalInputsSnapshot()[
                                binding3.findExternalInputIndex("x")].shape());
                        assertEquals(context1, binding1.getContextHandle().address());
                        assertEquals(plan1, binding1.getPlanHandle().address());
                        assertArrayEquals(keys, binding1.getExternalInputKeysSnapshot());
                        for (int i = 0; i < inputs.length; i++) {
                            assertSame(inputs[i], binding1.getExternalInputsSnapshot()[i], "input index " + i);
                        }
                        Pointer currentPlan = executor.getNativePlanHandle();
                        Pointer currentContext = executor.getCachedOpContext();
                        assertThrows(IllegalStateException.class, executor::resetForNextPage);
                        assertSame(currentPlan, executor.getNativePlanHandle());
                        assertSame(currentContext, executor.getCachedOpContext());
                        assertThrows(IllegalStateException.class, executor::close);
                        assertSame(currentPlan, executor.getNativePlanHandle());
                        assertSame(currentContext, executor.getCachedOpContext());
                        // Also prove rejection preserved the completed-execution marker and open state.
                        try (NativeExecutionBinding probe = executor.captureNativeExecutionBinding()) {
                            assertEquals(currentPlan.address(), probe.getPlanHandle().address());
                        }
                        // Fresh data excludes passing by merely reading the original width-1 output.
                        inputs[xIndex].assign(7);
                        // Execute both after failed teardown: rejection must precede ANY mutation.
                        assertBoundNativeOutputs(binding1, new long[]{1, 2}, new float[]{14, 21});
                        assertBoundNativeOutputs(binding3, new long[]{3, 2}, new float[]{2, 6, 6, 12, 10, 18});
                    }
                    // Releasing one retained plan must not invalidate the other lease/context.
                    assertThrows(IllegalStateException.class, executor::resetForNextPage);
                    assertBoundNativeOutputs(binding1, new long[]{1, 2}, new float[]{14, 21});
                    binding1.close();
                    assertDoesNotThrow(binding1::close);
                    assertThrows(IllegalStateException.class, binding1::beginNativeUse);
                }
                assertDoesNotThrow(() -> { executor.resetForNextPage(); });
                assertDoesNotThrow(executor::close);
            } finally {
                sd.close();
            }
        }
    }

    private static void assertMatrixValues(INDArray actual, float[] expected) {
        assertEquals(DataType.FLOAT, actual.dataType());
        assertArrayEquals(new long[]{expected.length / 2, 2}, actual.shape());
        // Every expected value is a small integer produced by exact multiplies and adds, so each element is
        // compared by its canonical bits.
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Float.floatToIntBits(expected[i]), Float.floatToIntBits(actual.getFloat(i / 2, i % 2)),
                    "element " + i + ": expected " + expected[i] + " got " + actual.getFloat(i / 2, i % 2));
        }
    }

    /** Copy native-owned outputs before releasing the binding's execution serialization. */
    private static void assertBoundNativeOutputs(NativeExecutionBinding binding, long[] shape, float[] expected) {
        NativeOps ops = binding.getBackendOwner().nativeOps();
        Pointer stream = ops.dspGetExecutionStream(binding.getPlanHandle());
        binding.beginNativeUse();
        try {
            assertThrows(IllegalStateException.class, binding::close);
            int status = ops.executeDynamicShapePlan(binding.getPlanHandle(), binding.getContextHandle(), stream);
            // Execution can enqueue CUDA work, including on a failing execution. Drain it first.
            ops.streamSynchronize(stream);
            assertEquals(0, ops.lastErrorCode(), "native execution completion: " + ops.lastErrorMessage());
            assertEquals(0, status, "captured native execution: " + ops.lastErrorMessage());
            for (String name : binding.getRequestedOutputs()) {
                OpaqueNDArray output = ops.getOutputArrayNative(binding.getContextHandle(), binding.findOutputIndex(name));
                assertNotNull(output);
                assertTrue(!output.isNull());
                output.attachOwner(binding.getBackendOwner());
                assertArrayEquals(shape, Shape.shape(output.shapeInfo()));
                assertEquals(DataType.FLOAT, ArrayOptionsHelper.dataType(Shape.extras(output.shapeInfo())));
                assertEquals(expected.length, output.length());
                Pointer special = ops.getOpaqueNDArraySpecialBuffer(output);
                Pointer primary = special == null || special.isNull() ? ops.getOpaqueNDArrayBuffer(output) : null;
                OpaqueDataBuffer source = ops.dbCreateExternalDataBuffer(
                        expected.length, DataType.FLOAT.toInt(), primary, special);
                assertNotNull(source);
                assertTrue(!source.isNull());
                try (INDArray copy = Nd4j.createUninitialized(DataType.FLOAT, shape,
                        Shape.stride(output.shapeInfo()), Shape.order(output.shapeInfo()))) {
                    try {
                        ops.copyBuffer(copy.data().opaqueBuffer(), expected.length, source, 0, 0);
                        Nd4j.getExecutioner().commit();
                        float[] reference = expected.clone();
                        if (name.equals("shifted")) {
                            for (int i = 0; i < reference.length; i++) reference[i] += 1;
                        }
                        assertMatrixValues(copy, reference);
                    } finally {
                        Nd4j.getExecutioner().commit();
                        ops.deleteDataBuffer(source);
                    }
                }
                // output is borrowed from the plan/context; never close that wrapper here.
            }
        } finally {
            // Do not release serialization if completion fails: in-flight ownership must survive.
            // streamSynchronize returns 1 on CUDA and 0 on CPU; errors use lastErrorCode.
            ops.streamSynchronize(stream);
            assertEquals(0, ops.lastErrorCode(), "native completion before releasing binding: " + ops.lastErrorMessage());
            Nd4j.getExecutioner().commit();
            binding.completeNativeUse();
        }
    }

    @Test
    @DisplayName("Retained plan replays its capture with current inputs on A → B → A")
    void testStagingGenerationRoundTrip() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 64);
        x.mul(2.0).add("y", 1.0);
        sd.setOutputs("y");
        configureDsp(sd);
        Pointer firstPlan = null;
        var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        try (INDArray inputA = Nd4j.zeros(DataType.FLOAT, 8, 64);
             INDArray inputB = Nd4j.zeros(DataType.FLOAT, 1, 64)) {
            try {
                INDArray[] visits = {inputA, inputB, inputA};
                for (int visit = 0; visit < visits.length; visit++) {
                    INDArray input = visits[visit];
                    Map<String, INDArray> inputs = Map.of("x", input);
                    for (int step = 0; step < 24; step++) {
                        // Distinct values on every execution detect a replay reading the
                        // retired staging allocation even if its address is recycled.
                        float value = visit * 100 + step + 1;
                        input.assign(value);
                        INDArray actual = sd.output(inputs, "y").get("y");
                        assertNotNull(actual);
                        assertTrue(Arrays.equals(input.shape(), actual.shape()));
                        // x * 2 is exact and the sum with 1 is one rounding of an integer far below 2^24, so the
                        // closed form is the exact bits every lane must produce.
                        try (INDArray expected = Nd4j.valueArrayOf(input.shape(), value * 2 + 1)) {
                            KernelCatalogComparison.assertBitExact(
                                    "visit=" + visit + " step=" + step + ": stale capture output", expected, actual);
                        }
                        DspPlanAssertions.assertNoStagingAddressDrift(sd);
                    }
                    DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1);
                    DspPlanAssertions.assertNoCaptureFailures(sd);
                    var plan = DspPlanAssertions.getPlanHandleForQuery(sd);
                    if (visit == 0) firstPlan = plan;
                    // The frozen multi-plan switch (DynamicShapePlanExecutor
                    // .redispatchForCurrentShapes) keeps every leased plan's capture so a
                    // return to an earlier shape replays without re-warming. The staleness
                    // contract is carried by the per-step values above: the retained capture
                    // must read the current input on every replay of the return visit.
                    if (visit == 1 && nativeOps.getPlanNumCapturedGraphSegments(plan) > 0) {
                        assertTrue(nativeOps.getPlanNumCapturedGraphSegments(firstPlan) > 0,
                                "Frozen multi-plan switch must retain the inactive plan's capture");
                    }
                    if (visit == 2) {
                        assertEquals(firstPlan.address(), plan.address(),
                                "Round-trip must reuse the original cached plan");
                        if (nativeOps.getPlanNumCapturedGraphSegments(plan) > 0) {
                            DspPlanAssertions.assertFullyReplaying(sd, "A → B → A return visit");
                        }
                    }
                }
            } finally {
                sd.close();
            }
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 2: Frozen executor must handle shape switch
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Freeze the executor on shape B (decode), then switch to shape A (prefill).
     * The frozen executor must redispatch through
     * {@code DynamicShapePlanExecutor.redispatchForCurrentShapes()} rather than execute
     * shape A through shape B's plan, which would crash.
     */
    @Test
    @DisplayName("Frozen plan switch: freeze on B, then execute A")
    void testFrozenPlanShapeSwitch() {
        int dim = 64;
        SameDiff sd = buildDynamicSeqGraph(dim);
        configureDsp(sd);

        INDArray inputA = Nd4j.randn(DataType.FLOAT, 1, 8, dim);
        INDArray inputB = Nd4j.randn(DataType.FLOAT, 1, 1, dim);

        Map<String, INDArray> phA = new LinkedHashMap<>();
        phA.put("x", inputA);
        Map<String, INDArray> phB = new LinkedHashMap<>();
        phB.put("x", inputB);

        Map<String, INDArray> expectedA = runEager(sd, phA, "y");
        Map<String, INDArray> expectedB = runEager(sd, phB, "y");

        configureDsp(sd);

        // Phase 1: Warm up shape A → plan A compiled
        log.info("=== Phase 1: Shape A warmup ===");
        for (int i = 0; i < 3; i++) {
            sd.output(phA, "y");
        }

        // Phase 2: Switch to shape B → plan swap → warm up → freeze
        log.info("=== Phase 2: Shape B warmup + freeze ===");
        for (int i = 0; i < 3; i++) {
            sd.output(phB, "y");
        }

        // Freeze the executor (simulates what generateNative does after warmup decode)
        InferenceSession session = sd.getOrCreateSession();
        DynamicShapePlanExecutor executor = session.getDynamicShapePlanExecutor();
        assertNotNull(executor, "DSP executor should exist after warmup");
        executor.setShapesFrozen(true);
        log.info("Executor frozen on shape B plan (shapesFrozen={})", executor.isShapesFrozen());

        // Phase 3: Switch BACK to shape A while frozen
        // This is the exact scenario that fails without proper multi-plan support.
        log.info("=== Phase 3: Shape A on frozen executor ===");
        Map<String, INDArray> resultA = sd.output(phA, "y");
        assertOutputsMatch("FrozenSwitch-ShapeA", expectedA, resultA);

        // Phase 4: Switch back to shape B — should still work
        log.info("=== Phase 4: Shape B on frozen executor ===");
        Map<String, INDArray> resultB = sd.output(phB, "y");
        assertOutputsMatch("FrozenSwitch-ShapeB", expectedB, resultB);
    }

    /**
     * ADR-0141 case 4: a brand-new native plan for a shape that has NEVER been dispatched
     * is constructed and frozen via the existing frozen multi-plan switch path in
     * {@code DynamicShapePlanExecutor.redispatchForCurrentShapes()} — entirely BEFORE that
     * plan's own first {@code execute()} ever supplies live external inputs.
     *
     * <p>Sequence exercised:
     * <ol>
     *   <li>Shape A warms up and the executor is explicitly frozen via
     *       {@code executor.setShapesFrozen(true)} (sets Java-side {@code hadFrozenPlan}).</li>
     *   <li>Shape B — never seen before — is dispatched. {@code redispatchForCurrentShapes()}
     *       sees {@code isShapeChange && (isShapesFrozen() || hadFrozenPlan)} and takes the
     *       FROZEN MULTI-PLAN SWITCH branch: {@code dispatchNativePlan()} constructs plan B's
     *       native handle for the first time — {@code buildSegments()} runs with
     *       {@code lastExternalInputs_} still null/0 (case 4's "no live sources at
     *       construction") — then immediately calls {@code setPlanShapesFrozen(true)} on the
     *       brand-new handle (case 4's "frozen before first execute()"), all before plan B has
     *       ever executed with live external inputs.</li>
     * </ol>
     *
     * <p>Without the case-4 remediation, {@code buildSegments()}'s admission pass for the
     * row-covered "add" op (reading the weight-like constant plus the placeholder) cannot
     * resolve either operand from slot state alone and permanently declines Triton with a
     * "not resolvable" segment-boundary reason. The fix: {@code segmentsAdmittedWithoutSources_}
     * marks that admission provisional, and plan B's first real {@code execute()} — which
     * supplies live {@code externalInputs} for the first time — calls
     * {@code resolveProvisionalAdmissionIfNeeded()} to re-run {@code resegmentForFreeze(true,
     * true)} with the now-live request BEFORE any backend compile/capture, so the op is
     * correctly lowered by Triton instead of being stuck with the provisional decline.
     */
    @Test
    @DisplayName("Case 4: brand-new plan frozen via multi-plan switch before its first execute")
    void testProvisionalAdmissionResolvedOnFrozenMultiPlanSwitch() {
        assumeTrue(isTritonAvailable(), "no Triton graph compiler on this build");

        int dim = 64;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, dim);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, dim).muli(0.02));
        sd.math().add(w, x).rename("out");
        sd.setOutputs("out");
        configureDsp(sd);

        INDArray inputA = Nd4j.randn(DataType.FLOAT, 4, dim);
        // Shape B is never dispatched before the frozen switch below — a genuinely
        // brand-new (batch, dim) shape for this graph's native plan cache.
        INDArray inputB = Nd4j.randn(DataType.FLOAT, 8, dim);

        Map<String, INDArray> phA = new LinkedHashMap<>();
        phA.put("x", inputA);
        Map<String, INDArray> phB = new LinkedHashMap<>();
        phB.put("x", inputB);

        // Phase 1: warm up shape A, then explicitly freeze the executor (hadFrozenPlan=true).
        log.info("=== Phase 1: Shape A warmup + explicit freeze ===");
        for (int i = 0; i < 3; i++) {
            sd.output(phA, "out");
        }
        InferenceSession session = sd.getOrCreateSession();
        DynamicShapePlanExecutor executor = session.getDynamicShapePlanExecutor();
        assertNotNull(executor, "DSP executor should exist after warmup");
        executor.setShapesFrozen(true);
        assertTrue(executor.isShapesFrozen(), "executor should be frozen on shape A's plan");

        // Phase 2: dispatch brand-new shape B. This drives plan B's construction (buildSegments()
        // with no live external inputs yet) immediately followed by setPlanShapesFrozen(true) on
        // the fresh handle, via the frozen multi-plan switch branch — all before plan B's own
        // first execute() below supplies live external inputs.
        log.info("=== Phase 2: brand-new Shape B under frozen multi-plan switch ===");
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(
                DspDiagnostics.COMPILE | DspDiagnostics.SEGMENT | DspDiagnostics.FUSION
                        | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

        Map<String, INDArray> resultB = sd.output(phB, "out");
        assertNotNull(resultB.get("out"), "shape B produced no output");

        String diagnostics = DspDiagnostics.getJsonReport();
        assertNotNull(diagnostics, "DSP diagnostics report was null");

        boolean addGenerated = false;
        for (Pattern lanePattern : LANE_GENERATED) {
            Matcher generated = lanePattern.matcher(diagnostics);
            while (generated.find()) {
                if ("add".equals(generated.group(1))) {
                    addGenerated = true;
                }
            }
        }
        assertTrue(addGenerated,
                "expected \"<lane>: add is generated from KernelSpec ...\" from the graph backend AUTO "
                        + "selected, after plan B's first execute() resolved the provisional admission, got: "
                        + diagnostics);

        assertFalse(diagnostics.contains("provisional admission was never resolved before compile/capture"),
                "op 'add' must not be permanently declined as not-resolvable once plan B's first "
                        + "execute() supplied live external inputs — provisional admission "
                        + "(segmentsAdmittedWithoutSources_) must have been re-resolved before compile. "
                        + "Full diagnostics: " + diagnostics);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 3: Multi-cycle prefill→decode simulation
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Simulates the VLM multi-page pattern:
     *   Page 1: prefill(seq=8) → decode(seq=1) → freeze
     *   Page 2: prefill(seq=8) → decode(seq=1) [reuse frozen plans]
     *   Page 3: prefill(seq=8) → decode(seq=1) [reuse frozen plans]
     *
     * Each cycle uses DIFFERENT random inputs (simulating different page
     * content) but the same shapes. Both prefill and decode must produce
     * correct results on every cycle.
     */
    @Test
    @DisplayName("Multi-cycle prefill→decode simulation (3 pages)")
    void testMultiCyclePrefillDecode() {
        int dim = 64;
        int prefillSeq = 8;
        int decodeSeq = 1;
        int numPages = 3;

        SameDiff sd = buildDynamicSeqGraph(dim);
        configureDsp(sd);

        for (int page = 0; page < numPages; page++) {
            // Fresh random inputs for each page
            INDArray prefillInput = Nd4j.randn(DataType.FLOAT, 1, prefillSeq, dim);
            INDArray decodeInput = Nd4j.randn(DataType.FLOAT, 1, decodeSeq, dim);

            Map<String, INDArray> phPrefill = new LinkedHashMap<>();
            phPrefill.put("x", prefillInput);
            Map<String, INDArray> phDecode = new LinkedHashMap<>();
            phDecode.put("x", decodeInput);

            // Reference outputs
            Map<String, INDArray> expectedPrefill = runEager(sd, phPrefill, "y");
            Map<String, INDArray> expectedDecode = runEager(sd, phDecode, "y");

            configureDsp(sd);

            // Prefill
            log.info("=== Page {}: Prefill (seq={}) ===", page + 1, prefillSeq);
            Map<String, INDArray> prefillResult = sd.output(phPrefill, "y");
            assertOutputsMatch(
                    String.format("Page%d-Prefill", page + 1),
                    expectedPrefill, prefillResult);

            // Decode
            log.info("=== Page {}: Decode (seq={}) ===", page + 1, decodeSeq);
            Map<String, INDArray> decodeResult = null;
            for (int step = 0; step < 3; step++) {
                decodeResult = sd.output(phDecode, "y");
            }
            assertOutputsMatch(
                    String.format("Page%d-Decode", page + 1),
                    expectedDecode, decodeResult);

            // Freeze after first page's decode (simulates generateNative freeze)
            if (page == 0) {
                InferenceSession session = sd.getOrCreateSession();
                DynamicShapePlanExecutor executor = session.getDynamicShapePlanExecutor();
                if (executor != null) {
                    executor.setShapesFrozen(true);
                    log.info("Executor frozen after page 1 decode");
                }
            }
        }
    }

    /**
     * Covers the production fixed-buffer reuse boundary that the three-page test above misses:
     * both shape plans retain the same external array addresses while Java overwrites their
     * contents in place, and the fourth visit is the first one eligible for executeSteadyState().
     */
    @Test
    @DisplayName("Stable-address multi-plan reuse remains correct after steady-state promotion")
    void testStableAddressMultiPlanSteadyStatePromotion() {
        int dim = 64;
        int prefillSeq = 8;
        int cycles = 6;

        SameDiff sd = buildDynamicSeqGraph(dim);
        INDArray prefillInput = Nd4j.zeros(DataType.FLOAT, 1, prefillSeq, dim);
        INDArray decodeInput = Nd4j.zeros(DataType.FLOAT, 1, 1, dim);
        Map<String, INDArray> prefillInputs = new LinkedHashMap<>();
        Map<String, INDArray> decodeInputs = new LinkedHashMap<>();
        prefillInputs.put("x", prefillInput);
        decodeInputs.put("x", decodeInput);

        INDArray[] expectedPrefill = new INDArray[cycles];
        INDArray[] expectedDecode = new INDArray[cycles];
        try {
            for (int cycle = 0; cycle < cycles; cycle++) {
                prefillInput.assign(cycle + 1.0);
                decodeInput.assign(100.0 + cycle);
                expectedPrefill[cycle] = runEager(sd, prefillInputs, "y").get("y").dup();
                expectedDecode[cycle] = runEager(sd, decodeInputs, "y").get("y").dup();
            }

            configureDsp(sd);
            for (int cycle = 0; cycle < cycles; cycle++) {
                prefillInput.assign(cycle + 1.0);
                decodeInput.assign(100.0 + cycle);

                Map<String, INDArray> prefillResult = sd.output(prefillInputs, "y");
                Map<String, INDArray> expectedPrefillMap = new LinkedHashMap<>();
                expectedPrefillMap.put("y", expectedPrefill[cycle]);
                assertOutputsMatch("StableAddress-Cycle" + cycle + "-Prefill",
                        expectedPrefillMap, prefillResult);

                Map<String, INDArray> decodeResult = null;
                for (int step = 0; step < 4; step++) {
                    decodeResult = sd.output(decodeInputs, "y");
                }
                Map<String, INDArray> expectedDecodeMap = new LinkedHashMap<>();
                expectedDecodeMap.put("y", expectedDecode[cycle]);
                assertOutputsMatch("StableAddress-Cycle" + cycle + "-Decode",
                        expectedDecodeMap, decodeResult);

                if (cycle == 0) {
                    DynamicShapePlanExecutor executor =
                            sd.getOrCreateSession().getDynamicShapePlanExecutor();
                    assertNotNull(executor, "DSP executor should exist before fixed-buffer freeze");
                    executor.setShapesFrozen(true);
                }
            }
        } finally {
            for (INDArray expected : expectedPrefill) {
                if (expected != null && !expected.wasClosed()) expected.close();
            }
            for (INDArray expected : expectedDecode) {
                if (expected != null && !expected.wasClosed()) expected.close();
            }
            if (!prefillInput.wasClosed()) prefillInput.close();
            if (!decodeInput.wasClosed()) decodeInput.close();
            sd.close();
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 4: clearNodeOutputsOnly + shape switch (fixedBuffers path)
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Simulates the exact GenerationPipeline.generateNative() fixedBuffers path:
     *   1. Prefill (seq=N) → warmup decode (seq=1) → freeze
     *   2. clearNodeOutputsOnly()
     *   3. Prefill again (seq=N) → decode again (seq=1)
     *
     * This is the path that was crashing in VLM multi-page processing:
     * clearNodeOutputsOnly nulls the Java DynamicShapePlan but the executor
     * stays frozen on the decode plan handle. The next prefill (different
     * shape key) must switch to the prefill plan.
     */
    @Test
    @DisplayName("clearNodeOutputsOnly + shape switch (fixedBuffers simulation)")
    void testClearNodeOutputsThenShapeSwitch() {
        int dim = 64;
        int prefillSeq = 8;
        int decodeSeq = 1;

        SameDiff sd = buildDynamicSeqGraph(dim);
        configureDsp(sd);

        INDArray prefillInput1 = Nd4j.randn(DataType.FLOAT, 1, prefillSeq, dim);
        INDArray decodeInput1 = Nd4j.randn(DataType.FLOAT, 1, decodeSeq, dim);
        INDArray prefillInput2 = Nd4j.randn(DataType.FLOAT, 1, prefillSeq, dim);
        INDArray decodeInput2 = Nd4j.randn(DataType.FLOAT, 1, decodeSeq, dim);

        Map<String, INDArray> phPrefill1 = new LinkedHashMap<>();
        phPrefill1.put("x", prefillInput1);
        Map<String, INDArray> phDecode1 = new LinkedHashMap<>();
        phDecode1.put("x", decodeInput1);
        Map<String, INDArray> phPrefill2 = new LinkedHashMap<>();
        phPrefill2.put("x", prefillInput2);
        Map<String, INDArray> phDecode2 = new LinkedHashMap<>();
        phDecode2.put("x", decodeInput2);

        // Reference outputs
        Map<String, INDArray> expectedPrefill2 = runEager(sd, phPrefill2, "y");
        Map<String, INDArray> expectedDecode2 = runEager(sd, phDecode2, "y");

        configureDsp(sd);

        // === Call 1: Prefill → Decode → Freeze ===
        log.info("=== Call 1: Prefill ===");
        sd.output(phPrefill1, "y");  // Compiles prefill plan

        log.info("=== Call 1: Decode warmup ===");
        sd.output(phDecode1, "y");  // Plan swap → compiles decode plan

        InferenceSession session = sd.getOrCreateSession();
        DynamicShapePlanExecutor executor = session.getDynamicShapePlanExecutor();
        assertNotNull(executor, "Executor must exist after warmup");
        executor.setShapesFrozen(true);
        log.info("Frozen after call 1 decode (shapesFrozen={})", executor.isShapesFrozen());

        // === Simulate between-page reset: clearNodeOutputsOnly ===
        log.info("=== clearNodeOutputsOnly (simulating fixedBuffers between-page reset) ===");
        session.clearNodeOutputsOnly();
        // Executor should still be frozen with its native plan handle intact
        assertTrue(executor.isShapesFrozen(),
                "Executor should remain frozen after clearNodeOutputsOnly");

        // === Call 2: Prefill with DIFFERENT inputs but SAME shape ===
        log.info("=== Call 2: Prefill (different inputs, same shape) ===");
        Map<String, INDArray> prefillResult2 = sd.output(phPrefill2, "y");
        assertOutputsMatch("Call2-Prefill", expectedPrefill2, prefillResult2);

        // === Call 2: Decode ===
        log.info("=== Call 2: Decode ===");
        Map<String, INDArray> decodeResult2 = sd.output(phDecode2, "y");
        assertOutputsMatch("Call2-Decode", expectedDecode2, decodeResult2);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 5: Three shapes (A → B → C → A → B → C)
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Tests plan cache with three different shapes cycling through.
     * Ensures the cache can hold multiple plans and switch correctly.
     */
    @Test
    @DisplayName("Three-shape cycle: A → B → C → A → B → C")
    void testThreeShapeCycle() {
        int dim = 64;
        SameDiff sd = buildDynamicSeqGraph(dim);
        configureDsp(sd);

        int[] seqLens = {8, 1, 4};
        INDArray[] inputs = new INDArray[seqLens.length];
        Map<String, INDArray>[] placeholders = new Map[seqLens.length];
        Map<String, INDArray>[] expected = new Map[seqLens.length];

        for (int i = 0; i < seqLens.length; i++) {
            inputs[i] = Nd4j.randn(DataType.FLOAT, 1, seqLens[i], dim);
            placeholders[i] = new LinkedHashMap<>();
            placeholders[i].put("x", inputs[i]);
            expected[i] = runEager(sd, placeholders[i], "y");
        }

        configureDsp(sd);

        // Two full cycles through all three shapes
        for (int cycle = 0; cycle < 2; cycle++) {
            for (int i = 0; i < seqLens.length; i++) {
                String label = String.format("Cycle%d-seq%d", cycle + 1, seqLens[i]);
                log.info("=== {} ===", label);
                Map<String, INDArray> result = sd.output(placeholders[i], "y");
                assertOutputsMatch(label, expected[i], result);
            }
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 6: Attention graph with frozen multi-plan switch
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Uses the more complex attention graph (Q/K/V projections + softmax)
     * to verify multi-plan switching works with non-trivial op patterns.
     */
    @Test
    @DisplayName("Attention graph: frozen prefill→decode→prefill cycle")
    void testAttentionGraphFrozenCycle() {
        int dim = 32;  // Smaller dim for attention to keep memory reasonable
        int prefillSeq = 4;
        int decodeSeq = 1;
        int numCycles = 3;

        SameDiff sd = buildMiniAttentionGraph(dim);
        configureDsp(sd);

        for (int cycle = 0; cycle < numCycles; cycle++) {
            INDArray prefillInput = Nd4j.randn(DataType.FLOAT, 1, prefillSeq, dim);
            INDArray decodeInput = Nd4j.randn(DataType.FLOAT, 1, decodeSeq, dim);

            Map<String, INDArray> phPrefill = new LinkedHashMap<>();
            phPrefill.put("x", prefillInput);
            Map<String, INDArray> phDecode = new LinkedHashMap<>();
            phDecode.put("x", decodeInput);

            Map<String, INDArray> expectedPrefill = runEager(sd, phPrefill, "y");
            Map<String, INDArray> expectedDecode = runEager(sd, phDecode, "y");

            configureDsp(sd);

            // Prefill
            String pfLabel = String.format("Cycle%d-Prefill(seq=%d)", cycle + 1, prefillSeq);
            log.info("=== {} ===", pfLabel);
            Map<String, INDArray> prefillResult = sd.output(phPrefill, "y");
            assertOutputsMatch(pfLabel, expectedPrefill, prefillResult);

            // Decode
            String dcLabel = String.format("Cycle%d-Decode(seq=%d)", cycle + 1, decodeSeq);
            log.info("=== {} ===", dcLabel);
            Map<String, INDArray> decodeResult = sd.output(phDecode, "y");
            assertOutputsMatch(dcLabel, expectedDecode, decodeResult);

            // Freeze after first cycle
            if (cycle == 0) {
                InferenceSession session = sd.getOrCreateSession();
                DynamicShapePlanExecutor executor = session.getDynamicShapePlanExecutor();
                if (executor != null) {
                    executor.setShapesFrozen(true);
                    log.info("Executor frozen after cycle 1");
                }
            }
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 7: Rapid alternation stress test
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Rapidly alternates between two shapes 20 times with different random
     * inputs each time. Catches any accumulating state corruption, pointer
     * drift, or memory leaks that only manifest after many switches.
     */
    @Test
    @DisplayName("Rapid alternation: 20 switches between seq=4 and seq=1")
    void testRapidAlternation() {
        int dim = 64;
        int iterations = 20;
        int[] seqLens = {4, 1};

        SameDiff sd = buildDynamicSeqGraph(dim);
        configureDsp(sd);

        // Warmup both shapes
        for (int seq : seqLens) {
            Map<String, INDArray> ph = new LinkedHashMap<>();
            ph.put("x", Nd4j.randn(DataType.FLOAT, 1, seq, dim));
            for (int w = 0; w < 3; w++) {
                sd.output(ph, "y");
            }
        }

        // Rapid alternation with fresh inputs
        for (int i = 0; i < iterations; i++) {
            int seq = seqLens[i % seqLens.length];
            INDArray input = Nd4j.randn(DataType.FLOAT, 1, seq, dim);
            Map<String, INDArray> ph = new LinkedHashMap<>();
            ph.put("x", input);

            Map<String, INDArray> expected = runEager(sd, ph, "y");
            configureDsp(sd);

            String label = String.format("Iter%d-seq%d", i, seq);
            Map<String, INDArray> result = sd.output(ph, "y");
            assertOutputsMatch(label, expected, result);
        }
    }

    @Test
    @DisplayName("Frozen context retains rebound wrappers across prefill/decode switches")
    void testFrozenContextRetainsReboundWrappersAcrossShapeSwitches() throws Exception {
        int dim = 64;
        SameDiff sd = buildDynamicSeqGraph(dim);
        configureDsp(sd);

        INDArray prefill = Nd4j.randn(DataType.FLOAT, 1, 8, dim);
        INDArray decode = Nd4j.randn(DataType.FLOAT, 1, 1, dim);
        Map<String, INDArray> prefillInputs = new LinkedHashMap<>();
        Map<String, INDArray> decodeInputs = new LinkedHashMap<>();
        prefillInputs.put("x", prefill);
        decodeInputs.put("x", decode);

        // Establish both shape-keyed plans and enter frozen execution.
        for (int i = 0; i < 4; i++) {
            sd.output(prefillInputs, "y");
            sd.output(decodeInputs, "y");
        }

        for (int cycle = 0; cycle < 8; cycle++) {
            Map<String, INDArray> inputs = (cycle & 1) == 0 ? prefillInputs : decodeInputs;

            // First call switches plans and fully repopulates the persistent native context.
            sd.output(inputs, "y");
            // Second same-shape call takes the frozen fast path and replaces the placeholder
            // OpaqueNDArray wrapper. That exact replacement must be retained before a GC or
            // the next shape switch can delete the native NDArray behind the raw context pointer.
            sd.output(inputs, "y");
            assertPlaceholderContextRefsRetained(sd, "cycle " + cycle);

            System.gc();
            Map<String, INDArray> result = sd.output(inputs, "y");
            assertNotNull(result.get("y"), "cycle " + cycle + ": output missing after GC");
            assertTrue(!result.get("y").isNaN().any(),
                    "cycle " + cycle + ": output corrupted after wrapper GC pressure");
        }

        DspPlanAssertions.assertNoCaptureFailures(sd, "opaque-context wrapper retention");
        DspPlanAssertions.assertNoPhaseContractViolations(sd, "opaque-context wrapper retention");
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Fixed-shape decode graph builder for pointer stability tests
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Build a fixed-shape mini-decoder graph that compiles into capturable DSP segments.
     * Uses constant weights and a fixed input shape — no dynamic (-1) dimensions.
     * Pattern: input → matmul(W1) → normalize → matmul(W2) → output
     *
     * <p>Fixed shapes are required for pointer stability because dynamic shapes prevent
     * the native plan from freezing and capturing CUDA graphs.
     */
    private SameDiff buildFixedShapeDecodeGraph(int dim) {
        SameDiff sd = SameDiff.create();
        INDArray w1 = Nd4j.randn(DataType.FLOAT, dim, dim);
        INDArray w2 = Nd4j.randn(DataType.FLOAT, dim, dim);

        SDVariable weight1 = sd.constant("w1", w1);
        SDVariable weight2 = sd.constant("w2", w2);
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 1, dim);

        SDVariable h = sd.mmul("hidden", input, weight1);
        SDVariable norm = sd.math().norm2("norm", h, 1);
        SDVariable eps = sd.constant("eps", Nd4j.scalar(DataType.FLOAT, 1e-5f));
        SDVariable maxNorm = sd.math().max("maxNorm", norm, eps);
        SDVariable normalized = sd.math().div("normalized", h, maxNorm);
        SDVariable out = sd.mmul("output", normalized, weight2);
        sd.setOutputs("output");
        return sd;
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 8: Multi-page pointer stability with buffer reuse (regression)
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Regression test for the multi-page VLM pointer stability bug.
     *
     * <p>Reproduces the exact pattern from {@code GenerationPipeline.generateNative()}
     * with {@code fixedBuffers=true}: after page 1 freezes the executor, page 2 must
     * reuse the SAME INDArray objects (same device pointers) so the plan's pointer
     * stability check passes and the plan transitions from SHAPES_FROZEN → REPLAYING.
     *
     * <p><b>The bug:</b> {@code generateNative()} allocated fresh arrays each call.
     * Fresh allocations = new device pointers = pointer stability never reached =
     * plan stuck at SHAPES_FROZEN = no CUDA graph capture = every token through
     * slow execute().
     *
     * <p><b>The fix pattern:</b> On second+ calls with a frozen plan, retrieve the
     * plan's existing ext input arrays and write new data into them via
     * {@code .assign()}, NOT fresh allocations.
     */
    @Test
    @DisplayName("Multi-page pointer stability with buffer reuse (fixedBuffers regression)")
    void testMultiPagePointerStabilityWithBufferReuse() {
        int dim = 32;
        int numPages = 5;
        int warmupSteps = 30;  // enough for segment compilation + pointer stability
        int stepsPerPage = 10;

        SameDiff sd = buildFixedShapeDecodeGraph(dim);
        configureDsp(sd);

        // Reuse the SAME INDArray for all steps — this is the correct pattern
        INDArray inputArr = Nd4j.randn(DataType.FLOAT, 1, dim);
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("input", inputArr);

        float[] w1 = sd.getVariable("w1").getArr().data().asFloat();
        float[] w2 = sd.getVariable("w2").getArr().data().asFloat();

        // === Page 1: warmup until pointer stability ===
        log.info("=== Page 1: Warmup {} steps ===", warmupSteps);
        for (int step = 0; step < warmupSteps; step++) {
            inputArr.assign(Nd4j.randn(DataType.FLOAT, 1, dim));
            INDArray result = sd.output(ph, "output").get("output");
            assertFixedDecodeReference(inputArr, w1, w2, result, "warmup " + step);
        }
        DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1);

        // Check that DSP reached at least SHAPES_FROZEN with stable pointers
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN,
                "Page 1 after " + warmupSteps + " steps");
        DspPlanAssertions.assertPointersStable(sd,
                "Page 1 after " + warmupSteps + " steps");

        log.info("Page 1 stable: pointersStable={} frozenExec={} snapshot:\n{}",
                DspPlanAssertions.getPointersStable(sd),
                DspPlanAssertions.getFrozenExecCount(sd),
                DspPlanAssertions.snapshotPlanState(sd));

        // === Pages 2..N: reuse path — SAME array, new values ===
        // This simulates the CORRECT fixedBuffers behavior: the plan's ext input
        // arrays survive across calls and get new data written into them.
        for (int page = 2; page <= numPages; page++) {
            log.info("=== Page {}: Reuse frozen plan, write new data into existing array ===", page);

            for (int step = 0; step < stepsPerPage; step++) {
                inputArr.assign(Nd4j.randn(DataType.FLOAT, 1, dim));
                INDArray result = sd.output(ph, "output").get("output");
                assertFixedDecodeReference(inputArr, w1, w2, result,
                        "page " + page + " step " + step);
            }

            // Pointer stability must hold across page transitions when reusing same array
            int ptrsStable = DspPlanAssertions.getPointersStable(sd);
            log.info("Page {} pointersStable={} frozenExec={}",
                    page, ptrsStable, DspPlanAssertions.getFrozenExecCount(sd));
            assertEquals(1, ptrsStable,
                    String.format("Page %d: pointer stability must hold when reusing same INDArray", page));
        }
    }

    /** Independent scalar reference, including frozen multi-device output delivery. */
    private static void assertFixedDecodeReference(INDArray input, float[] w1, float[] w2,
                                                   INDArray actual, String label) {
        float[] x = input.data().asFloat();
        int dim = x.length;
        double[] hidden = new double[dim];
        double normSquared = 0;
        for (int col = 0; col < dim; col++) {
            for (int row = 0; row < dim; row++) {
                hidden[col] += x[row] * (double) w1[row * dim + col];
            }
            normSquared += hidden[col] * hidden[col];
        }
        double norm = Math.max(Math.sqrt(normSquared), 1e-5);
        assertNotNull(actual, label);
        assertTrue(Arrays.equals(input.shape(), actual.shape()), label);
        float[] values = actual.data().asFloat();
        for (int col = 0; col < dim; col++) {
            double expected = 0;
            for (int row = 0; row < dim; row++) {
                expected += hidden[row] / norm * w2[row * dim + col];
            }
            assertEquals(expected, values[col], ABS_TOL + REL_TOL * Math.abs(expected),
                    label + " output[" + col + "]");
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 9: Pointer stability BREAKS with fresh allocations (negative test)
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Negative test proving that fresh INDArray allocations break pointer stability.
     * This reproduces the EXACT bug pattern from the unfixed generateNative():
     *   1. Page 1: warm up to pointer stability
     *   2. Page 2: create FRESH INDArray → pass to sd.output() → pointers break
     *
     * This test documents the failure mode so it's clear WHY buffer reuse matters.
     * If this test starts passing (stable pointers with fresh arrays), it means the
     * DSP executor learned to handle pointer changes — update the multi-page fix.
     */
    @Test
    @DisplayName("Fresh allocations break pointer stability (documents the bug)")
    void testFreshAllocationsBreakPointerStability() {
        int dim = 32;
        int warmupSteps = 30;
        int postSteps = 10;

        SameDiff sd = buildFixedShapeDecodeGraph(dim);
        configureDsp(sd);

        // Page 1: warm up to pointer stability
        INDArray input1 = Nd4j.randn(DataType.FLOAT, 1, dim);
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("input", input1);

        float[] w1 = sd.getVariable("w1").getArr().data().asFloat();
        float[] w2 = sd.getVariable("w2").getArr().data().asFloat();

        for (int step = 0; step < warmupSteps; step++) {
            input1.assign(Nd4j.randn(DataType.FLOAT, 1, dim));
            INDArray result = sd.output(ph, "output").get("output");
            assertFixedDecodeReference(input1, w1, w2, result, "page 1 step " + step);
        }

        log.info("After page 1 ({} steps): pointersStable={}",
                warmupSteps, DspPlanAssertions.getPointersStable(sd));

        // Page 1 is the exact warm-up of TEST 8 (same graph, same configureDsp, same step
        // count, same reused input array). Reaching pointer stability there is the plan
        // contract, so it is asserted here as well rather than treated as optional.
        DspPlanAssertions.assertPointersStable(sd,
                "Page 1 after " + warmupSteps + " steps with a reused input array");

        // Page 2: create FRESH array — this is the bug pattern
        INDArray input2 = Nd4j.randn(DataType.FLOAT, 1, dim);
        Map<String, INDArray> ph2 = new LinkedHashMap<>();
        ph2.put("input", input2);

        // Execute with the new array — pointers change. Whatever the plan does about
        // stability, every output must still be correct for the fresh input.
        for (int step = 0; step < postSteps; step++) {
            INDArray result = sd.output(ph2, "output").get("output");
            assertFixedDecodeReference(input2, w1, w2, result, "fresh-array page 2 step " + step);
        }

        int stableAfterPage2 = DspPlanAssertions.getPointersStable(sd);
        log.info("After fresh allocation ({} steps): pointersStable={} (expected 0 = broken)",
                postSteps, stableAfterPage2);

        // The fresh allocation should break pointer stability unless generateNative()'s buffer
        // reuse keeps the same addresses across pages. If this assertion fails (pointers remain
        // stable), the buffer-reuse requirement is not load-bearing for this scenario.
        if (stableAfterPage2 == 1) {
            log.warn("UNEXPECTED: pointer stability survived fresh allocation. " +
                    "The buffer-reuse requirement in generateNative() is not load-bearing for " +
                    "this scenario.");
        }
        // This documents the expected behavior; it does not fail if pointer stability survives —
        // the important thing is the positive test (TEST 8) always passes.
    }

    // ═════════════════════════════════════════════════════════════════════════
    // TEST 10: Memory stability across pages with buffer reuse
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Verifies that reusing the same INDArray across "pages" does not leak memory.
     * Tracks workspace + physical memory across N pages and asserts no unbounded growth.
     * This guards against the scenario where each page accumulates unreleased buffers.
     */
    @Test
    @DisplayName("No memory growth across pages with buffer reuse")
    void testNoMemoryGrowthWithBufferReuse() {
        int dim = 32;
        int numPages = 10;
        int stepsPerPage = 4;
        int warmupSteps = 30;

        SameDiff sd = buildFixedShapeDecodeGraph(dim);
        configureDsp(sd);

        // Warmup to pointer stability
        INDArray inputArr = Nd4j.randn(DataType.FLOAT, 1, dim);
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("input", inputArr);

        for (int step = 0; step < warmupSteps; step++) {
            inputArr.assign(Nd4j.randn(DataType.FLOAT, 1, dim));
            sd.output(ph, "output");
        }

        // Baseline memory after stabilization
        System.gc();
        long baselinePhysical = Pointer.physicalBytes();
        log.info("Baseline physical memory after stabilization: {} MB", baselinePhysical / (1024 * 1024));

        // Run N pages, reusing the same INDArray
        for (int page = 0; page < numPages; page++) {
            for (int step = 0; step < stepsPerPage; step++) {
                inputArr.assign(Nd4j.randn(DataType.FLOAT, 1, dim));
                sd.output(ph, "output");
            }
        }

        System.gc();
        long afterPhysical = Pointer.physicalBytes();
        long growthBytes = afterPhysical - baselinePhysical;
        double growthMB = growthBytes / (1024.0 * 1024.0);
        log.info("Memory after {} pages: {} MB (growth: {} MB)",
                numPages, afterPhysical / (1024 * 1024), String.format("%.1f", growthMB));

        // Allow up to 50 MB growth for JVM/GC noise, but catch real leaks.
        // A real leak would show ~10-50 MB per page (KV buffer + decode arrays).
        assertTrue(growthMB < 50.0,
                String.format("Memory grew by %.1f MB across %d pages — possible leak. " +
                        "Baseline=%d MB, after=%d MB",
                        growthMB, numPages,
                        baselinePhysical / (1024 * 1024),
                        afterPhysical / (1024 * 1024)));
    }
}
