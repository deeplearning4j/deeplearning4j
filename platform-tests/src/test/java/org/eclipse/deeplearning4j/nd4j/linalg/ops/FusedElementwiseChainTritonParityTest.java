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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import java.nio.ByteBuffer;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.Arguments;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Raw-bit parity of the actual fused-chain custom op, with mandatory Triton compilation. */
@Tag("dsp")
class FusedElementwiseChainTritonParityTest {

    private static final long[] X_SHAPE = {8, 8};
    private static final int ITERATIONS = 8;
    private static final String TRITON_BACKEND = "Triton GPU";

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.backends().isCudaAvailable() && Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    static Stream<Arguments> chainCases() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE).flatMap(dtype ->
                Stream.of(
                        Arguments.of(dtype, "sigmoid_mul_add", new int[]{FusedElementwiseChain.OP_SIGMOID,
                                FusedElementwiseChain.OP_MUL, FusedElementwiseChain.OP_ADD}),
                        Arguments.of(dtype, "materialized_product_boundary", new int[]{FusedElementwiseChain.OP_MUL,
                                FusedElementwiseChain.OP_ADD}),
                        Arguments.of(dtype, "mixed_double_floor_div", new int[]{FusedElementwiseChain.OP_FLOORDIV,
                                FusedElementwiseChain.OP_ADD}),
                        Arguments.of(dtype, "relu6_secondary_threshold", new int[]{FusedElementwiseChain.OP_RELU6,
                                FusedElementwiseChain.OP_ADD})));
    }

    /** sigmoid(x) * y + w: one unary member (FUSED_SIGMOID) and two binary members
     *  (FUSED_MUL, FUSED_ADD) -- the shape of a 3-member chain FusionPass fuses, mirroring
     *  FusedElementwiseChainDspParityTest#testMixedChain's proven-fusable pattern. */
    private static SDVariable buildChain(SameDiff sd, SDVariable x, SDVariable y, SDVariable w, int[] codes) {
        return sd.nn.fusedElementwiseChain("out", x, new SDVariable[]{y, w}, codes);
    }

    private static INDArray input(DataType dtype, int seed, long[] shape) {
        int n = 1;
        for (long d : shape) n *= d;
        double[] values = new double[n];
        for (int i = 0; i < n; i++) {
            values[i] = (i - n / 2.0) * 0.0625 + seed * 0.03125;
        }
        if (n > 5) {
            values[0] = seed == 100 ? 0.25 : seed == 200 ? 0.0 :
                    dtype == DataType.DOUBLE ? -Double.MIN_VALUE : -Float.MIN_VALUE;
            // FLOAT 3 / 0.6f rounds to 5 in f32, but native FloorDiv computes
            // in double and floors to 4. A mixed chain must retain that scope.
            values[5] = seed >= 100 ? 0.6 : 3.0;
            values[1] = -0.0;
            values[2] = 0.0;
            values[3] = Double.NaN;
            values[4] = Double.POSITIVE_INFINITY;
        }
        return storedInput(dtype, shape, values);
    }

    private static INDArray storedInput(DataType dtype, long[] shape, double... values) {
        try (INDArray source = Nd4j.createFromArray(values)) {
            INDArray cast = source.castTo(dtype);
            try {
                return cast.reshape(shape).dup('c');
            } finally {
                if (cast != source) cast.close();
            }
        }
    }

    private static void assertSameBits(INDArray expected, INDArray actual, DataType dtype, String message) {
        assertEquals(dtype, expected.dataType(), message + ": oracle dtype");
        assertEquals(dtype, actual.dataType(), message + ": compiled dtype");
        assertArrayEquals(expected.shape(), actual.shape(), message + ": shape");
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer expectedBytes = e.data().asNio();
            ByteBuffer actualBytes = a.data().asNio();
            int bytes = Math.toIntExact(e.length() * dtype.width());
            for (int i = 0; i < bytes; i++) {
                assertEquals(expectedBytes.get(i), actualBytes.get(i), message + ": storage byte " + i);
            }
        }
    }

    private static void assertCompiledBackend(SameDiff graph, String context) {
        assertCompiledBackend(graph, context, 1);
    }

    private static void selectTritonOnce(SameDiff graph, Map<String, INDArray> feeds, String... outputs) {
        graph.output(feeds, outputs);
        DspHandle handle = graph.dsp();
        DspPlanCompilation.requireCompiled(handle, "fused chain Triton selection");
        DspPlanCompilation.requireSegmentBackend(handle, TRITON_BACKEND);
        assertTrue(handle.numSegments() > 0, "no fused-chain segments");
        // One-time compiler selection before the target executions, not a forced
        // execution mode or cache invalidation inside the active replay loop.
        for (int i = 0; i < handle.numSegments(); i++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, TRITON_BACKEND);
            handle.invalidateSegmentCache(i);
        }
        // Invalidation restarts the compile cadence (the compiling call commits warmup output);
        // settle until every segment's Triton artifact has provably executed before replay checks.
        DspPlanCompilation.executeUntilLaneExecuted(handle, () -> graph.output(feeds, outputs),
                "fused chain Triton settle after override");
    }

    private static void assertCompiledBackend(SameDiff graph, String context, int expectedChains) {
        DspHandle handle = graph.dsp();
        DspPlanCompilation.requireCompiled(handle, context);
        assertTrue(handle.numSegments() > 0, context + ": no compiled plan segments");
        int compiledChains = 0;
        Set<Integer> compiledSlots = new HashSet<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertEquals(TRITON_BACKEND, handle.segmentCompiledBackend(i), context + ": segment " + i);
            String json = handle.segmentCompilationAudit(i);
            assertTrue(json != null && !json.isEmpty(), context + ": missing compilation audit");
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertEquals(TRITON_BACKEND, audit.get("compiledByBackend").getAsString(), context + ": " + json);
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                assertTrue(compiledSlots.add(op.get("slotIndex").getAsInt()), context + ": duplicate chain slot: " + op);
                assertEquals("fused_elementwise_chain", op.get("opName").getAsString(), context + ": " + op);
                assertTrue(op.get("wasCompiled").getAsBoolean() && !op.get("isNativeHandled").getAsBoolean(),
                        context + ": every chain must be compiled, not native-supplied: " + op);
                compiledChains++;
            }
        }
        assertEquals(expectedChains, compiledChains, context + ": every fused-chain op needs a compiled audit entry");
        assertEquals(0, handle.lastExecSegmentsFailed(), context + ": segment execution failed");
    }

    static Stream<Arguments> scalarStorageCases() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16).flatMap(dtype ->
                Stream.of(1.0003, 1.003, 0.10001, 0.6, 65520.1, -0.0, Double.MIN_VALUE,
                        Math.nextUp(1.00048828125), Math.nextUp(1.00390625),
                        Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN)
                        .map(value -> Arguments.of(dtype, value)));
    }

    @ParameterizedTest(name = "scalar_storage_{0}_{1}")
    @MethodSource("scalarStorageCases")
    void storedScalarSecondariesRetainNativeBoundaries(DataType dtype, double constant) {
        assumeTrue(isTritonAvailable());
        boolean compileAll = Nd4j.getEnvironment().tritonCompileAll();
        boolean dspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = storedInput(dtype, new long[]{8}, -1.0, 3.0, -0.0, 0.0,
                     Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, Double.NaN, Double.MIN_VALUE);
             INDArray secondary = Nd4j.scalar(dtype, constant);
             INDArray sum = Nd4j.exec(new FusedElementwiseChain(new INDArray[]{x, secondary}, null,
                     FusedElementwiseChain.OP_ADD))[0];
             INDArray quotient = Nd4j.exec(new FusedElementwiseChain(new INDArray[]{x, secondary}, null,
                     FusedElementwiseChain.OP_FLOORDIV))[0];
             SameDiff sd = SameDiff.create()) {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable in = sd.placeHolder("x", dtype, 8);
            // The graph owns its constant; keep the eager operand independently owned.
            SDVariable scalar = sd.constant("secondary", secondary.dup('c'));
            new FusedElementwiseChain(sd, in, new SDVariable[]{scalar},
                    new int[]{FusedElementwiseChain.OP_ADD}).outputVariable().rename("sum");
            new FusedElementwiseChain(sd, in, new SDVariable[]{scalar},
                    new int[]{FusedElementwiseChain.OP_FLOORDIV}).outputVariable().rename("quotient");
            sd.setOutputs("sum", "quotient");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            selectTritonOnce(sd, Map.of("x", x), "sum", "quotient");
            for (int replay = 0; replay < ITERATIONS; replay++) {
                Map<String, INDArray> actual = sd.output(Map.of("x", x), "sum", "quotient");
                assertSameBits(sum, actual.get("sum"), dtype, "add scalar=" + constant + " replay=" + replay);
                assertSameBits(quotient, actual.get("quotient"), dtype,
                        "double floorDiv scalar=" + constant + " replay=" + replay);
                assertCompiledBackend(sd, "stored scalar " + dtype + " " + constant + " replay=" + replay, 2);
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(compileAll);
            InferenceSession.setDynamicShapePlanEnabled(dspEnabled);
        }
    }

    static Stream<Arguments> clipStorageCases() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16).flatMap(dtype -> Stream.of(
                Arguments.of(dtype, -0.10001, 0.10001),
                Arguments.of(dtype, 1.0003, 1.003),
                Arguments.of(dtype, Math.nextUp(1.00048828125), 2.0),
                Arguments.of(dtype, Math.nextUp(1.00390625), 2.0),
                Arguments.of(dtype, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY)));
    }

    @ParameterizedTest(name = "clip_storage_{0}_{1}_{2}")
    @MethodSource("clipStorageCases")
    void clipTArgsBindAtNativeStorageBoundary(DataType dtype, double low, double high) {
        assumeTrue(isTritonAvailable());
        boolean compileAll = Nd4j.getEnvironment().tritonCompileAll();
        boolean dspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = storedInput(dtype, new long[]{8}, -2.0, 2.0, -0.0, 0.0,
                     Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, Double.NaN, 1.0);
             SameDiff sd = SameDiff.create()) {
            FusedElementwiseChain nativeOp = new FusedElementwiseChain(new INDArray[]{x}, null,
                    FusedElementwiseChain.OP_CLIP);
            nativeOp.addTArgument(low, high);
            try (INDArray expected = Nd4j.exec(nativeOp)[0]) {
                Nd4j.getEnvironment().setTritonCompileAll(true);
                InferenceSession.setDynamicShapePlanEnabled(true);
                SDVariable in = sd.placeHolder("x", dtype, 8);
                FusedElementwiseChain op = new FusedElementwiseChain(sd, in, FusedElementwiseChain.OP_CLIP);
                op.addTArgument(low, high);
                op.outputVariable().rename("out");
                sd.setOutputs("out");
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                selectTritonOnce(sd, Map.of("x", x), "out");
                for (int replay = 0; replay < ITERATIONS; replay++) {
                    assertSameBits(expected, sd.output(Map.of("x", x), "out").get("out"), dtype,
                            "clip bounds=" + low + "," + high + " replay=" + replay);
                    assertCompiledBackend(sd, "clip scalar " + dtype + " " + low + "," + high + " replay=" + replay);
                }
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(compileAll);
            InferenceSession.setDynamicShapePlanEnabled(dspEnabled);
        }
    }

    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("chainCases")
    void fusedChainUnderTritonModeMatchesEagerBitExact(DataType dtype, String chainName, int[] codes) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        final boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean dspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray y = input(dtype, 100, new long[]{8});
             INDArray w = input(dtype, 200, new long[]{8})) {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            InferenceSession.setDynamicShapePlanEnabled(true);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                // Artifact-native custom-op oracle at the tested storage dtype;
                // DSP stays enabled throughout, including baseline generation.
                try (INDArray xIn = input(dtype, iteration, X_SHAPE);
                     INDArray eager = Nd4j.exec(new FusedElementwiseChain(xIn, new INDArray[]{y, w}, codes))[0];
                     SameDiff dspGraph = SameDiff.create()) {
                    SDVariable x = dspGraph.placeHolder("x", dtype, X_SHAPE);
                    SDVariable yv = dspGraph.placeHolder("y", dtype, 8);
                    SDVariable wv = dspGraph.placeHolder("w", dtype, 8);
                    SDVariable out = buildChain(dspGraph, x, yv, wv, codes);
                    dspGraph.setOutputs(out.name());
                    dspGraph.setDspAutoCompileEnabled(true);
                    dspGraph.setDspNativeAutoCompileEnabled(true);

                    Map<String, INDArray> placeholders = new HashMap<>();
                    placeholders.put("x", xIn);
                    placeholders.put("y", y);
                    placeholders.put("w", w);
                    selectTritonOnce(dspGraph, placeholders, out.name());
                    for (int replay = 0; replay < ITERATIONS; replay++) {
                        INDArray actual = dspGraph.output(placeholders, out.name()).get(out.name());
                        assertSameBits(eager, actual, dtype,
                                dtype + " fused chain iteration " + iteration + ", replay " + replay);
                        assertCompiledBackend(dspGraph, dtype + " " + chainName + " replay=" + replay);
                    }
                }
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            InferenceSession.setDynamicShapePlanEnabled(dspEnabled);
        }
    }
}
