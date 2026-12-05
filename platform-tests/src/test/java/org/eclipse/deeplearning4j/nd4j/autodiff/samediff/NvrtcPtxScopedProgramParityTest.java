/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Igamma;
import org.nd4j.linalg.api.ops.custom.Igammac;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Real GPU consumers of shared per-member precision and storage/contraction boundaries. */
@Tag("dsp")
class NvrtcPtxScopedProgramParityTest {
    static Stream<Arguments> programs() {
        return Stream.of("NVRTC", "PTX Template").flatMap(backend ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16).flatMap(dtype ->
                        Stream.of(
                                Arguments.of(backend, dtype, "mul_add", new int[]{
                                        FusedElementwiseChain.OP_MUL, FusedElementwiseChain.OP_ADD}),
                                Arguments.of(backend, dtype, "f64_to_storage", new int[]{
                                        FusedElementwiseChain.OP_FLOORDIV}),
                                Arguments.of(backend, dtype, "mixed_scopes", new int[]{
                                        FusedElementwiseChain.OP_FLOORDIV, FusedElementwiseChain.OP_MUL,
                                        FusedElementwiseChain.OP_ADD}))));
    }


    static Stream<Arguments> boundedLoops() {
        return Stream.of("NVRTC", "PTX Template").flatMap(backend ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16).flatMap(dtype ->
                        Stream.of(false, true).map(upper -> Arguments.of(backend, dtype, upper))));
    }

    private static INDArray boundedInput(DataType dtype, double[] data) {
        INDArray raw = Nd4j.createFromArray(data);
        if (raw.dataType() == dtype) return raw;
        try (INDArray owned = raw) {
            return owned.castTo(dtype);
        }
    }

    @ParameterizedTest(name = "{0}/{1}/upper={2}")
    @MethodSource("boundedLoops")
    void boundedLoopKeepsDoubleCarriedState(String backend, DataType dtype, boolean upper) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires nd4j-cuda-12.9");
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        String context = backend + "/" + dtype + "/upper=" + upper;
        // Both convergence algorithms, near their crossover and at long tails.
        try (INDArray a = boundedInput(dtype, new double[]{0.5, 1, 2, 20, 100, 100, 2, 20});
             INDArray x = boundedInput(dtype, new double[]{0.125, 0.25, 1.5, 19.5, 99.5, 120, 6, 45});
             INDArray expected = Nd4j.exec(upper ? new Igammac(a, x) : new Igamma(a, x))[0];
             SameDiff sd = SameDiff.create()) {
            SDVariable av = sd.placeHolder("a", dtype, a.shape());
            SDVariable xv = sd.placeHolder("x", dtype, x.shape());
            SDVariable staged = av.mul(1.0);
            (upper ? new Igammac(sd, staged, xv).outputVariable()
                    : new Igamma(sd, staged, xv).outputVariable()).rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            InferenceSession.setDynamicShapePlanEnabled(true);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("a", a);
            feeds.put("x", x);
            sd.output(feeds, "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, context);
            String opName = sd.getVariableOutputOp("out").opName();
            String verdict = laneUnderTest(backend).coverageVerdict(opName, dtype);
            if ("DECLINE".equals(verdict)) {
                // The registry does not admit the convergence loop to this lane: it runs native on
                // the plan as its own mode compiled it, still exact on every replay.
                for (int replay = 0; replay < 4; ++replay) {
                    assertBits(expected, sd.output(feeds, "out").get("out"), context + " native replay=" + replay);
                }
                assertCentralVerdict(handle, backend, opName, dtype, verdict, context);
                return;
            }
            DspPlanCompilation.requireSegmentBackend(handle, backend);
            for (int s = 0; s < handle.numSegments(); ++s) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, backend);
                handle.invalidateSegmentCache(s);
            }
            INDArray settled = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, "out").get("out"), context);
            assertBits(expected, settled, context + " settle");
            for (int replay = 0; replay < 4; ++replay) {
                assertBits(expected, sd.output(feeds, "out").get("out"), context + " replay=" + replay);
                for (int s = 0; s < handle.numSegments(); ++s) {
                    assertEquals(backend, handle.segmentCompiledBackend(s), context);
                }
                assertEquals(0, handle.lastExecSegmentsFailed(), context);
                assertCentralVerdict(handle, backend, opName, dtype, verdict, context + " replay=" + replay);
            }
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static INDArray input(DataType dtype, int operand) {
        // The first product has a nonzero FMA residual but a rounded product of
        // exactly one. Include storage boundaries, signed zero and denormals.
        double[] x = {1.0000001192092896, -1.0000001192092896, 1.00048828125, 1.00390625,
                -0.0, 0.0, Float.MIN_VALUE, Double.MIN_VALUE,
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN, 65504.0};
        double[] y = {0.9999998807907104, 0.9999998807907104, 1.0003, 1.003,
                1.0, -1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.6};
        double[] z = {-1.0, 1.0, -1.0, -1.0, -0.0, 0.0, 0.0, 0.0,
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, 1.0, -65504.0};
        double[] values = operand == 0 ? x : operand == 1 ? y : z;
        try (INDArray source = Nd4j.createFromArray(values)) {
            INDArray cast = source.castTo(dtype);
            try {
                return cast.dup('c');
            } finally {
                if (cast != source) cast.close();
            }
        }
    }

    private static void assertBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer eb = e.data().asNio();
            ByteBuffer ab = a.data().asNio();
            int bytes = Math.toIntExact(e.length() * e.dataType().width());
            for (int i = 0; i < bytes; ++i)
                assertEquals(eb.get(i), ab.get(i), context + ": storage byte " + i);
        }
    }

    private static LaneUnderTest laneUnderTest(String backend) {
        return backend.equals("PTX Template") ? LaneUnderTest.PTX : LaneUnderTest.NVRTC;
    }

    /** Holds {@code opName} to the central registry's verdict for its row at {@code dtype}. */
    private static void assertCentralVerdict(DspHandle handle, String backend, String opName, DataType dtype,
                                             String verdict, String context) {
        LaneUnderTest lane = laneUnderTest(backend);
        lane.assertCoverageVerdict(handle, opName, verdict, null, new ArrayList<>(), null,
                lane.coverageContext(context, opName, dtype, verdict));
    }

    /**
     * Every segment is the requested lane's clean compile with exactly one audit entry, the fused
     * op itself; an EMIT verdict compiles it into the lane's body, a SUPPLY verdict runs it native
     * inside the lane's plan.
     */
    private static void assertCompiled(DspHandle handle, String backend, DataType dtype, String verdict,
                                       String context) {
        Set<Integer> slots = new HashSet<>();
        for (int s = 0; s < handle.numSegments(); ++s) {
            assertEquals(backend, handle.segmentCompiledBackend(s), context);
            String json = handle.segmentCompilationAudit(s);
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertEquals(backend, audit.get("compiledByBackend").getAsString(), context + ": " + json);
            assertFalse(audit.get("compilationFailed").getAsBoolean(), context + ": " + json);
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                assertTrue(slots.add(op.get("slotIndex").getAsInt()), context + ": duplicate slot " + op);
                assertEquals(FUSED_CHAIN, op.get("opName").getAsString(), context + ": " + op);
            }
        }
        assertEquals(1, slots.size(), context + ": the actual fused op needs one audit entry");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        assertCentralVerdict(handle, backend, FUSED_CHAIN, dtype, verdict, context);
    }

    private static final String FUSED_CHAIN = "fused_elementwise_chain";

    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("programs")
    void sharedProgramIsCompiledAndBitExact(String backend, DataType dtype, String name, int[] ops) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires nd4j-cuda-12.9");
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        try (INDArray x = input(dtype, 0); INDArray y = input(dtype, 1); INDArray z = input(dtype, 2);
             SameDiff sd = SameDiff.create()) {
            INDArray[] secondaries = new INDArray[ops.length];
            for (int i = 0; i < secondaries.length; ++i) secondaries[i] = i == ops.length - 1 && ops.length > 1 ? z : y;
            // Direct native custom-op execution is the oracle, never another
            // compiler graph or a FLOAT oracle recast to low storage afterward.
            try (INDArray expected = Nd4j.exec(new FusedElementwiseChain(x, secondaries, ops))[0]) {
                SDVariable in = sd.placeHolder("x", dtype, x.shape());
                SDVariable[] secondaryVariables = new SDVariable[secondaries.length];
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", x);
                for (int i = 0; i < secondaries.length; ++i) {
                    String key = "s" + i;
                    secondaryVariables[i] = sd.placeHolder(key, dtype, secondaries[i].shape());
                    feeds.put(key, secondaries[i]);
                }
                new FusedElementwiseChain(sd, in, secondaryVariables, ops).outputVariable().rename("out");
                sd.setOutputs("out");
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.output(feeds, "out");
                DspHandle handle = sd.dsp();
                String context = backend + "/" + dtype + "/" + name;
                DspPlanCompilation.requireCompiled(handle, backend + "/" + name);
                String verdict = laneUnderTest(backend).coverageVerdict(FUSED_CHAIN, dtype);
                if ("DECLINE".equals(verdict)) {
                    // The registry does not admit this program to the lane: it runs native on the
                    // plan as its own mode compiled it, still exact on every replay.
                    for (int replay = 0; replay < 8; ++replay) {
                        assertBits(expected, sd.output(feeds, "out").get("out"), context + " native replay=" + replay);
                    }
                    assertCentralVerdict(handle, backend, FUSED_CHAIN, dtype, verdict, context);
                    return;
                }
                DspPlanCompilation.requireSegmentBackend(handle, backend);
                assertTrue(handle.numSegments() > 0, "a compiled segment is required");
                // Select a compiler once, before measured replay. Do not force
                // GraphExecutionMode or repeatedly invalidate active plans.
                for (int s = 0; s < handle.numSegments(); ++s) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, backend);
                    handle.invalidateSegmentCache(s);
                }
                // Invalidation restarts the DSP compile cadence (the compiling call commits its
                // warmup output); settle until the overridden lane's artifact provably executed.
                INDArray settled = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, "out").get("out"), context + " settle");
                assertBits(expected, settled, context + " settle");
                for (int replay = 0; replay < 8; ++replay) {
                    INDArray actual = sd.output(feeds, "out").get("out");
                    assertBits(expected, actual, context + " replay=" + replay);
                    assertCompiled(handle, backend, dtype, verdict, context + " replay=" + replay);
                }
            }
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }
}
