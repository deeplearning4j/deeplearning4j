package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/** Actual dispatch receipts, not a before/after guess from compilation state.
 * Initial setup/warmup is separate from the FOUR requested emitted invocations;
 * none of those four calls may be retried, skipped, or replaced by native output.
 */
class DspEmittedReplayAuditTest {
    static Stream<LaneUnderTest> lanes() {
        if (Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN) {
            return Stream.of(LaneUnderTest.VULKAN);
        }
        if (Nd4j.backends().isCudaAvailable()) {
            return Stream.of(LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX);
        }
        return Stream.of(LaneUnderTest.CPU_MLIR);
    }

    private static SameDiff graph(LaneUnderTest lane, boolean multiply) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 32);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, 32);
        if (multiply) x.mul("out", y); else x.add("out", y);
        sd.setGraphExecutionMode(lane.mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }

    private static JsonObject audit(DspHandle handle, int segment) {
        JsonObject result = new JsonParser().parse(handle.segmentCompilationAudit(segment)).getAsJsonObject();
        assertTrue(result.has("invocationGeneration"), "missing actual-dispatch audit: " + result);
        assertTrue(result.has("backendExecutionGeneration"), result.toString());
        for (JsonElement element : result.getAsJsonArray("operations")) {
            JsonObject op = element.getAsJsonObject();
            assertTrue(op.has("emittedExecutedThisInvocation"), result.toString());
            if (op.get("isNativeHandled").getAsBoolean() || !op.get("wasCompiled").getAsBoolean()
                    || !result.get("backendExecutedThisInvocation").getAsBoolean()) {
                assertFalse(op.get("emittedExecutedThisInvocation").getAsBoolean(),
                        "native/supplied/warmup/compile-only work masqueraded as emitted: " + result);
            }
        }
        return result;
    }

    private static JsonObject receipt(DspHandle handle, String opName) {
        for (int segment = 0; segment < handle.numSegments(); ++segment) {
            JsonObject result = audit(handle, segment);
            for (JsonElement element : result.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                if (opName.equals(op.get("opName").getAsString())
                        && op.get("emittedExecutedThisInvocation").getAsBoolean()) {
                    assertTrue(op.get("wasCompiled").getAsBoolean(), result.toString());
                    assertFalse(op.get("isNativeHandled").getAsBoolean(), result.toString());
                    assertEquals(result.get("invocationGeneration").getAsLong(),
                            result.get("backendExecutionGeneration").getAsLong(), result.toString());
                    assertFalse(result.get("executedByBackend").getAsString().isEmpty(), result.toString());
                    return result;
                }
            }
        }
        return null;
    }

    private static void prime(SameDiff sd, LaneUnderTest lane, LaneUnderTest.LanePin pin,
                              Map<String, INDArray> feeds, String op) {
        try {
            sd.output(feeds, "out");
        } catch (RuntimeException failure) {
            throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(op), "emitted invocation setup");
        }
        assertTrue(sd.dsp().isCompiled(), lane + ": no DSP plan");
        assertTrue(lane.selectForPlan(sd.dsp(), "emitted invocation setup").isEmpty(),
                lane + ": emitted setup must not decline");
        for (int setup = 0; setup < 12; ++setup) {
            sd.output(feeds, "out");
            if (receipt(sd.dsp(), op) != null
                    && sd.dsp().planPhase() >= PlanPhase.SHAPES_FROZEN.getNativeCode()) return;
        }
        fail(lane + ": bounded setup never delivered a frozen emitted artifact");
    }

    @ParameterizedTest(name = "four separate emitted generations: {0}")
    @MethodSource("lanes")
    void everyRequestedInvocationExecutesItsOwnEmittedArtifact(LaneUnderTest lane) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try (SameDiff sd = graph(lane, false);
             INDArray x = Nd4j.create(DataType.FLOAT, 32);
             INDArray y = Nd4j.create(DataType.FLOAT, 32);
             LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, "emitted invocation setup")) {
            x.assign(2); y.assign(3);
            Map<String, INDArray> feeds = Map.of("x", x, "y", y);
            prime(sd, lane, pin, feeds, "add");
            long previous = receipt(sd.dsp(), "add").get("invocationGeneration").getAsLong();
            for (int call = 0; call < 4; ++call) {
                x.assign(call + 7); y.assign(call + 13);
                INDArray actual = sd.output(feeds, "out").get("out");
                JsonObject current = receipt(sd.dsp(), "add");
                assertNotNull(current, lane + ": requested emitted call " + call + " did not execute");
                long generation = current.get("invocationGeneration").getAsLong();
                assertTrue(generation > previous, "stale/reused invocation receipt: " + current);
                String ownerTag = lane == LaneUnderTest.VULKAN ? "vulkan" : lane.tag.toLowerCase();
                assertTrue(current.get("executedByBackend").getAsString().toLowerCase()
                        .contains(ownerTag), current.toString());
                try (INDArray expected = x.add(y)) {
                    KernelCatalogComparison.assertBitExact("call " + call + ": " + current, expected, actual);
                }
                previous = generation;
            }
            for (int segment = 0; segment < sd.dsp().numSegments(); ++segment) {
                sd.dsp().invalidateSegmentCache(segment);
                JsonObject invalidated = audit(sd.dsp(), segment);
                assertFalse(invalidated.get("backendExecutedThisInvocation").getAsBoolean(),
                        "invalidated artifact retained a dispatch receipt: " + invalidated);
                assertEquals(previous, invalidated.get("invocationGeneration").getAsLong(),
                        "cache invalidation reset the plan generation");
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "plan-owned compile audit: {0}")
    @MethodSource("lanes")
    void anotherPlanCannotReplaceThisPlansArtifactAudit(LaneUnderTest lane) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try (SameDiff add = graph(lane, false); SameDiff mul = graph(lane, true);
             INDArray x = Nd4j.create(DataType.FLOAT, 32);
             INDArray y = Nd4j.create(DataType.FLOAT, 32);
             LaneUnderTest.LanePin addPin = lane.pinBeforeFirstCompile(add, "emitted invocation setup");
             LaneUnderTest.LanePin mulPin = lane.pinBeforeFirstCompile(mul, "emitted invocation setup")) {
            x.assign(3); y.assign(7);
            Map<String, INDArray> feeds = Map.of("x", x, "y", y);
            prime(add, lane, addPin, feeds, "add");
            JsonObject before = receipt(add.dsp(), "add");
            assertNotNull(before);
            prime(mul, lane, mulPin, feeds, "multiply");
            assertNotNull(receipt(mul.dsp(), "multiply"));
            JsonObject after = receipt(add.dsp(), "add");
            assertNotNull(after, "another plan replaced this plan's compilation audit");
            assertEquals(before, after, "other-plan compilation rewrote the first plan's receipt");
            for (int call = 0; call < 4; ++call) {
                INDArray sum = add.output(feeds, "out").get("out");
                assertNotNull(receipt(add.dsp(), "add"));
                INDArray product = mul.output(feeds, "out").get("out");
                assertNotNull(receipt(mul.dsp(), "multiply"));
                try (INDArray expectedSum = x.add(y); INDArray expectedProduct = x.mul(y)) {
                    KernelCatalogComparison.assertBitExact("parity", expectedSum, sum);
                    KernelCatalogComparison.assertBitExact("parity", expectedProduct, product);
                }
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    void nativeExecutionNeverPublishesAnEmittedReceipt() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create(); INDArray x = Nd4j.create(DataType.FLOAT, 32)) {
            sd.placeHolder("x", DataType.FLOAT, 32).add("out", 2.0);
            // Deliberate native CONTROL baseline, not a response to an emitted failure.
            sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            for (int call = 0; call < 8; ++call) {
                x.assign(call);
                INDArray out = sd.output(Map.of("x", x), "out").get("out");
                try (INDArray expected = x.add(2.0)) {
                    KernelCatalogComparison.assertBitExact("parity", expected, out);
                }
                assertTrue(sd.dsp().isCompiled());
                for (int segment = 0; segment < sd.dsp().numSegments(); ++segment) {
                    JsonObject current = audit(sd.dsp(), segment);
                    assertFalse(current.get("backendExecutedThisInvocation").getAsBoolean(),
                            "native execution acquired an emitted backend receipt: " + current);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
