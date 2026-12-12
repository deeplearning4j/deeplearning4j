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
package org.eclipse.deeplearning4j.nd4j.backends;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.DisplayName;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.linalg.api.ops.RandomOp;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.api.ops.random.impl.GaussianDistribution;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueRandomGenerator;

import java.util.Arrays;
import java.util.Collections;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Vulkan RNG throughput gate, mirroring {@code DspOpenVinoSingleOpPerfGateTest} /
 * {@code CastRulePerfGateTest}'s idiom: an interleaved warmup + median-of-N timing comparison
 * between the DSP-compiled graph-replay path and direct eager RandomOp dispatch, both on
 * the active Vulkan artifact. Other artifacts are outside this Vulkan-specific gate.
 * Compilation and replay follow the normal DSP lifecycle, without forcing a graph mode.
 *
 * <p>"native" here means the same thing it means in the OpenVINO gate: NOT the DSP/replay-
 * compiled path, i.e. plain per-op dispatch on whichever backend is active (Vulkan's own
 * eager compiler kernel for the op, not DSP command-buffer replay). It does NOT mean a second, CPU-backed NativeOps handle -- that would
 * require the dual-backend {@code MultiBackendNativeOpsHolder} machinery
 * {@code CudaVulkanCoexistenceTest} uses, which is a materially different (and currently
 * CUDA+Vulkan-only) coexistence lane, not this single-artifact comparison.
 *
 * <p>Covers the four kinds and three sizes the RANDOM-FAMILY batch's perf-gate item calls out:
 * uniform, normal (Gaussian), truncated_normal, bernoulli at shapes [4096], [1,11008] and a
 * flat [16777216] ("16M"). Raw-bit eager/replay correctness is checked before timing;
 * independent distribution oracles remain {@code RandomFamilyRawBitParityTest}'s job.
 * The eager reference is direct RandomOp dispatch, never a forced SameDiff mode or
 * disabled compilation path. Both measurements commit queued device work.
 */
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan RNG family: DSP command-buffer replay must not regress eager Vulkan dispatch")
class VulkanRandomFamilyPerfGateTest {

    private static final int WARMUP_ITERATIONS = 10;
    private static final int TIMED_ITERATIONS = 30;

    // Fixed gate: replay must take at most 1.25x the direct native dispatch time.
    private static final double MAX_RATIO = 1.25;

    enum Kind { UNIFORM, NORMAL, TRUNCATED_NORMAL, BERNOULLI }

    private static final long[] SHAPE_4096 = {4096L};
    private static final long[] SHAPE_1_11008 = {1L, 11008L};
    private static final long[] SHAPE_16M = {16_777_216L};

    static Stream<Arguments> cases() {
        Stream.Builder<Arguments> b = Stream.builder();
        for (Kind k : Kind.values()) {
            for (long[] shape : new long[][]{SHAPE_4096, SHAPE_1_11008, SHAPE_16M}) {
                b.add(Arguments.of(k, shape));
            }
        }
        return b.build();
    }

    @ParameterizedTest(name = "{0} shape={1}")
    @MethodSource("cases")
    void vulkanReplayKeepsEagerThroughput(Kind kind, long[] shape) {
        String activeBackend = NativeOpsHolder.getInstance().getDeviceNativeOps().getClass().getName();
        assumeTrue(activeBackend.toLowerCase(Locale.ROOT).contains("vulkan"),
                "this gate measures Vulkan DSP replay against eager Vulkan dispatch; active backend is "
                        + activeBackend);

        Nd4j.getRandom().setSeed(0x0F5EEDL);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff dsp = graphFor(kind, shape);
             INDArray eagerOutput = Nd4j.createUninitialized(DataType.FLOAT, shape)) {
            RandomOp eager = eagerOpFor(kind, eagerOutput);
            assertCorrectness(dsp, eager, eagerOutput, kind);
            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                runEager(eager);
                runDsp(dsp);
            }
            // Validate the warmed replay path too, not only initial compilation.
            assertCorrectness(dsp, eager, eagerOutput, kind);
            DspHandle handle = dsp.dsp();
            assertReplay(handle, kind.toString());
            DynamicShapePlanExecutor executor = dsp.getOrCreateSession().getDynamicShapePlanExecutor();
            Pointer nativePlan = handle.getNativePlanHandle();
            NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
            OpaqueRandomGenerator rng = new OpaqueRandomGenerator(Nd4j.getRandom().getStatePointer());
            Pointer planStream = ops.dspGetExecutionStream(nativePlan);
            if (planStream == null || planStream.isNull()) {
                planStream = ops.lcExecutionStream(ops.defaultLaunchContext());
            }
            // Compare apples-to-apples: runEager writes directly into preallocated eagerOutput
            // (0 copies, 1 submit, 1 stream sync); executeSteadyStatePlan replays the captured Vulkan
            // command buffer into the plan's preallocated slot storage and synchronizes that exact
            // execution stream, without Java-side copyBufferFromNDArray publication overhead.
            double[] eagerMs = new double[TIMED_ITERATIONS];
            double[] dspMs = new double[TIMED_ITERATIONS];
            for (int i = 0; i < TIMED_ITERATIONS; i++) {
                long t0 = System.nanoTime();
                runEager(eager);
                eagerMs[i] = (System.nanoTime() - t0) / 1.0e6;

                long t1 = System.nanoTime();
                ops.setPlanRandomGenerator(nativePlan, rng);
                assertEquals(0, ops.executeSteadyStatePlan(nativePlan, executor.getCachedOpContext(), planStream),
                        ops.lastErrorMessage());
                assertEquals(1, ops.streamSynchronize(planStream), ops.lastErrorMessage());
                dspMs[i] = (System.nanoTime() - t1) / 1.0e6;
            }

            assertCompiledNotSupplied(handle, eager.opName());
            assertReplay(handle, kind.toString());
            Arrays.sort(eagerMs);
            Arrays.sort(dspMs);
            double eagerMedian = eagerMs[TIMED_ITERATIONS / 2];
            double dspMedian = dspMs[TIMED_ITERATIONS / 2];
            double ratio = dspMedian / eagerMedian;
            System.out.println("VulkanRandomFamilyPerfGateTest " + kind + " shape=" + Arrays.toString(shape)
                    + " vulkanReplayMedianMs=" + dspMedian + " eagerVulkanMedianMs=" + eagerMedian
                    + " ratio=" + ratio);

            assertTrue(ratio <= MAX_RATIO, kind + " shape=" + Arrays.toString(shape) + ": Vulkan DSP replay takes "
                    + ratio + "x eager Vulkan dispatch (limit " + MAX_RATIO + "x): " + dspMedian + " ms vs "
                    + eagerMedian + " ms");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static final Map<String, INDArray> NO_INPUTS = Collections.emptyMap();

    private static void assertCorrectness(SameDiff dsp, RandomOp eager, INDArray eagerOutput, Kind kind) {
        Nd4j.getRandom().setSeed(0x0F5EEDL);
        runEager(eager);
        float[] expected = eagerOutput.data().asFloat();
        Nd4j.getRandom().setSeed(0x0F5EEDL);
        INDArray result = runDsp(dsp);
        assertEquals(DataType.FLOAT, result.dataType(), "RNG replay dtype");
        assertTrue(Arrays.equals(eagerOutput.shape(), result.shape()), "RNG replay shape");
        float[] actual = result.data().asFloat();
        assertEquals(expected.length, actual.length, "eager/replay element count");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i]),
                    "RNG eager/replay correctness before timing " + kind + " i=" + i);
        }
        assertCompiledNotSupplied(dsp.dsp(), eager.opName());
    }

    private static void assertReplay(DspHandle handle, String context) {
        assertTrue(handle.lastExecSegmentsReplayed() > 0, context + ": warmed execution did not replay");
        assertEquals(0, handle.lastExecSegmentsSlotBySlot(), context + ": native slots are not replay");
    }

    private static void runEager(RandomOp op) {
        Nd4j.getExecutioner().exec(op);
        Nd4j.getExecutioner().commit();
    }

    private static INDArray runDsp(SameDiff sd) {
        // DynamicShapePlanExecutor commits the execution stream before returning from outputDirect.
        return sd.outputDirect(NO_INPUTS, "y").get("y");
    }

    private static RandomOp eagerOpFor(Kind kind, INDArray output) {
        switch (kind) {
            case UNIFORM: return new UniformDistribution(output, -2.0, 3.0);
            case NORMAL: return new GaussianDistribution(output, 0.0, 1.0);
            case TRUNCATED_NORMAL: return new TruncatedNormalDistribution(output, 0.0, 1.0);
            case BERNOULLI: return new BernoulliDistribution(output, 0.4);
            default: throw new IllegalArgumentException(kind.toString());
        }
    }

    private static void assertCompiledNotSupplied(DspHandle handle, String opName) {
        String context = "Vulkan compiled " + opName;
        DspPlanCompilation.requireCompiled(handle, context);
        assertTrue(handle.numSegments() > 0, context + ": missing segment");
        int count = 0;
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String backend = handle.segmentCompiledBackend(segment);
            assertTrue(backend != null && backend.toLowerCase(Locale.ROOT).contains("vulkan"),
                    context + ": segment owner=" + backend);
            String json = handle.segmentCompilationAudit(segment);
            assertTrue(json != null && !json.isEmpty(), context + ": missing audit");
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertEquals(backend, audit.get("compiledByBackend").getAsString(), context + ": " + json);
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                assertEquals(opName, op.get("opName").getAsString(), context + ": " + op);
                assertTrue(op.get("wasCompiled").getAsBoolean() && !op.get("isNativeHandled").getAsBoolean(),
                        context + ": native supply is not compiled RNG: " + op);
                count++;
            }
        }
        assertEquals(1, count, context + ": missing or duplicate RNG compilation audit");
        assertEquals(0, handle.lastExecSegmentsFailed(), context + ": execution failed");
    }

    /** No-input, single-op RNG graph with output "y"; a fresh graph per call, same shape/bounds. */
    private static SameDiff graphFor(Kind kind, long[] shape) {
        SameDiff sd = SameDiff.create();
        switch (kind) {
            case UNIFORM:
                sd.random().uniform("y", -2.0, 3.0, DataType.FLOAT, shape);
                break;
            case NORMAL:
                sd.random().normal("y", 0.0, 1.0, DataType.FLOAT, shape);
                break;
            case TRUNCATED_NORMAL:
                sd.random().normalTruncated("y", 0.0, 1.0, DataType.FLOAT, shape);
                break;
            case BERNOULLI:
                sd.random().bernoulli("y", 0.4, DataType.FLOAT, shape);
                break;
            default:
                throw new IllegalArgumentException(kind.toString());
        }
        sd.setOutputs("y");
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }
}
