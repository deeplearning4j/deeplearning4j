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
package org.nd4j.autodiff.samediff.dsp;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.random.custom.RandomGamma;
import org.nd4j.linalg.api.ops.random.custom.RandomPoisson;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Random-state contract (ADR 0126) of {@code random_gamma} and {@code random_poisson}.
 *
 * <p>Both read their seed argument through {@code helpers::applySeedArgument}: a nonzero seed
 * fixes the generator's states to {@code (seed, seed ^ 0xdeadbeef)} in place, and seed 0 (the
 * default built by every constructor used here) leaves the bound context generator alone, so the
 * fill draws from, and advances, {@code Nd4j.getRandom()} exactly as the token samplers do. A
 * fill draws element {@code e} from its own counter range of the generator and advances it once
 * per call ({@code rewindH}), so the draws do not depend on how CPU threads split the work and a
 * {@code setSeed} reproduces the whole fill.
 *
 * <p>On CUDA both ops declare {@code OP_TRAIT_STATEFUL} like every other random op, so a compiled
 * DSP plan captures them with the same device-resident (root, node) state and in-capture advance
 * kernel as {@code DspRandomOpReplayTest}'s normal fill: every replay draws fresh samples with no
 * host wait, and a host {@code setSeed} between replays reaches the next replay through a
 * stream-ordered device write.
 *
 * <p>The output type follows the native shape function on both paths: the D-argument, else the
 * alpha/lambda type. The Java ops must report that same type, not {@code FLOAT} unconditionally --
 * reporting {@code FLOAT} for every graph would make a DOUBLE or HALF SameDiff graph declare a type
 * its native output does not have; the plan tests run every type.
 */
@DisplayName("DSP gamma/poisson random-state replay")
public class DspGammaPoissonReplayTest {

    private static final int N = 256;
    private static final int WARMUP_STEPS = 12;
    private static final int SEQUENCE_STEPS = 16;
    private static final long SEED = 20261014L;
    private static final double ALPHA = 2.0;
    private static final double LAMBDA = 3.0;

    static Stream<DataType> dtypes() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF);
    }

    private static boolean cuda() {
        return Nd4j.backends().isCudaAvailable();
    }

    private static boolean vulkan() {
        return DspPlanCompilation.backendName().toLowerCase(Locale.ROOT).contains("vulkan");
    }

    private static void enableDsp(SameDiff g) {
        g.setDspAutoCompileEnabled(true);
        g.setDspNativeAutoCompileEnabled(true);
        g.setGraphExecutionMode(cuda() ? GraphExecutionMode.CUDA_GRAPHS : GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    private static double[] flat(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static void assertSequencesEqual(List<double[]> a, List<double[]> b, String message) {
        assertEquals(a.size(), b.size(), message + ": sequence length");
        for (int i = 0; i < a.size(); i++) {
            assertArrayEquals(a.get(i), b.get(i), 0.0, message + " at step " + i);
        }
    }

    private static boolean allStepsEqual(List<double[]> sequence) {
        double[] first = sequence.get(0);
        for (double[] step : sequence) {
            if (!Arrays.equals(step, first)) return false;
        }
        return true;
    }

    /**
     * Find the plan segment holding the random op and require it to be captured: capturable,
     * holding a replay handle, not failed. Mirrors
     * {@code DspRandomOpReplayTest#assertRandomSlotCaptured}.
     */
    private static int assertRandomSlotCaptured(SameDiff g) {
        String json = Nd4j.getNativeOps().getPlanSegmentsSummaryJson(DspPlanAssertions.getPlanHandleForQuery(g));
        JsonArray segments = new JsonParser().parse(json).getAsJsonArray();
        for (JsonElement element : segments) {
            JsonObject segment = element.getAsJsonObject();
            JsonObject ops = segment.getAsJsonObject("ops");
            if (ops == null) continue;
            boolean holdsRandomOp = false;
            for (Map.Entry<String, JsonElement> op : ops.entrySet()) {
                holdsRandomOp |= op.getKey().toLowerCase(Locale.ROOT).startsWith("random");
            }
            if (!holdsRandomOp) continue;
            int index = segment.get("index").getAsInt();
            String context = "segment " + index + " " + segment + "\n" + DspPlanAssertions.snapshotPlanState(g);
            assertTrue(segment.get("isCapturable").getAsBoolean(),
                    "the random op's segment must be capturable on CUDA (device-resident generator state): " + context);
            assertTrue(segment.get("hasReplayHandle").getAsBoolean(),
                    "the random op's segment must hold a captured replay handle: " + context);
            assertFalse(segment.get("compilationFailed").getAsBoolean(),
                    "the random op's segment must not have failed compilation/capture: " + context);
            assertFalse(DspPlanAssertions.isSegmentCaptureFailed(g, index),
                    "the random op's segment capture failed: " + context);
            return index;
        }
        throw new AssertionError("no plan segment contains the random op: " + json + "\n"
                + DspPlanAssertions.snapshotPlanState(g));
    }

    // ============================================================================================
    // random_gamma
    // ============================================================================================

    @ParameterizedTest(name = "random_gamma plan {0}")
    @MethodSource("dtypes")
    @Tag("dsp")
    @DisplayName("random_gamma: inside a compiled DSP plan, reseeding reproduces the sequence")
    void randomGammaDspPlanReplayReproducesAdvancesAndVaries(DataType dtype) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable shape = sd.constant("shape", Nd4j.createFromArray((long) N));
            SDVariable alpha = sd.constant("alpha", Nd4j.scalar(dtype, ALPHA));
            SDVariable output = new RandomGamma(sd, shape, alpha, null).outputVariable();
            assertEquals(dtype, output.dataType(), dtype + ": the graph must declare alpha's type for random_gamma");
            String out = output.name();
            enableDsp(sd);

            for (int i = 0; i < WARMUP_STEPS; i++) sd.output(Collections.emptyMap(), out);
            DspPlanCompilation.requireCompiled(sd.dsp(), "random_gamma plan warm-up");
            if (cuda() || vulkan()) assertRandomSlotCaptured(sd);

            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqA = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) {
                INDArray step = sd.output(Collections.emptyMap(), out).get(out);
                assertEquals(dtype, step.dataType(), dtype + ": random_gamma plan output type");
                seqA.add(flat(step));
            }
            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqB = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) {
                seqB.add(flat(sd.output(Collections.emptyMap(), out).get(out)));
            }

            assertSequencesEqual(seqA, seqB, dtype + ": random_gamma: reseeding must reproduce the plan's sequence");
            assertFalse(allStepsEqual(seqA), dtype + ": random_gamma: consecutive plan replays must vary");
        } finally {
            sd.close();
        }
    }

    @ParameterizedTest(name = "random_gamma {0}")
    @MethodSource("dtypes")
    @DisplayName("random_gamma: eager dtype coverage, reseeding reproduces, consecutive draws vary")
    void randomGammaEagerDtypeReproducesAdvancesAndVaries(DataType dtype) {
        INDArray shape = Nd4j.createFromArray((long) N);
        INDArray alpha = Nd4j.scalar(dtype, ALPHA);

        Nd4j.getRandom().setSeed(SEED);
        List<double[]> seqA = new ArrayList<>();
        for (int i = 0; i < SEQUENCE_STEPS; i++) {
            INDArray out = Nd4j.exec(new RandomGamma(shape, alpha, null))[0];
            assertEquals(dtype, out.dataType(), dtype + ": random_gamma output dtype must match alpha's dtype");
            seqA.add(flat(out));
        }
        Nd4j.getRandom().setSeed(SEED);
        List<double[]> seqB = new ArrayList<>();
        for (int i = 0; i < SEQUENCE_STEPS; i++) {
            seqB.add(flat(Nd4j.exec(new RandomGamma(shape, alpha, null))[0]));
        }

        assertSequencesEqual(seqA, seqB, dtype + ": reseeding Nd4j.getRandom() must reproduce the random_gamma sequence");
        assertFalse(allStepsEqual(seqA), dtype + ": consecutive random_gamma draws must vary");
    }

    // ============================================================================================
    // random_poisson
    // ============================================================================================

    @ParameterizedTest(name = "random_poisson plan {0}")
    @MethodSource("dtypes")
    @Tag("dsp")
    @DisplayName("random_poisson: inside a compiled DSP plan, reseeding reproduces the sequence")
    void randomPoissonDspPlanReplayReproducesAdvancesAndVaries(DataType dtype) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable shape = sd.constant("shape", Nd4j.createFromArray((long) N));
            SDVariable lambda = sd.constant("lambda", Nd4j.scalar(dtype, LAMBDA));
            SDVariable output = new RandomPoisson(sd, shape, lambda).outputVariable();
            assertEquals(dtype, output.dataType(), dtype + ": the graph must declare lambda's type for random_poisson");
            String out = output.name();
            enableDsp(sd);

            for (int i = 0; i < WARMUP_STEPS; i++) sd.output(Collections.emptyMap(), out);
            DspPlanCompilation.requireCompiled(sd.dsp(), "random_poisson plan warm-up");
            if (cuda() || vulkan()) assertRandomSlotCaptured(sd);

            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqA = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) {
                INDArray step = sd.output(Collections.emptyMap(), out).get(out);
                assertEquals(dtype, step.dataType(), dtype + ": random_poisson plan output type");
                seqA.add(flat(step));
            }
            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqB = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) {
                seqB.add(flat(sd.output(Collections.emptyMap(), out).get(out)));
            }

            assertSequencesEqual(seqA, seqB, dtype + ": random_poisson: reseeding must reproduce the plan's sequence");
            assertFalse(allStepsEqual(seqA), dtype + ": random_poisson: consecutive plan replays must vary");
        } finally {
            sd.close();
        }
    }

    @ParameterizedTest(name = "random_poisson {0}")
    @MethodSource("dtypes")
    @DisplayName("random_poisson: eager dtype coverage, reseeding reproduces, consecutive draws vary")
    void randomPoissonEagerDtypeReproducesAdvancesAndVaries(DataType dtype) {
        INDArray shape = Nd4j.createFromArray((long) N);
        INDArray lambda = Nd4j.scalar(dtype, LAMBDA);

        Nd4j.getRandom().setSeed(SEED);
        List<double[]> seqA = new ArrayList<>();
        for (int i = 0; i < SEQUENCE_STEPS; i++) {
            INDArray out = Nd4j.exec(new RandomPoisson(shape, lambda))[0];
            assertEquals(dtype, out.dataType(), dtype + ": random_poisson output dtype must match lambda's dtype");
            seqA.add(flat(out));
        }
        Nd4j.getRandom().setSeed(SEED);
        List<double[]> seqB = new ArrayList<>();
        for (int i = 0; i < SEQUENCE_STEPS; i++) {
            seqB.add(flat(Nd4j.exec(new RandomPoisson(shape, lambda))[0]));
        }

        assertSequencesEqual(seqA, seqB, dtype + ": reseeding Nd4j.getRandom() must reproduce the random_poisson sequence");
        assertFalse(allStepsEqual(seqA), dtype + ": consecutive random_poisson draws must vary");
    }
}
