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
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopKSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopPSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * Random-state contract (ADR 0126, "Seeds" section) of the four token samplers: {@code
 * gpu_top_k_sample}, {@code gpu_top_p_sample}, {@code token_sample} and {@code xtc_filter}.
 *
 * <p>Every sampler reads its own {@code seed} int argument the same way: a positive seed fixes
 * the draw from a generator keyed only by that seed, independent of {@code Nd4j.getRandom()}'s
 * state; a seed {@code <= 0} draws from, and advances, the thread's {@code Nd4j.getRandom()}
 * generator, so {@code setSeed} reproduces the draw and every call advances it to a fresh one.
 * {@code gpu_top_k_sample}/{@code gpu_top_p_sample} draw one value per row and advance by the row
 * count; {@code token_sample}/{@code xtc_filter} draw one root per call ({@code
 * tokenSampleContextRoot}) and advance by exactly one step, deriving every row's value from that
 * root ({@code tokenSampleUniform}). A greedy selection (temperature {@code <= 0} and no top-k/
 * top-p) and an {@code xtc_filter} call with {@code xtcProbability <= 0} read no randomness at
 * all. {@code gpu_top_k_sample}/{@code gpu_top_p_sample} also accept explicit uniforms, which
 * bypass the generator entirely regardless of the seed argument.
 *
 * <p>The generator's node state ({@code Nd4j.getRandom().nodeState()}) changes under {@code
 * rewindH} in a way that depends on the prior state, not a simple increment, so "the generator
 * advanced" is asserted as "the (root, node) pair changed", and "the generator was not touched"
 * as "the pair is bit-for-bit identical" -- both exact, non-flaky comparisons.
 */
public class TokenSamplerRandomStateTest {

    private static final int VOCAB = 8;
    private static final int BATCH = 8;
    /** Consecutive draws compared for the reseed-reproduces / consecutive-steps-differ checks. */
    private static final int SEQUENCE_STEPS = 16;
    /** Plan executions before the measured window: enough to pass warm-up, freeze and capture. */
    private static final int WARMUP_STEPS = 12;
    private static final long SEED = 20261014L;
    private static final double XTC_PROBABILITY = 0.5;
    /** Comfortably below the near-uniform softmax (~1/VOCAB = 0.125) of the small logits used here. */
    private static final double XTC_THRESHOLD = 0.05;

    @FunctionalInterface
    private interface SeedRunner {
        double[] run(long opSeed);
    }

    // ------------------------------------------------------------------------------------------
    // Shared helpers
    // ------------------------------------------------------------------------------------------

    private static boolean cuda() {
        return Nd4j.backends().isCudaAvailable();
    }

    static Stream<GraphExecutionMode> modes() {
        return cuda() ? Stream.of(GraphExecutionMode.AUTO, GraphExecutionMode.CUDA_GRAPHS)
                : Stream.of(GraphExecutionMode.AUTO);
    }

    static Stream<DataType> floatDtypes() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16);
    }

    private static void enableDsp(SameDiff sd, GraphExecutionMode mode) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(mode);
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    private static INDArray randomLogits(Random rng, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = (rng.nextFloat() * 2f - 1f) * 0.3f;
        return Nd4j.create(values, shape, 'c');
    }

    private static long[] rngState() {
        return new long[]{Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState()};
    }

    private static double[] flat(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static List<double[]> drawSequence(long ambientSeed, int steps, SeedRunner runner, long opSeed) {
        Nd4j.getRandom().setSeed(ambientSeed);
        List<double[]> sequence = new ArrayList<>(steps);
        for (int i = 0; i < steps; i++) {
            sequence.add(runner.run(opSeed));
        }
        return sequence;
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

    // ============================================================================================
    // gpu_top_k_sample
    // ============================================================================================

    @Test
    @DisplayName("gpu_top_k_sample: seed <= 0 advances Nd4j.getRandom(), reseeding reproduces the sequence, steps vary")
    void gpuTopKSampleSeedLessEqualZeroReproducesAdvancesAndVaries() {
        Random rng = new Random(SEED + 1);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        SeedRunner runner = opSeed -> flat(Nd4j.exec(new GpuTopKSample(logits, 4, 1.0, opSeed))[0]);
        for (long opSeed : new long[]{0L, -1L, -7L}) {
            Nd4j.getRandom().setSeed(SEED);
            long[] before = rngState();
            runner.run(opSeed);
            assertFalse(Arrays.equals(before, rngState()),
                    "gpu_top_k_sample seed " + opSeed + " must advance Nd4j.getRandom()");

            List<double[]> seqA = drawSequence(SEED, SEQUENCE_STEPS, runner, opSeed);
            List<double[]> seqB = drawSequence(SEED, SEQUENCE_STEPS, runner, opSeed);
            assertSequencesEqual(seqA, seqB,
                    "gpu_top_k_sample seed " + opSeed + ": reseeding must reproduce the sequence");
            assertFalse(allStepsEqual(seqA),
                    "gpu_top_k_sample seed " + opSeed + ": consecutive draws must vary");
        }
    }

    @Test
    @DisplayName("gpu_top_k_sample: a positive seed fixes the draw and never touches Nd4j.getRandom()")
    void gpuTopKSamplePositiveSeedIsFixedAndGeneratorUnchanged() {
        Random rng = new Random(SEED + 2);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new GpuTopKSample(logits, 4, 1.0, 42L))[0].dup();
        assertArrayEquals(before, rngState(), "a positive seed must not touch Nd4j.getRandom()");
        Nd4j.getRandom().setSeed(SEED + 999);
        long[] reseeded = rngState();
        INDArray second = Nd4j.exec(new GpuTopKSample(logits, 4, 1.0, 42L))[0].dup();
        assertArrayEquals(reseeded, rngState(), "a positive seed must not touch Nd4j.getRandom() (2nd call)");
        assertEquals(first, second, "a positive seed must fix the draw regardless of the context generator's state");
    }

    @Test
    @DisplayName("gpu_top_k_sample: greedy (temperature<=0, k<=0) reads no randomness")
    void gpuTopKSampleGreedyDoesNotTouchGenerator() {
        Random rng = new Random(SEED + 3);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new GpuTopKSample(logits, 0, 0.0, 0L))[0].dup();
        assertArrayEquals(before, rngState(), "greedy gpu_top_k_sample must not touch the generator");
        INDArray second = Nd4j.exec(new GpuTopKSample(logits, 0, 0.0, 0L))[0].dup();
        assertArrayEquals(before, rngState(), "greedy gpu_top_k_sample must not touch the generator (2nd call)");
        assertEquals(first, second, "greedy selection must be deterministic for fixed logits");
    }

    @Test
    @DisplayName("gpu_top_k_sample: supplied uniforms bypass the generator entirely")
    void gpuTopKSampleSuppliedUniformsDoesNotTouchGenerator() {
        Random rng = new Random(SEED + 4);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        INDArray uniforms = Nd4j.create(DataType.FLOAT, BATCH);
        for (int b = 0; b < BATCH; b++) uniforms.putScalar(b, (b + 0.5) / BATCH);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new GpuTopKSample(logits, uniforms, 4, 1.0))[0].dup();
        assertArrayEquals(before, rngState(), "supplied uniforms must not touch the generator");
        INDArray second = Nd4j.exec(new GpuTopKSample(logits, uniforms, 4, 1.0))[0].dup();
        assertArrayEquals(before, rngState(), "supplied uniforms must not touch the generator (2nd call)");
        assertEquals(first, second, "the same uniforms must reproduce the same draw");
    }

    @ParameterizedTest(name = "gpu_top_k_sample {0}")
    @MethodSource("floatDtypes")
    @DisplayName("gpu_top_k_sample: dtype coverage")
    void gpuTopKSampleDtypeCoverage(DataType dtype) {
        Random rng = new Random(SEED + 5);
        INDArray logits = randomLogits(rng, BATCH, VOCAB).castTo(dtype);
        Nd4j.getRandom().setSeed(SEED);
        INDArray[] firstOut = Nd4j.exec(new GpuTopKSample(logits, 4, 1.0, 0L));
        assertEquals(DataType.INT64, firstOut[0].dataType(), dtype + ": token ids must be INT64");
        assertEquals(dtype, firstOut[1].dataType(), dtype + ": probabilities must stay in the logits dtype");
        double[] first = flat(firstOut[0]);
        Nd4j.getRandom().setSeed(SEED);
        double[] second = flat(Nd4j.exec(new GpuTopKSample(logits, 4, 1.0, 0L))[0]);
        assertArrayEquals(first, second, 0.0, dtype + ": reseeding must reproduce the draw");
    }

    @ParameterizedTest(name = "gpu_top_k_sample {0}")
    @MethodSource("modes")
    @Tag("dsp")
    @DisplayName("gpu_top_k_sample: inside a compiled DSP plan, reseeding reproduces the sequence")
    void gpuTopKSampleDspPlanReplay(GraphExecutionMode mode) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable logitsVar = sd.placeHolder("logits", DataType.FLOAT, BATCH, VOCAB);
            String out = new GpuTopKSample(sd, logitsVar, 4, 1.0, 0L).outputVariables()[0].name();
            enableDsp(sd, mode);
            Random rng = new Random(SEED + 6);
            Map<String, INDArray> ph = Collections.singletonMap("logits", randomLogits(rng, BATCH, VOCAB));

            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < WARMUP_STEPS; i++) sd.output(ph, out);
            DspPlanCompilation.requireCompiled(sd.dsp(), "gpu_top_k_sample plan " + mode);

            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqA = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) seqA.add(flat(sd.output(ph, out).get(out)));
            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqB = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) seqB.add(flat(sd.output(ph, out).get(out)));

            assertSequencesEqual(seqA, seqB, mode + ": reseeding must reproduce the plan's sequence");
            assertFalse(allStepsEqual(seqA), mode + ": consecutive plan replays must vary");
        } finally {
            sd.close();
        }
    }

    // ============================================================================================
    // gpu_top_p_sample
    // ============================================================================================

    @Test
    @DisplayName("gpu_top_p_sample: seed <= 0 advances Nd4j.getRandom(), reseeding reproduces the sequence, steps vary")
    void gpuTopPSampleSeedLessEqualZeroReproducesAdvancesAndVaries() {
        Random rng = new Random(SEED + 11);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        SeedRunner runner = opSeed -> flat(Nd4j.exec(new GpuTopPSample(logits, 0.75, 1.0, opSeed))[0]);
        for (long opSeed : new long[]{0L, -1L, -7L}) {
            Nd4j.getRandom().setSeed(SEED);
            long[] before = rngState();
            runner.run(opSeed);
            assertFalse(Arrays.equals(before, rngState()),
                    "gpu_top_p_sample seed " + opSeed + " must advance Nd4j.getRandom()");

            List<double[]> seqA = drawSequence(SEED, SEQUENCE_STEPS, runner, opSeed);
            List<double[]> seqB = drawSequence(SEED, SEQUENCE_STEPS, runner, opSeed);
            assertSequencesEqual(seqA, seqB,
                    "gpu_top_p_sample seed " + opSeed + ": reseeding must reproduce the sequence");
            assertFalse(allStepsEqual(seqA),
                    "gpu_top_p_sample seed " + opSeed + ": consecutive draws must vary");
        }
    }

    @Test
    @DisplayName("gpu_top_p_sample: a positive seed fixes the draw and never touches Nd4j.getRandom()")
    void gpuTopPSamplePositiveSeedIsFixedAndGeneratorUnchanged() {
        Random rng = new Random(SEED + 12);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new GpuTopPSample(logits, 0.75, 1.0, 42L))[0].dup();
        assertArrayEquals(before, rngState(), "a positive seed must not touch Nd4j.getRandom()");
        Nd4j.getRandom().setSeed(SEED + 999);
        long[] reseeded = rngState();
        INDArray second = Nd4j.exec(new GpuTopPSample(logits, 0.75, 1.0, 42L))[0].dup();
        assertArrayEquals(reseeded, rngState(), "a positive seed must not touch Nd4j.getRandom() (2nd call)");
        assertEquals(first, second, "a positive seed must fix the draw regardless of the context generator's state");
    }

    @Test
    @DisplayName("gpu_top_p_sample: greedy (temperature<=0, p<=0) reads no randomness")
    void gpuTopPSampleGreedyDoesNotTouchGenerator() {
        Random rng = new Random(SEED + 13);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new GpuTopPSample(logits, 0.0, 0.0, 0L))[0].dup();
        assertArrayEquals(before, rngState(), "greedy gpu_top_p_sample must not touch the generator");
        INDArray second = Nd4j.exec(new GpuTopPSample(logits, 0.0, 0.0, 0L))[0].dup();
        assertArrayEquals(before, rngState(), "greedy gpu_top_p_sample must not touch the generator (2nd call)");
        assertEquals(first, second, "greedy selection must be deterministic for fixed logits");
    }

    @Test
    @DisplayName("gpu_top_p_sample: supplied uniforms bypass the generator entirely")
    void gpuTopPSampleSuppliedUniformsDoesNotTouchGenerator() {
        Random rng = new Random(SEED + 14);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        INDArray uniforms = Nd4j.create(DataType.FLOAT, BATCH);
        for (int b = 0; b < BATCH; b++) uniforms.putScalar(b, (b + 0.5) / BATCH);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new GpuTopPSample(logits, uniforms, 0.75, 1.0))[0].dup();
        assertArrayEquals(before, rngState(), "supplied uniforms must not touch the generator");
        INDArray second = Nd4j.exec(new GpuTopPSample(logits, uniforms, 0.75, 1.0))[0].dup();
        assertArrayEquals(before, rngState(), "supplied uniforms must not touch the generator (2nd call)");
        assertEquals(first, second, "the same uniforms must reproduce the same draw");
    }

    @ParameterizedTest(name = "gpu_top_p_sample {0}")
    @MethodSource("floatDtypes")
    @DisplayName("gpu_top_p_sample: dtype coverage")
    void gpuTopPSampleDtypeCoverage(DataType dtype) {
        Random rng = new Random(SEED + 15);
        INDArray logits = randomLogits(rng, BATCH, VOCAB).castTo(dtype);
        Nd4j.getRandom().setSeed(SEED);
        INDArray[] firstOut = Nd4j.exec(new GpuTopPSample(logits, 0.75, 1.0, 0L));
        assertEquals(DataType.INT64, firstOut[0].dataType(), dtype + ": token ids must be INT64");
        assertEquals(dtype, firstOut[1].dataType(), dtype + ": probabilities must stay in the logits dtype");
        double[] first = flat(firstOut[0]);
        Nd4j.getRandom().setSeed(SEED);
        double[] second = flat(Nd4j.exec(new GpuTopPSample(logits, 0.75, 1.0, 0L))[0]);
        assertArrayEquals(first, second, 0.0, dtype + ": reseeding must reproduce the draw");
    }

    @ParameterizedTest(name = "gpu_top_p_sample {0}")
    @MethodSource("modes")
    @Tag("dsp")
    @DisplayName("gpu_top_p_sample: inside a compiled DSP plan, reseeding reproduces the sequence")
    void gpuTopPSampleDspPlanReplay(GraphExecutionMode mode) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable logitsVar = sd.placeHolder("logits", DataType.FLOAT, BATCH, VOCAB);
            String out = new GpuTopPSample(sd, logitsVar, 0.75, 1.0, 0L).outputVariables()[0].name();
            enableDsp(sd, mode);
            Random rng = new Random(SEED + 16);
            Map<String, INDArray> ph = Collections.singletonMap("logits", randomLogits(rng, BATCH, VOCAB));

            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < WARMUP_STEPS; i++) sd.output(ph, out);
            DspPlanCompilation.requireCompiled(sd.dsp(), "gpu_top_p_sample plan " + mode);

            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqA = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) seqA.add(flat(sd.output(ph, out).get(out)));
            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqB = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) seqB.add(flat(sd.output(ph, out).get(out)));

            assertSequencesEqual(seqA, seqB, mode + ": reseeding must reproduce the plan's sequence");
            assertFalse(allStepsEqual(seqA), mode + ": consecutive plan replays must vary");
        } finally {
            sd.close();
        }
    }

    // ============================================================================================
    // token_sample
    // ============================================================================================

    @Test
    @DisplayName("token_sample: seed <= 0 advances Nd4j.getRandom(), reseeding reproduces the sequence, steps vary")
    void tokenSampleSeedLessEqualZeroReproducesAdvancesAndVaries() {
        Random rng = new Random(SEED + 21);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        SeedRunner runner = opSeed -> flat(Nd4j.exec(new TokenSample(logits, 1.0, 0, 0.0, opSeed))[0]);
        for (long opSeed : new long[]{0L, -1L, -7L}) {
            Nd4j.getRandom().setSeed(SEED);
            long[] before = rngState();
            runner.run(opSeed);
            assertFalse(Arrays.equals(before, rngState()),
                    "token_sample seed " + opSeed + " must advance Nd4j.getRandom()");

            List<double[]> seqA = drawSequence(SEED, SEQUENCE_STEPS, runner, opSeed);
            List<double[]> seqB = drawSequence(SEED, SEQUENCE_STEPS, runner, opSeed);
            assertSequencesEqual(seqA, seqB,
                    "token_sample seed " + opSeed + ": reseeding must reproduce the sequence");
            assertFalse(allStepsEqual(seqA),
                    "token_sample seed " + opSeed + ": consecutive draws must vary");
        }
    }

    @Test
    @DisplayName("token_sample: a positive seed fixes the draw and never touches Nd4j.getRandom()")
    void tokenSamplePositiveSeedIsFixedAndGeneratorUnchanged() {
        Random rng = new Random(SEED + 22);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new TokenSample(logits, 1.0, 0, 0.0, 42L))[0].dup();
        assertArrayEquals(before, rngState(), "a positive seed must not touch Nd4j.getRandom()");
        Nd4j.getRandom().setSeed(SEED + 999);
        long[] reseeded = rngState();
        INDArray second = Nd4j.exec(new TokenSample(logits, 1.0, 0, 0.0, 42L))[0].dup();
        assertArrayEquals(reseeded, rngState(), "a positive seed must not touch Nd4j.getRandom() (2nd call)");
        assertEquals(first, second, "a positive seed must fix the draw regardless of the context generator's state");
    }

    @Test
    @DisplayName("token_sample: greedy (temperature<=0, topK<=0, topP<=0) reads no randomness")
    void tokenSampleGreedyDoesNotTouchGenerator() {
        Random rng = new Random(SEED + 23);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new TokenSample(logits))[0].dup();
        assertArrayEquals(before, rngState(), "greedy token_sample must not touch the generator");
        INDArray second = Nd4j.exec(new TokenSample(logits))[0].dup();
        assertArrayEquals(before, rngState(), "greedy token_sample must not touch the generator (2nd call)");
        assertEquals(first, second, "greedy selection must be deterministic for fixed logits");
    }

    @ParameterizedTest(name = "token_sample {0}")
    @MethodSource("floatDtypes")
    @DisplayName("token_sample: dtype coverage")
    void tokenSampleDtypeCoverage(DataType dtype) {
        Random rng = new Random(SEED + 25);
        INDArray logits = randomLogits(rng, BATCH, VOCAB).castTo(dtype);
        Nd4j.getRandom().setSeed(SEED);
        INDArray firstOut = Nd4j.exec(new TokenSample(logits, 1.0, 0, 0.0, 0L))[0];
        assertEquals(DataType.INT64, firstOut.dataType(), dtype + ": token ids must be INT64");
        double[] first = flat(firstOut);
        Nd4j.getRandom().setSeed(SEED);
        double[] second = flat(Nd4j.exec(new TokenSample(logits, 1.0, 0, 0.0, 0L))[0]);
        assertArrayEquals(first, second, 0.0, dtype + ": reseeding must reproduce the draw");
    }

    @ParameterizedTest(name = "token_sample {0}")
    @MethodSource("modes")
    @Tag("dsp")
    @DisplayName("token_sample: inside a compiled DSP plan, reseeding reproduces the sequence")
    void tokenSampleDspPlanReplay(GraphExecutionMode mode) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable logitsVar = sd.placeHolder("logits", DataType.FLOAT, BATCH, VOCAB);
            String out = new TokenSample(sd, logitsVar, 1.0, 0, 0.0, 0L).outputVariables()[0].name();
            enableDsp(sd, mode);
            Random rng = new Random(SEED + 26);
            Map<String, INDArray> ph = Collections.singletonMap("logits", randomLogits(rng, BATCH, VOCAB));

            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < WARMUP_STEPS; i++) sd.output(ph, out);
            DspPlanCompilation.requireCompiled(sd.dsp(), "token_sample plan " + mode);

            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqA = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) seqA.add(flat(sd.output(ph, out).get(out)));
            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqB = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) seqB.add(flat(sd.output(ph, out).get(out)));

            assertSequencesEqual(seqA, seqB, mode + ": reseeding must reproduce the plan's sequence");
            assertFalse(allStepsEqual(seqA), mode + ": consecutive plan replays must vary");
        } finally {
            sd.close();
        }
    }

    // ============================================================================================
    // xtc_filter
    // ============================================================================================

    @Test
    @DisplayName("xtc_filter: seed <= 0 advances Nd4j.getRandom(), reseeding reproduces the sequence, steps vary")
    void xtcFilterSeedLessEqualZeroReproducesAdvancesAndVaries() {
        Random rng = new Random(SEED + 31);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        SeedRunner runner = opSeed ->
                flat(Nd4j.exec(new XtcFilter(logits, XTC_PROBABILITY, XTC_THRESHOLD, opSeed))[0]);
        for (long opSeed : new long[]{0L, -1L, -7L}) {
            Nd4j.getRandom().setSeed(SEED);
            long[] before = rngState();
            runner.run(opSeed);
            assertFalse(Arrays.equals(before, rngState()),
                    "xtc_filter seed " + opSeed + " must advance Nd4j.getRandom()");

            List<double[]> seqA = drawSequence(SEED, SEQUENCE_STEPS, runner, opSeed);
            List<double[]> seqB = drawSequence(SEED, SEQUENCE_STEPS, runner, opSeed);
            assertSequencesEqual(seqA, seqB,
                    "xtc_filter seed " + opSeed + ": reseeding must reproduce the sequence");
            assertFalse(allStepsEqual(seqA),
                    "xtc_filter seed " + opSeed + ": consecutive draws must vary");
        }
    }

    @Test
    @DisplayName("xtc_filter: a positive seed fixes the apply/skip draw and never touches Nd4j.getRandom()")
    void xtcFilterPositiveSeedIsFixedAndGeneratorUnchanged() {
        Random rng = new Random(SEED + 32);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new XtcFilter(logits, XTC_PROBABILITY, XTC_THRESHOLD, 42L))[0].dup();
        assertArrayEquals(before, rngState(), "a positive seed must not touch Nd4j.getRandom()");
        Nd4j.getRandom().setSeed(SEED + 999);
        long[] reseeded = rngState();
        INDArray second = Nd4j.exec(new XtcFilter(logits, XTC_PROBABILITY, XTC_THRESHOLD, 42L))[0].dup();
        assertArrayEquals(reseeded, rngState(), "a positive seed must not touch Nd4j.getRandom() (2nd call)");
        assertEquals(first, second, "a positive seed must fix the draw regardless of the context generator's state");
    }

    @Test
    @DisplayName("xtc_filter: xtcProbability <= 0 reads no randomness and never changes the logits")
    void xtcFilterProbabilityZeroDoesNotTouchGenerator() {
        Random rng = new Random(SEED + 33);
        INDArray logits = randomLogits(rng, BATCH, VOCAB);
        Nd4j.getRandom().setSeed(SEED);
        long[] before = rngState();
        INDArray first = Nd4j.exec(new XtcFilter(logits, 0.0, XTC_THRESHOLD, 0L))[0].dup();
        assertArrayEquals(before, rngState(), "xtcProbability=0 must not touch the generator");
        INDArray second = Nd4j.exec(new XtcFilter(logits, 0.0, XTC_THRESHOLD, 0L))[0].dup();
        assertArrayEquals(before, rngState(), "xtcProbability=0 must not touch the generator (2nd call)");
        assertEquals(logits, first, "xtcProbability=0 must leave the logits unchanged");
        assertEquals(first, second, "xtcProbability=0 must be deterministic for fixed logits");
    }

    @ParameterizedTest(name = "xtc_filter {0}")
    @MethodSource("floatDtypes")
    @DisplayName("xtc_filter: dtype coverage")
    void xtcFilterDtypeCoverage(DataType dtype) {
        Random rng = new Random(SEED + 35);
        INDArray logits = randomLogits(rng, BATCH, VOCAB).castTo(dtype);
        Nd4j.getRandom().setSeed(SEED);
        INDArray firstOut = Nd4j.exec(new XtcFilter(logits, XTC_PROBABILITY, XTC_THRESHOLD, 0L))[0];
        assertEquals(dtype, firstOut.dataType(), dtype + ": filtered logits must stay in the input dtype");
        double[] first = flat(firstOut);
        Nd4j.getRandom().setSeed(SEED);
        double[] second = flat(Nd4j.exec(new XtcFilter(logits, XTC_PROBABILITY, XTC_THRESHOLD, 0L))[0]);
        assertArrayEquals(first, second, 0.0, dtype + ": reseeding must reproduce the draw");
    }

    @ParameterizedTest(name = "xtc_filter {0}")
    @MethodSource("modes")
    @Tag("dsp")
    @DisplayName("xtc_filter: inside a compiled DSP plan, reseeding reproduces the sequence")
    void xtcFilterDspPlanReplay(GraphExecutionMode mode) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable logitsVar = sd.placeHolder("logits", DataType.FLOAT, BATCH, VOCAB);
            String out = new XtcFilter(sd, logitsVar, XTC_PROBABILITY, XTC_THRESHOLD, 0L)
                    .outputVariables()[0].name();
            enableDsp(sd, mode);
            Random rng = new Random(SEED + 36);
            Map<String, INDArray> ph = Collections.singletonMap("logits", randomLogits(rng, BATCH, VOCAB));

            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < WARMUP_STEPS; i++) sd.output(ph, out);
            DspPlanCompilation.requireCompiled(sd.dsp(), "xtc_filter plan " + mode);

            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqA = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) seqA.add(flat(sd.output(ph, out).get(out)));
            Nd4j.getRandom().setSeed(SEED);
            List<double[]> seqB = new ArrayList<>();
            for (int i = 0; i < SEQUENCE_STEPS; i++) seqB.add(flat(sd.output(ph, out).get(out)));

            assertSequencesEqual(seqA, seqB, mode + ": reseeding must reproduce the plan's sequence");
            assertFalse(allStepsEqual(seqA), mode + ": consecutive plan replays must vary");
        } finally {
            sd.close();
        }
    }

    // ============================================================================================
    // xtc_filter -> token_sample in one plan
    // ============================================================================================

    @ParameterizedTest(name = "xtc_filter -> token_sample {0}")
    @MethodSource("modes")
    @Tag("dsp")
    @DisplayName("xtc_filter -> token_sample: two seed-0 samplers in one plan draw in execution order, like eager calls")
    void chainedSamplersDspPlanDrawInExecutionOrder(GraphExecutionMode mode) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable logitsVar = sd.placeHolder("logits", DataType.FLOAT, BATCH, VOCAB);
            SDVariable filtered = new XtcFilter(sd, logitsVar, XTC_PROBABILITY, XTC_THRESHOLD, 0L).outputVariables()[0];
            String filteredName = filtered.name();
            String out = new TokenSample(sd, filtered, 1.0, 0, 0.0, 0L).outputVariables()[0].name();
            enableDsp(sd, mode);
            Random rng = new Random(SEED + 41);
            INDArray logits = randomLogits(rng, BATCH, VOCAB);
            Map<String, INDArray> ph = Collections.singletonMap("logits", logits);

            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < WARMUP_STEPS; i++) sd.output(ph, filteredName, out);
            DspPlanCompilation.requireCompiled(sd.dsp(), "xtc_filter -> token_sample plan " + mode);

            Nd4j.getRandom().setSeed(SEED);
            long[] before = rngState();
            sd.output(ph, filteredName, out);
            assertFalse(Arrays.equals(before, rngState()), mode + ": one plan execution must advance Nd4j.getRandom()");

            List<double[]> filteredA = new ArrayList<>();
            List<double[]> tokensA = new ArrayList<>();
            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < SEQUENCE_STEPS; i++) {
                Map<String, INDArray> step = sd.output(ph, filteredName, out);
                filteredA.add(flat(step.get(filteredName)));
                tokensA.add(flat(step.get(out)));
            }
            List<double[]> filteredB = new ArrayList<>();
            List<double[]> tokensB = new ArrayList<>();
            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < SEQUENCE_STEPS; i++) {
                Map<String, INDArray> step = sd.output(ph, filteredName, out);
                filteredB.add(flat(step.get(filteredName)));
                tokensB.add(flat(step.get(out)));
            }
            assertSequencesEqual(filteredA, filteredB, mode + ": reseeding must reproduce the plan's xtc_filter sequence");
            assertSequencesEqual(tokensA, tokensB, mode + ": reseeding must reproduce the plan's token_sample sequence");
            assertFalse(allStepsEqual(tokensA), mode + ": consecutive plan replays must vary");

            // Each sampler takes its own root from the generator in execution order, exactly as the same
            // two ops do when called one after the other.
            List<double[]> filteredEager = new ArrayList<>();
            List<double[]> tokensEager = new ArrayList<>();
            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < SEQUENCE_STEPS; i++) {
                INDArray x = Nd4j.exec(new XtcFilter(logits, XTC_PROBABILITY, XTC_THRESHOLD, 0L))[0];
                filteredEager.add(flat(x));
                tokensEager.add(flat(Nd4j.exec(new TokenSample(x, 1.0, 0, 0.0, 0L))[0]));
            }
            assertSequencesEqual(filteredEager, filteredA, mode + ": the plan's xtc_filter draws must match eager calls");
            assertSequencesEqual(tokensEager, tokensA, mode + ": the plan's token_sample draws must match eager calls");
        } finally {
            sd.close();
        }
    }
}
