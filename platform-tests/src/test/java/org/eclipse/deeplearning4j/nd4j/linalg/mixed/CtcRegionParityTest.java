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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe.buildDeclares;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe.helperRanOn;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe.withHelpers;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The CTC region (ADR-0159, graph/kernelspec/CtcContract.h) on ctc_loss / ctc_loss_grad / ctc_beam /
 * ctc_greedy_decoder:
 * <ul>
 *     <li>ONE blank rule against the class count K: blank in [0, K) as given, anything else (-1, K, ...) the last class.
 *     blank == K used to read class K out of bounds on CUDA and in ctc_beam, and the CPU loss compared the blank
 *     against the LABEL width instead of K ({@link #blankIndexFollowsTheOneRule}).</li>
 *     <li>Losses against a double-precision forward recursion that, like native, uses the logits as
 *     log-probabilities.</li>
 *     <li>An empty sample (label or input length 0) has loss -infinity and an all-zero gradient; gradient frames past
 *     a sample's input length are zero. Both were never written ({@link #gradientRowsOutsideFramesAreZero}).</li>
 *     <li>Length arrays of another index type than the labels are read at their own type (they were
 *     reinterpreted).</li>
 *     <li>No vendor lists either op (ADR-0184). cuDNN (CUDNN_LOSS_NORMALIZATION_SOFTMAX, blank fixed at 0) computes on
 *     log_softmax(logits), and the only road from its loss and gradient to native's was a native kernel editing the
 *     vendor's result after the call, which a delegation never does. On every build, a cuDNN one included, no helper
 *     serves ctc_loss or ctc_loss_grad and a call with helpers allowed returns native's bits
 *     ({@link #noVendorServesCtcAndNativeComputesTheCall}).</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class CtcRegionParityTest {

    private static final long SEED = 20261030L;
    private static final int BATCH = 3, FRAMES = 6, CLASSES = 5, MAX_LABELS = 3;

    // ------------------------------------------------------------------------------------------------------------
    // Inputs

    /** Per-frame log-softmax normalized logits [BATCH, FRAMES, CLASSES], or raw ones when `normalized` is false. */
    private static double[] logits(Random rng, boolean normalized) {
        double[] v = new double[BATCH * FRAMES * CLASSES];
        for (int f = 0; f < BATCH * FRAMES; f++) {
            double max = Double.NEGATIVE_INFINITY;
            for (int k = 0; k < CLASSES; k++) {
                v[f * CLASSES + k] = 3 * rng.nextDouble() - 1.5;
                max = Math.max(max, v[f * CLASSES + k]);
            }
            if (!normalized) continue;
            double sum = 0;
            for (int k = 0; k < CLASSES; k++)
                sum += Math.exp(v[f * CLASSES + k] - max);
            double lse = max + Math.log(sum);
            for (int k = 0; k < CLASSES; k++)
                v[f * CLASSES + k] -= lse;
        }
        return v;
    }

    /** Labels drawn from the non-blank classes. */
    private static int[] labels(Random rng, int blank) {
        int[] l = new int[BATCH * MAX_LABELS];
        for (int i = 0; i < l.length; i++) {
            int c;
            do {
                c = rng.nextInt(CLASSES);
            } while (c == blank);
            l[i] = c;
        }
        return l;
    }

    private static int normalizedBlank(long blank) {
        return blank >= 0 && blank < CLASSES ? (int) blank : CLASSES - 1;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Reference: the forward recursion over the blank-extended label, the logits used as log-probabilities

    private static double logSumExp(double a, double b) {
        if (a == Double.NEGATIVE_INFINITY) return b;
        if (b == Double.NEGATIVE_INFINITY) return a;
        double m = Math.max(a, b);
        return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
    }

    private static double ctcLossReference(double[] logp, int sample, int[] labels, int labelLength, int inputLength,
                                           int blank) {
        int frames = Math.min(inputLength, FRAMES);
        int s = Math.min(labelLength, MAX_LABELS);
        if (frames <= 0 || s <= 0) return Double.NEGATIVE_INFINITY;
        s = Math.min(s, frames);
        int extended = 2 * s + 1;
        int[] ext = new int[extended];
        for (int i = 0; i < extended; i++)
            ext[i] = i % 2 == 0 ? blank : labels[sample * MAX_LABELS + i / 2];
        double[] alpha = new double[extended];
        Arrays.fill(alpha, Double.NEGATIVE_INFINITY);
        int base = sample * FRAMES * CLASSES;
        alpha[0] = logp[base + blank];
        alpha[1] = logp[base + ext[1]];
        for (int t = 1; t < frames; t++) {
            double[] next = new double[extended];
            for (int i = 0; i < extended; i++) {
                double v = alpha[i];
                if (i > 0) v = logSumExp(v, alpha[i - 1]);
                if (i > 1 && ext[i] != blank && ext[i] != ext[i - 2]) v = logSumExp(v, alpha[i - 2]);
                next[i] = v + logp[base + t * CLASSES + ext[i]];
            }
            alpha = next;
        }
        return -logSumExp(alpha[extended - 1], alpha[extended - 2]);
    }

    // ------------------------------------------------------------------------------------------------------------
    // Execution

    private static INDArray[] ctcInputs(double[] logp, DataType logitType, int[] labels, int[] labelLengths,
                                        int[] inputLengths, DataType labelType, DataType lengthType) {
        return new INDArray[]{
                Nd4j.createFromArray(labels).reshape(BATCH, MAX_LABELS).castTo(labelType),
                Nd4j.createFromArray(logp).reshape('c', BATCH, FRAMES, CLASSES).castTo(logitType),
                Nd4j.createFromArray(labelLengths).castTo(lengthType),
                Nd4j.createFromArray(inputLengths).castTo(lengthType)};
    }

    private static INDArray loss(boolean helpers, INDArray[] inputs, long blank) {
        return withHelpers(helpers, () -> {
            INDArray out = Nd4j.exec(DynamicCustomOp.builder("ctc_loss").addInputs(inputs)
                    .addIntegerArguments(blank).build())[0];
            Nd4j.getExecutioner().commit();
            return out.dup();
        });
    }

    /** ctc_loss_grad into an output pre-filled with NaN, so an element the op never writes stays NaN. */
    private static INDArray gradient(boolean helpers, INDArray[] inputs, long blank) {
        return withHelpers(helpers, () -> {
            INDArray out = Nd4j.valueArrayOf(inputs[1].shape(), Double.NaN, inputs[1].dataType());
            Nd4j.exec(DynamicCustomOp.builder("ctc_loss_grad").addInputs(inputs).addOutputs(out)
                    .addIntegerArguments(blank).build());
            Nd4j.getExecutioner().commit();
            return out.dup();
        });
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static double tolerance(DataType type) {
        return type == DataType.DOUBLE ? 1e-9 : 2e-4;
    }

    private static boolean cudnnCompiledIn() {
        return !Nd4j.getEnvironment().isCPU() && buildDeclares("HAVE_CUDNN");
    }

    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> blankCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT})
            // 0, the last class, -1 (the last class) and K (out of range: the last class, was an out-of-bounds read),
            // and 2^32 + 3, whose low 32 bits are the valid class 3: the op's argument is 64-bit and the one rule runs
            // on the full value (native used to narrow to int first), so it is the last class too
            for (long blank : new long[]{0, CLASSES - 1, -1, CLASSES, CLASSES + 7, 4294967299L})
                out.add(Arguments.of(type, blank));
        return out.stream();
    }

    @ParameterizedTest(name = "ctc_loss {0} blank={1}")
    @MethodSource("blankCases")
    public void blankIndexFollowsTheOneRule(DataType type, long blank) {
        Random rng = new Random(SEED);
        int effective = normalizedBlank(blank);
        double[] logp = logits(rng, true);
        int[] labels = labels(rng, effective);
        int[] labelLengths = {3, 2, 1};
        int[] inputLengths = {6, 5, 4};
        INDArray[] inputs = ctcInputs(logp, type, labels, labelLengths, inputLengths, DataType.INT, DataType.INT);
        double[] rounded = values(inputs[1]);
        for (boolean helpers : new boolean[]{false, true}) {
            double[] loss = values(loss(helpers, inputs, blank));
            for (int b = 0; b < BATCH; b++) {
                double expected = ctcLossReference(rounded, b, labels, labelLengths[b], inputLengths[b], effective);
                assertEquals(expected, loss[b], tolerance(type) * (1 + Math.abs(expected)),
                        "sample " + b + " blank " + blank + " (class " + effective + "), helpers " + helpers);
            }
        }
        // blank == K and every other out-of-range value is exactly blank == K - 1
        if (blank >= CLASSES)
            assertArrayEquals(values(loss(false, inputs, CLASSES - 1)), values(loss(false, inputs, blank)), 0.0);
    }

    @Test
    public void gradientRowsOutsideFramesAreZero() {
        Random rng = new Random(SEED);
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            double[] logp = logits(rng, true);
            int[] labels = labels(rng, CLASSES - 1);
            // sample 1: an empty label; sample 2: an empty input; sample 0: 4 of 6 frames
            int[] labelLengths = {2, 0, 2};
            int[] inputLengths = {4, 6, 0};
            INDArray[] inputs = ctcInputs(logp, type, labels, labelLengths, inputLengths, DataType.INT, DataType.INT);
            for (boolean helpers : new boolean[]{false, true}) {
                double[] loss = values(loss(helpers, inputs, -1));
                assertTrue(Double.isFinite(loss[0]), "a non-empty sample has a finite loss");
                assertEquals(Double.NEGATIVE_INFINITY, loss[1], "an empty label: loss -infinity");
                assertEquals(Double.NEGATIVE_INFINITY, loss[2], "an empty input: loss -infinity");

                double[] grad = values(gradient(helpers, inputs, -1));
                for (int b = 0; b < BATCH; b++) {
                    int frames = b == 0 ? 4 : 0;
                    for (int t = 0; t < FRAMES; t++) {
                        double frameSum = 0;
                        for (int k = 0; k < CLASSES; k++) {
                            double g = grad[(b * FRAMES + t) * CLASSES + k];
                            if (t >= frames) {
                                assertEquals(0.0, g, "sample " + b + " frame " + t + " is outside the sample: zero");
                            } else {
                                assertFalse(Double.isNaN(g), "sample " + b + " frame " + t + " was never written");
                                frameSum += g;
                            }
                        }
                        // normalized logits: softmax mass minus posterior mass, both 1
                        if (t < frames) assertEquals(0.0, frameSum, 1e-3, "a frame's gradient sums to zero");
                    }
                }
            }
        }
    }

    @Test
    public void lengthsOfAnotherIndexTypeAreReadAtTheirOwnType() {
        Random rng = new Random(SEED);
        double[] logp = logits(rng, true);
        int[] labels = labels(rng, CLASSES - 1);
        int[] labelLengths = {3, 2, 1};
        int[] inputLengths = {6, 5, 4};
        INDArray[] sameType =
                ctcInputs(logp, DataType.DOUBLE, labels, labelLengths, inputLengths, DataType.INT, DataType.INT);
        for (DataType[] types : new DataType[][]{{DataType.INT, DataType.LONG}, {DataType.LONG, DataType.INT}}) {
            INDArray[] mixed = ctcInputs(logp, DataType.DOUBLE, labels, labelLengths, inputLengths, types[0], types[1]);
            assertArrayEquals(values(loss(false, sameType, -1)), values(loss(false, mixed, -1)), 0.0,
                    "labels " + types[0] + " with lengths " + types[1]);
            assertArrayEquals(values(gradient(false, sameType, -1)), values(gradient(false, mixed, -1)), 0.0,
                    "gradient: labels " + types[0] + " with lengths " + types[1]);
        }
    }

    /** Infinities and NaNs exactly (JUnit compares their bits under a zero delta), finite values 2e-4 relative. */
    private static double parityDelta(double expected) {
        return Double.isFinite(expected) ? 2e-4 * (1 + Math.abs(expected)) : 0.0;
    }

    static Stream<Arguments> ctcCallCases() {
        List<Arguments> out = new ArrayList<>();
        for (boolean normalized : new boolean[]{true, false})
            for (int blank : new int[]{0, -1})
                for (boolean edgeSamples : new boolean[]{false, true})
                    out.add(Arguments.of(normalized, blank, edgeSamples));
        return out.stream();
    }

    /**
     * No vendor lists ctc_loss or ctc_loss_grad (ADR-0184). cuDNN (CUDNN_LOSS_NORMALIZATION_SOFTMAX) computes on
     * log_softmax(logits) with the blank fixed at class 0, so its loss and gradient equal native's only after a native
     * kernel edits them (loss minus the frames' log-sum-exp, gradient plus exp(x) - softmax(x), native's own results
     * for an empty, past-the-end and infeasible sample). A vendor result is never edited by native code, so the row is
     * gone: on every build, a cuDNN one included (MIOpen has no CTC row either), no helper serves either op for any
     * blank, normalized or raw logits and edge samples, and the call with helpers allowed returns native's bits.
     * The edge set: sample 0 uses 4 of 6 frames, sample 1 has an empty label, sample 2 is infeasible (labels c c d
     * need 4 frames, it has 3).
     */
    @ParameterizedTest(name = "ctc normalized={0} blank={1} edgeSamples={2}")
    @MethodSource("ctcCallCases")
    public void noVendorServesCtcAndNativeComputesTheCall(boolean normalized, int blank, boolean edgeSamples) {
        Random rng = new Random(SEED);
        boolean cudnn = cudnnCompiledIn();
        double[] logp = logits(rng, normalized);
        int effective = normalizedBlank(blank);
        int[] labels = labels(rng, effective);
        int[] labelLengths = edgeSamples ? new int[]{2, 0, 3} : new int[]{3, 2, 1};
        int[] inputLengths = edgeSamples ? new int[]{4, 6, 3} : new int[]{6, 5, 4};
        if (edgeSamples) {
            // sample 2: a repeated label, so 3 labels need 4 frames
            labels[2 * MAX_LABELS + 1] = labels[2 * MAX_LABELS];
        }
        INDArray[] inputs = ctcInputs(logp, DataType.FLOAT, labels, labelLengths, inputLengths, DataType.INT,
                DataType.INT);
        String what = "normalized=" + normalized + " blank=" + blank + " edgeSamples=" + edgeSamples;

        INDArray[] onLoss = new INDArray[1];
        INDArray[] onGrad = new INDArray[1];
        // cuDNN's delegation rows would register on the CUDA engine; another engine's helper never counts as cuDNN's
        boolean lossRan = helperRanOn("ctc_loss", HelperEngineTiming.CUDA,
                () -> onLoss[0] = loss(true, inputs, blank));
        boolean gradRan = helperRanOn("ctc_loss_grad", HelperEngineTiming.CUDA,
                () -> onGrad[0] = gradient(true, inputs, blank));
        assertFalse(lossRan, "no vendor serves ctc_loss, " + what + (cudnn ? " (cuDNN compiled in)" : ""));
        assertFalse(gradRan, "no vendor serves ctc_loss_grad, " + what + (cudnn ? " (cuDNN compiled in)" : ""));

        // helpers allowed or not, native's own kernels compute the call: the same bits, infinities and NaNs included
        double[] nativeLoss = values(loss(false, inputs, blank));
        assertArrayEquals(nativeLoss, values(onLoss[0]), 0.0, "loss, helpers on == native, " + what);
        assertArrayEquals(values(gradient(false, inputs, blank)), values(onGrad[0]), 0.0,
                "gradient, helpers on == native, " + what);
        // native semantics: the logits used as log-probabilities, normalized or not; empty -infinity, infeasible
        // +infinity
        double[] rounded = values(inputs[1]);
        for (int b = 0; b < BATCH; b++) {
            double reference = ctcLossReference(rounded, b, labels, labelLengths[b], inputLengths[b], effective);
            assertEquals(reference, nativeLoss[b], parityDelta(reference), "sample " + b + ", " + what);
        }
        if (edgeSamples) {
            assertEquals(Double.NEGATIVE_INFINITY, nativeLoss[1], "an empty label: loss -infinity, " + what);
            assertEquals(Double.POSITIVE_INFINITY, nativeLoss[2], "an infeasible sample: loss +infinity, " + what);
        }
    }

    /**
     * The retired C++ cases of CuDnnTests.cu (ctc_loss_time_major_view_*): logits that are a PERMUTED VIEW of
     * time-major storage -- [BATCH, FRAMES, CLASSES] over a [FRAMES, BATCH, CLASSES] buffer, so the class stride is 1
     * and the frame stride is BATCH * CLASSES -- and inputs the op must leave exactly as they were. No vendor serves
     * ctc_loss or ctc_loss_grad (ADR-0184; cuDNN's CUDA engine is named explicitly below), so native reads the strided
     * view as it is: the call with helpers allowed returns native's bits, the loss matches the double forward
     * recursion over the view's logical values, the gradient matches the contiguous batch-major run, and neither run
     * reshapes, permutes or rewrites the view, the storage under it or the labels.
     */
    @Test
    public void permutedTimeMajorLogitsViewIsReadAsIsAndKeepsItsInputs() {
        Random rng = new Random(SEED);
        boolean cudnn = cudnnCompiledIn();
        double[] logp = logits(rng, true);
        int blank = 0;
        int[] labels = labels(rng, blank);
        int[] labelLengths = {3, 2, 1};
        int[] inputLengths = {FRAMES, FRAMES, FRAMES};
        INDArray[] contiguous =
                ctcInputs(logp, DataType.FLOAT, labels, labelLengths, inputLengths, DataType.INT, DataType.INT);

        // time-major storage holding the same values, read batch-major through a permuted view
        INDArray storage = contiguous[1].permute(1, 0, 2).dup('c');
        INDArray view = storage.permute(1, 0, 2);
        assertArrayEquals(new long[]{BATCH, FRAMES, CLASSES}, view.shape(), "view shape");
        assertArrayEquals(new long[]{CLASSES, (long) BATCH * CLASSES, 1}, view.stride(),
                "the view keeps the time-major storage strides: a non-contiguous layout");
        INDArray[] inputs = {contiguous[0], view, contiguous[2], contiguous[3]};

        long[] viewShape = view.shape().clone();
        long[] viewStride = view.stride().clone();
        long[] labelStride = inputs[0].stride().clone();
        double[] viewValues = values(view);
        double[] storageValues = values(storage);
        double[] labelValues = values(inputs[0]);

        INDArray[] onLoss = new INDArray[1];
        INDArray[] onGrad = new INDArray[1];
        boolean lossRan = helperRanOn("ctc_loss", HelperEngineTiming.CUDA,
                () -> onLoss[0] = loss(true, inputs, blank));
        boolean gradRan = helperRanOn("ctc_loss_grad", HelperEngineTiming.CUDA,
                () -> onGrad[0] = gradient(true, inputs, blank));
        assertFalse(lossRan, "no vendor serves ctc_loss on a permuted view" + (cudnn ? " (cuDNN compiled in)" : ""));
        assertFalse(gradRan,
                "no vendor serves ctc_loss_grad on a permuted view" + (cudnn ? " (cuDNN compiled in)" : ""));

        // helpers allowed or not, native's own kernels compute the call: the same bits
        double[] nativeLoss = values(loss(false, inputs, blank));
        assertArrayEquals(nativeLoss, values(onLoss[0]), 0.0, "loss on the view, helpers on == native");
        double[] nativeGrad = values(gradient(false, inputs, blank));
        assertArrayEquals(nativeGrad, values(onGrad[0]), 0.0, "gradient on the view, helpers on == native");

        // the view's logical values are the contiguous logits: native's loss on it is the forward recursion's and its
        // gradient is the batch-major run's
        double[] rounded = values(contiguous[1]);
        for (int b = 0; b < BATCH; b++) {
            double reference = ctcLossReference(rounded, b, labels, labelLengths[b], inputLengths[b], blank);
            assertEquals(reference, nativeLoss[b], parityDelta(reference), "sample " + b + " on the permuted view");
        }
        double[] expectedGrad = values(gradient(false, contiguous, blank));
        for (int i = 0; i < expectedGrad.length; i++)
            assertEquals(expectedGrad[i], nativeGrad[i], parityDelta(expectedGrad[i]), "gradient element " + i);

        // inputs untouched: layout and values of the view, the storage under it and the labels
        assertArrayEquals(viewShape, view.shape(), "view shape after the runs");
        assertArrayEquals(viewStride, view.stride(), "view strides after the runs");
        assertArrayEquals(labelStride, inputs[0].stride(), "labels strides after the runs");
        assertArrayEquals(viewValues, values(view), 0.0, "view values after the runs");
        assertArrayEquals(storageValues, values(storage), 0.0, "time-major storage after the runs");
        assertArrayEquals(labelValues, values(inputs[0]), 0.0, "labels after the runs");
    }

    // ------------------------------------------------------------------------------------------------------------
    // Decoders

    private static INDArray[] beam(INDArray logp, INDArray lengths, long blank) {
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder("ctc_beam").addInputs(logp, lengths)
                .addIntegerArguments(blank, 4, 1).build());
        Nd4j.getExecutioner().commit();
        return new INDArray[]{out[0].dup(), out[1].dup(), out[2].dup()};
    }

    private static INDArray[] greedy(INDArray logp, INDArray lengths, int blank) {
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder("ctc_greedy_decoder").addInputs(logp, lengths)
                .addIntegerArguments(1, blank).build());
        Nd4j.getExecutioner().commit();
        return new INDArray[]{out[0].dup(), out[1].dup()};
    }

    @Test
    public void decodersFollowTheOneBlankRule() {
        Random rng = new Random(SEED);
        INDArray logp = Nd4j.createFromArray(logits(rng, true)).reshape('c', BATCH, FRAMES, CLASSES).castTo(DataType.FLOAT);
        INDArray lengths = Nd4j.createFromArray(new int[]{6, 5, 4});
        INDArray[] last = beam(logp, lengths, CLASSES - 1);
        // -1, K, and 2^32 + 3 (low 32 bits = the valid class 3; the op's argument is 64-bit and the one rule runs on
        // the full value, so it is the last class too: the beam helper used to narrow first)
        for (long blank : new long[]{-1, CLASSES, 4294967299L}) {
            INDArray[] other = beam(logp, lengths, blank);
            for (int i = 0; i < 3; i++)
                assertArrayEquals(values(last[i]), values(other[i]), 0.0, "ctc_beam blank " + blank + " output " + i);
        }
        INDArray[] greedyLast = greedy(logp, lengths, CLASSES - 1);
        INDArray[] greedyDefault = greedy(logp, lengths, -1);
        for (int i = 0; i < 2; i++)
            assertArrayEquals(values(greedyLast[i]), values(greedyDefault[i]), 0.0, "ctc_greedy_decoder output " + i);
    }

    @Test
    public void beamHonorsTheClassStride() {
        Random rng = new Random(SEED);
        INDArray contiguous =
                Nd4j.createFromArray(logits(rng, true)).reshape('c', BATCH, FRAMES, CLASSES).castTo(DataType.FLOAT);
        // the same values with a class stride != 1: an F-order copy
        INDArray strided = contiguous.dup('f');
        assertTrue(strided.stride(2) != 1, "the F-order copy has a non-unit class stride");
        INDArray lengths = Nd4j.createFromArray(new int[]{6, 5, 4});
        INDArray[] expected = beam(contiguous, lengths, -1);
        INDArray[] actual = beam(strided, lengths, -1);
        for (int i = 0; i < 3; i++)
            assertArrayEquals(values(expected[i]), values(actual[i]), 0.0, "ctc_beam on strided logits, output " + i);
    }

    /**
     * ADR-0182 (index argmax): over logits that hold NaN the FIRST NaN's index wins, on every backend and whatever the
     * block size. Frame 0 below picks class 1 (the first NaN, not the 5.0 at class 2) and frame 1 picks class 0; with
     * class 3 as the blank the decoded tokens are [1, 0] and the unused tail stays -1.
     */
    @Test
    public void greedyArgmaxPicksTheFirstNaN() {
        double nan = Double.NaN;
        INDArray logp = Nd4j.createFromArray(new double[][][]{{{0.1, nan, 5.0, nan}, {nan, 0.5, 0.2, 0.1}}})
                .castTo(DataType.FLOAT);
        INDArray lengths = Nd4j.createFromArray(new int[]{2});
        INDArray[] out = greedy(logp, lengths, 3);
        assertArrayEquals(new double[]{1, 0}, values(out[0]), 0.0, "decoded tokens follow the first NaN");
    }

    /**
     * The per-frame maxima accumulate in float and round once into the HALF log probability: 3000 frames of -0.5 sum to
     * -1500 (exact in HALF), where a HALF accumulator would stall at -1024 once the 0.5 steps fall below its ulp.
     */
    @Test
    public void greedyLogProbabilityOfHalfLogitsAccumulatesInFloat() {
        final int frames = 3000, classes = 3;
        float[] data = new float[frames * classes];
        for (int t = 0; t < frames; t++) {
            data[t * classes] = -0.5f;
            data[t * classes + 1] = -3f;
            data[t * classes + 2] = -3f;
        }
        INDArray logp = Nd4j.createFromArray(data).reshape('c', 1, frames, classes).castTo(DataType.HALF);
        INDArray lengths = Nd4j.createFromArray(new int[]{frames});
        INDArray[] out = greedy(logp, lengths, 2);
        assertEquals(DataType.HALF, out[1].dataType(), "the log probability takes the logits' type");
        assertEquals(-1500.0, values(out[1])[0], 1.0, "log probability of 3000 frames of -0.5");
    }
}
