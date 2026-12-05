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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@code prelu_bp}'s {@code dLdA} gradient, which sums {@code grad * x} over every input position that shares an
 * alpha position (every position where {@code x < 0}), against a plain double-precision reference. The production
 * fix this gates:
 * <ul>
 *   <li>CUDA ({@code libnd4j/include/ops/declarable/helpers/cuda/activations.cu}, {@code preluBPCuda} /
 *       {@code preluBPCudaLauncher}, around lines 122-229): the launcher now derives
 *       {@code AccT = AggregateType<promote_type<X,Y>>} (float for HALF/BFLOAT16) and atomically sums into an
 *       {@code AccT} scratch array shaped like {@code dLdA}, casting into {@code dLdA} once after the kernel. The
 *       kernel's grid-stride index ({@code tid}/{@code i}) is {@code LongType} (it was {@code int}).</li>
 *   <li>CPU ({@code libnd4j/include/ops/declarable/helpers/cpu/activations.cpp}, {@code preluBP_}): the same
 *       {@code AccT}; one strided pass sums into a {@code std::vector<AccT> alphaGrad} and stores each alpha
 *       position once. Before, every partial was rounded through {@code NDArray::p()} into alpha's own (possibly
 *       HALF/BFLOAT16) dtype on every addition.</li>
 *   <li>The op ({@code libnd4j/include/ops/declarable/generic/nn/activations/prelu.cpp}, {@code prelu_bp}) decides
 *       the (input, alpha) dtype pairs and reshapes alpha through {@code helpers::preluAlphaShape}; both are
 *       exercised below.</li>
 * </ul>
 *
 * <h2>The stress bucket</h2>
 * The op accepts any number of input positions per alpha position, so the shared-axis case uses input
 * {@code [64, 48, 8]} with alpha {@code [8]}: 3072 contributions per alpha position. One alpha position's
 * contributions are 8 large terms followed by tiny ones (all with {@code x = -1} so every one contributes). A
 * narrow accumulator that rounds back into HALF/BFLOAT16 after every addition reaches a
 * magnitude after the 8 large terms whose ULP already exceeds the tiny term size, so it would silently drop every
 * remaining addition. {@link #simulateNarrowAccumulation} replays exactly that, using the framework's own cast (not
 * a hand-rolled rounding rule), and every test that can exercise it (HALF or BFLOAT16 alpha) asserts the replay is
 * far outside the tolerance used to judge the real op -- proving this scenario would be caught if it ever
 * occurred.
 * <p>
 * FLOAT and DOUBLE alpha are controls: {@code AggregateType<float>} and {@code AggregateType<double>} are the
 * identity, so {@code AccT} equals the storage dtype and there is no narrow-rounding step for these to separate
 * from; they assert plain correctness of the launcher/grid-stride instead.
 * <p>
 * A case large enough that an {@code int} grid-stride index would actually overflow needs more than 2^31
 * ({@literal >} 2.1 billion) input elements -- gigabytes just for one HALF input buffer -- and is impractical for a
 * unit test; {@link #fullAlphaManyBucketsHalfHalf} instead runs 2500 buckets of 128 (320,000 elements) as a scale
 * sanity check for the {@code LongType} conversion.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.FULL_CI)
@DisplayName("prelu_bp dLdA wide accumulation (closed form)")
public class PReluBackpropAccumulationTest extends BaseOpValidation {

    // Relative machine epsilon (the gap between 1 and the next representable value) of each dtype;
    // tolerances below are stated as a small multiple of this times the expected magnitude, i.e. "a
    // few ULPs of the dtype the value is stored in".
    private static final double HALF_EPS = Math.pow(2, -10);
    private static final double BFLOAT16_EPS = Math.pow(2, -7);
    private static final double FLOAT_EPS = Math.pow(2, -23);
    private static final double DOUBLE_EPS = Math.pow(2, -52);

    // sharedAxes = {1}: input [SA_D0, SA_D1, SA_D2], alpha reshaped to [1, SA_D2] -> alpha varies only
    // over the last axis, and each alpha position receives SA_D0 * SA_D1 = 3072 contributions.
    private static final int SA_D0 = 64, SA_D1 = 48, SA_D2 = 8;
    private static final int[] SA_SHARED_AXES = {1};

    // Full alpha (no sharedAxes): input [d0, d1, d2], alpha [d1, d2]; each alpha position receives d0
    // contributions.
    private static final int FA_D0 = 512;

    private static double ulpTolerance(DataType dtype, double factor) {
        switch (dtype) {
            case HALF:
                return factor * HALF_EPS;
            case BFLOAT16:
                return factor * BFLOAT16_EPS;
            case FLOAT:
                return factor * FLOAT_EPS;
            case DOUBLE:
                return factor * DOUBLE_EPS;
            default:
                throw new IllegalArgumentException("Unexpected dtype for this test: " + dtype);
        }
    }

    /** {@code big} repeated {@code bigCount} times, then {@code tiny} for the rest of a {@code total}-length
     * bucket, tuned per alpha dtype so that repeated narrow rounding (the pre-fix bug) loses the tiny terms. */
    private static final class StressParams {
        final double big, tiny;
        final int bigCount;

        StressParams(double big, double tiny, int bigCount) {
            this.big = big;
            this.tiny = tiny;
            this.bigCount = bigCount;
        }
    }

    /** Only HALF/BFLOAT16 alpha actually widen through {@code AggregateType}; FLOAT/DOUBLE are controls (see
     * class javadoc), so there is nothing to stress for them. */
    private static StressParams stressParamsFor(DataType alphaDtype) {
        if (alphaDtype == DataType.HALF) return new StressParams(150.0, 0.5, 8);
        if (alphaDtype == DataType.BFLOAT16) return new StressParams(20.0, 0.5, 8);
        return null;
    }

    /**
     * Replays the pre-fix accumulation: read back the narrow-dtype accumulator, add one double-precision term,
     * round the sum into {@code dtype} immediately, store, repeat -- using the framework's own cast so this
     * matches whatever rounding the active backend implements rather than a hand-rolled rounding rule.
     */
    private static double simulateNarrowAccumulation(double[] terms, DataType dtype) {
        double acc = 0.0;
        for (double term : terms) {
            acc = Nd4j.scalar(acc + term).castTo(dtype).getDouble(0);
        }
        return acc;
    }

    /** Row-major (c order) values of any layout/dtype, in double -- what the native op itself reads/wrote. */
    private static double[] flat(INDArray arr) {
        return arr.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static INDArray shaped(double[] flatC, long... shape) {
        return Nd4j.createFromArray(flatC).reshape('c', shape);
    }

    // ───────────────────────────── sharedAxes = {1}: alpha [SA_D2] ─────────────────────────────

    /**
     * Builds input/alpha/dLdO so that alpha position {@code f == 0} is the 64-term stress bucket (tuned for
     * {@code alphaDtype}, see {@link #stressParamsFor}; {@code x = -1} for every one of its 64 positions so every
     * term contributes) and every other alpha position gets an ordinary mixed-sign pattern.
     */
    private static INDArray[] buildSharedAxisCase(DataType inputDtype, DataType alphaDtype) {
        double[] x = new double[SA_D0 * SA_D1 * SA_D2];
        double[] gro = new double[SA_D0 * SA_D1 * SA_D2];
        double[] alpha = new double[SA_D2];
        for (int f = 0; f < SA_D2; f++) {
            alpha[f] = 0.15 + 0.1 * Math.sin(0.33 * f + 0.2);
        }
        StressParams stress = stressParamsFor(alphaDtype);
        for (int d0 = 0; d0 < SA_D0; d0++) {
            for (int d1 = 0; d1 < SA_D1; d1++) {
                int k = d0 * SA_D1 + d1;
                for (int f = 0; f < SA_D2; f++) {
                    int idx = (d0 * SA_D1 + d1) * SA_D2 + f;
                    if (f == 0 && stress != null) {
                        x[idx] = -1.0;
                        gro[idx] = k < stress.bigCount ? stress.big : stress.tiny;
                    } else {
                        double phase = d0 * 0.53 + d1 * 0.31 + f * 0.19;
                        x[idx] = 0.6 * Math.sin(phase + 0.4);
                        gro[idx] = 0.5 + 0.3 * Math.cos(phase * 0.7 + 1.1);
                    }
                }
            }
        }
        INDArray inputArr = shaped(x, SA_D0, SA_D1, SA_D2).castTo(inputDtype);
        INDArray alphaArr = shaped(alpha, SA_D2).castTo(alphaDtype);
        INDArray dLdOArr = shaped(gro, SA_D0, SA_D1, SA_D2).castTo(inputDtype);
        return new INDArray[]{inputArr, alphaArr, dLdOArr};
    }

    private void assertSharedAxisCase(String label, DataType inputDtype, DataType alphaDtype) {
        INDArray[] built = buildSharedAxisCase(inputDtype, alphaDtype);
        INDArray inputArr = built[0], alphaArr = built[1], dLdOArr = built[2];
        double[] xRounded = flat(inputArr), groRounded = flat(dLdOArr), alphaRounded = flat(alphaArr);

        DynamicCustomOp op = DynamicCustomOp.builder("prelu_bp")
                .addInputs(inputArr, alphaArr, dLdOArr)
                .addIntegerArguments(SA_SHARED_AXES)
                .build();
        INDArray[] outs = Nd4j.exec(op);
        Nd4j.getExecutioner().commit();
        INDArray dLdI = outs[0], dLdA = outs[1];

        assertEquals(inputDtype, dLdI.dataType(), label + ": dLdI dtype");
        assertEquals(alphaDtype, dLdA.dataType(), label + ": dLdA dtype");
        assertArrayEquals(new long[]{SA_D0, SA_D1, SA_D2}, dLdI.shape(), label + ": dLdI shape");
        assertArrayEquals(new long[]{SA_D2}, dLdA.shape(), label + ": dLdA shape");

        // dLdI: a single elementwise multiply-or-copy, no accumulation -- a few ULPs of the input dtype.
        double iTol = ulpTolerance(inputDtype, 3);
        double[] alphaSum = new double[SA_D2];
        for (int d0 = 0; d0 < SA_D0; d0++) {
            for (int d1 = 0; d1 < SA_D1; d1++) {
                for (int f = 0; f < SA_D2; f++) {
                    int idx = (d0 * SA_D1 + d1) * SA_D2 + f;
                    double x = xRounded[idx], gro = groRounded[idx], alpha = alphaRounded[f];
                    double expected = x < 0 ? gro * alpha : gro;
                    double actual = dLdI.getDouble(d0, d1, f);
                    assertEquals(expected, actual, iTol * Math.max(1.0, Math.abs(expected)),
                            label + " dLdI[" + d0 + "," + d1 + "," + f + "]");
                    if (x < 0) alphaSum[f] += gro * x;
                }
            }
        }

        // dLdA: double-precision sum of the rounded contributions, within a handful of ULPs of alpha's dtype --
        // see the class javadoc for why this separates the fix from the pre-fix narrow-rounding bug.
        double aTolFactor = alphaDtype == DataType.FLOAT ? 300 : (alphaDtype == DataType.DOUBLE ? 1e7 : 4);
        for (int f = 0; f < SA_D2; f++) {
            double expected = alphaSum[f];
            double actual = dLdA.getDouble(f);
            double tol = ulpTolerance(alphaDtype, aTolFactor) * Math.max(1.0, Math.abs(expected));
            assertEquals(expected, actual, tol, label + " dLdA[" + f + "]");
        }

        assertSeparatesFromBuggyAccumulation(label, alphaDtype, alphaSum[0], SA_D0 * SA_D1, aTolFactor);
    }

    private static void assertSeparatesFromBuggyAccumulation(String label, DataType alphaDtype, double trueSum,
                                                              int bucketSize, double aTolFactor) {
        StressParams stress = stressParamsFor(alphaDtype);
        if (stress == null) return; // FLOAT/DOUBLE: nothing to separate from, see class javadoc
        double[] terms = new double[bucketSize];
        for (int k = 0; k < terms.length; k++) {
            terms[k] = -(k < stress.bigCount ? stress.big : stress.tiny);
        }
        double buggy = simulateNarrowAccumulation(terms, alphaDtype);
        double tol = ulpTolerance(alphaDtype, aTolFactor) * Math.max(1.0, Math.abs(trueSum));
        assertTrue(Math.abs(buggy - trueSum) > tol * 5,
                label + ": the stress bucket must separate the fix from the pre-fix narrow accumulation (buggy="
                        + buggy + ", true=" + trueSum + ", assertion tolerance=" + tol + ")");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, HALF input / HALF alpha: dLdA matches the double sum of rounded contributions")
    public void sharedAxesHalfHalf(Nd4jBackend backend) {
        assertSharedAxisCase("HALF/HALF", DataType.HALF, DataType.HALF);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, BFLOAT16 input / BFLOAT16 alpha: dLdA matches the double sum of rounded contributions")
    public void sharedAxesBfloat16Bfloat16(Nd4jBackend backend) {
        assertSharedAxisCase("BFLOAT16/BFLOAT16", DataType.BFLOAT16, DataType.BFLOAT16);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, FLOAT input / FLOAT alpha (control): dLdA matches the double sum")
    public void sharedAxesFloatFloat(Nd4jBackend backend) {
        assertSharedAxisCase("FLOAT/FLOAT", DataType.FLOAT, DataType.FLOAT);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, DOUBLE input / DOUBLE alpha (control): dLdA matches the double sum")
    public void sharedAxesDoubleDouble(Nd4jBackend backend) {
        assertSharedAxisCase("DOUBLE/DOUBLE", DataType.DOUBLE, DataType.DOUBLE);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, FLOAT input / HALF alpha: dLdA matches the double sum of rounded contributions")
    public void sharedAxesFloatInputHalfAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("FLOAT input/HALF alpha", DataType.FLOAT, DataType.HALF);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, FLOAT input / BFLOAT16 alpha: dLdA matches the double sum of rounded contributions")
    public void sharedAxesFloatInputBfloat16Alpha(Nd4jBackend backend) {
        assertSharedAxisCase("FLOAT input/BFLOAT16 alpha", DataType.FLOAT, DataType.BFLOAT16);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, HALF input / FLOAT alpha: dLdA matches the double sum (control, see javadoc)")
    public void sharedAxesHalfInputFloatAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("HALF input/FLOAT alpha", DataType.HALF, DataType.FLOAT);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, BFLOAT16 input / FLOAT alpha: dLdA matches the double sum (control, see javadoc)")
    public void sharedAxesBfloat16InputFloatAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("BFLOAT16 input/FLOAT alpha", DataType.BFLOAT16, DataType.FLOAT);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, HALF input / BFLOAT16 alpha: dLdA matches the double sum of rounded contributions")
    public void sharedAxesHalfInputBfloat16Alpha(Nd4jBackend backend) {
        assertSharedAxisCase("HALF input/BFLOAT16 alpha", DataType.HALF, DataType.BFLOAT16);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, BFLOAT16 input / HALF alpha: dLdA matches the double sum of rounded contributions")
    public void sharedAxesBfloat16InputHalfAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("BFLOAT16 input/HALF alpha", DataType.BFLOAT16, DataType.HALF);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, DOUBLE input / FLOAT alpha: dLdA matches the double sum (control, see javadoc)")
    public void sharedAxesDoubleInputFloatAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("DOUBLE input/FLOAT alpha", DataType.DOUBLE, DataType.FLOAT);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, FLOAT input / DOUBLE alpha: dLdA matches the double sum (control, see javadoc)")
    public void sharedAxesFloatInputDoubleAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("FLOAT input/DOUBLE alpha", DataType.FLOAT, DataType.DOUBLE);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, DOUBLE input / HALF alpha: dLdA matches the double sum of rounded contributions")
    public void sharedAxesDoubleInputHalfAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("DOUBLE input/HALF alpha", DataType.DOUBLE, DataType.HALF);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, HALF input / DOUBLE alpha: dLdA matches the double sum (control, see javadoc)")
    public void sharedAxesHalfInputDoubleAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("HALF input/DOUBLE alpha", DataType.HALF, DataType.DOUBLE);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, DOUBLE input / BFLOAT16 alpha: dLdA matches the double sum of rounded contributions")
    public void sharedAxesDoubleInputBfloat16Alpha(Nd4jBackend backend) {
        assertSharedAxisCase("DOUBLE input/BFLOAT16 alpha", DataType.DOUBLE, DataType.BFLOAT16);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("sharedAxes, BFLOAT16 input / DOUBLE alpha: dLdA matches the double sum (control, see javadoc)")
    public void sharedAxesBfloat16InputDoubleAlpha(Nd4jBackend backend) {
        assertSharedAxisCase("BFLOAT16 input/DOUBLE alpha", DataType.BFLOAT16, DataType.DOUBLE);
    }

    // ───────────────────────────── full alpha (no sharedAxes): alpha [d1, d2] ─────────────────────────────

    /**
     * Builds input/alpha/dLdO of input shape {@code [bucket, d1, d2]} for a full (unshared) alpha of shape
     * {@code [d1, d2]} so that bucket {@code (r, c) == (0, 0)} is the {@code bucket}-term stress bucket and every
     * other bucket gets an ordinary mixed-sign pattern.
     */
    private static INDArray[] buildFullAlphaCase(int bucket, int d1, int d2, DataType inputDtype,
                                                 DataType alphaDtype) {
        double[] x = new double[bucket * d1 * d2];
        double[] gro = new double[bucket * d1 * d2];
        double[] alpha = new double[d1 * d2];
        for (int r = 0; r < d1; r++) {
            for (int c = 0; c < d2; c++) {
                alpha[r * d2 + c] = 0.15 + 0.1 * Math.sin(0.29 * (r * d2 + c) + 0.2);
            }
        }
        StressParams stress = stressParamsFor(alphaDtype);
        for (int d0 = 0; d0 < bucket; d0++) {
            for (int r = 0; r < d1; r++) {
                for (int c = 0; c < d2; c++) {
                    int idx = (d0 * d1 + r) * d2 + c;
                    if (r == 0 && c == 0 && stress != null) {
                        x[idx] = -1.0;
                        gro[idx] = d0 < stress.bigCount ? stress.big : stress.tiny;
                    } else {
                        double phase = d0 * 0.37 + r * 0.5 + c * 0.2;
                        x[idx] = 0.6 * Math.sin(phase + 0.4);
                        gro[idx] = 0.5 + 0.3 * Math.cos(phase * 0.7 + 1.1);
                    }
                }
            }
        }
        INDArray inputArr = shaped(x, bucket, d1, d2).castTo(inputDtype);
        INDArray alphaArr = shaped(alpha, d1, d2).castTo(alphaDtype);
        INDArray dLdOArr = shaped(gro, bucket, d1, d2).castTo(inputDtype);
        return new INDArray[]{inputArr, alphaArr, dLdOArr};
    }

    private void assertFullAlphaCase(String label, int d1, int d2, DataType inputDtype, DataType alphaDtype) {
        assertFullAlphaCase(label, FA_D0, d1, d2, inputDtype, alphaDtype);
    }

    private void assertFullAlphaCase(String label, int bucket, int d1, int d2, DataType inputDtype,
                                     DataType alphaDtype) {
        INDArray[] built = buildFullAlphaCase(bucket, d1, d2, inputDtype, alphaDtype);
        INDArray inputArr = built[0], alphaArr = built[1], dLdOArr = built[2];
        double[] xRounded = flat(inputArr), groRounded = flat(dLdOArr), alphaRounded = flat(alphaArr);

        DynamicCustomOp op = DynamicCustomOp.builder("prelu_bp")
                .addInputs(inputArr, alphaArr, dLdOArr)
                .build();
        INDArray[] outs = Nd4j.exec(op);
        Nd4j.getExecutioner().commit();
        INDArray dLdI = outs[0], dLdA = outs[1];

        assertEquals(inputDtype, dLdI.dataType(), label + ": dLdI dtype");
        assertEquals(alphaDtype, dLdA.dataType(), label + ": dLdA dtype");
        assertArrayEquals(new long[]{bucket, d1, d2}, dLdI.shape(), label + ": dLdI shape");
        assertArrayEquals(new long[]{d1, d2}, dLdA.shape(), label + ": dLdA shape");

        double iTol = ulpTolerance(inputDtype, 3);
        double[] alphaSum = new double[d1 * d2];
        for (int d0 = 0; d0 < bucket; d0++) {
            for (int r = 0; r < d1; r++) {
                for (int c = 0; c < d2; c++) {
                    int idx = (d0 * d1 + r) * d2 + c;
                    double x = xRounded[idx], gro = groRounded[idx], alpha = alphaRounded[r * d2 + c];
                    double expected = x < 0 ? gro * alpha : gro;
                    double actual = dLdI.getDouble(d0, r, c);
                    assertEquals(expected, actual, iTol * Math.max(1.0, Math.abs(expected)),
                            label + " dLdI[" + d0 + "," + r + "," + c + "]");
                    if (x < 0) alphaSum[r * d2 + c] += gro * x;
                }
            }
        }

        double aTolFactor = alphaDtype == DataType.FLOAT ? 300 : (alphaDtype == DataType.DOUBLE ? 1e7 : 4);
        for (int r = 0; r < d1; r++) {
            for (int c = 0; c < d2; c++) {
                double expected = alphaSum[r * d2 + c];
                double actual = dLdA.getDouble(r, c);
                double tol = ulpTolerance(alphaDtype, aTolFactor) * Math.max(1.0, Math.abs(expected));
                assertEquals(expected, actual, tol, label + " dLdA[" + r + "," + c + "]");
            }
        }

        assertSeparatesFromBuggyAccumulation(label, alphaDtype, alphaSum[0], bucket, aTolFactor);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("full alpha, HALF input / HALF alpha: dLdA matches the double sum of rounded contributions")
    public void fullAlphaHalfHalf(Nd4jBackend backend) {
        assertFullAlphaCase("HALF/HALF", 6, 4, DataType.HALF, DataType.HALF);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("full alpha, BFLOAT16 input / BFLOAT16 alpha: dLdA matches the double sum of rounded contributions")
    public void fullAlphaBfloat16Bfloat16(Nd4jBackend backend) {
        assertFullAlphaCase("BFLOAT16/BFLOAT16", 6, 4, DataType.BFLOAT16, DataType.BFLOAT16);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("full alpha, FLOAT input / FLOAT alpha (control): dLdA matches the double sum")
    public void fullAlphaFloatFloat(Nd4jBackend backend) {
        assertFullAlphaCase("FLOAT/FLOAT", 6, 4, DataType.FLOAT, DataType.FLOAT);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("full alpha, DOUBLE input / DOUBLE alpha (control): dLdA matches the double sum")
    public void fullAlphaDoubleDouble(Nd4jBackend backend) {
        assertFullAlphaCase("DOUBLE/DOUBLE", 6, 4, DataType.DOUBLE, DataType.DOUBLE);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("full alpha, FLOAT input / HALF alpha: dLdA matches the double sum of rounded contributions")
    public void fullAlphaFloatInputHalfAlpha(Nd4jBackend backend) {
        assertFullAlphaCase("FLOAT input/HALF alpha", 6, 4, DataType.FLOAT, DataType.HALF);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("full alpha, HALF input / FLOAT alpha: dLdA matches the double sum (control, see javadoc)")
    public void fullAlphaHalfInputFloatAlpha(Nd4jBackend backend) {
        assertFullAlphaCase("HALF input/FLOAT alpha", 6, 4, DataType.HALF, DataType.FLOAT);
    }

    /**
     * Alpha [50, 50] (2500 buckets) of 128 contributions each, 320,000 input elements. Far short of the {@code int}
     * grid-stride overflow boundary ({@literal >} 2^31 elements), but a practical scale check for the
     * {@code LongType} conversion in {@code preluBPCuda}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("full alpha, many buckets, HALF input / HALF alpha: dLdA matches the double sum at larger scale")
    public void fullAlphaManyBucketsHalfHalf(Nd4jBackend backend) {
        assertFullAlphaCase("HALF/HALF many buckets", 128, 50, 50, DataType.HALF, DataType.HALF);
    }
}
