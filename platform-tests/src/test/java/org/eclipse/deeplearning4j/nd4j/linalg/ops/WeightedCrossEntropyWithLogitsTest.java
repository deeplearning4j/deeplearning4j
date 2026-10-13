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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.nd4j.linalg.indexing.NDArrayIndex.interval;
import static org.nd4j.linalg.indexing.NDArrayIndex.point;

/**
 * weighted_cross_entropy_with_logits computes
 * out = (1 - z) * x + (1 + (q - 1) * z) * (log1p(exp(-|x|)) + max(-x, 0))
 * for logits x, targets z and a positive-class weight q that is either one scalar or one value per position
 * along the last dimension. Every operand is taken in the output's type (the targets' type), no input is
 * modified, the op runs in place on the targets or the logits, and on views with offsets it reads and writes
 * through each operand's own strides.
 */
public class WeightedCrossEntropyWithLogitsTest {

    private static final double SENTINEL = -512.0;
    /** One logit per row: both saturated tails, both signs, zero. */
    private static final double[] LOGITS = {-30.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 30.0};
    /** One target per column. */
    private static final double[] TARGETS = {0.0, 0.25, 0.5, 1.0, 0.75};
    private static final double SCALAR_WEIGHT = 2.5;
    /** One weight per column, i.e. per last-dimension position. */
    private static final double[] CLASS_WEIGHTS = {0.5, 1.0, 2.0, 3.0, 4.0};
    private static final int ROWS = LOGITS.length;
    private static final int COLS = TARGETS.length;

    enum FloatType {
        DOUBLE(DataType.DOUBLE, 1e-10), FLOAT(DataType.FLOAT, 1e-5), HALF(DataType.HALF, 1e-2),
        BFLOAT16(DataType.BFLOAT16, 5e-2);

        final DataType dataType;
        /** Relative to the magnitude of the two summed terms: the result cancels at large negative x. */
        final double tolerance;

        FloatType(DataType dataType, double tolerance) {
            this.dataType = dataType;
            this.tolerance = tolerance;
        }
    }

    enum Weights { SCALAR, PER_CLASS }

    enum Layout {
        FRESH_OUTPUT,
        OUTPUT_IS_TARGETS,
        OUTPUT_IS_LOGITS,
        /** Targets, logits, weights and output are stepped views with offsets; three parents are F-order. */
        STRIDED_VIEWS,
        /** Stepped views, with the output view being the logits view. */
        STRIDED_VIEW_OUTPUT_IS_LOGITS
    }

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (FloatType type : FloatType.values())
            for (Weights weights : Weights.values())
                for (Layout layout : Layout.values())
                    cases.add(Arguments.of(type, weights, layout));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("cases")
    void lossMatchesTheReference(FloatType type, Weights weightKind, Layout layout) {
        DataType dt = type.dataType;
        INDArray targetValues = grid(false).castTo(dt);
        INDArray logitValues = grid(true).castTo(dt);
        INDArray weightValues = weightKind == Weights.SCALAR ? Nd4j.scalar(dt, SCALAR_WEIGHT)
                : Nd4j.createFromArray(CLASS_WEIGHTS).castTo(dt);
        double[] zs = values(targetValues);
        double[] xs = values(logitValues);
        double[] qs = values(weightValues);
        String what = type + " " + weightKind + " " + layout;

        switch (layout) {
            case FRESH_OUTPUT:
            case OUTPUT_IS_TARGETS:
            case OUTPUT_IS_LOGITS: {
                INDArray targets = targetValues.dup('c');
                INDArray logits = logitValues.dup('c');
                INDArray weights = weightValues.dup('c');
                INDArray out = layout == Layout.OUTPUT_IS_TARGETS ? targets
                        : layout == Layout.OUTPUT_IS_LOGITS ? logits
                        : Nd4j.create(dt, ROWS, COLS).assign(SENTINEL);
                exec(targets, logits, weights, out);
                assertLoss(zs, xs, qs, values(out), type.tolerance, what);
                if (layout != Layout.OUTPUT_IS_TARGETS)
                    assertStored(zs, values(targets), what + " targets");
                if (layout != Layout.OUTPUT_IS_LOGITS)
                    assertStored(xs, values(logits), what + " logits");
                assertStored(qs, values(weights), what + " weights");
                break;
            }
            case STRIDED_VIEWS:
            case STRIDED_VIEW_OUTPUT_IS_LOGITS: {
                boolean outputIsLogits = layout == Layout.STRIDED_VIEW_OUTPUT_IS_LOGITS;
                INDArray targetsParent = Nd4j.create(dt, new long[]{ROWS + 2, 2 * COLS + 3}, 'f').assign(SENTINEL);
                INDArray logitsParent = Nd4j.create(dt, new long[]{ROWS + 3, 2 * COLS + 1}, 'c').assign(SENTINEL);
                INDArray outParent = Nd4j.create(dt, new long[]{ROWS + 2, 3 * COLS + 2}, 'f').assign(SENTINEL);
                ViewSpec targetsSpec = new ViewSpec(1, 2, 2);
                ViewSpec logitsSpec = new ViewSpec(2, 1, 2);
                ViewSpec outSpec = new ViewSpec(1, 1, 3);
                INDArray targets = targetsSpec.view(targetsParent);
                INDArray logits = logitsSpec.view(logitsParent);
                INDArray out = outputIsLogits ? logits : outSpec.view(outParent);
                targets.assign(targetValues);
                logits.assign(logitValues);
                INDArray weightsParent = null;
                INDArray weights;
                if (weightKind == Weights.PER_CLASS) {
                    // Row 1 of an F-order parent, every second column: a rank-1 view with a stride and an offset.
                    weightsParent = Nd4j.create(dt, new long[]{3, 2 * COLS + 1}, 'f').assign(SENTINEL);
                    weights = weightsParent.get(point(1), interval(1, 2, 2 * COLS));
                    assertEquals(COLS, weights.length(), what);
                    assertTrue(weights.offset() > 0, what + ": weights view must have an offset");
                    weights.assign(weightValues);
                } else {
                    weights = weightValues.dup('c');
                }
                assertTrue(targets.offset() > 0 && logits.offset() > 0 && out.offset() > 0,
                        what + ": views must have offsets");
                exec(targets, logits, weights, out);

                double[] expected = expected(zs, xs, qs);
                double[] scales = scales(zs, xs, qs);
                assertLoss(zs, xs, qs, values(out), type.tolerance, what);
                assertParent(targetsParent, targetsSpec, zs, null, 0, what + " targets parent");
                if (outputIsLogits) {
                    assertParent(logitsParent, logitsSpec, expected, scales, type.tolerance, what + " output parent");
                } else {
                    assertParent(logitsParent, logitsSpec, xs, null, 0, what + " logits parent");
                    assertParent(outParent, outSpec, expected, scales, type.tolerance, what + " output parent");
                }
                if (weightsParent != null) {
                    double[] parentValues = weightsParent.dup('c').data().asDouble();
                    long parentCols = weightsParent.size(1);
                    for (long row = 0; row < weightsParent.size(0); row++) {
                        for (long col = 0; col < parentCols; col++) {
                            double actual = parentValues[Math.toIntExact(row * parentCols + col)];
                            boolean inside = row == 1 && col % 2 == 1 && col / 2 < COLS;
                            double stored = inside ? qs[Math.toIntExact(col / 2)] : SENTINEL;
                            assertEquals(stored, actual, 0.0, what + " weights parent at " + row + "," + col);
                        }
                    }
                }
                break;
            }
            default:
                throw new IllegalStateException("Unknown layout " + layout);
        }
    }

    /** Logits and weights of other types are taken in the targets' (output's) type. */
    @Test
    void operandsOfOtherTypesAreTakenInTheOutputType() {
        INDArray targets = grid(false).castTo(DataType.FLOAT);
        INDArray logits = grid(true).castTo(DataType.HALF);
        INDArray weights = Nd4j.createFromArray(CLASS_WEIGHTS);
        assertEquals(DataType.DOUBLE, weights.dataType());
        double[] zs = values(targets);
        double[] xs = values(logits);
        double[] qs = values(weights);
        INDArray out = Nd4j.create(DataType.FLOAT, ROWS, COLS).assign(SENTINEL);
        exec(targets, logits, weights, out);
        assertLoss(zs, xs, qs, values(out), FloatType.FLOAT.tolerance, "FLOAT targets, HALF logits, DOUBLE weights");
        assertStored(xs, values(logits), "HALF logits");
        assertStored(qs, values(weights), "DOUBLE weights");
        assertEquals(DataType.HALF, logits.dataType());
        assertEquals(DataType.DOUBLE, weights.dataType());
    }

    /** ROWS x COLS; logits vary along rows and targets along columns, so every pair occurs. */
    private static INDArray grid(boolean logits) {
        double[] values = new double[ROWS * COLS];
        for (int i = 0; i < ROWS; i++)
            for (int j = 0; j < COLS; j++)
                values[i * COLS + j] = logits ? LOGITS[i] : TARGETS[j];
        return Nd4j.createFromArray(values).reshape(ROWS, COLS);
    }

    private static double[] values(INDArray array) {
        return array.dup('c').data().asDouble();
    }

    private static void exec(INDArray targets, INDArray logits, INDArray weights, INDArray out) {
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("weighted_cross_entropy_with_logits")
                .addInputs(targets, logits, weights).addOutputs(out).build());
    }

    private static double weightAt(double[] qs, int k) {
        return qs.length == 1 ? qs[0] : qs[k % COLS];
    }

    private static double[] expected(double[] zs, double[] xs, double[] qs) {
        double[] expected = new double[zs.length];
        for (int k = 0; k < zs.length; k++) {
            double z = zs[k];
            double x = xs[k];
            double targetWeight = 1.0 + (weightAt(qs, k) - 1.0) * z;
            expected[k] = (1.0 - z) * x + targetWeight * (Math.log1p(Math.exp(-Math.abs(x))) + Math.max(-x, 0.0));
        }
        return expected;
    }

    /** max(1, |(1 - z) * x| + |targetWeight * softplus(-x)|): the rounding error of the low-precision sum. */
    private static double[] scales(double[] zs, double[] xs, double[] qs) {
        double[] scales = new double[zs.length];
        for (int k = 0; k < zs.length; k++) {
            double z = zs[k];
            double x = xs[k];
            double targetWeight = 1.0 + (weightAt(qs, k) - 1.0) * z;
            double softplus = Math.log1p(Math.exp(-Math.abs(x))) + Math.max(-x, 0.0);
            scales[k] = Math.max(1.0, Math.abs((1.0 - z) * x) + Math.abs(targetWeight * softplus));
        }
        return scales;
    }

    private static void assertLoss(double[] zs, double[] xs, double[] qs, double[] actual, double tolerance,
                                   String what) {
        double[] expected = expected(zs, xs, qs);
        double[] scales = scales(zs, xs, qs);
        assertEquals(expected.length, actual.length, what);
        for (int k = 0; k < expected.length; k++) {
            assertTrue(Double.isFinite(actual[k]), what + " element " + k + " is " + actual[k]);
            assertEquals(expected[k], actual[k], tolerance * scales[k],
                    what + " x=" + xs[k] + " z=" + zs[k] + " q=" + weightAt(qs, k));
        }
    }

    private static void assertStored(double[] stored, double[] actual, String what) {
        assertEquals(stored.length, actual.length, what);
        for (int k = 0; k < stored.length; k++)
            assertEquals(Double.doubleToRawLongBits(stored[k]), Double.doubleToRawLongBits(actual[k]),
                    what + " element " + k + " was modified: " + stored[k] + " became " + actual[k]);
    }

    /** ROWS x COLS stepped view of a parent: rows from rowStart, columns from colStart every colStep. */
    private static final class ViewSpec {
        final int rowStart;
        final int colStart;
        final int colStep;

        ViewSpec(int rowStart, int colStart, int colStep) {
            this.rowStart = rowStart;
            this.colStart = colStart;
            this.colStep = colStep;
        }

        INDArray view(INDArray parent) {
            return parent.get(interval(rowStart, rowStart + ROWS),
                    interval(colStart, colStep, colStart + colStep * (COLS - 1) + 1));
        }

        /** The logical index of parent element (row, col) in the view, or -1 outside it. */
        int logicalIndex(long row, long col) {
            long r = row - rowStart;
            long c = col - colStart;
            if (r < 0 || r >= ROWS || c < 0 || c % colStep != 0 || c / colStep >= COLS)
                return -1;
            return Math.toIntExact(r * COLS + c / colStep);
        }
    }

    /**
     * Inside the view the parent holds the logical values: exactly, or within tolerance * scale when scales are
     * given. Outside it the parent still holds the sentinel.
     */
    private static void assertParent(INDArray parent, ViewSpec spec, double[] inside, double[] scales,
                                     double tolerance, String what) {
        long parentCols = parent.size(1);
        double[] values = parent.dup('c').data().asDouble();
        for (long row = 0; row < parent.size(0); row++) {
            for (long col = 0; col < parentCols; col++) {
                double actual = values[Math.toIntExact(row * parentCols + col)];
                int k = spec.logicalIndex(row, col);
                String where = what + " at " + row + "," + col;
                if (k < 0) {
                    assertEquals(SENTINEL, actual, 0.0, where + ": written outside the view");
                } else if (scales != null) {
                    assertEquals(inside[k], actual, tolerance * scales[k], where);
                } else {
                    assertEquals(Double.doubleToRawLongBits(inside[k]), Double.doubleToRawLongBits(actual), where);
                }
            }
        }
    }
}
