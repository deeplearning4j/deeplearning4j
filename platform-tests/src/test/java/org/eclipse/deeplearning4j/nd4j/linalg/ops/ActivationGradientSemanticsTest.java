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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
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

/**
 * Native activation gradients (cpu/legacy_helper.cpp, cpu/activations.cpp, cpu/squared_relu.cpp) are either
 * selects or products, and every backend must keep the distinction.
 *
 * A select (relu, relu6, thresholdedrelu, rectifiedtanh, squared_relu) returns +0 wherever x is gated off,
 * NaN x included, whatever dL/dz holds there. lrelu passes dL/dz through unless x < 0, so a NaN x passes it
 * through too. A product dL/dz * f'(x) propagates a NaN or infinite dL/dz everywhere (an infinite one times a
 * zero factor is NaN), keeps the sign of a -0 dL/dz, and turns a negative dL/dz times a zero factor into -0.
 *
 * Every operand is read before the output element is written, so the ops also run in place on either input,
 * and on strided views with offsets they write only the view.
 */
public class ActivationGradientSemanticsTest {

    private static final double SELU_ALPHA = 1.6732632423543772848170429916717;
    private static final double SELU_LAMBDA = 1.0507009873554804934193349852946;
    private static final double SENTINEL = -512.0;
    private static final double[] NONE = {};

    /** dL/dz: finite of both signs, both zeros, NaN and both infinities. */
    private static final double[] GRADIENTS = {1.5, -2.0, -0.0, 0.0, Double.NaN,
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};

    /**
     * Inputs every op sees. Each is exact in every float type, and each keeps every product's factor f'(x)
     * well away from 0 in every type, so an infinite dL/dz gives an infinite gradient, not inf * 0.
     */
    private static final double[] INPUTS = {-2.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.0, Double.NaN};

    enum FloatType {
        DOUBLE(DataType.DOUBLE, 1e-7), FLOAT(DataType.FLOAT, 1e-5), HALF(DataType.HALF, 1e-2),
        BFLOAT16(DataType.BFLOAT16, 1e-1);

        final DataType dataType;
        /** Relative to max(1, |expected|); the low-precision types round after every operation. */
        final double tolerance;

        FloatType(DataType dataType, double tolerance) {
            this.dataType = dataType;
            this.tolerance = tolerance;
        }

        /**
         * thresholdedrelu_bp compares x with the double theta: a float x is promoted to double, while the
         * half and bfloat16 comparison operators take both sides as float.
         */
        double comparisonTheta(double theta) {
            return this == HALF || this == BFLOAT16 ? (double) (float) theta : theta;
        }
    }

    enum Layout {
        /** A fresh contiguous output. */
        FRESH_OUTPUT,
        /** The output is the dL/dz array. */
        OUTPUT_IS_GRADIENT,
        /** The output is the x array. */
        OUTPUT_IS_INPUT,
        /** Every operand is a stepped view with an offset into a larger parent; two parents are F-order. */
        STRIDED_VIEWS,
        /** Stepped views, with the output view being the dL/dz view. */
        STRIDED_VIEW_OUTPUT_IS_GRADIENT
    }

    @FunctionalInterface
    interface Reference {
        double grad(double x, double dLdz, FloatType type);
    }

    static final class GradOp {
        final String name;
        final double[] tArgs;
        final double[] extraInputs;
        final Reference reference;

        GradOp(String name, double[] tArgs, double[] extraInputs, Reference reference) {
            this.name = name;
            this.tArgs = tArgs;
            this.extraInputs = extraInputs;
            this.reference = reference;
        }

        double[] inputs() {
            double[] all = new double[INPUTS.length + extraInputs.length];
            System.arraycopy(INPUTS, 0, all, 0, INPUTS.length);
            System.arraycopy(extraInputs, 0, all, INPUTS.length, extraInputs.length);
            return all;
        }

        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder(name);
            for (double t : tArgs)
                sb.append('(').append(t).append(')');
            return sb.toString();
        }
    }

    private static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    private static double tanhDerivative(double x) {
        double t = Math.tanh(x);
        return 1.0 - t * t;
    }

    /** simdOps::RationalTanhDerivative, with its float constants. */
    private static double rationalTanhDerivative(double x) {
        double c = (double) 1.41645f;
        double dis = (2.0 / 3.0) * x;
        double a = 1.0 + Math.abs(dis) + dis * dis + c * Math.pow(dis, 4);
        double t = (1.0 + Math.signum(dis) * (2.0 * dis + 4.0 * c * Math.pow(dis, 3))) / (a * a);
        return (double) 1.7159f * (2.0 / 3.0) * t;
    }

    static List<GradOp> ops() {
        List<GradOp> ops = new ArrayList<>();
        // selects
        ops.add(new GradOp("relu_bp", NONE, NONE, (x, dz, t) -> x > 0 ? dz : 0.0));
        ops.add(new GradOp("relu6_bp", NONE, new double[]{5.5, 6.0, 7.0}, (x, dz, t) -> x > 0 && x < 6 ? dz : 0.0));
        // 0.1 is not representable: the stored 0.1 is above theta in float and bfloat16, below it in half and
        // equal to it in double.
        ops.add(new GradOp("thresholdedrelu_bp", new double[]{0.1}, new double[]{0.1, 0.25},
                (x, dz, t) -> x > t.comparisonTheta(0.1) ? dz : 0.0));
        ops.add(new GradOp("thresholdedrelu_bp", new double[]{-0.5}, NONE, (x, dz, t) -> x > -0.5 ? dz : 0.0));
        ops.add(new GradOp("rectifiedtanh_bp", NONE, NONE, (x, dz, t) -> x > 0 ? dz * tanhDerivative(x) : 0.0));
        ops.add(new GradOp("squared_relu_bp", NONE, NONE, (x, dz, t) -> x > 0 ? dz * 2 * x : 0.0));
        ops.add(new GradOp("lrelu_bp", new double[]{0.2}, NONE, (x, dz, t) -> x < 0 ? 0.2 * dz : dz));
        // products
        ops.add(new GradOp("elu_bp", NONE, NONE, (x, dz, t) -> dz * (x >= 0 ? 1.0 : Math.exp(x))));
        ops.add(new GradOp("elu_bp", new double[]{0.5}, NONE, (x, dz, t) -> dz * (x >= 0 ? 1.0 : 0.5 * Math.exp(x))));
        ops.add(new GradOp("selu_bp", NONE, NONE,
                (x, dz, t) -> dz * (x > 0 ? SELU_LAMBDA : SELU_ALPHA * SELU_LAMBDA * Math.exp(x))));
        ops.add(new GradOp("tanh_bp", NONE, NONE, (x, dz, t) -> dz * tanhDerivative(x)));
        // hardtanh_bp is a select (legacy_helper.cpp: out-of-range or NaN gives +0 whatever dL/dz holds).
        ops.add(new GradOp("hardtanh_bp", NONE, new double[]{-1.5, 1.5},
                (x, dz, t) -> x >= -1 && x <= 1 ? dz : 0.0));
        ops.add(new GradOp("rationaltanh_bp", NONE, NONE, (x, dz, t) -> dz * rationalTanhDerivative(x)));
        ops.add(new GradOp("softsign_bp", NONE, NONE, (x, dz, t) -> {
            double s = 1.0 + Math.abs(x);
            return dz * (1.0 / (s * s));
        }));
        // softplus'(x) = sigmoid(x) is exactly 1 at these large x, where e^x / (1 + e^x) is inf / inf.
        ops.add(new GradOp("softplus_bp", NONE, new double[]{50.0, 100.0, 1000.0}, (x, dz, t) -> dz * sigmoid(x)));
        // sigmoid_bp divides dL/dz by (2 + exp(x) + exp(-x)) with sd_exp clamped to [-88, 88]
        // (activation_gradients.h), avoiding 1 - s cancellation and preserving infinite dL/dz.
        ops.add(new GradOp("sigmoid_bp", NONE, new double[]{50.0, 100.0}, (x, dz, t) -> {
            double cxPos = Math.max(-88.0, Math.min(88.0, x));
            double cxNeg = Math.max(-88.0, Math.min(88.0, -x));
            double divisor = (2.0 + Math.exp(cxPos)) + Math.exp(cxNeg);
            double result = dz / divisor;
            return t == FloatType.HALF && Double.isFinite(result) && Math.abs(result) < 0x1p-25
                    ? Math.copySign(0.0, result) : result;
        }));
        ops.add(new GradOp("hardsigmoid_bp", NONE, new double[]{-3.0, -2.5, 2.5, 3.0},
                (x, dz, t) -> dz * (x >= -2.5 && x <= 2.5 ? 0.2 : 0.0)));
        ops.add(new GradOp("cube_bp", NONE, NONE, (x, dz, t) -> dz * (3 * x * x)));
        return ops;
    }

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (GradOp op : ops())
            for (FloatType type : FloatType.values())
                for (Layout layout : Layout.values())
                    cases.add(Arguments.of(op, type, layout));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("cases")
    void gradientMatchesTheNativeReference(GradOp op, FloatType type, Layout layout) {
        DataType dt = type.dataType;
        double[] inputs = op.inputs();
        int rows = inputs.length;
        int cols = GRADIENTS.length;
        double[] xGrid = new double[rows * cols];
        double[] dzGrid = new double[rows * cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                xGrid[i * cols + j] = inputs[i];
                dzGrid[i * cols + j] = GRADIENTS[j];
            }
        }
        INDArray xValues = Nd4j.createFromArray(xGrid).reshape(rows, cols).castTo(dt);
        INDArray dzValues = Nd4j.createFromArray(dzGrid).reshape(rows, cols).castTo(dt);
        // The stored values, which the reference takes as its operands.
        double[] xs = xValues.dup('c').data().asDouble();
        double[] dzs = dzValues.dup('c').data().asDouble();
        double[] expected = new double[rows * cols];
        for (int k = 0; k < expected.length; k++)
            expected[k] = op.reference.grad(xs[k], dzs[k], type);
        String what = op + " " + type + " " + layout;

        switch (layout) {
            case FRESH_OUTPUT: {
                INDArray x = xValues.dup('c');
                INDArray dz = dzValues.dup('c');
                INDArray out = Nd4j.create(dt, rows, cols).assign(SENTINEL);
                exec(op, x, dz, out);
                assertGradients(expected, xs, dzs, out, type, what);
                assertStored(xs, x, what + " x");
                assertStored(dzs, dz, what + " dL/dz");
                break;
            }
            case OUTPUT_IS_GRADIENT: {
                INDArray x = xValues.dup('c');
                INDArray dz = dzValues.dup('c');
                exec(op, x, dz, dz);
                assertGradients(expected, xs, dzs, dz, type, what);
                assertStored(xs, x, what + " x");
                break;
            }
            case OUTPUT_IS_INPUT: {
                INDArray x = xValues.dup('c');
                INDArray dz = dzValues.dup('c');
                exec(op, x, dz, x);
                assertGradients(expected, xs, dzs, x, type, what);
                assertStored(dzs, dz, what + " dL/dz");
                break;
            }
            case STRIDED_VIEWS:
            case STRIDED_VIEW_OUTPUT_IS_GRADIENT: {
                boolean outputIsGradient = layout == Layout.STRIDED_VIEW_OUTPUT_IS_GRADIENT;
                INDArray xParent = Nd4j.create(dt, new long[]{rows + 2, 2 * cols + 3}, 'c').assign(SENTINEL);
                INDArray dzParent = Nd4j.create(dt, new long[]{rows + 3, 2 * cols + 1}, 'f').assign(SENTINEL);
                INDArray outParent = Nd4j.create(dt, new long[]{rows + 2, 3 * cols + 2}, 'f').assign(SENTINEL);
                ViewSpec xSpec = new ViewSpec(1, 2, 2, rows, cols);
                ViewSpec dzSpec = new ViewSpec(2, 1, 2, rows, cols);
                ViewSpec outSpec = new ViewSpec(1, 1, 3, rows, cols);
                INDArray x = xSpec.view(xParent);
                INDArray dz = dzSpec.view(dzParent);
                INDArray out = outputIsGradient ? dz : outSpec.view(outParent);
                assertTrue(x.offset() > 0 && dz.offset() > 0 && out.offset() > 0, what + ": views must have offsets");
                x.assign(xValues);
                dz.assign(dzValues);
                exec(op, x, dz, out);
                assertGradients(expected, xs, dzs, out, type, what);
                assertParent(xParent, xSpec, xs, null, type, what + " x parent");
                if (outputIsGradient) {
                    assertParent(dzParent, dzSpec, expected, dzs, type, what + " output parent");
                } else {
                    assertParent(dzParent, dzSpec, dzs, null, type, what + " dL/dz parent");
                    assertParent(outParent, outSpec, expected, dzs, type, what + " output parent");
                }
                break;
            }
            default:
                throw new IllegalStateException("Unknown layout " + layout);
        }
    }

    /** Every op admits a dL/dz of any float type and takes it in the input's type. */
    @ParameterizedTest
    @EnumSource(value = FloatType.class, names = {"DOUBLE", "HALF", "BFLOAT16"})
    void gradientOfAnotherTypeIsTakenInTheInputType(FloatType gradientType) {
        for (GradOp op : ops()) {
            double[] inputs = op.inputs();
            int rows = inputs.length;
            int cols = GRADIENTS.length;
            double[] xGrid = new double[rows * cols];
            double[] dzGrid = new double[rows * cols];
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    xGrid[i * cols + j] = inputs[i];
                    dzGrid[i * cols + j] = GRADIENTS[j];
                }
            }
            INDArray x = Nd4j.createFromArray(xGrid).reshape(rows, cols).castTo(DataType.FLOAT);
            INDArray dz = Nd4j.createFromArray(dzGrid).reshape(rows, cols).castTo(gradientType.dataType);
            double[] xs = x.dup('c').data().asDouble();
            // The gradient as the op sees it: converted to the input's type.
            double[] dzs = dz.castTo(DataType.FLOAT).dup('c').data().asDouble();
            double[] expected = new double[rows * cols];
            for (int k = 0; k < expected.length; k++)
                expected[k] = op.reference.grad(xs[k], dzs[k], FloatType.FLOAT);
            INDArray out = Nd4j.create(DataType.FLOAT, rows, cols).assign(SENTINEL);
            exec(op, x, dz, out);
            String what = op + " FLOAT input with " + gradientType + " dL/dz";
            assertGradients(expected, xs, dzs, out, FloatType.FLOAT, what);
        }
    }

    static Stream<Arguments> largeGradientCases() {
        List<Arguments> cases = new ArrayList<>();
        for (FloatType type : new FloatType[]{FloatType.DOUBLE, FloatType.FLOAT, FloatType.BFLOAT16}) {
            cases.add(Arguments.of(new GradOp("elu_bp", new double[]{2.0}, NONE,
                    (x, dz, t) -> x >= 0 ? dz : dz * 2.0 * Math.exp(x)), type));
            cases.add(Arguments.of(new GradOp("selu_bp", NONE, NONE,
                    (x, dz, t) -> x > 0 ? dz * SELU_LAMBDA : dz * SELU_ALPHA * SELU_LAMBDA * Math.exp(x)), type));
        }
        return cases.stream();
    }

    /**
     * elu_bp's and selu_bp's x < 0 branch is dL/dz * c * e^x, c = alpha (here 2) or alpha * lambda (1.7581). A dL/dz
     * of 3e38 makes dL/dz * c alone larger than FLOAT32's (and BFLOAT16's) largest finite value, while the gradient at
     * x = -1 is finite (elu: 2.2073e38). Native divides dL/dz by e^-x before it multiplies by c
     * (activation_gradients.h), so the gradient is the finite value, where (dL/dz * c) / e^-x was the infinity. At
     * x = -0.5 elu's true gradient, 3.64e38, is itself past FLT_MAX and stays the infinity; DOUBLE never overflows.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("largeGradientCases")
    void expBranchOfAGradientPastTheLargestProductIsTheTrueGradient(GradOp op, FloatType type) {
        DataType dt = type.dataType;
        INDArray x = Nd4j.createFromArray(new double[]{-1.0, -1.0, -0.5, -2.0}).castTo(dt);
        INDArray dz = Nd4j.createFromArray(new double[]{3e38, -3e38, 3e38, 3e38}).castTo(dt);
        double[] xs = x.dup('c').data().asDouble();
        double[] dzs = dz.dup('c').data().asDouble();
        INDArray out = Nd4j.create(dt, xs.length).assign(SENTINEL);
        exec(op, x, dz, out);
        double[] actual = out.dup('c').data().asDouble();
        for (int k = 0; k < xs.length; k++) {
            double expected = Nd4j.scalar(op.reference.grad(xs[k], dzs[k], type)).castTo(dt).getDouble(0);
            String where = op + " " + type + " x=" + xs[k] + " dL/dz=" + dzs[k] + ": expected " + expected
                    + " got " + actual[k];
            if (Double.isInfinite(expected)) {
                assertEquals(expected, actual[k], where);
            } else {
                assertTrue(Double.isFinite(actual[k]), where);
                assertEquals(expected, actual[k], type.tolerance * Math.abs(expected), where);
            }
        }
    }

    private static void exec(GradOp op, INDArray x, INDArray dLdz, INDArray out) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op.name)
                .addInputs(x, dLdz).addOutputs(out);
        for (double t : op.tArgs)
            builder.addFloatingPointArguments(t);
        // Native select-vs-product bit semantics (signed zero and boundary picks); oneDNN
        // declares its own C2b BOUNDARY_PICK/SIGNED_ZERO vendorEdges separately.
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            Nd4j.getExecutioner().exec(builder.build());
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
        }
    }

    /** rows x cols stepped view of a parent: rows from rowStart, columns from colStart every colStep. */
    private static final class ViewSpec {
        final int rowStart;
        final int colStart;
        final int colStep;
        final int rows;
        final int cols;

        ViewSpec(int rowStart, int colStart, int colStep, int rows, int cols) {
            this.rowStart = rowStart;
            this.colStart = colStart;
            this.colStep = colStep;
            this.rows = rows;
            this.cols = cols;
        }

        INDArray view(INDArray parent) {
            return parent.get(interval(rowStart, rowStart + rows),
                    interval(colStart, colStep, colStart + colStep * (cols - 1) + 1));
        }

        /** The logical index of parent element (row, col) in the view, or -1 outside it. */
        int logicalIndex(long row, long col) {
            long r = row - rowStart;
            long c = col - colStart;
            if (r < 0 || r >= rows || c < 0 || c % colStep != 0 || c / colStep >= cols)
                return -1;
            return Math.toIntExact(r * cols + c / colStep);
        }
    }

    /**
     * Inside the view the parent holds the logical values (gradients when gradientOperands is given,
     * stored operands otherwise); outside it the parent still holds the sentinel.
     */
    private static void assertParent(INDArray parent, ViewSpec spec, double[] inside, double[] gradientOperands,
                                     FloatType type, String what) {
        long parentCols = parent.size(1);
        double[] values = parent.dup('c').data().asDouble();
        for (long row = 0; row < parent.size(0); row++) {
            for (long col = 0; col < parentCols; col++) {
                double actual = values[Math.toIntExact(row * parentCols + col)];
                int k = spec.logicalIndex(row, col);
                String where = what + " at " + row + "," + col;
                if (k < 0) {
                    assertEquals(SENTINEL, actual, 0.0, where + ": written outside the view");
                } else if (gradientOperands != null) {
                    assertGradient(inside[k], actual, type.tolerance, where + " dL/dz=" + gradientOperands[k]);
                } else {
                    assertSameValue(inside[k], actual, where);
                }
            }
        }
    }

    private static void assertGradients(double[] expected, double[] xs, double[] dzs, INDArray out, FloatType type,
                                        String what) {
        double[] actual = out.dup('c').data().asDouble();
        assertEquals(expected.length, actual.length, what);
        for (int k = 0; k < expected.length; k++)
            assertGradient(expected[k], actual[k], type.tolerance, what + " x=" + xs[k] + " dL/dz=" + dzs[k]);
    }

    /** NaN is NaN; zeros (with their sign) and infinities are exact; finite values agree within tolerance. */
    private static void assertGradient(double expected, double actual, double tolerance, String where) {
        if (Double.isNaN(expected)) {
            assertTrue(Double.isNaN(actual), where + ": expected NaN but got " + actual);
        } else if (expected == 0.0 || Double.isInfinite(expected)) {
            assertEquals(Double.doubleToRawLongBits(expected), Double.doubleToRawLongBits(actual),
                    where + ": expected " + expected + " but got " + actual);
        } else {
            assertEquals(expected, actual, tolerance * Math.max(1.0, Math.abs(expected)), where);
        }
    }

    /** An input array still holds its stored values. */
    private static void assertStored(double[] stored, INDArray array, String what) {
        double[] actual = array.dup('c').data().asDouble();
        for (int k = 0; k < stored.length; k++)
            assertSameValue(stored[k], actual[k], what + " element " + k + " was modified");
    }

    private static void assertSameValue(double expected, double actual, String where) {
        if (Double.isNaN(expected)) {
            assertTrue(Double.isNaN(actual), where + ": expected NaN but got " + actual);
        } else {
            assertEquals(Double.doubleToRawLongBits(expected), Double.doubleToRawLongBits(actual),
                    where + ": expected " + expected + " but got " + actual);
        }
    }
}
