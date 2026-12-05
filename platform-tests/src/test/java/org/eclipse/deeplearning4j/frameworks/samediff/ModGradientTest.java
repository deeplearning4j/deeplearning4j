/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.ModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.BaseArithmeticBackpropOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorModBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.ModBpOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Remainder derivatives use the almost-everywhere convention, away from quotient jumps. */
public class ModGradientTest extends BaseNd4jTestWithBackends {
    private DataType initialType;

    @BeforeEach
    void useDouble() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    void restoreType() {
        Nd4j.setDataType(initialType);
    }

    @Override
    public char ordering() {
        return 'c';
    }

    private static final class Shapes {
        final String name;
        final long[] x;
        final long[] y;
        final char layout;

        Shapes(String name, long[] x, long[] y, char layout) {
            this.name = name;
            this.x = x;
            this.y = y;
            this.layout = layout;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static Stream<Arguments> cases() {
        List<Shapes> shapes = Arrays.asList(
                new Shapes("same_C", new long[]{2, 3}, new long[]{2, 3}, 'c'),
                new Shapes("same_F", new long[]{2, 3}, new long[]{2, 3}, 'f'),
                new Shapes("same_stepped", new long[]{2, 3}, new long[]{2, 3}, 'v'),
                new Shapes("both_broadcast", new long[]{2, 1}, new long[]{1, 3}, 'c'),
                new Shapes("both_broadcast_F", new long[]{2, 1}, new long[]{1, 3}, 'f'),
                new Shapes("x_lower_rank", new long[]{3}, new long[]{2, 3}, 'c'),
                new Shapes("y_lower_rank", new long[]{2, 3}, new long[]{3}, 'c'),
                new Shapes("x_singleton", new long[]{1, 3}, new long[]{2, 3}, 'c'),
                new Shapes("y_singleton", new long[]{2, 3}, new long[]{2, 1}, 'c'),
                new Shapes("leading_unit", new long[]{1, 1, 3}, new long[]{2, 3}, 'c'),
                new Shapes("x_scalar", new long[]{}, new long[]{2, 3}, 'c'),
                new Shapes("y_scalar", new long[]{2, 3}, new long[]{}, 'c'),
                new Shapes("both_scalar", new long[]{}, new long[]{}, 'c'));
        return BACKENDS.stream().flatMap(backend -> Stream.of(true, false).flatMap(floor ->
                shapes.stream().map(shape -> Arguments.of(backend, floor ? "floormod" : "mod", shape))));
    }

    @ParameterizedTest(name = "forwardAndNativeBp_{1}_{2}")
    @MethodSource("cases")
    void forwardAndNativeBp(Nd4jBackend backend, String op, Shapes shape) {
        boolean floor = op.equals("floormod");
        long[] outputShape = broadcastShape(shape.x, shape.y);
        INDArray x = input(shape.x, 0, shape.layout);
        INDArray y = input(shape.y, 1, shape.layout);
        INDArray eps = input(outputShape, 2, shape.layout);
        INDArray xBefore = x.dup();
        INDArray yBefore = y.dup();
        INDArray epsBefore = eps.dup();
        INDArray result = Nd4j.exec(floor ? new FloorModOp(x, y) : new ModOp(x, y))[0];
        assertArray(reference(shape, floor, 0), result);

        // Preallocated strided outputs must be fully written without modifying the inputs.
        INDArray gradXParent = sentinelParent(shape.x);
        INDArray gradYParent = sentinelParent(shape.y);
        INDArray gradX = stepped(gradXParent, shape.x);
        INDArray gradY = stepped(gradYParent, shape.y);
        Nd4j.exec(DynamicCustomOp.builder(op + "_bp").addInputs(x, y, eps)
                .addOutputs(gradX, gradY).build());
        assertArray(reference(shape, floor, 1), gradX);
        assertArray(reference(shape, floor, 2), gradY);
        assertSentinels(gradXParent);
        assertSentinels(gradYParent);
        assertArray(xBefore, x);
        assertArray(yBefore, y);
        assertArray(epsBefore, eps);
    }

    @ParameterizedTest(name = "firstOrder_{1}_{2}")
    @MethodSource("cases")
    void firstOrder(Nd4jBackend backend, String op, Shapes shape) {
        boolean floor = op.equals("floormod");
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", input(shape.x, 0, shape.layout));
        SDVariable y = sd.var("y", input(shape.y, 1, shape.layout));
        SDVariable eps = sd.var("gradOut", input(broadcastShape(shape.x, shape.y), 2, shape.layout));
        SDVariable result = floor ? new FloorModOp(sd, x, y).outputVariable()
                : new ModOp(sd, x, y).outputVariable();
        sd.setLossVariables(result.mul(eps).sum());
        assertTrue(GradCheckUtil.checkGradients(sd, null), op + ":" + shape);
        Map<String, INDArray> gradients = sd.calculateGradients(null, "x", "y", "gradOut");
        assertArray(reference(shape, floor, 1), gradients.get("x"));
        assertArray(reference(shape, floor, 2), gradients.get("y"));
        assertArray(reference(shape, floor, 0), gradients.get("gradOut"));
    }

    @ParameterizedTest(name = "secondOrder_{1}_{2}")
    @MethodSource("cases")
    void secondOrder(Nd4jBackend backend, String op, Shapes shape) {
        boolean floor = op.equals("floormod");
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", input(shape.x, 0, shape.layout));
        SDVariable y = sd.var("y", input(shape.y, 1, shape.layout));
        SDVariable eps = sd.var("gradOut", input(broadcastShape(shape.x, shape.y), 2, shape.layout));
        BaseArithmeticBackpropOp bp = floor ? new FloorModBpOp(sd, x, y, eps) : new ModBpOp(sd, x, y, eps);
        SDVariable[] gradients = bp.outputVariables();
        SDVariable loss = gradients[0].mul(sd.constant(input(shape.x, 3, 'c'))).sum()
                .add(gradients[1].mul(sd.constant(input(shape.y, 4, 'c'))).sum());
        sd.setLossVariables(loss);
        assertTrue(GradCheckUtil.checkGradients(sd, null), op + ":" + shape);
        Map<String, INDArray> second = sd.calculateGradients(null, "x", "y", "gradOut");
        assertArray(Nd4j.zeros(DataType.DOUBLE, shape.x), second.get("x"));
        assertArray(Nd4j.zeros(DataType.DOUBLE, shape.y), second.get("y"));
        assertArray(reference(shape, floor, 3), second.get("gradOut"));
    }

    private static Stream<Arguments> dynamicCases() {
        return BACKENDS.stream().flatMap(backend -> Stream.of("floormod", "mod")
                .map(op -> Arguments.of(backend, op)));
    }

    @ParameterizedTest(name = "dynamicSecondOrder_{1}")
    @MethodSource("dynamicCases")
    void dynamicSecondOrder(Nd4jBackend backend, String op) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, -1, 1);
        SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 1, -1);
        SDVariable eps = sd.placeHolder("gradOut", DataType.DOUBLE, -1, -1);
        SDVariable vx = sd.placeHolder("vx", DataType.DOUBLE, -1, 1);
        SDVariable vy = sd.placeHolder("vy", DataType.DOUBLE, 1, -1);
        boolean floor = op.equals("floormod");
        BaseArithmeticBackpropOp bp = floor ? new FloorModBpOp(sd, x, y, eps) : new ModBpOp(sd, x, y, eps);
        SDVariable[] first = bp.outputVariables();
        SDVariable forward = floor ? new FloorModOp(sd, x, y).outputVariable()
                : new ModOp(sd, x, y).outputVariable();
        List<SDVariable> second = bp.doDiff(Arrays.asList(vx, vy));
        for (Shapes shape : Arrays.asList(
                new Shapes("two_by_three", new long[]{2, 1}, new long[]{1, 3}, 'c'),
                new Shapes("three_by_two", new long[]{3, 1}, new long[]{1, 2}, 'c'))) {
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", input(shape.x, 0, 'c'));
            feeds.put("y", input(shape.y, 1, 'c'));
            feeds.put("gradOut", input(broadcastShape(shape.x, shape.y), 2, 'c'));
            feeds.put("vx", input(shape.x, 3, 'c'));
            feeds.put("vy", input(shape.y, 4, 'c'));
            Map<String, INDArray> outputs = sd.output(feeds, forward.name(), first[0].name(), first[1].name(),
                    second.get(0).name(), second.get(1).name(), second.get(2).name());
            assertArray(reference(shape, floor, 0), outputs.get(forward.name()));
            assertArray(reference(shape, floor, 1), outputs.get(first[0].name()));
            assertArray(reference(shape, floor, 2), outputs.get(first[1].name()));
            assertArray(Nd4j.zeros(DataType.DOUBLE, shape.x), outputs.get(second.get(0).name()));
            assertArray(Nd4j.zeros(DataType.DOUBLE, shape.y), outputs.get(second.get(1).name()));
            assertArray(reference(shape, floor, 3), outputs.get(second.get(2).name()));
        }
    }

    private static int length(long[] shape) {
        int length = 1;
        for (long dimension : shape) {
            length *= (int) dimension;
        }
        return length;
    }

    private static double[] values(long[] shape, int kind) {
        double[][] seeds = {{5.3, -4.7, 7.4, -8.6, 9.3, -6.2},
                {2.1, -1.9, 3.2, -2.7, 1.6, -3.6},
                {0.7, -1.3, 2.2, -0.4, 1.1, -2.3},
                {1.2, -0.8, 0.6, -1.4, 0.9, 1.7},
                {-0.6, 1.3, -1.1, 0.4, -1.7, 0.8}};
        double[] result = new double[length(shape)];
        for (int i = 0; i < result.length; ++i) {
            result[i] = seeds[kind][i % seeds[kind].length];
        }
        return result;
    }

    private static INDArray input(long[] shape, int kind, char layout) {
        double[] data = values(shape, kind);
        INDArray dense = Nd4j.createFromArray(data).reshape('c', shape);
        if (layout != 'v') {
            return dense.dup(layout);
        }
        INDArray view = stepped(sentinelParent(shape), shape);
        view.assign(dense);
        return view;
    }

    private static INDArray sentinelParent(long[] shape) {
        return Nd4j.valueArrayOf(new long[]{length(shape) * 2L + 2}, 91.0, DataType.DOUBLE);
    }

    private static INDArray stepped(INDArray parent, long[] shape) {
        return parent.get(NDArrayIndex.interval(1, 2, length(shape) * 2L + 1)).reshape('c', shape);
    }

    private static void assertSentinels(INDArray parent) {
        for (long i = 0; i < parent.length(); ++i) {
            if (i % 2 == 0 || i == parent.length() - 1) {
                assertEquals(91.0, parent.getDouble(i), "output wrote outside its view at " + i);
            }
        }
    }

    private static long[] broadcastShape(long[] x, long[] y) {
        int rank = Math.max(x.length, y.length);
        long[] shape = new long[rank];
        for (int i = 0; i < rank; ++i) {
            long a = i < rank - x.length ? 1 : x[i - rank + x.length];
            long b = i < rank - y.length ? 1 : y[i - rank + y.length];
            shape[i] = Math.max(a, b);
        }
        return shape;
    }

    private static int inputIndex(int index, long[] output, long[] input) {
        int result = 0;
        int stride = 1;
        for (int axis = output.length - 1; axis >= 0; --axis) {
            int coordinate = index % (int) output[axis];
            index /= (int) output[axis];
            int inputAxis = axis - output.length + input.length;
            if (inputAxis >= 0) {
                result += input[inputAxis] == 1 ? 0 : coordinate * stride;
                stride *= (int) input[inputAxis];
            }
        }
        return result;
    }

    /** Independent scalar reference, including the transpose of each broadcast-axis sum. */
    private static INDArray reference(Shapes shape, boolean floor, int output) {
        long[] domain = broadcastShape(shape.x, shape.y);
        long[] target = output == 1 ? shape.x : output == 2 ? shape.y : domain;
        double[] result = new double[length(target)];
        double[] x = values(shape.x, 0);
        double[] y = values(shape.y, 1);
        double[] eps = values(domain, 2);
        double[] vx = values(shape.x, 3);
        double[] vy = values(shape.y, 4);
        for (int i = 0; i < length(domain); ++i) {
            int ix = inputIndex(i, domain, shape.x);
            int iy = inputIndex(i, domain, shape.y);
            double ratio = x[ix] / y[iy];
            assertTrue(Math.abs(ratio - Math.rint(ratio)) > 1e-3, "quotient too close to a jump");
            double quotient = floor ? Math.floor(ratio) : ratio < 0 ? Math.ceil(ratio) : Math.floor(ratio);
            if (output == 0) {
                result[i] = x[ix] - y[iy] * quotient;
            } else if (output == 1) {
                result[ix] += eps[i];
            } else if (output == 2) {
                result[iy] -= eps[i] * quotient;
            } else {
                result[i] = vx[ix] - vy[iy] * quotient;
            }
        }
        return Nd4j.createFromArray(result).reshape('c', target);
    }

    private static void assertArray(INDArray expected, INDArray actual) {
        assertEquals(DataType.DOUBLE, actual.dataType());
        assertTrue(expected.equalShapes(actual), "shape mismatch: " + expected + " vs " + actual);
        assertTrue(expected.equalsWithEps(actual, 1e-8), "expected " + expected + ", got " + actual);
    }
}
