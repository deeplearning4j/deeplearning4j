/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.*;

/** Strict native CPU/CUDA tests of only the two scoped lstmLayer activation defects. */
public class LstmLayerActivationRegressionTest extends BaseNd4jTestWithBackends {
    private static final double SENTINEL = -512.0;
    private static final boolean[] BARGS = {true, false, true, true, false, true, false, false};

    @Override
    public char ordering() {
        return 'c';
    }

    static Stream<Arguments> hardSigmoidParameterCases() {
        List<Arguments> cases = new ArrayList<>();
        configs().forEach(cfg -> {
            Object backend = cfg.get()[0];
            for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
                for (int layout = 0; layout < 3; layout++) {
                    for (int role = 0; role < 3; role++) {
                        cases.add(Arguments.of(backend, type, layout, role));
                    }
                }
            }
        });
        return cases.stream();
    }

    @ParameterizedTest(name = "{1} layout={2} role={3}")
    @MethodSource("hardSigmoidParameterCases")
    void testHardSigmoidParametersAndViews(Nd4jBackend backend, DataType type, int layout, int role) {
        for (double[] pair : new double[][]{{0.4, 0.3}, {-0.4, 0.6}, {0.0, 0.3}, {0.5, -0.25}}) {
            int[] acts = {2, 3, 3};
            acts[role] = 7;
            double[][] parameters = parameters();
            parameters[role] = pair;
            INDArray[] inputs = inputs(type, layout);
            Slot out = new Slot(type, inputs[0].shape());
            INDArray expected = reference(inputs, acts, parameters);
            for (int repeat = 0; repeat < 2; repeat++) {
                out.parent.assign(SENTINEL);
                execute(false, inputs, acts, targs(acts, parameters, true), new INDArray[]{out.array});
                assertEquals(type, out.array.dataType());
                double tolerance = type == DataType.DOUBLE ? 1e-9 : type == DataType.FLOAT ? 2e-6 :
                                   type == DataType.HALF ? 0.004 : 0.03;
                assertValues(expected, out.array, tolerance, backend + " " + type + " layout=" + layout +
                             " role=" + role + " pair=" + Arrays.toString(pair));
                out.assertSentinels();
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testHardSigmoidDefaultsAndArgumentOrder(Nd4jBackend backend) {
        INDArray[] inputs = inputs(DataType.DOUBLE, 2);
        for (int role = 0; role < 3; role++) {
            int[] acts = {2, 3, 3};
            acts[role] = 7;
            double[][] p = parameters();
            p[role] = new double[]{0.2, 0.5};
            double[] omitted = targs(acts, p, false);
            double[] explicit = targs(acts, p, true);
            assertValues(reference(inputs, acts, p), forward(inputs, acts, omitted), 1e-9, "legacy role=" + role);
            assertValues(forward(inputs, acts, omitted), forward(inputs, acts, explicit), 0, "default forward");
            INDArray[] legacyBp = backward(inputs, acts, omitted);
            INDArray[] explicitBp = backward(inputs, acts, explicit);
            for (int i = 0; i < legacyBp.length; i++) {
                assertValues(legacyBp[i], explicitBp[i], 0, "default bp role=" + role + " input=" + i);
            }
        }
        int[] allHard = {7, 7, 7};
        double[][] distinct = {{0.35, 0.2}, {-0.45, 0.7}, {0.6, -0.1}};
        assertValues(reference(inputs, allHard, distinct), forward(inputs, allHard, targs(allHard, distinct, true)),
                     1e-9, "separate gate/cell/output pairs");
        double[] incomplete = {0.0, 0.35, 0.2};
        assertThrows(RuntimeException.class, () -> forward(inputs, allHard, incomplete));
        assertThrows(RuntimeException.class, () -> backward(inputs, allHard, incomplete));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testHardSigmoidFiniteDifferences(Nd4jBackend backend) {
        for (int role = 0; role < 3; role++) {
            for (double[] pair : new double[][]{{0.4, 0.3}, {-0.4, 0.6}, {0.0, 0.3}}) {
                int[] acts = {2, 3, 3};
                acts[role] = 7;
                double[][] p = parameters();
                p[role] = pair;
                checkFiniteDifferences(inputs(DataType.DOUBLE, 2), acts, targs(acts, p, true),
                                       backend + " hard sigmoid role=" + role + " " + Arrays.toString(pair));
            }
        }
        int[] allHard = {7, 7, 7};
        double[][] p = {{0.35, 0.2}, {-0.45, 0.7}, {0.6, 0.1}};
        checkFiniteDifferences(inputs(DataType.DOUBLE, 1), allHard, targs(allHard, p, true), "all hard sigmoid");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testThresholdedReluFiniteDifferences(Nd4jBackend backend) {
        int[] acts = {2, 3, 5};
        for (int layout = 0; layout < 3; layout++) {
            for (double threshold : new double[]{0.1, -0.1}) {
                INDArray[] inputs = inputs(DataType.DOUBLE, layout);
                double[][] p = parameters();
                p[2] = new double[]{threshold, 0};
                double[] args = targs(acts, p, true);
                assertValues(reference(inputs, acts, p), forward(inputs, acts, args), 1e-9, "threshold forward");
                // One cell is above and one below theta; neither is at the discontinuity.
                checkFiniteDifferences(inputs, acts, args, backend + " threshold=" + threshold + " layout=" + layout);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testThresholdedReluStrictBoundary(Nd4jBackend backend) {
        INDArray[] inputs = inputs(DataType.DOUBLE, 0);
        for (INDArray input : inputs) input.assign(0.0);
        inputs[3].putScalar(4, 0.25);
        inputs[3].putScalar(5, 0.5);
        int[] acts = {3, 3, 5};
        double[][] p = {{0.0, 1.0}, {1.0, 0.0}, {0.25, 0.0}};
        double[] args = targs(acts, p, true);
        INDArray[] gradients = backward(inputs, acts, args);
        assertEquals(0.0, gradients[3].getDouble(4), 0, "x == theta has zero slope");
        assertEquals(2.0, gradients[3].getDouble(5), 0, "x > theta has unit slope in both batches");
        for (int batch = 0; batch < 2; batch++) {
            assertEquals(0.0, gradients[5].getDouble(batch, 0), 0);
            assertEquals(1.0, gradients[5].getDouble(batch, 1), 0);
        }
    }

    private static double[][] parameters() {
        return new double[][]{{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}};
    }

    private static double[] targs(int[] acts, double[][] p, boolean includeHard) {
        List<Double> args = new ArrayList<>();
        args.add(0.0); // cellClip
        for (int role = 0; role < 3; role++) {
            int act = acts[role];
            if (act == 3 || act == 5 || (act == 7 && includeHard)) args.add(p[role][0]);
            if (act == 3 || (act == 7 && includeHard)) args.add(p[role][1]);
        }
        return args.stream().mapToDouble(Double::doubleValue).toArray();
    }

    private static INDArray[] inputs(DataType type, int layout) {
        INDArray[] source = {
            Nd4j.createFromArray(0.4, -0.2, -0.3, 0.5).reshape(2, 2, 1),
            Nd4j.createFromArray(-0.08, 0.06, 0.04, -0.05, 0.1, -0.07, 0.03, 0.09,
                                 0.07, -0.04, -0.03, 0.08, -0.06, 0.05, -0.02, 0.04).reshape(2, 8),
            Nd4j.createFromArray(0.04, -0.03, 0.02, 0.05, -0.04, 0.01, 0.03, -0.02,
                                 -0.02, 0.05, -0.04, 0.01, 0.03, -0.05, 0.02, 0.04).reshape(2, 8),
            Nd4j.createFromArray(-3.0, 3.0, -0.4, 0.3, 0.45, -0.4, 0.5, -0.3),
            Nd4j.createFromArray(0.12, -0.08, -0.06, 0.15).reshape(2, 2),
            Nd4j.createFromArray(0.35, -0.25, 0.2, -0.3).reshape(2, 2)
        };
        INDArray[] result = new INDArray[source.length];
        for (int i = 0; i < source.length; i++) {
            INDArray converted = source[i].castTo(type);
            if (layout == 2) {
                Slot slot = new Slot(type, source[i].shape());
                slot.array.assign(converted);
                result[i] = slot.array;
            } else {
                result[i] = converted.dup(layout == 0 ? 'c' : 'f');
            }
        }
        return result;
    }

    private static void execute(boolean bp, INDArray[] inputs, int[] acts, double[] args, INDArray[] outputs) {
        long[] iargs = {2, 0, acts[0], acts[1], acts[2]}; // NST, forward
        DynamicCustomOp op = DynamicCustomOp.builder(bp ? "lstmLayer_bp" : "lstmLayer")
                .addInputs(inputs).addOutputs(outputs).addIntegerArguments(iargs)
                .addFloatingPointArguments(Arrays.stream(args).boxed().toArray(Double[]::new))
                .addBooleanArguments(BARGS).build();
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            // These tests own the requested generic CPU/CUDA contract, not a vendor LSTM.
            context.allowHelpers(false);
            context.setInputArrays(inputs);
            context.setOutputArrays(outputs);
            context.setIArguments(iargs);
            context.setTArguments(args);
            context.setBArguments(BARGS);
            Nd4j.exec(op, context);
        } catch (Exception e) {
            throw new RuntimeException("Native lstmLayer execution/context close failed", e);
        }
    }

    private static INDArray forward(INDArray[] inputs, int[] acts, double[] args) {
        INDArray out = Nd4j.create(inputs[0].dataType(), inputs[0].shape());
        execute(false, inputs, acts, args, new INDArray[]{out});
        return out;
    }

    private static INDArray[] backward(INDArray[] inputs, int[] acts, double[] args) {
        INDArray[] bpInputs = Arrays.copyOf(inputs, inputs.length + 1);
        bpInputs[inputs.length] = Nd4j.ones(inputs[0].dataType(), inputs[0].shape());
        INDArray[] outputs = new INDArray[inputs.length];
        Slot[] slots = new Slot[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            slots[i] = new Slot(inputs[i].dataType(), inputs[i].shape());
            outputs[i] = slots[i].array;
        }
        execute(true, bpInputs, acts, args, outputs);
        for (int i = 0; i < slots.length; i++) {
            slots[i].assertSentinels();
            assertEquals(inputs[i].dataType(), outputs[i].dataType());
        }
        return outputs;
    }

    private static void checkFiniteDifferences(INDArray[] inputs, int[] acts, double[] args, String label) {
        INDArray[] gradients = backward(inputs, acts, args);
        INDArray[] repeated = backward(inputs, acts, args);
        final double step = 1e-5;
        for (int input = 0; input < inputs.length; input++) {
            assertValues(gradients[input], repeated[input], 1e-12, label + " repeat input=" + input);
            for (long index = 0; index < inputs[input].length(); index++) {
                long[] coordinate = coordinates(index, inputs[input].shape());
                double original = inputs[input].getDouble(coordinate);
                double plus;
                double minus;
                try {
                    inputs[input].putScalar(coordinate, original + step);
                    plus = forward(inputs, acts, args).sumNumber().doubleValue();
                    inputs[input].putScalar(coordinate, original - step);
                    minus = forward(inputs, acts, args).sumNumber().doubleValue();
                } finally {
                    inputs[input].putScalar(coordinate, original);
                }
                double numerical = (plus - minus) / (2 * step);
                double analytic = gradients[input].getDouble(coordinate);
                assertEquals(numerical, analytic, 3e-6 * Math.max(1, Math.abs(numerical)),
                             label + " input=" + input + " coordinate=" + Arrays.toString(coordinate));
            }
        }
    }

    private static INDArray reference(INDArray[] in, int[] acts, double[][] p) {
        INDArray expected = Nd4j.create(DataType.DOUBLE, 2, 2, 1);
        for (int batch = 0; batch < 2; batch++) {
            double[] z = new double[8];
            for (int column = 0; column < 8; column++) {
                z[column] = in[3].getDouble(column);
                for (int feature = 0; feature < 2; feature++) {
                    z[column] += in[0].getDouble(batch, feature, 0) * in[1].getDouble(feature, column);
                    z[column] += in[4].getDouble(batch, feature) * in[2].getDouble(feature, column);
                }
            }
            for (int hidden = 0; hidden < 2; hidden++) {
                double i = activation(z[hidden], acts[0], p[0]);
                double f = activation(z[2 + hidden], acts[0], p[0]);
                double g = activation(z[4 + hidden], acts[1], p[1]);
                double o = activation(z[6 + hidden], acts[0], p[0]);
                double c = f * in[5].getDouble(batch, hidden) + i * g;
                expected.putScalar(new long[]{batch, hidden, 0}, o * activation(c, acts[2], p[2]));
            }
        }
        return expected;
    }

    private static double activation(double x, int act, double[] parameters) {
        double alpha = (float) parameters[0]; // existing native parameter storage is float
        double beta = (float) parameters[1];
        switch (act) {
            case 2: return 1.0 / (1.0 + Math.exp(-x));
            case 3: return alpha * x + beta;
            case 5: return x > alpha ? x : 0.0;
            case 7: return Math.min(1.0, Math.max(0.0, alpha * x + beta));
            default: throw new AssertionError("Unexpected activation " + act);
        }
    }

    private static void assertValues(INDArray expected, INDArray actual, double tolerance, String label) {
        assertArrayEquals(expected.shape(), actual.shape(), label + " shape");
        for (long i = 0; i < expected.length(); i++) {
            long[] coordinate = coordinates(i, expected.shape());
            assertEquals(expected.getDouble(coordinate), actual.getDouble(coordinate), tolerance,
                         label + " " + Arrays.toString(coordinate));
        }
    }

    private static long[] coordinates(long index, long[] shape) {
        long[] result = new long[shape.length];
        for (int dimension = shape.length - 1; dimension >= 0; dimension--) {
            result[dimension] = index % shape[dimension];
            index /= shape[dimension];
        }
        return result;
    }

    /** Every output is a stepped, offset view in a differently-strided sentinel parent. */
    private static final class Slot {
        final INDArray parent;
        final INDArray array;

        Slot(DataType type, long[] shape) {
            long[] parentShape = new long[shape.length];
            INDArrayIndex[] indices = new INDArrayIndex[shape.length];
            for (int dimension = 0; dimension < shape.length; dimension++) {
                parentShape[dimension] = 2 * shape[dimension] + 1;
                indices[dimension] = NDArrayIndex.interval(1, 2, parentShape[dimension]);
            }
            parent = Nd4j.create(type, parentShape).assign(SENTINEL);
            array = parent.get(indices);
            assertTrue(array.isView());
            assertArrayEquals(shape, array.shape());
        }

        void assertSentinels() {
            for (long i = 0; i < parent.length(); i++) {
                long[] coordinate = coordinates(i, parent.shape());
                boolean selected = true;
                for (long value : coordinate) selected &= (value & 1) == 1;
                if (!selected) assertEquals(SENTINEL, parent.getDouble(coordinate), 0, "sentinel " + Arrays.toString(coordinate));
            }
        }
    }
}
