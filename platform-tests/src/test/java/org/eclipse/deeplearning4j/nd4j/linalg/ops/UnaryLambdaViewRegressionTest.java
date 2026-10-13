/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import static org.junit.jupiter.api.Assertions.*;

/** ThresholdedRelu must preserve view origins, aliasing, and device-current siblings. */
class UnaryLambdaViewRegressionTest {
    @Test
    void thresholdedReluInPlaceViewsPreserveExceptionalValuesAndSentinels() {
        double[] values = {Double.NEGATIVE_INFINITY, -1.0, -0.0, 0.0,
                0.25, 0.5, Double.POSITIVE_INFINITY, Double.NaN};
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            for (char order : new char[]{'c', 'f'}) {
                for (double theta : new double[]{-0.5, 0.0, 0.24999, Double.NaN}) {
                    try (INDArray parent = Nd4j.create(type, new long[]{4, 11}, order);
                         INDArray data = Nd4j.createFromArray(values).castTo(type).reshape(2, 4);
                         INDArray threshold = Nd4j.scalar(type, theta);
                         INDArray view = parent.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(1, 2, 9))) {
                        parent.assign(-512);
                        view.assign(data);
                        double typedTheta = threshold.getDouble(0);
                        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("thresholdedrelu")
                                .addInputs(view).addOutputs(view).callInplace(true)
                                .addFloatingPointArguments(theta).build());
                        assertEquals(type, view.dataType());
                        double[] actual = parent.data().asDouble();
                        long[] strides = parent.stride();
                        for (int row = 0; row < 4; row++) {
                            for (int col = 0; col < 11; col++) {
                                double expected = -512;
                                if (row >= 1 && row < 3 && col >= 1 && col < 9 && (col - 1) % 2 == 0) {
                                    double x = values[(row - 1) * 4 + (col - 1) / 2];
                                    expected = x > typedTheta ? x : 0.0;
                                }
                                double value = actual[Math.toIntExact(row * strides[0] + col * strides[1])];
                                assertEquals(Double.doubleToRawLongBits(expected), Double.doubleToRawLongBits(value),
                                        type + "/" + order + "/" + theta + " at " + row + "," + col);
                            }
                        }
                    }
                }
            }
        }
    }

    @Test
    void thresholdedReluDoesNotOverwriteDeviceCurrentSiblingViews() {
        float[] values = {-1f, 0f, 0.5f, 1f, -0.25f, 0.25f};
        for (char order : new char[]{'c', 'f'}) {
            try (INDArray parent = Nd4j.create(DataType.FLOAT, new long[]{6, 10}, order);
                 INDArray data = Nd4j.createFromArray(values).reshape(2, 3);
                 INDArray input = parent.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(1, 2, 7));
                 INDArray output = parent.get(NDArrayIndex.interval(3, 5), NDArrayIndex.interval(2, 2, 8))) {
                parent.assign(-256f);
                input.assign(data);
                // On CUDA this leaves the whole backing buffer device-current. Do not
                // read it on the host before writing the disjoint output sibling.
                parent.muli(2f);
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("thresholdedrelu")
                        .addInputs(input).addOutputs(output).addFloatingPointArguments(0.5).build());
                float[] actual = parent.data().asFloat();
                long[] strides = parent.stride();
                for (int row = 0; row < 6; row++) {
                    for (int col = 0; col < 10; col++) {
                        float expected = -512f;
                        if (row >= 1 && row < 3 && col >= 1 && col < 7 && (col - 1) % 2 == 0)
                            expected = 2f * values[(row - 1) * 3 + (col - 1) / 2];
                        if (row >= 3 && row < 5 && col >= 2 && col < 8 && (col - 2) % 2 == 0) {
                            float x = 2f * values[(row - 3) * 3 + (col - 2) / 2];
                            expected = x > 0.5f ? x : 0f;
                        }
                        assertEquals(expected, actual[Math.toIntExact(row * strides[0] + col * strides[1])],
                                "device-current sibling " + order + " at " + row + "," + col);
                    }
                }
            }
        }
    }

    @Test
    void thresholdedReluPreservesViewOriginsAndOutputSentinels() {
        float[] values = {-1f, 0f, 0.5f, 1f, -0.3f, 0.25f};
        for (char order : new char[]{'c', 'f'}) {
            try (INDArray source = Nd4j.create(DataType.FLOAT, 4, 8);
                 INDArray target = Nd4j.create(DataType.FLOAT, new long[]{5, 9}, order);
                 INDArray data = Nd4j.createFromArray(values).reshape(2, 3);
                 INDArray input = source.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(1, 2, 7));
                 INDArray output = target.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(2, 2, 8))) {
                source.assign(-512f);
                target.assign(-512f);
                input.assign(data);
                assertTrue(input.offset() > 0 && output.offset() > 0);
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("thresholdedrelu")
                        .addInputs(input).addOutputs(output).addFloatingPointArguments(0.25).build());
                float[] actual = target.data().asFloat();
                long[] strides = target.stride();
                for (int row = 0; row < 5; row++) {
                    for (int col = 0; col < 9; col++) {
                        float expected = -512f;
                        if (row >= 1 && row < 3 && col >= 2 && col < 8 && (col - 2) % 2 == 0) {
                            float x = values[(row - 1) * 3 + (col - 2) / 2];
                            expected = x > 0.25f ? x : 0f;
                        }
                        assertEquals(expected, actual[Math.toIntExact(row * strides[0] + col * strides[1])],
                                "order=" + order + " row=" + row + " col=" + col);
                    }
                }
                try (INDArray logicalInput = input.dup('c')) {
                    assertArrayEquals(values, logicalInput.data().asFloat(), "input must remain unchanged");
                }
            }
        }
    }
}
