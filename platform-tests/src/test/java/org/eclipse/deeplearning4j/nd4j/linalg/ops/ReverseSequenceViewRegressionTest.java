/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.*;

/** Common logical coordinates, independent operand strides, and valid-prefix reversal. */
class ReverseSequenceViewRegressionTest {
    @Test
    void reverseSequencePreservesLayoutViewsZeroLengthsAndPoisonedTails() {
        int[] lengths = {0, 2, 4};
        for (char inputOrder : new char[]{'c', 'f'}) {
            for (char outputOrder : new char[]{'c', 'f'}) {
                for (int layout = 0; layout < 2; layout++) {
                    for (DataType lengthType : new DataType[]{DataType.INT, DataType.LONG}) {
                        try (INDArray source = Nd4j.create(DataType.FLOAT, new long[]{6, 8, 7}, inputOrder);
                             INDArray target = Nd4j.create(DataType.FLOAT, new long[]{7, 9, 8}, outputOrder);
                             INDArray lengthParent = Nd4j.createFromArray(99, 0, 99, 2, 99, 4, 99).castTo(lengthType);
                             INDArray seqLengths = lengthParent.get(NDArrayIndex.interval(1, 2, 7));
                             INDArray inputBase = source.get(NDArrayIndex.interval(1, 5),
                                     NDArrayIndex.interval(1, 2, 7), NDArrayIndex.interval(2, 2, 6));
                             INDArray outputBase = target.get(NDArrayIndex.interval(2, 6),
                                     NDArrayIndex.interval(2, 2, 8), NDArrayIndex.interval(1, 3, 7));
                             INDArray data = Nd4j.create(DataType.FLOAT, 4, 3, 2)) {
                            source.assign(-512f);
                            target.assign(-512f);
                            for (int t = 0; t < 4; t++) for (int b = 0; b < 3; b++) for (int f = 0; f < 2; f++)
                                data.putScalar(new long[]{t, b, f}, value(t, b, f));
                            inputBase.assign(data);
                            INDArray input = layout == 0 ? inputBase : inputBase.permute(1, 0, 2);
                            INDArray output = layout == 0 ? outputBase : outputBase.permute(1, 0, 2);
                            assertTrue(input.offset() > 0 && output.offset() > 0);
                            Nd4j.getExecutioner().exec(DynamicCustomOp.builder("reverse_sequence")
                                    .addInputs(input, seqLengths).addOutputs(output)
                                    .addIntegerArguments(layout == 0 ? 0 : 1, layout == 0 ? 1 : 0).build());
                            float[] actual = target.data().asFloat();
                            long[] strides = target.stride();
                            String context = inputOrder + "/" + outputOrder + "/" + layout + "/" + lengthType;
                            for (int t = 0; t < 7; t++) for (int b = 0; b < 9; b++) for (int f = 0; f < 8; f++) {
                                float expected = -512f;
                                if (t >= 2 && t < 6 && b >= 2 && b < 8 && (b - 2) % 2 == 0 && (f == 1 || f == 4)) {
                                    int logicalT = t - 2, logicalB = (b - 2) / 2, logicalF = (f - 1) / 3;
                                    int sourceT = logicalT < lengths[logicalB] ? lengths[logicalB] - 1 - logicalT : logicalT;
                                    expected = value(sourceT, logicalB, logicalF);
                                }
                                assertEquals(expected, actual[Math.toIntExact(t * strides[0] + b * strides[1] + f * strides[2])],
                                        context + " at " + t + "," + b + "," + f);
                            }
                            float[] original = source.data().asFloat();
                            strides = source.stride();
                            for (int t = 0; t < 6; t++) for (int b = 0; b < 8; b++) for (int f = 0; f < 7; f++) {
                                float expected = -512f;
                                if (t >= 1 && t < 5 && b >= 1 && b < 7 && (b - 1) % 2 == 0 && (f == 2 || f == 4))
                                    expected = value(t - 1, (b - 1) / 2, (f - 2) / 2);
                                assertEquals(expected, original[Math.toIntExact(t * strides[0] + b * strides[1] + f * strides[2])],
                                        context + " input changed at " + t + "," + b + "," + f);
                            }
                        }
                    }
                }
            }
        }
    }

    private static float value(int time, int batch, int feature) {
        if (batch == 0 || (batch == 1 && time >= 2)) return Float.NaN;
        return 100f * time + 10f * batch + feature;
    }
}
