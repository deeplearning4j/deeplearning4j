/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.frameworks.samediff;

import java.util.Collections;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.loss.bp.CtcLossBp;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** CTC loop indices are INT64 metadata, independent of storage dtypes. */
@Tag("samediff")
public class CtcGradientIndexTypeContractTest {
    private static final long[] SHAPE = {1, 4, 4};
    private static final double[] LOGITS = {
            -1.4, -1.6, -1.2, -1.5, -1.45, -1.62, -1.19, -1.46,
            -1.5, -1.64, -1.18, -1.42, -1.55, -1.66, -1.17, -1.38};
    private static final double[] SEED = {
            0.3, 0.2, -0.1, 0.4, -0.2, 0.5, 0.25, -0.15,
            0.35, 0.45, 0.1, -0.3, 0.6, -0.5, 0.2, 0.15};

    static Stream<Arguments> storageTypes() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF)
                .flatMap(logits -> Stream.of(DataType.INT32, DataType.INT64)
                        .map(indices -> Arguments.of(logits, indices)));
    }

    private static INDArray metadata(DataType dtype, long... values) {
        if (dtype == DataType.INT64) {
            return Nd4j.createFromArray(values);
        }
        int[] ints = new int[values.length];
        for (int i = 0; i < values.length; ++i) {
            ints[i] = Math.toIntExact(values[i]);
        }
        return Nd4j.createFromArray(ints);
    }

    private static double[] values(INDArray array) {
        double[] values = new double[Math.toIntExact(array.length())];
        for (int i = 0; i < values.length; ++i) {
            values[i] = array.getDouble(i);
        }
        return values;
    }

    /** Native first derivative only: this oracle never invokes CtcLossBp.doDiff. */
    private static double nativeSeededGradient(INDArray labels, INDArray logits,
                                              INDArray labelLengths, INDArray inputLengths,
                                              double[] seed) {
        DynamicCustomOp op = DynamicCustomOp.builder("ctc_loss_grad")
                .addInputs(labels, logits, labelLengths, inputLengths)
                .addIntegerArguments(0)
                .build();
        INDArray[] result = Nd4j.exec(op);
        try {
            assertEquals(1, result.length);
            double value = 0;
            for (int i = 0; i < seed.length; ++i) {
                value += seed[i] * result[0].getDouble(i);
            }
            return value;
        } finally {
            for (INDArray array : result) {
                array.close();
            }
        }
    }

    @ParameterizedTest(name = "logits={0}, metadata={1}")
    @MethodSource("storageTypes")
    void secondDerivativeUsesWideLoopIndices(DataType logitType, DataType metadataType) {
        try (INDArray logits = Nd4j.create(LOGITS, SHAPE, logitType);
             INDArray labels = metadata(metadataType, 1, 2).reshape(1, 2);
             INDArray labelLengths = metadata(metadataType, 2);
             INDArray inputLengths = metadata(metadataType, 4);
             INDArray seed = Nd4j.create(SEED, SHAPE, logitType);
             SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.var("logits", logits.dup());
            SDVariable firstDerivative = new CtcLossBp(sd,
                    sd.constant("labels", labels.dup()), x,
                    sd.constant("labelLengths", labelLengths.dup()),
                    sd.constant("inputLengths", inputLengths.dup()), 0).outputVariable();
            firstDerivative.mul(sd.constant("seed", seed.dup())).sum().markAsLoss();

            // Differentiate w.r.t. logits, not a multiplier: this must traverse doDiff.
            INDArray actual = sd.calculateGradients(Collections.emptyMap(), "logits").get("logits");
            assertEquals(logitType, actual.dataType());
            assertArrayEquals(SHAPE, actual.shape());
            double[] seedValues = values(seed);
            double maxExpected = 0;
            // DOUBLE finite differences at the actual (possibly quantized) input/seed.
            // A second graph using the same doDiff would not be an independent oracle.
            try (INDArray referenceInput = Nd4j.create(values(logits), SHAPE, DataType.DOUBLE)) {
                double epsilon = 1e-5;
                for (int i = 0; i < referenceInput.length(); ++i) {
                    double original = referenceInput.getDouble(i);
                    referenceInput.putScalar(i, original + epsilon);
                    double plus = nativeSeededGradient(labels, referenceInput,
                            labelLengths, inputLengths, seedValues);
                    referenceInput.putScalar(i, original - epsilon);
                    double minus = nativeSeededGradient(labels, referenceInput,
                            labelLengths, inputLengths, seedValues);
                    referenceInput.putScalar(i, original);
                    double expected = (plus - minus) / (2 * epsilon);
                    double observed = actual.getDouble(i);
                    assertTrue(Double.isFinite(expected), "finite numerical reference at " + i);
                    assertTrue(Double.isFinite(observed), "finite analytic derivative at " + i);
                    maxExpected = Math.max(maxExpected, Math.abs(expected));
                    double absolute = logitType == DataType.HALF ? 5e-3
                            : logitType == DataType.FLOAT ? 5e-5 : 1e-6;
                    double relative = logitType == DataType.HALF ? 5e-2
                            : logitType == DataType.FLOAT ? 5e-3 : 1e-5;
                    assertEquals(expected, observed, absolute + relative * Math.abs(expected),
                            "CTC Hessian-vector component " + i);
                }
            }
            assertTrue(maxExpected > 1e-6, "the independent numerical witness must be nonzero");
        }
    }
}
