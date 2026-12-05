/*
 *  ******************************************************************************
 *  *
 *  * Licensed under the Apache License, Version 2.0 (the "License");
 *  * you may not use this file except in compliance with the License.
 *  * You may obtain a copy of the License at
 *  *
 *  *     http://www.apache.org/licenses/LICENSE-2.0
 *  *
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS,
 *  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  * See the License for the specific language governing permissions and
 *  * limitations under the License.
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.loss.LogPoissonLoss;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Strict dtype and branch-boundary contract for the full Poisson loss Stirling correction. */
public class LogPoissonFullContractRegressionTest extends BaseNd4jTestWithBackends {

    private static final double[] LABELS = {0.0, 0.5, 1.0, 1.000001, 2.0};
    private static final double[] LOG_PREDICTIONS = {0.2, -0.15, 0.4, -0.3, 0.1};

    private static Stream<Nd4jBackend> backends() {
        return BACKENDS.stream();
    }

    @ParameterizedTest
    @MethodSource("backends")
    public void testStirlingCorrectionBoundaryDouble(Nd4jBackend backend) {
        assertFullLossContract(DataType.DOUBLE, 1e-12);
    }

    @ParameterizedTest
    @MethodSource("backends")
    public void testStirlingCorrectionBoundaryFloat(Nd4jBackend backend) {
        assertFullLossContract(DataType.FLOAT, 2e-6);
    }

    private static void assertFullLossContract(DataType type, double tolerance) {
        try (INDArray labels = Nd4j.create(LABELS, new long[]{1, LABELS.length}, type);
             INDArray logPredictions = Nd4j.create(LOG_PREDICTIONS, new long[]{1, LOG_PREDICTIONS.length}, type);
             INDArray output = Nd4j.loss().logPoisson(labels, logPredictions, null, LossReduce.NONE, true);
             SameDiff sd = SameDiff.create()) {

        for (int i = 0; i < LABELS.length; i++) {
            double z = LABELS[i];
            double c = LOG_PREDICTIONS[i];
            double stirling = z > 1.0
                    ? z * Math.log(z) - z + 0.5 * Math.log(2.0 * Math.PI * z)
                    : 0.0;
            double expected = Math.exp(c) - z * c + stirling;
            double actual = output.getDouble(0, i);
            assertTrue(Double.isFinite(actual), "dtype=" + type + ", z=" + z + " produced " + actual);
            assertEquals(expected, actual, tolerance, "dtype=" + type + ", z=" + z);
        }

        SDVariable labelsVar = sd.var("labels", labels.dup());
        SDVariable predictionsVar = sd.var("logPredictions", logPredictions.dup());
        SDVariable weightsVar = sd.var("weights", Nd4j.ones(type, labels.shape()));
        new LogPoissonLoss(sd, labelsVar, predictionsVar, weightsVar, LossReduce.NONE, true)
                .outputVariable().sum().markAsLoss();
        Map<String, INDArray> gradients = sd.calculateGradients(Collections.emptyMap(),
                Arrays.asList("labels", "logPredictions"));
        INDArray labelGradient = gradients.get("labels");
        INDArray predictionGradient = gradients.get("logPredictions");
        for (int i = 0; i < LABELS.length; i++) {
            double z = LABELS[i];
            double c = LOG_PREDICTIONS[i];
            assertEquals(Math.exp(c) - z, predictionGradient.getDouble(0, i), tolerance,
                    "dL/dc dtype=" + type + ", z=" + z);
            if (z != 1.0) {
                double expectedLabelGradient = z > 1.0 ? Math.log(z) + 0.5 / z - c : -c;
                assertEquals(expectedLabelGradient, labelGradient.getDouble(0, i), tolerance,
                        "dL/dz dtype=" + type + ", z=" + z);
            }
        }
        }
    }
}
