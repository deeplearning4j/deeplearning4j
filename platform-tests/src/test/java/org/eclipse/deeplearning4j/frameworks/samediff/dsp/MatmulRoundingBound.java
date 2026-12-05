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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * How far two correct GEMM kernels can differ on {@code alpha * (x . y)} for 2-D {@code x} [M, K]
 * and {@code y} [K, N].
 *
 * <p>Each evaluation of one output element is within
 * {@code gamma * |alpha| * sum_k |x[m,k] * y[k,n]|} of the exact value, with
 * {@code gamma = t * u / (1 - t * u)}, {@code t = K + 2} and {@code u} the unit roundoff of the
 * data type, whatever order the K products are accumulated in, with or without fused
 * multiply-add, and wherever alpha is applied. Two kernels therefore differ by at most twice that.
 * A DSP plan runs a matmul through more than one kernel over its life (a member's own matmul,
 * the grouped call, a graph backend's lowering), so their results differ in the last bits; a wrong
 * alpha or beta, a member in the wrong group or an output that was not zeroed differs by orders of
 * magnitude more.
 */
final class MatmulRoundingBound {

    private MatmulRoundingBound() {
    }

    /** The bound for every output element, in C order over [M, N]. */
    static double[] of(INDArray x, INDArray y, double alpha) {
        int rows = (int) x.size(0);
        int terms = (int) x.size(1);
        int columns = (int) y.size(1);
        double unitRoundoff = unitRoundoff(x.dataType());
        double factors = terms + 2;
        double gamma = factors * unitRoundoff / (1.0 - factors * unitRoundoff);
        double[] xValues = x.dup('c').data().asDouble();
        double[] yValues = y.dup('c').data().asDouble();
        double[] bounds = new double[rows * columns];
        for (int m = 0; m < rows; m++) {
            for (int n = 0; n < columns; n++) {
                double magnitude = 0.0;
                for (int k = 0; k < terms; k++) {
                    magnitude += Math.abs(xValues[m * terms + k] * yValues[k * columns + n]);
                }
                bounds[m * columns + n] = 2.0 * gamma * Math.abs(alpha) * magnitude;
            }
        }
        return bounds;
    }

    /** Fails unless every element of {@code actual} is within its bound of {@code expected}. */
    static void assertWithin(INDArray expected, INDArray actual, double[] bounds, String where) {
        double[] expectedValues = expected.dup('c').data().asDouble();
        double[] actualValues = actual.dup('c').data().asDouble();
        assertEquals(expectedValues.length, actualValues.length, where + ": element count");
        for (int i = 0; i < expectedValues.length; i++) {
            final int element = i;
            assertTrue(Math.abs(expectedValues[i] - actualValues[i]) <= bounds[i],
                    () -> where + " element " + element + ": differs from the eager reference by more "
                            + "than GEMM rounding. expected=" + expectedValues[element]
                            + " actual=" + actualValues[element] + " bound=" + bounds[element]
                            + " expectedArray=" + expected + " actualArray=" + actual);
        }
    }

    /** Half the distance from 1.0 to the next representable value of {@code dataType}. */
    static double unitRoundoff(DataType dataType) {
        switch (dataType) {
            case DOUBLE:
                return 0x1p-53;
            case FLOAT:
                return 0x1p-24;
            case HALF:
                return 0x1p-11;
            case BFLOAT16:
                return 0x1p-8;
            default:
                throw new IllegalArgumentException("No rounding bound for matmul operands of type " + dataType);
        }
    }
}
