/*
 *  ******************************************************************************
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
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.nd4j.linalg.indexing.NDArrayIndex.interval;

/**
 * Native norm_max is max(|x|) and, per INC-513fe7ccf87b (NaN-FIRST everywhere), propagates NaN.
 *
 * Any NaN element in a reduction slice produces NaN regardless of where it sits relative to
 * thread or block partition boundaries. Per-thread and per-block partials are merged with max
 * (propagating NaN), so a large multithreaded finite reduction equals the true maximum rather
 * than a sum of partial maxima. The maximum of |x| is one of the stored inputs, so every finite
 * comparison here is exact.
 */
public class NormMaxNanAndMergeTest {

    enum FloatType {
        DOUBLE(DataType.DOUBLE), FLOAT(DataType.FLOAT), HALF(DataType.HALF), BFLOAT16(DataType.BFLOAT16);

        final DataType dataType;

        FloatType(DataType dataType) {
            this.dataType = dataType;
        }
    }

    @ParameterizedTest
    @EnumSource(FloatType.class)
    void largeFullReduceIsTheTrueMaximum(FloatType type) {
        DataType dt = type.dataType;
        int n = 1 << 22;
        Nd4j.getRandom().setSeed(11);
        INDArray x = Nd4j.rand(DataType.DOUBLE, n).muli(2.0).subi(1.0).castTo(dt);
        x.putScalar(3, 4.25);
        x.putScalar(n - 8, -5.5);

        assertEquals(5.5, x.normmaxNumber().doubleValue(), 0.0,
                "norm_max of a large " + dt + " array must be the largest |x|, not a merge of partials");
    }

    @ParameterizedTest
    @EnumSource(FloatType.class)
    void largeFullReducePropagatesNanAfterTheMaximum(FloatType type) {
        DataType dt = type.dataType;
        int n = 1 << 22;
        Nd4j.getRandom().setSeed(13);
        INDArray x = Nd4j.rand(DataType.DOUBLE, n).muli(2.0).subi(1.0).castTo(dt);
        // The maximum is immediately followed by a NaN in the same partition, and
        // further NaNs are spread across every partition.
        x.putScalar(n - 8, -5.5);
        x.putScalar(n - 7, Double.NaN);
        for (int i = 0; i < n; i += 100_003)
            x.putScalar(i, Double.NaN);

        assertTrue(Double.isNaN(x.normmaxNumber().doubleValue()),
                "norm_max of a large " + dt + " array must propagate NaN wherever it sits");
    }

    @ParameterizedTest
    @EnumSource(FloatType.class)
    void alongDimensionPropagatesNan(FloatType type) {
        DataType dt = type.dataType;
        long rows = 64, cols = 4099;
        Nd4j.getRandom().setSeed(17);
        INDArray x = Nd4j.rand(DataType.DOUBLE, rows, cols).muli(8.0).subi(4.0).castTo(dt);
        plantNans(x);

        assertReductionsMatchReference(x, dt + " C-order");
    }

    @ParameterizedTest
    @EnumSource(FloatType.class)
    void steppedViewPropagatesNanAndStaysInsideTheView(FloatType type) {
        DataType dt = type.dataType;
        long rows = 64, cols = 4099;
        Nd4j.getRandom().setSeed(19);
        // Everything outside the view is larger than any element inside it, so a
        // reduction that reads outside the view cannot pass on finite slices.
        INDArray base = Nd4j.create(dt, new long[]{2 * rows, 2 * cols + 1}, 'c').assign(100.0);
        INDArray x = base.get(interval(0, 2, 2 * rows, false), interval(1, 2, 2 * cols + 1, false));
        assertArrayEquals(new long[]{rows, cols}, x.shape());
        x.assign(Nd4j.rand(DataType.DOUBLE, rows, cols).muli(8.0).subi(4.0).castTo(dt));
        plantNans(x);

        assertReductionsMatchReference(x, dt + " stepped view");
    }

    @ParameterizedTest
    @EnumSource(FloatType.class)
    void nanDominatesInfinityAndFinite(FloatType type) {
        DataType dt = type.dataType;
        INDArray x = Nd4j.createFromArray(Double.NaN, -2.0, Double.NEGATIVE_INFINITY, 1.5, Double.NaN).castTo(dt);
        assertTrue(Double.isNaN(x.normmaxNumber().doubleValue()), "NaN must dominate -Infinity");

        INDArray infOnly = Nd4j.createFromArray(-2.0, Double.NEGATIVE_INFINITY, 1.5).castTo(dt);
        assertEquals(Double.POSITIVE_INFINITY, infOnly.normmaxNumber().doubleValue(), 0.0);

        INDArray y = Nd4j.createFromArray(Double.NaN, -2.0, 1.5, Double.NaN).castTo(dt);
        assertTrue(Double.isNaN(y.normmaxNumber().doubleValue()), "NaN must dominate finite values");
    }

    private static void plantNans(INDArray x) {
        long rows = x.size(0), cols = x.size(1);
        // Plant NaNs on even rows only so odd rows and unaffected columns remain finite and exercise
        // exact finite max(|x|) plus the stepped-view out-of-bounds canary.
        x.putScalar(0, 0, Double.NaN);
        x.putScalar(2, cols - 1, Double.NaN);
        for (long r = 0; r < rows; r += 2) {
            x.putScalar(r, (r * 977) % cols, Double.NaN);
            x.putScalar(r, (r * 131 + 5) % cols, Double.NaN);
        }
    }

    private static void assertReductionsMatchReference(INDArray x, String label) {
        long rows = x.size(0), cols = x.size(1);
        double[] values = x.dup('c').castTo(DataType.DOUBLE).data().asDouble();

        double[] rowMax = new double[(int) rows];
        double[] colMax = new double[(int) cols];
        double all = 0.0;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                double v = values[(int) (r * cols + c)];
                if (Double.isNaN(v)) {
                    rowMax[r] = Double.NaN;
                    colMax[c] = Double.NaN;
                    all = Double.NaN;
                    continue;
                }
                double a = Math.abs(v);
                if (!Double.isNaN(rowMax[r])) rowMax[r] = Math.max(rowMax[r], a);
                if (!Double.isNaN(colMax[c])) colMax[c] = Math.max(colMax[c], a);
                if (!Double.isNaN(all)) all = Math.max(all, a);
            }
        }

        assertArrayEquals(rowMax, x.normmax(1).castTo(DataType.DOUBLE).data().asDouble(), 0.0,
                label + ": norm_max along dimension 1");
        assertArrayEquals(colMax, x.normmax(0).castTo(DataType.DOUBLE).data().asDouble(), 0.0,
                label + ": norm_max along dimension 0");
        assertTrue(Double.isNaN(all) ? Double.isNaN(x.normmaxNumber().doubleValue())
                : all == x.normmaxNumber().doubleValue(), label + ": full norm_max");
    }
}
