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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.opentest4j.AssertionFailedError;

/**
 * {@link KernelCatalogComparison#assertNotSignificantBound}'s two shares, each in its own measure ({@link
 * KernelCatalogComparison#notSignificantBound}), and the floating lattices it measures on ({@link
 * TranscendentalUlp}), FLOAT8 (E4M3FN) and FLOAT8_E5M2 included.
 *
 * <p>A leaf share bounds {@code expected}'s own value, so a tiny normal result is held to its own ULP: a lane that
 * doubles erfc(5) = 1.5e-12 FAILS (the unit-scale floor it used to be held to, 2 ULP of 1/2 = 1.2e-7, admitted it).
 * A contraction share keeps the unit-scale floor: its terms are unit scale however small their sum is.
 */
class NotSignificantLatticeBoundTest {

    private static final float ERFC_5 = 1.5374597e-12f;

    private static INDArray floats(float... values) {
        return Nd4j.createFromArray(values);
    }

    private static void holds(INDArray expected, INDArray actual, double declared, double contraction) {
        KernelCatalogComparison.assertNotSignificantBound("lattice", expected, actual, declared, contraction, null);
    }

    private static void rejects(INDArray expected, INDArray actual, double declared, double contraction) {
        assertThrows(AssertionFailedError.class, () -> holds(expected, actual, declared, contraction),
                () -> expected + " vs " + actual + " must fail at declared " + declared + " (contraction share "
                        + contraction + ")");
    }

    @Test
    void aHundredPercentErrorOnATinyNormalLeafResultFails() {
        rejects(floats(ERFC_5), floats(3.0e-12f), 2.0, 0.0);
        rejects(floats(ERFC_5), floats(3.0e-12f), 8.0, 0.0);
        // The same pair as a contraction share keeps the unit-scale floor and passes: the policy difference.
        holds(floats(ERFC_5), floats(3.0e-12f), 2.0, 2.0);
    }

    @Test
    void aLeafShareIsHeldToTheResultsOwnUlp() {
        holds(floats(ERFC_5), floats(Math.nextUp(ERFC_5)), 1.0, 0.0);
        holds(floats(ERFC_5), floats(Math.nextDown(ERFC_5)), 1.0, 0.0);
        rejects(floats(ERFC_5), floats(Math.nextUp(Math.nextUp(ERFC_5))), 1.0, 0.0);
        final float small = 1.0e-3f;
        holds(floats(small), floats(Math.nextUp(Math.nextUp(small))), 2.0, 0.0);
        rejects(floats(small), floats(small + 3.0e-8f), 1.0, 0.0);
    }

    @Test
    void aContractionShareKeepsTheUnitScaleFloor() {
        final float small = 1.0e-3f;
        // 3e-8 is half a FLOAT32 ULP of 1/2 and about 258 ULP of 1e-3.
        holds(floats(small), floats(small + 3.0e-8f), 1.0, 1.0);
        assertEquals(MatmulContractionBound.unitRoundoff(DataType.FLOAT),
                KernelCatalogComparison.notSignificantBound(DataType.FLOAT, small, 1.0, 0.0));
    }

    @Test
    void bothSharesAgreeAtAndAboveOneHalf() {
        for (float value : new float[] {0.5f, 0.75f, 1.0f, 375.0f, 6.0e4f}) {
            assertEquals(KernelCatalogComparison.notSignificantBound(DataType.FLOAT, value, 3.0, 0.0),
                    KernelCatalogComparison.notSignificantBound(DataType.FLOAT, value, 0.0, 3.0), "at " + value);
            holds(floats(value), floats(Math.nextUp(value)), 1.0, 0.0);
            holds(floats(value), floats(Math.nextUp(value)), 1.0, 1.0);
        }
        // exp(5.9) = 375: one FLOAT32 ULP there is 3.05e-5.
        assertEquals(0x1p-15, KernelCatalogComparison.notSignificantBound(DataType.FLOAT, 375.0, 0.0, 1.0));
    }

    @Test
    void theSharesAddAsIndependentRoundings() {
        final double contraction = KernelCatalogComparison.notSignificantBound(DataType.FLOAT, ERFC_5, 2.0, 0.0);
        final double leaf = KernelCatalogComparison.notSignificantBound(DataType.FLOAT, ERFC_5, 0.0, 3.0);
        assertEquals(contraction + leaf, KernelCatalogComparison.notSignificantBound(DataType.FLOAT, ERFC_5, 2.0, 3.0));
    }

    /**
     * A FLOAT subnormal {@code expected} is held on its own lattice (the comparison's subnormal branch, never {@link
     * KernelCatalogComparison#notSignificantBound}): a flush to +0 FAILS (the signed-zero clause), and a flush to the
     * nearest normal 2^-126 FAILS (2^23 - 1 lattice steps from 2^-149), whatever the declared bound and whether or not
     * it is a contraction share, whose unit-scale floor would otherwise admit either.
     */
    @Test
    void aFloatSubnormalFlushedToZeroOrToTheNearestNormalFails() {
        final INDArray smallest = floats(Float.MIN_VALUE);
        assertEquals(Float.MIN_VALUE, smallest.getFloat(0), "the expected subnormal must survive its own storage");
        rejects(smallest, floats(0.0f), 8.0, 0.0);
        rejects(smallest, floats(0.0f), 8.0, 8.0);
        rejects(smallest, floats(Float.MIN_NORMAL), 8.0, 0.0);
        rejects(smallest, floats(Float.MIN_NORMAL), 8.0, 8.0);
        // The lattice itself: one subnormal step holds at one ULP; the other sign fails.
        holds(smallest, floats(2 * Float.MIN_VALUE), 1.0, 0.0);
        rejects(smallest, floats(-Float.MIN_VALUE), 8.0, 0.0);
    }

    @Test
    void narrowStorageUsesItsOwnLattice() {
        final INDArray expected = floats(1.0e-3f).castTo(DataType.HALF);
        final double e = expected.getDouble(0);
        final double up = TranscendentalUlp.neighbor(e, 1, DataType.HALF);
        final double far = TranscendentalUlp.neighbor(e, 3, DataType.HALF);
        holds(expected, Nd4j.createFromArray(new float[] {(float) up}).castTo(DataType.HALF), 1.0, 0.0);
        rejects(expected, Nd4j.createFromArray(new float[] {(float) far}).castTo(DataType.HALF), 2.0, 0.0);
    }

    @Test
    void aNonFloatingOutputComparesExactly() {
        final INDArray expected = Nd4j.createFromArray(new int[] {1_000_000_000});
        holds(expected, Nd4j.createFromArray(new int[] {1_000_000_000}), 8.0, 0.0);
        rejects(expected, Nd4j.createFromArray(new int[] {1_000_000_001}), 8.0, 0.0);
        rejects(expected, Nd4j.createFromArray(new int[] {1_000_000_001}), 8.0, 8.0);
    }

    // ---- the floating lattices ---------------------------------------------------------------------

    @Test
    void everyFloatingDtypeHasALattice() {
        for (DataType dtype : DataType.values()) {
            assertEquals(dtype.isFPType(), TranscendentalUlp.isLatticeType(dtype), dtype.name());
        }
        assertEquals(0x1p-6, TranscendentalUlp.minNormal(DataType.FLOAT8));
        assertEquals(0x1p-14, TranscendentalUlp.minNormal(DataType.FLOAT8_E5M2));
        assertEquals(0x1p-14, TranscendentalUlp.minNormal(DataType.HALF));
        assertEquals(Float.MIN_NORMAL, TranscendentalUlp.minNormal(DataType.BFLOAT16));
        assertEquals(Float.MIN_NORMAL, TranscendentalUlp.minNormal(DataType.FLOAT));
        assertEquals(Double.MIN_NORMAL, TranscendentalUlp.minNormal(DataType.DOUBLE));
        assertEquals(0x1p-4, TranscendentalUlp.unitRoundoff(DataType.FLOAT8));
        assertEquals(0x1p-3, TranscendentalUlp.unitRoundoff(DataType.FLOAT8_E5M2));
        assertEquals(0x1p-11, TranscendentalUlp.unitRoundoff(DataType.HALF));
        assertEquals(0x1p-8, TranscendentalUlp.unitRoundoff(DataType.BFLOAT16));
        assertEquals(0x1p-24, TranscendentalUlp.unitRoundoff(DataType.FLOAT));
        assertEquals(0x1p-53, TranscendentalUlp.unitRoundoff(DataType.DOUBLE));
        assertEquals(0x1p-4, MatmulContractionBound.unitRoundoff(DataType.FLOAT8));
        assertEquals(0x1p-3, MatmulContractionBound.unitRoundoff(DataType.FLOAT8_E5M2));
        assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.minNormal(DataType.INT));
    }

    @Test
    void halfOrdinalsAreUnchanged() {
        assertEquals(1L, TranscendentalUlp.ordinal(0x1p-24, DataType.HALF));
        assertEquals(1024L, TranscendentalUlp.ordinal(0x1p-14, DataType.HALF));
        assertEquals(15L << 10, TranscendentalUlp.ordinal(1.0, DataType.HALF));
        assertEquals((30L << 10) | 1023L, TranscendentalUlp.ordinal(65504.0, DataType.HALF));
        assertEquals(65504.0, TranscendentalUlp.valueOfOrdinal((30L << 10) | 1023L, DataType.HALF));
        assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.valueOfOrdinal(31L << 10, DataType.HALF));
    }

    /**
     * Every finite non-negative value of {@code dtype}, by ordinal: strictly increasing, the ordinal round trip exact,
     * the value representable by libnd4j's own conversion (float8.h), and the step from each value to the next its
     * {@link TranscendentalUlp#spacing}.
     */
    private static void walkLattice(DataType dtype, long lastOrdinal, double maxFinite) {
        final double[] values = new double[(int) lastOrdinal + 1];
        for (int k = 0; k <= lastOrdinal; k++) {
            values[k] = TranscendentalUlp.valueOfOrdinal(k, dtype);
            assertEquals(k, TranscendentalUlp.ordinal(values[k], dtype), dtype + " ordinal " + k);
            if (k > 0) {
                assertTrue(values[k] > values[k - 1], dtype + " ordinal " + k + " does not increase");
                assertEquals(values[k] - values[k - 1], TranscendentalUlp.spacing(values[k - 1], dtype),
                        dtype + " step below ordinal " + k);
            }
        }
        assertEquals(maxFinite, values[(int) lastOrdinal], dtype + " largest finite");
        final long beyond = lastOrdinal + 1;
        assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.valueOfOrdinal(beyond, dtype));
        final float[] asFloats = new float[values.length];
        for (int k = 0; k < values.length; k++) asFloats[k] = (float) values[k];
        final INDArray stored = Nd4j.createFromArray(asFloats).castTo(dtype).castTo(DataType.FLOAT);
        assertArrayEquals(asFloats, stored.toFloatVector(), dtype + ": every lattice value survives libnd4j's cast");
    }

    @Test
    void float8E4m3fnLattice() {
        // 3 mantissa bits, bias 7: 8 subnormals of 2^-9, normals from 2^-6, largest finite 448 at ordinal 126
        // (exponent 15 holds normals; only its all-ones mantissa is NaN).
        assertEquals(8L, TranscendentalUlp.ordinal(0x1p-6, DataType.FLOAT8));
        assertEquals(1L, TranscendentalUlp.ordinal(0x1p-9, DataType.FLOAT8));
        assertEquals(1L, TranscendentalUlp.ulpDistance(1.0, 1.125, DataType.FLOAT8));
        walkLattice(DataType.FLOAT8, 126L, 448.0);
        assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.ordinal(1.0625, DataType.FLOAT8));
    }

    @Test
    void float8E5m2Lattice() {
        // 2 mantissa bits, bias 15: 4 subnormals of 2^-16, normals from 2^-14, largest finite 57344 at ordinal 123.
        assertEquals(4L, TranscendentalUlp.ordinal(0x1p-14, DataType.FLOAT8_E5M2));
        assertEquals(1L, TranscendentalUlp.ordinal(0x1p-16, DataType.FLOAT8_E5M2));
        assertEquals(1L, TranscendentalUlp.ulpDistance(1.0, 1.25, DataType.FLOAT8_E5M2));
        walkLattice(DataType.FLOAT8_E5M2, 123L, 57344.0);
        assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.ordinal(1.125, DataType.FLOAT8_E5M2));
    }

    @Test
    void float8OutputsAreHeldOnTheirLattice() {
        final INDArray expected = Nd4j.createFromArray(new float[] {0.5f, 3.0f, 0x1p-8f}).castTo(DataType.FLOAT8);
        final INDArray oneStep = Nd4j.createFromArray(new float[] {0.5625f, 3.25f, 0x1.8p-8f}).castTo(DataType.FLOAT8);
        final INDArray twoSteps = Nd4j.createFromArray(new float[] {0.625f, 3.5f, 0x1p-7f}).castTo(DataType.FLOAT8);
        holds(expected, oneStep, 1.0, 0.0);
        rejects(expected, twoSteps, 1.0, 0.0);
    }
}
