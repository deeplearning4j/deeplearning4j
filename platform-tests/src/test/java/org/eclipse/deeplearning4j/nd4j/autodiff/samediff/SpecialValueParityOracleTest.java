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

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.specialValueParity;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.ElementParity;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.opentest4j.AssertionFailedError;

/**
 * The parity oracle ({@link KernelCatalogComparison#specialValueParity}, ADR-0154's 2026-11-28 addendum) and every
 * comparison that applies it. For a computed float result any NaN equals any NaN: neither payload nor sign is compared.
 * A NaN against a value that is not NaN, and an infinity against anything but the same infinity, still fail; two
 * finite values are each comparison's own measure.
 */
class SpecialValueParityOracleTest {

    private static final float QUIET_NAN = Float.intBitsToFloat(0x7FC00000);
    private static final float NEGATIVE_PAYLOAD_NAN = Float.intBitsToFloat(0xFFC00123);
    private static final float SIGNALLING_NAN = Float.intBitsToFloat(0x7F800001);
    private static final double DOUBLE_PAYLOAD_NAN = Double.longBitsToDouble(0xFFF8000000000ABCL);

    private static INDArray floats(float... values) {
        return Nd4j.createFromArray(values);
    }

    // ---- the rule ------------------------------------------------------------------------------------------

    @Test
    void everyNaNAgreesWithEveryNaN() {
        assertEquals(ElementParity.AGREE, specialValueParity(QUIET_NAN, NEGATIVE_PAYLOAD_NAN));
        assertEquals(ElementParity.AGREE, specialValueParity(SIGNALLING_NAN, QUIET_NAN));
        assertEquals(ElementParity.AGREE, specialValueParity(Double.NaN, DOUBLE_PAYLOAD_NAN));
    }

    @Test
    void aNaNAgainstAValueThatIsNotNaNDiffersEitherWay() {
        for (double other : new double[] {0.0, -0.0, 1.0, Double.MIN_VALUE, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY}) {
            assertEquals(ElementParity.DIFFER, specialValueParity(Double.NaN, other), "NaN vs " + other);
            assertEquals(ElementParity.DIFFER, specialValueParity(other, Double.NaN), other + " vs NaN");
        }
    }

    @Test
    void anInfinityAgreesOnlyWithTheSameInfinity() {
        assertEquals(ElementParity.AGREE, specialValueParity(Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY));
        assertEquals(ElementParity.AGREE, specialValueParity(Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY));
        assertEquals(ElementParity.DIFFER, specialValueParity(Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY));
        assertEquals(ElementParity.DIFFER, specialValueParity(Double.POSITIVE_INFINITY, Double.MAX_VALUE));
        assertEquals(ElementParity.DIFFER, specialValueParity(-Double.MAX_VALUE, Double.NEGATIVE_INFINITY));
    }

    @Test
    void twoFiniteValuesAreTheCallersToMeasure() {
        assertEquals(ElementParity.FINITE, specialValueParity(1.0, 2.0));
        assertEquals(ElementParity.FINITE, specialValueParity(0.0, -0.0));
        assertEquals(ElementParity.FINITE, specialValueParity(Double.MIN_VALUE, 0.0));
    }

    // ---- every comparison that applies it --------------------------------------------------------------------

    @Test
    void bitExactComparisonAdmitsAnyNaNAndHoldsEverythingElse() {
        KernelCatalogComparison.assertBitExact("NaN payload and sign", floats(QUIET_NAN, 1.5f, SIGNALLING_NAN),
                floats(NEGATIVE_PAYLOAD_NAN, 1.5f, QUIET_NAN));
        assertThrows(AssertionFailedError.class,
                () -> KernelCatalogComparison.assertBitExact("NaN vs 0", floats(QUIET_NAN), floats(0.0f)));
        assertThrows(AssertionFailedError.class,
                () -> KernelCatalogComparison.assertBitExact("0 vs NaN", floats(0.0f), floats(QUIET_NAN)));
        assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertBitExact("opposite infinities",
                floats(Float.POSITIVE_INFINITY), floats(Float.NEGATIVE_INFINITY)));
        // A finite element keeps native's own bits: a signed zero differs from its opposite.
        assertThrows(AssertionFailedError.class,
                () -> KernelCatalogComparison.assertBitExact("signed zero", floats(0.0f), floats(-0.0f)));
        final INDArray doubles = Nd4j.createFromArray(Double.NaN, 2.0);
        KernelCatalogComparison.assertBitExact("DOUBLE NaN payload", doubles,
                Nd4j.createFromArray(DOUBLE_PAYLOAD_NAN, 2.0));
        assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertBitExact("DOUBLE NaN vs 0",
                doubles, Nd4j.createFromArray(0.0, 2.0)));
    }

    @Test
    void narrowFloatNaNsAgreeWhateverTheirWord() {
        for (DataType dtype : new DataType[] {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT8, DataType.FLOAT8_E5M2}) {
            final INDArray positive = floats(QUIET_NAN, 1.0f).castTo(dtype);
            final INDArray negative = floats(NEGATIVE_PAYLOAD_NAN, 1.0f).castTo(dtype);
            KernelCatalogComparison.assertBitExact(dtype + " NaN of either sign", positive, negative);
            assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertBitExact(dtype + " NaN vs 1",
                    positive, floats(1.0f, 1.0f).castTo(dtype)));
        }
    }

    /** FP8 compares by value: two different fractional values once both read as the integer 0. */
    @Test
    void fp8ValuesCompareAsFloats() {
        for (DataType dtype : new DataType[] {DataType.FLOAT8, DataType.FLOAT8_E5M2}) {
            assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertBitExact(dtype + " 0.25 vs 0.5",
                    floats(0.25f).castTo(dtype), floats(0.5f).castTo(dtype)));
            KernelCatalogComparison.assertBitExact(dtype + " 0.25", floats(0.25f).castTo(dtype),
                    floats(0.25f).castTo(dtype));
        }
    }

    @Test
    void theBoundedComparisonsApplyTheSameRule() {
        final INDArray expected = floats(QUIET_NAN, Float.POSITIVE_INFINITY, 1.0f);
        final INDArray otherNaN = floats(NEGATIVE_PAYLOAD_NAN, Float.POSITIVE_INFINITY, 1.0f);
        final INDArray zeroForNaN = floats(0.0f, Float.POSITIVE_INFINITY, 1.0f);
        final INDArray flippedInfinity = floats(QUIET_NAN, Float.NEGATIVE_INFINITY, 1.0f);
        final INDArray noBound = Nd4j.zeros(DataType.DOUBLE, 3);

        KernelCatalogComparison.assertNotSignificantBound("not significant", expected, otherNaN, 2.0, 0.0, null);
        assertTrue(TranscendentalUlp.compare("transcendental", expected, otherNaN, 1.0, i -> "").ok());
        MatmulContractionBound.assertWithin("contraction", expected, otherNaN, noBound);

        for (INDArray wrong : new INDArray[] {zeroForNaN, flippedInfinity}) {
            assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertNotSignificantBound(
                    "not significant", expected, wrong, 2.0, 0.0, null));
            assertFalse(TranscendentalUlp.compare("transcendental", expected, wrong, 1.0, i -> "").ok());
            assertThrows(AssertionFailedError.class,
                    () -> MatmulContractionBound.assertWithin("contraction", expected, wrong, noBound));
        }
    }
}
