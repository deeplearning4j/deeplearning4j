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

import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.opentest4j.AssertionFailedError;

/**
 * {@link KernelCatalogComparison#assertNotSignificantBound} on a subnormal expected value: held on the dtype's own
 * lattice to the declared ULP bound (NumericsPermission.h), with a flush to zero, a sign flip and a flush to the
 * nearest normal SIGNIFICANT whatever the bound. ERFC's subnormal band is the case that needs it: a lane whose EXP is
 * within its declared bound lands one lattice step from native's underflowing result
 * ({@link OneDnnGraphErfcSubnormalBandTest}).
 */
class NotSignificantSubnormalBoundTest {

    private static INDArray floatWord(int bits) {
        return Nd4j.createFromArray(new float[] {Float.intBitsToFloat(bits)});
    }

    /** A one-element {@code type} array holding exactly the 16-bit storage word named, never produced through a
     *  conversion (OneDnnGraphExactConvertParityTest's idiom). */
    private static INDArray narrowWord(int word, DataType type) {
        try (INDArray integers = Nd4j.createFromArray(new int[] {word});
             INDArray asCarrier = integers.castTo(DataType.UINT16)) {
            INDArray out = Nd4j.create(type, 1);
            Nd4j.exec(new BitCast(asCarrier, type, out));
            return out;
        }
    }

    /** HALF / BFLOAT16 on their own lattices: ordinal's HALF branch and BFLOAT16's shifted FLOAT word. */
    private static void narrowLattice(DataType type) {
        final INDArray two = narrowWord(0x0002, type);
        KernelCatalogComparison.assertNotSignificantBound("subnormal " + type, two, narrowWord(0x0001, type), 1.0,
                0.0, null);
        assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertNotSignificantBound(
                "subnormal " + type, two, narrowWord(0x0000, type), 1.0, 0.0, null));
        assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertNotSignificantBound(
                "subnormal " + type, two, narrowWord(0x8000, type), 1.0, 0.0, null));
    }

    private static void holds(int expected, int actual, double bound) {
        KernelCatalogComparison.assertNotSignificantBound("subnormal", floatWord(expected), floatWord(actual), bound, 0.0,
                null);
    }

    private static void rejects(int expected, int actual, double bound) {
        assertThrows(AssertionFailedError.class, () -> holds(expected, actual, bound),
                String.format("expected 0x%08x vs actual 0x%08x must fail at bound %s", expected, actual, bound));
    }

    @Test
    void oneLatticeStepIsInsideTheDeclaredBound() {
        holds(0x00000002, 0x00000001, 1.0);
        holds(0x00000002, 0x00000001, 8.0);
        holds(0x00000002, 0x00000003, 1.0);
    }

    @Test
    void flushToZeroFailsWhateverTheBound() {
        rejects(0x00000002, 0x00000000, 8.0);
        rejects(0x00000002, 0x80000000, 8.0);
        rejects(0x00000001, 0x00000000, 1.0e9);
    }

    @Test
    void signMismatchFails() {
        rejects(0x00000002, 0x80000001, 8.0);
        rejects(0x80000002, 0x00000001, 8.0);
    }

    @Test
    void flushToTheNearestNormalFails() {
        rejects(0x00000002, Float.floatToRawIntBits(Float.MIN_NORMAL), 8.0);
        rejects(0x00400000, Float.floatToRawIntBits(Float.MIN_NORMAL), 8.0);
    }

    /**
     * The largest subnormal and the smallest normal are adjacent lattice values: one rounding step apart, a
     * neighbour, not a flush.
     */
    @Test
    void boundaryNeighboursAreOneLatticeStep() {
        holds(0x007fffff, 0x00800000, 1.0);
        rejects(0x007ffffe, 0x00800000, 1.0);
    }

    @Test
    void boundZeroIsExact() {
        holds(0x00000002, 0x00000002, 0.0);
        rejects(0x00000002, 0x00000001, 0.0);
    }

    @Test
    void doubleSubnormalsUseTheirOwnLattice() {
        final INDArray two = Nd4j.createFromArray(new double[] {2 * Double.MIN_VALUE});
        KernelCatalogComparison.assertNotSignificantBound("subnormal double", two,
                Nd4j.createFromArray(new double[] {Double.MIN_VALUE}), 1.0, 0.0, null);
        assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertNotSignificantBound(
                "subnormal double", two, Nd4j.createFromArray(new double[] {0.0}), 8.0, 0.0, null));
    }

    @Test
    void halfSubnormalsUseTheirOwnLattice() {
        narrowLattice(DataType.HALF);
    }

    @Test
    void bfloat16SubnormalsUseTheirOwnLattice() {
        narrowLattice(DataType.BFLOAT16);
    }

    /** A wider-dtype actual is an assertion failure, never an IllegalArgumentException from the lattice. */
    @Test
    void actualOfAnotherDtypeFails() {
        assertThrows(AssertionFailedError.class, () -> KernelCatalogComparison.assertNotSignificantBound("dtype",
                floatWord(0x00000002), Nd4j.createFromArray(new double[] {Float.intBitsToFloat(0x00000002)}), 1.0,
                0.0, null));
    }
}
