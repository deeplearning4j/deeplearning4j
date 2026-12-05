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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.*;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Witness for the degenerate-sample fixes of NativeTransformSameOp r5: every row below had a registered sample whose
 * native output was one constant or x itself, so a lane cell compared it against the reference without exercising
 * the row's arithmetic. Each sample is built exactly as a lane cell builds it (the row's sweep report: sample
 * relations, sample TArgs, alternative calls) and run on the native reference with DSP off. Run on nd4j-native:
 * {@code -Dbackend.artifactId=nd4j-native -Dtest=DegenerateSampleWitnessTest}. Values are compared NaN-aware: the
 * legacy x holds the catalog's NaN and infinity edges in its first row.
 */
public class DegenerateSampleWitnessTest {

    /** The rows whose sample declares equal operand parts (KernelSpec::sampleOperandRelations). */
    private static final List<String> RELATION_ROWS = Collections.unmodifiableList(Arrays.asList(
            "scalar_bool/Epsilon", "scalar_bool/MatchCondition",
            "broadcast_bool/Epsilon", "broadcast_bool/MatchCondition",
            "pairwise_bool/Epsilon", "pairwise_bool/MatchCondition",
            "reduce3/EqualsWithEps"));

    /** The floating storage types every relation row admits; an integer or BOOL operand's 5e-6 offset casts away. */
    private static final List<DataType> FLOAT_TYPES = Collections.unmodifiableList(Arrays.asList(
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF));

    static Stream<Arguments> relationCells() {
        List<Arguments> cells = new ArrayList<>();
        for (String row : RELATION_ROWS) {
            for (DataType dtype : FLOAT_TYPES) cells.add(Arguments.of(row, dtype));
        }
        return cells.stream();
    }

    /** The row's sample, with its relations, reaches both branches: the output is neither one value nor x. */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("relationCells")
    public void relationSampleIsNotDegenerate(String row, DataType dtype) {
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(row);
        SampleArgs sample = parseSampleArgs(report).get(row);
        assertNotNull(sample, row + ": no sample lines");
        assertFalse(sample.relations.isEmpty(), row + ": the row sweep reports no COVERAGE_BUILD_SAMPLE_RELATION");
        INDArray[] xAndOut = KernelSpecLegacyIdentityParityTest.legacyReferenceSample(row, dtype);
        assertNotDegenerate(row + "/" + dtype, xAndOut[0], xAndOut[1]);
    }

    /** scale's optional factor defaults to 1, a copy; its declared sample TArg 2.5 is the call the sample makes. */
    @Test
    public void scaleSampleIsNotACopy() {
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport("scale");
        SampleArgs sample = parseSampleArgs(report).get("scale");
        assertNotNull(sample, "scale: no COVERAGE_BUILD_SAMPLE_TARGS line");
        assertArrayEquals(new double[] {2.5}, sample.tArgs, 0.0, "scale: sample tArgs");
        for (DataType dtype : FLOAT_TYPES) {
            CatalogRow c = new CatalogRow(null, dtype, parseBuildRows(report).get("scale"),
                    parseBuildScalars(report).getOrDefault("scale", Collections.emptyList()),
                    parseBuildIArgs(report).getOrDefault("scale", Collections.emptyList()),
                    parseBuildLiteralInts(report).getOrDefault("scale", Collections.emptyList()),
                    parseIndexMovement(report).get("scale"),
                    parseAlignments(report).getOrDefault("scale", Collections.emptyList()),
                    parseMatmulRows(report).get("scale"), sample);
            assertArrayEquals(new double[] {2.5}, tArgDefaultsFor(c), 0.0, "scale: the call's tArgs");
            INDArray x = operandFor(c, 0, 0);
            INDArray out = KernelCatalogReference.nativePrimitiveReferenceOutputs(c, new INDArray[] {x}, 0)[0];
            assertNotDegenerate("scale/" + dtype, x, out);
        }
    }

    /**
     * scalar/CompareAndSet's condition reads the scalar y alone, so each call is all y or all x. Its two alternative
     * calls (mode 14, y finite; mode 15, y not finite) are complements: the legacy y (2.5) is finite, so the first
     * returns y everywhere and the second x.
     */
    @Test
    public void compareAndSetAlternativesAreComplements() {
        for (DataType dtype : FLOAT_TYPES) {
            INDArray[] finite =
                    KernelSpecLegacyIdentityParityTest.legacyReferenceSample("scalar/CompareAndSet@alt0", dtype);
            INDArray[] notFinite =
                    KernelSpecLegacyIdentityParityTest.legacyReferenceSample("scalar/CompareAndSet@alt1", dtype);
            assertTrue(sameValues(finite[0], notFinite[0]), dtype + ": the two calls read different x");
            double[] finiteOut = valuesOf(finite[1]);
            for (double v : finiteOut) {
                assertTrue(v == 2.5, dtype + ": the finite-y call is not y everywhere: " + finite[1]);
            }
            assertTrue(sameValues(notFinite[1], notFinite[0]), dtype + ": the not-finite-y call is not x: "
                    + notFinite[1]);
            assertFalse(sameValues(finite[1], finite[0]), dtype + ": the finite-y call returned x");
        }
    }

    /** {@code out} holds more than one value and is not {@code x} (an output of another shape is not x). */
    private static void assertNotDegenerate(String cell, INDArray x, INDArray out) {
        double[] values = valuesOf(out);
        assertTrue(values.length > 1, cell + ": the sample output has one element, so it cannot witness two "
                + "branches: " + out);
        boolean constant = true;
        for (double v : values) constant = constant && same(v, values[0]);
        assertFalse(constant, cell + ": the sample output is one constant: " + out);
        boolean sameShape = Arrays.equals(x.shape(), out.shape());
        assertFalse(sameShape && sameValues(x, out), cell + ": the sample output is x");
    }

    private static double[] valuesOf(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** Equal element for element, a NaN equal to a NaN. */
    private static boolean sameValues(INDArray a, INDArray b) {
        double[] u = valuesOf(a);
        double[] v = valuesOf(b);
        if (u.length != v.length) return false;
        for (int i = 0; i < u.length; i++) {
            if (!same(u[i], v[i])) return false;
        }
        return true;
    }

    private static boolean same(double a, double b) {
        return a == b || (Double.isNaN(a) && Double.isNaN(b));
    }
}
