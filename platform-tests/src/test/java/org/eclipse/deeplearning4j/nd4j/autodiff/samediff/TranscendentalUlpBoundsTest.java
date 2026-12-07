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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The ULP comparator every vendor-transcendental parity comparison goes through ({@link TranscendentalUlp}) and
 * the declaration it reads (ADR-0179, {@code TranscendentalUlpBounds.h}).
 *
 * <p>Parity against native is bit-exact except for a transcendental a lane evaluates with its target's own
 * library, which may sit a declared number of ULP of the OUTPUT dtype from native's result. The comparator
 * measures that distance on the dtype's own value lattice, so the tests here hold it to the lattice facts that
 * decide a verdict for each of HALF, BFLOAT16, FLOAT and DOUBLE: ordinals are contiguous across the
 * subnormal/normal boundary and the binade edges, the bound is inclusive, a NaN, an infinity and a signed zero
 * are never inside any bound, and a bound of zero is the bit-exact rule every row without a declared share
 * keeps. The report readers are held to synthetic reports in the format the native catalog prints, and the live
 * declaration is held to the ruling it states.
 */
public class TranscendentalUlpBoundsTest {

    private static final DataType[] LATTICE_TYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    private static final String[] LATTICE_TYPE_NAMES = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"};

    /** The transcendental class of the user ruling: the only ops a declared vendor bound may name. */
    private static final String[] RULING_OPS = {"exp", "expm1", "log", "log1p", "log10", "log2", "sqrt", "tanh", "sin",
            "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "asinh", "acosh", "atanh", "erf", "erfc",
            "pow"};

    /** Ops that are never transcendental: no evaluator may carry a declared bound for any of them. */
    private static final String[] NON_TRANSCENDENTAL_OPS = {"add", "sub", "mul", "div", "abs", "neg", "max", "min",
            "square", "floor", "ceil", "round", "sign", "rint", "trunc", "reciprocal"};

    /** Rows that depend on no transcendental: no lane may carry a declared share for any of them. */
    private static final String[] NON_TRANSCENDENTAL_ROWS = {"add", "subtract", "multiply", "maximum", "minimum",
            "transform_same/Abs", "transform_same/Neg", "transform_same/Square"};

    private static final Pattern DECLARED_LINE =
            Pattern.compile("^TRANSCENDENTAL_ULP (\\S+) (\\S+) (\\S+) (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    /** A report in the format the native catalog prints (KernelSpecConsistency.cpp, default stream formatting). */
    private static final String SYNTHETIC_REPORT = String.join("\n",
            "ENGINE_TRANSCENDENTAL_EVALUATOR mlx MLX_DEVICE",
            "ENGINE_TRANSCENDENTAL_EVALUATOR cpu_mlir EXACT",
            "TRANSCENDENTAL_ULP MLX_DEVICE exp FLOAT 2 0 numerics-policy-default",
            "TRANSCENDENTAL_ULP MLX_DEVICE exp HALF 1 0 numerics-policy-default",
            "TRANSCENDENTAL_ULP CUDA_FAST_INTRINSIC exp FLOAT 2 1.16 cuda-guide-expf-intrinsic",
            "CONTRACT_ROW_VENDOR_ULP transform_strict/Exp mlx FLOAT 2 LEAF",
            "CONTRACT_ROW_VENDOR_ULP transform_strict/Exp mlx HALF 1 LEAF",
            "CONTRACT_ROW_VENDOR_ULP swish_mul_bp mlx FLOAT 4.5 GLUE",
            "");

    // ---- lattice constants of the four dtypes -----------------------------------------------------

    /** The array holding exactly {@code values} at {@code dtype}; fails when the cast did not hold one. */
    private static INDArray exact(DataType dtype, double... values) {
        final INDArray array = Nd4j.createFromArray(values).castTo(dtype);
        final double[] held = array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(values.length, held.length, dtype + ": element count");
        for (int i = 0; i < values.length; i++) {
            assertEquals(Double.doubleToLongBits(values[i]), Double.doubleToLongBits(held[i]),
                    dtype + ": " + values[i] + " must be held exactly by the cast, got " + held[i]);
        }
        return array;
    }

    private static double smallestSubnormal(DataType dtype) {
        switch (dtype) {
            case HALF:
                return 0x1.0p-24;
            case BFLOAT16:
                return 0x1.0p-133;
            case FLOAT:
                return Float.MIN_VALUE;
            default:
                return Double.MIN_VALUE;
        }
    }

    private static double smallestNormal(DataType dtype) {
        switch (dtype) {
            case HALF:
                return 0x1.0p-14;
            case BFLOAT16:
            case FLOAT:
                return Float.MIN_NORMAL;
            default:
                return Double.MIN_NORMAL;
        }
    }

    private static double largestFinite(DataType dtype) {
        switch (dtype) {
            case HALF:
                return 65504.0;
            case BFLOAT16:
                return 0x1.FEp127;
            case FLOAT:
                return Float.MAX_VALUE;
            default:
                return Double.MAX_VALUE;
        }
    }

    /** The mantissa bits a dtype stores explicitly: the spacing of 1.0's upper neighbour is 2^-mantissaBits. */
    private static int mantissaBits(DataType dtype) {
        switch (dtype) {
            case HALF:
                return 10;
            case BFLOAT16:
                return 7;
            case FLOAT:
                return 23;
            default:
                return 52;
        }
    }

    /** The ordinal of the largest lattice value not above {@code value} (a sample generator, not a rounding rule). */
    private static long ordinalAtOrBelow(double value, DataType dtype) {
        long low = 0;
        long high = dtype == DataType.HALF ? 0x7BFFL : dtype == DataType.BFLOAT16 ? 0x7F7FL
                : dtype == DataType.FLOAT ? 0x7F7FFFFFL : 0x7FEFFFFFFFFFFFFFL;
        while (low < high) {
            final long middle = low + (high - low + 1) / 2;
            if (TranscendentalUlp.valueOfOrdinal(middle, dtype) <= value) low = middle;
            else high = middle - 1;
        }
        return low;
    }

    // ---- the value lattice -----------------------------------------------------------------------

    @Test
    @Tag("fast")
    public void ordinalsAreContiguousAcrossTheSubnormalNormalBoundary() {
        for (DataType dtype : LATTICE_TYPES) {
            assertEquals(0L, TranscendentalUlp.ordinal(0.0, dtype), dtype + ": zero is the origin");
            assertEquals(1L, TranscendentalUlp.ordinal(smallestSubnormal(dtype), dtype),
                    dtype + ": the smallest subnormal is the first step");
            final long minNormal = TranscendentalUlp.ordinal(smallestNormal(dtype), dtype);
            // The subnormals are linear in the ordinal and tile exactly up to the smallest normal.
            assertEquals(1L << mantissaBits(dtype), minNormal, dtype + ": the smallest normal's ordinal");
            assertEquals(smallestSubnormal(dtype) * (1L << mantissaBits(dtype)), smallestNormal(dtype),
                    dtype + ": the subnormal spacing tiles up to the smallest normal");
            final double largestSubnormal = TranscendentalUlp.valueOfOrdinal(minNormal - 1, dtype);
            assertTrue(largestSubnormal < smallestNormal(dtype), dtype + ": the step below the smallest normal");
            assertEquals(minNormal - 1, TranscendentalUlp.ordinal(largestSubnormal, dtype), dtype + ": round trip");
        }
    }

    @Test
    @Tag("fast")
    public void ordinalAndValueAreInverseOnEveryDtype() {
        final double[] samples = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 100.0, 0x1.0p-10, 0x1.8p-20};
        for (DataType dtype : LATTICE_TYPES) {
            final List<Double> held = new ArrayList<>();
            for (double sample : samples) {
                // A sample the dtype cannot hold is moved to the lattice value at or below it.
                held.add(TranscendentalUlp.valueOfOrdinal(ordinalAtOrBelow(sample, dtype), dtype));
            }
            held.add(smallestSubnormal(dtype));
            held.add(smallestNormal(dtype));
            held.add(largestFinite(dtype));
            for (double value : held) {
                final long ordinal = TranscendentalUlp.ordinal(value, dtype);
                assertEquals(value, TranscendentalUlp.valueOfOrdinal(ordinal, dtype), dtype + ": " + value);
                if (value != largestFinite(dtype)) {
                    assertTrue(TranscendentalUlp.valueOfOrdinal(ordinal + 1, dtype) > value,
                            dtype + ": the next ordinal is the next larger value than " + value);
                }
            }
            assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.ordinal(-1.0, dtype));
            assertThrows(IllegalArgumentException.class,
                    () -> TranscendentalUlp.ordinal(Double.POSITIVE_INFINITY, dtype));
            assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.ordinal(Double.NaN, dtype));
        }
        assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.ordinal(1.0, DataType.INT));
        assertFalse(TranscendentalUlp.isLatticeType(DataType.INT));
        assertFalse(TranscendentalUlp.isLatticeType(DataType.BOOL));
        // A double the dtype cannot hold is not a lattice point: 1 + 2^-30 is not a FLOAT, 0.1 is neither a HALF
        // nor a BFLOAT16.
        assertThrows(IllegalArgumentException.class,
                () -> TranscendentalUlp.ordinal(1.0 + 0x1.0p-30, DataType.FLOAT));
        assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.ordinal(0.1, DataType.HALF));
        assertThrows(IllegalArgumentException.class, () -> TranscendentalUlp.ordinal(0.1, DataType.BFLOAT16));
    }

    @Test
    @Tag("fast")
    public void distanceCountsLatticeStepsNotValueDifferences() {
        for (DataType dtype : LATTICE_TYPES) {
            final double one = 1.0;
            final double above = TranscendentalUlp.neighbor(one, 1, dtype);
            final double below = TranscendentalUlp.neighbor(one, -1, dtype);
            assertEquals(1.0 + Math.scalb(1.0, -mantissaBits(dtype)), above, dtype + ": the step above 1.0");
            // The binade below 1.0 has half the spacing: one step down is half as far in value.
            assertEquals(1.0 - Math.scalb(1.0, -mantissaBits(dtype) - 1), below, dtype + ": the step below 1.0");
            assertEquals(1L, TranscendentalUlp.ulpDistance(one, above, dtype), dtype.name());
            assertEquals(1L, TranscendentalUlp.ulpDistance(one, below, dtype), dtype.name());
            assertEquals(2L, TranscendentalUlp.ulpDistance(below, above, dtype), dtype + ": across the binade edge");
            assertEquals(0L, TranscendentalUlp.ulpDistance(one, one, dtype), dtype.name());
            assertEquals(TranscendentalUlp.ulpDistance(above, below, dtype),
                    TranscendentalUlp.ulpDistance(below, above, dtype), dtype + ": symmetric");
            assertEquals(37L, TranscendentalUlp.ulpDistance(one, TranscendentalUlp.neighbor(one, 37, dtype), dtype));
            assertEquals(37L, TranscendentalUlp.ulpDistance(TranscendentalUlp.neighbor(-3.0, -37, dtype), -3.0, dtype));
        }
    }

    @Test
    @Tag("fast")
    public void distanceCountsThroughZeroForOppositeSigns() {
        for (DataType dtype : LATTICE_TYPES) {
            final double tiny = smallestSubnormal(dtype);
            assertEquals(2L, TranscendentalUlp.ulpDistance(tiny, -tiny, dtype), dtype + ": +tiny to -tiny passes zero");
            assertEquals(1L, TranscendentalUlp.ulpDistance(0.0, tiny, dtype), dtype.name());
            assertEquals(1L, TranscendentalUlp.ulpDistance(-0.0, -tiny, dtype), dtype.name());
            assertEquals(0L, TranscendentalUlp.ulpDistance(0.0, -0.0, dtype),
                    dtype + ": the distance does not separate the zeros; the comparison does");
            assertEquals(-tiny, TranscendentalUlp.neighbor(tiny, -2, dtype), dtype + ": a step count may cross zero");
            assertEquals(tiny, TranscendentalUlp.neighbor(-tiny, 2, dtype), dtype.name());
            // The widest span saturates instead of wrapping negative: a double's ordinals do not fit twice in a long.
            final long ordinalMax = TranscendentalUlp.ordinal(largestFinite(dtype), dtype);
            final long widest =
                    TranscendentalUlp.ulpDistance(largestFinite(dtype), -largestFinite(dtype), dtype);
            assertEquals(ordinalMax > Long.MAX_VALUE / 2 ? Long.MAX_VALUE : 2 * ordinalMax, widest, dtype.name());
        }
    }

    // ---- the comparison --------------------------------------------------------------------------

    @Test
    @Tag("fast")
    public void boundIsInclusiveAndExactOnEveryDtype() {
        for (DataType dtype : LATTICE_TYPES) {
            for (int bound : new int[] {0, 1, 2, 4}) {
                final double base = 1.0;
                final INDArray expected = exact(dtype, base, -base, 3.0);
                final INDArray atBound = exact(dtype, TranscendentalUlp.neighbor(base, bound, dtype),
                        TranscendentalUlp.neighbor(-base, -bound, dtype), TranscendentalUlp.neighbor(3.0, bound, dtype));
                final TranscendentalUlp.Result inside =
                        TranscendentalUlp.compare(dtype + " bound=" + bound, expected, atBound, bound, i -> "");
                assertTrue(inside.ok(), dtype + " at " + bound + " ULP: " + inside.failure);
                assertEquals((long) bound, inside.maxObservedUlp, dtype + ": the largest observed distance");

                final INDArray pastBound =
                        exact(dtype, TranscendentalUlp.neighbor(base, bound + 1, dtype), -base, 3.0);
                final TranscendentalUlp.Result outside =
                        TranscendentalUlp.compare(dtype + " bound=" + bound, expected, pastBound, bound, i -> "");
                assertFalse(outside.ok(), dtype + ": " + (bound + 1) + " ULP is outside a bound of " + bound);
                assertEquals(1, outside.mismatches, dtype.name());
                assertEquals((long) (bound + 1), outside.maxObservedUlp, dtype.name());
                assertNotNull(outside.failure);
            }
        }
    }

    @Test
    @Tag("fast")
    public void aBoundOfZeroIsTheBitExactRuleOfEveryRowWithoutADeclaredShare() {
        for (DataType dtype : LATTICE_TYPES) {
            final INDArray expected = exact(dtype, 0.75, 1.0, 1.5, 100.0);
            assertTrue(TranscendentalUlp.compare("same", expected, expected.dup(), 0.0, i -> "").ok(), dtype.name());
            for (int element = 0; element < 4; element++) {
                final double[] moved = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                moved[element] = TranscendentalUlp.neighbor(moved[element], 1, dtype);
                final TranscendentalUlp.Result result =
                        TranscendentalUlp.compare("one step", expected, exact(dtype, moved), 0.0, i -> "");
                assertFalse(result.ok(), dtype + ": one ULP on element " + element + " is not bit-exact");
                assertEquals(1, result.mismatches, dtype.name());
                assertEquals(1L, result.maxObservedUlp, dtype.name());
            }
        }
    }

    @Test
    @Tag("fast")
    public void nanInfinityAndSignedZeroAreNeverInsideAnyBound() {
        final double hugeBound = 1.0e18;
        for (DataType dtype : LATTICE_TYPES) {
            final double max = largestFinite(dtype);
            // Each pair differs in special-value class only; none is inside even an enormous bound.
            final double[][] pairs = {
                    {Double.NaN, 1.0}, {1.0, Double.NaN}, {Double.POSITIVE_INFINITY, max},
                    {max, Double.POSITIVE_INFINITY}, {Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY},
                    {Double.NEGATIVE_INFINITY, -max}, {0.0, -0.0}, {-0.0, 0.0},
                    {0.0, smallestSubnormal(dtype)}, {smallestSubnormal(dtype), 0.0},
                    {-0.0, -smallestSubnormal(dtype)}, {Double.NaN, Double.POSITIVE_INFINITY}};
            for (double[] pair : pairs) {
                final TranscendentalUlp.Result result = TranscendentalUlp.compare(dtype + " special",
                        exact(dtype, pair[0]), exact(dtype, pair[1]), hugeBound, i -> "");
                assertFalse(result.ok(), dtype + ": " + pair[0] + " vs " + pair[1] + " must not be inside a bound");
            }
            // The same class on both sides is exact, whatever the bound.
            final INDArray sameValues =
                    exact(dtype, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 0.0, -0.0);
            assertTrue(TranscendentalUlp.compare(dtype + " same class", sameValues, sameValues.dup(), 0.0, i -> "").ok(),
                    dtype + ": NaN, the infinities and both zeros match themselves");
        }
    }

    @Test
    @Tag("fast")
    public void subnormalsAreMeasuredOnTheirOwnLattice() {
        for (DataType dtype : LATTICE_TYPES) {
            final double tiny = smallestSubnormal(dtype);
            final INDArray expected = exact(dtype, 4 * tiny, -4 * tiny);
            final INDArray plusTwo = exact(dtype, 6 * tiny, -6 * tiny);
            assertTrue(TranscendentalUlp.compare(dtype + " subnormal", expected, plusTwo, 2.0, i -> "").ok(),
                    dtype + ": two subnormal steps are inside a bound of 2");
            final TranscendentalUlp.Result tight =
                    TranscendentalUlp.compare(dtype + " subnormal", expected, plusTwo, 1.0, i -> "");
            assertFalse(tight.ok(), dtype + ": two subnormal steps are outside a bound of 1");
            assertEquals(2L, tight.maxObservedUlp, dtype.name());
            // A subnormal result flushed to zero is a signed-zero mismatch, never a small distance.
            assertFalse(TranscendentalUlp.compare(dtype + " flush", exact(dtype, tiny), exact(dtype, 0.0), 8.0,
                    i -> "").ok(), dtype + ": a flush to zero is not within any bound");
            // Across the subnormal/normal boundary the lattice stays contiguous: one step between the two.
            final double largestSubnormal = smallestNormal(dtype) - tiny;
            assertTrue(TranscendentalUlp.compare(dtype + " boundary", exact(dtype, largestSubnormal),
                    exact(dtype, smallestNormal(dtype)), 1.0, i -> "").ok(),
                    dtype + ": the largest subnormal is one step from the smallest normal");
        }
    }

    @Test
    @Tag("fast")
    public void failureNamesTheElementTheOperandsAndTheObservedDistance() {
        final INDArray expected = exact(DataType.FLOAT, 1.0, 2.0, 3.0);
        final INDArray actual = exact(DataType.FLOAT, 1.0, TranscendentalUlp.neighbor(2.0, 5, DataType.FLOAT), 3.0);
        final TranscendentalUlp.Result result =
                TranscendentalUlp.compare("exp row", expected, actual, 2.0, i -> " x=" + (i + 10));
        assertFalse(result.ok());
        assertEquals(3, result.elements);
        assertEquals(1, result.mismatches);
        assertEquals(5L, result.maxObservedUlp);
        assertTrue(result.failure.startsWith("exp row: 1/3 element(s)"), result.failure);
        assertTrue(result.failure.contains("[1] expected=2.0"), result.failure);
        assertTrue(result.failure.contains("ulp=5"), result.failure);
        assertTrue(result.failure.contains("bound=2.0"), result.failure);
        assertTrue(result.failure.contains(" x=11"), result.failure);
        assertTrue(result.failure.contains("FLOAT"), result.failure);
    }

    @Test
    @Tag("fast")
    public void shapeAndDtypeMismatchesFailInsteadOfComparing() {
        final INDArray floats = exact(DataType.FLOAT, 1.0, 2.0);
        final INDArray doubles = exact(DataType.DOUBLE, 1.0, 2.0);
        assertFalse(TranscendentalUlp.compare("dtype", floats, doubles, 4.0, i -> "").ok());
        assertFalse(TranscendentalUlp.compare("count", floats, exact(DataType.FLOAT, 1.0), 4.0, i -> "").ok());
        assertThrows(IllegalArgumentException.class,
                () -> TranscendentalUlp.compare("int", Nd4j.createFromArray(1, 2), Nd4j.createFromArray(1, 2), 1.0,
                        i -> ""));
    }

    // ---- an argument-dependent bound -------------------------------------------------------------

    @Test
    @Tag("fast")
    public void anInputDependentBoundGrowsWithTheArgument() {
        final TranscendentalUlp.Declared fast =
                TranscendentalUlp.declared("CUDA_FAST_INTRINSIC", "exp", DataType.FLOAT, SYNTHETIC_REPORT);
        assertNotNull(fast);
        assertTrue(fast.inputDependent());
        assertEquals("cuda-guide-expf-intrinsic", fast.source);
        // CUDA C++ Programming Guide: __expf has a maximum error of 2 + floor(abs(1.16 * x)) ULP.
        assertEquals(2.0, fast.at(0.0));
        assertEquals(2.0, fast.at(0.5));
        assertEquals(3.0, fast.at(1.0));
        assertEquals(2.0 + Math.floor(1.16 * 10.0), fast.at(10.0));
        assertEquals(104.0, fast.at(88.0));

        final INDArray argument = exact(DataType.FLOAT, 0.5, 10.0, -10.0, 88.0);
        final double[] bounds = TranscendentalUlp.boundsAt(fast, argument);
        assertArrayEquals(new double[] {2.0, 13.0, 13.0, 104.0}, bounds);

        final INDArray expected = exact(DataType.FLOAT, 1.0, 1.0, 1.0, 1.0);
        final INDArray atBounds = exact(DataType.FLOAT, TranscendentalUlp.neighbor(1.0, 2, DataType.FLOAT),
                TranscendentalUlp.neighbor(1.0, 13, DataType.FLOAT), TranscendentalUlp.neighbor(1.0, -13, DataType.FLOAT),
                TranscendentalUlp.neighbor(1.0, 104, DataType.FLOAT));
        assertTrue(TranscendentalUlp.compare("fast exp", expected, atBounds, bounds, i -> "").ok());
        // 13 ULP is inside |x| = 10's bound and outside |x| = 0.5's: the same difference, a different argument.
        final INDArray wide = exact(DataType.FLOAT, TranscendentalUlp.neighbor(1.0, 13, DataType.FLOAT), 1.0, 1.0, 1.0);
        final TranscendentalUlp.Result nearZero = TranscendentalUlp.compare("fast exp", expected, wide, bounds, i -> "");
        assertFalse(nearZero.ok());
        assertEquals(1, nearZero.mismatches);
        assertFalse(TranscendentalUlp.compare("fast exp", expected, wide, new double[] {2.0, 13.0}, i -> "").ok(),
                "a bound per element: the count must match the output");
    }

    // ---- the report readers ----------------------------------------------------------------------

    @Test
    @Tag("fast")
    public void theReportReadersRouteEachLineToItsKey() {
        assertEquals("MLX_DEVICE", TranscendentalUlp.evaluatorOf("mlx", SYNTHETIC_REPORT));
        assertEquals("EXACT", TranscendentalUlp.evaluatorOf("cpu_mlir", SYNTHETIC_REPORT));
        assertEquals("EXACT", TranscendentalUlp.evaluatorOf("an_unregistered_lane", SYNTHETIC_REPORT),
                "a lane the report does not name evaluates nothing with its own library");

        final TranscendentalUlp.Declared wide =
                TranscendentalUlp.declared("MLX_DEVICE", "exp", DataType.FLOAT, SYNTHETIC_REPORT);
        assertNotNull(wide);
        assertEquals(2.0, wide.ulp);
        assertFalse(wide.inputDependent());
        assertEquals(2.0, wide.at(1000.0), "a flat bound does not grow with the argument");
        assertEquals(1.0, TranscendentalUlp.declared("MLX_DEVICE", "exp", DataType.HALF, SYNTHETIC_REPORT).ulp);
        assertNull(TranscendentalUlp.declared("MLX_DEVICE", "exp", DataType.DOUBLE, SYNTHETIC_REPORT),
                "no line, no allowance");
        assertNull(TranscendentalUlp.declared("EXACT", "exp", DataType.FLOAT, SYNTHETIC_REPORT));
        assertNull(TranscendentalUlp.declared("MLX_DEVICE", "add", DataType.FLOAT, SYNTHETIC_REPORT));

        final TranscendentalUlp.RowBound leaf =
                TranscendentalUlp.rowBound("transform_strict/Exp", "mlx", DataType.FLOAT, SYNTHETIC_REPORT);
        assertNotNull(leaf);
        assertTrue(leaf.leafShaped);
        assertEquals(2.0, leaf.ulp);
        final TranscendentalUlp.RowBound glue =
                TranscendentalUlp.rowBound("swish_mul_bp", "mlx", DataType.FLOAT, SYNTHETIC_REPORT);
        assertNotNull(glue);
        assertFalse(glue.leafShaped);
        assertEquals(4.5, glue.ulp);
        // The row is keyed by lane and dtype: the same row on another lane or at another dtype has no share.
        assertNull(TranscendentalUlp.rowBound("transform_strict/Exp", "cpu_mlir", DataType.FLOAT, SYNTHETIC_REPORT));
        assertNull(TranscendentalUlp.rowBound("transform_strict/Exp", "mlx", DataType.DOUBLE, SYNTHETIC_REPORT));
        // A row that depends on no declared transcendental has no line anywhere: it stays bit-exact.
        for (String row : NON_TRANSCENDENTAL_ROWS) {
            for (DataType dtype : LATTICE_TYPES) {
                assertNull(TranscendentalUlp.rowBound(row, "mlx", dtype, SYNTHETIC_REPORT), row + " " + dtype);
            }
        }
    }

    // ---- the live declaration --------------------------------------------------------------------

    @Test
    @Tag("fast")
    public void theLiveDeclarationNamesOnlyTheRulingsTranscendentals() {
        final String report = TranscendentalUlp.inventoryReport();
        final Set<String> declaredOps = new HashSet<>();
        final Set<String> cudaLibdeviceOps = new HashSet<>();
        int lines = 0;
        final Matcher m = DECLARED_LINE.matcher(report);
        while (m.find()) {
            lines++;
            final String evaluator = m.group(1);
            final String op = m.group(2);
            declaredOps.add(op);
            if ("CUDA_LIBDEVICE".equals(evaluator)) cudaLibdeviceOps.add(op);
            assertFalse("EXACT".equals(evaluator), "the EXACT evaluator carries no allowance: " + m.group());
            assertTrue(Arrays.asList(LATTICE_TYPE_NAMES).contains(m.group(3)), "dtype of " + m.group());
            assertTrue(Double.parseDouble(m.group(4)) > 0.0, "a declared bound states at least one ULP: " + m.group());
            assertTrue(Double.parseDouble(m.group(5)) >= 0.0, m.group());
            assertFalse(m.group(6).isEmpty(), "every bound names its source: " + m.group());
        }
        assertTrue(lines > 0, "the catalog declares no vendor-transcendental bound at all");
        // The declaration is the ruling's class and nothing else.
        for (String op : declaredOps) {
            assertTrue(Arrays.asList(RULING_OPS).contains(op), op + " is not a transcendental of the ruling");
        }
        for (String op : NON_TRANSCENDENTAL_OPS) {
            assertFalse(declaredOps.contains(op), op + " is not a transcendental: it stays bit-exact on every lane");
        }
        // A native CUDA kernel's libdevice call is held against the host libm for every op of the class.
        for (String op : RULING_OPS) {
            assertTrue(cudaLibdeviceOps.contains(op), "the ruling's " + op + " has no CUDA_LIBDEVICE bound");
        }
    }

    @Test
    @Tag("fast")
    public void aNarrowOutputIsNeverGivenMoreRoomThanAWideOne() {
        final String report = TranscendentalUlp.inventoryReport();
        final Matcher m = DECLARED_LINE.matcher(report);
        int checked = 0;
        while (m.find()) {
            final String evaluator = m.group(1);
            final String op = m.group(2);
            final String dtypeName = m.group(3);
            if (!"HALF".equals(dtypeName) && !"BFLOAT16".equals(dtypeName)) continue;
            final TranscendentalUlp.Declared narrow = TranscendentalUlp.declared(evaluator, op,
                    "HALF".equals(dtypeName) ? DataType.HALF : DataType.BFLOAT16, report);
            final TranscendentalUlp.Declared wide = TranscendentalUlp.declared(evaluator, op, DataType.FLOAT, report);
            assertNotNull(narrow);
            assertNotNull(wide, evaluator + "/" + op + " declares a narrow bound and no FLOAT one");
            // A narrow output is computed in FLOAT32 and rounded once: a FLOAT32 deviation of a few ULP moves the
            // stored value by at most one narrow ULP, so the stored bound never exceeds the FLOAT one.
            assertTrue(narrow.ulp <= wide.ulp, evaluator + "/" + op + ": " + narrow + " vs " + wide);
            checked++;
        }
        assertTrue(checked > 0);
    }

    @Test
    @Tag("fast")
    public void everyRegisteredLaneNamesItsEvaluator() {
        final String report = TranscendentalUlp.inventoryReport();
        final Matcher policies =
                Pattern.compile("^ENGINE_FMA_POLICY (\\S+) (\\S+)$", Pattern.MULTILINE).matcher(report);
        int engines = 0;
        while (policies.find()) {
            engines++;
            final Matcher evaluator = Pattern.compile(
                    "^ENGINE_TRANSCENDENTAL_EVALUATOR " + Pattern.quote(policies.group(1)) + " (\\S+)$",
                    Pattern.MULTILINE).matcher(report);
            assertTrue(evaluator.find(), "lane " + policies.group(1) + " registers no transcendental evaluator line");
            final String name = evaluator.group(1);
            // Every evaluator a lane names is one the declaration states bounds for, or EXACT.
            if (!"EXACT".equals(name)) {
                final Matcher declared = Pattern.compile("^TRANSCENDENTAL_ULP " + Pattern.quote(name) + " ",
                        Pattern.MULTILINE).matcher(report);
                assertTrue(declared.find(), "lane " + policies.group(1) + " names evaluator " + name
                        + " that the catalog declares no bound for");
            }
        }
        assertTrue(engines > 0);
    }

    /**
     * A row that depends on no transcendental keeps the exact rule on every live lane: the declared-bound
     * entry of {@link KernelCatalogComparison} compares nothing for it and returns false, so the caller's
     * bit-exact comparison stands, however far apart the two outputs are.
     */
    @Test
    @Tag("fast")
    public void aNonTranscendentalRowIsNeverGivenAnAllowanceOnAnyLiveLane() {
        final String report = TranscendentalUlp.inventoryReport();
        final Matcher lanes =
                Pattern.compile("^ENGINE_TRANSCENDENTAL_EVALUATOR (\\S+) (\\S+)$", Pattern.MULTILINE).matcher(report);
        final INDArray expected = exact(DataType.FLOAT, 1.0, 2.0);
        final INDArray far = exact(DataType.FLOAT, TranscendentalUlp.neighbor(1.0, 1000, DataType.FLOAT), 2.0);
        int engines = 0;
        while (lanes.find()) {
            engines++;
            for (String row : NON_TRANSCENDENTAL_ROWS) {
                for (DataType dtype : LATTICE_TYPES) {
                    assertNull(TranscendentalUlp.rowBound(row, lanes.group(1), dtype, report),
                            row + " on " + lanes.group(1) + " " + dtype + " declares a vendor share");
                }
                assertFalse(KernelCatalogComparison.assertWithinDeclaredEngineBound(lanes.group(1),
                        Collections.singletonList(row), row + " on " + lanes.group(1), expected, far),
                        row + " on " + lanes.group(1) + ": no declared bound means nothing is compared here");
            }
        }
        assertTrue(engines > 0);
    }
}
