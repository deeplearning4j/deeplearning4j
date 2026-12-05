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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.api.ops.impl.transforms.bool.MatchConditionTransform;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndReplace;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndSet;
import org.nd4j.linalg.api.ops.impl.transforms.same.AMax;
import org.nd4j.linalg.api.ops.impl.transforms.same.AMin;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Every Conditions.ConditionMode on every native functor that takes one, against one exact reference
 * (ops.h simdOps::conditionHolds):
 * <ul>
 * <li>MatchConditionTransform (x -> bool) and MatchCondition (count) test x;</li>
 * <li>CompareAndReplace is cond(x) ? y : x;</li>
 * <li>CompareAndSet pairwise is cond(y) ? y : x for every mode -- it used to read x at 12, 13 and 14;</li>
 * <li>CompareAndSet one-operand is cond(x) ? set : x -- IS_FINITE used to return the comparand and NOT_FINITE
 * was missing.</li>
 * </ul>
 * IS_FINITE / NOT_FINITE follow IEEE (NaN is not finite). Integer storage decides the tolerance and magnitude modes
 * exactly: MAX is not within eps of -1, and |MIN| is the largest magnitude. EQUALS (10) is exact equality and
 * ABS_EQUALS (16) is |x| == compare. AMax / AMin pairwise order magnitudes the same way.
 */
@NativeTag
public class ConditionModeFunctorContractTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};

    /** Written where a condition holds: representable in every type above and not among the probe values' results. */
    private static final double FILL = 3.0;

    public static Stream<Arguments> types() {
        return configs().flatMap(backend -> Arrays.stream(TYPES).map(type -> Arguments.of(backend.get()[0], type)));
    }

    private static final class Case {
        final String name;
        final Condition condition;
        final int mode;
        final double compare;

        Case(String name, Condition condition, double compare) {
            this.name = name;
            this.condition = condition;
            this.mode = condition.conditionType().index;
            this.compare = compare;
        }
    }

    private static List<Case> cases(DataType type) {
        List<Case> cases = new ArrayList<>();
        double[] comparands = type.isFPType() ? new double[]{5, -1} : type.isSigned() ? new double[]{5, -1}
                : new double[]{5, 0};
        for (double c : comparands) {
            cases.add(new Case("epsEquals(" + c + ")", Conditions.equals(c), c));
            cases.add(new Case("epsNotEquals(" + c + ")", Conditions.epsNotEquals(c), c));
            cases.add(new Case("lessThan(" + c + ")", Conditions.lessThan(c), c));
            cases.add(new Case("greaterThan(" + c + ")", Conditions.greaterThan(c), c));
            cases.add(new Case("lessThanOrEqual(" + c + ")", Conditions.lessThanOrEqual(c), c));
            cases.add(new Case("greaterThanOrEqual(" + c + ")", Conditions.greaterThanOrEqual(c), c));
            cases.add(new Case("absLessThan(" + c + ")", Conditions.absLessThan(c), c));
            cases.add(new Case("absGreaterThan(" + c + ")", Conditions.absGreaterThan(c), c));
            cases.add(new Case("exactEquals(" + c + ")", Conditions.exactEquals(c), c));
            cases.add(new Case("notEquals(" + c + ")", Conditions.notEquals(c), c));
            cases.add(new Case("absGreaterThanOrEqual(" + c + ")", Conditions.absGreaterThanOrEqual(c), c));
            cases.add(new Case("absLessThanOrEqual(" + c + ")", Conditions.absLessThanOrEqual(c), c));
            cases.add(new Case("absEquals(" + c + ")", Conditions.absEquals(c), c));
        }
        cases.add(new Case("isInfinite", Conditions.isInfinite(), 0));
        cases.add(new Case("isNan", Conditions.isNan(), 0));
        cases.add(new Case("isFinite", Conditions.isFinite(), 0));
        cases.add(new Case("notFinite", Conditions.notFinite(), 0));
        return cases;
    }

    private static long signedMax(DataType type) {
        int bits = 8 * type.width();
        return bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
    }

    private static long signedMin(DataType type) {
        int bits = 8 * type.width();
        return bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
    }

    /** The probe values, created in {@code type}. */
    private static INDArray values(DataType type) {
        if (type.isFPType()) {
            return Nd4j.createFromArray(-7.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0, Double.POSITIVE_INFINITY,
                    Double.NEGATIVE_INFINITY, Double.NaN).castTo(type);
        }
        if (type.isSigned()) {
            long min = signedMin(type);
            long max = signedMax(type);
            return Nd4j.createFromArray(min, min + 1, -5L, -1L, 0L, 1L, 5L, max).castTo(type);
        }
        // UINT64's maximum is not a long; its largest probe is Long.MAX_VALUE.
        long max = type == DataType.UINT64 ? Long.MAX_VALUE : (1L << (8 * type.width())) - 1;
        return Nd4j.createFromArray(0L, 1L, 3L, 5L, 100L, max).castTo(type);
    }

    private static boolean holds(int mode, BigInteger v, BigInteger c) {
        // Integer storage: eps (1e-5) is 0 in the storage type, nothing is infinite or NaN.
        BigInteger magnitude = v.abs();
        switch (mode) {
            case 0: return v.subtract(c).abs().signum() == 0;
            case 1: return v.subtract(c).abs().signum() > 0;
            case 2: return v.compareTo(c) < 0;
            case 3: return v.compareTo(c) > 0;
            case 4: return v.compareTo(c) <= 0;
            case 5: return v.compareTo(c) >= 0;
            case 6: return magnitude.compareTo(c) < 0;
            case 7: return magnitude.compareTo(c) > 0;
            case 8: case 9: case 15: return false;
            case 10: return v.equals(c);
            case 11: return !v.equals(c);
            case 12: return magnitude.compareTo(c) >= 0;
            case 13: return magnitude.compareTo(c) <= 0;
            case 14: return true;
            case 16: return magnitude.equals(c);
            default: throw new IllegalArgumentException("mode " + mode);
        }
    }

    private static boolean holds(int mode, double v, double c, double eps) {
        switch (mode) {
            case 0: return Math.abs(v - c) <= eps;
            case 1: return Math.abs(v - c) > eps;
            case 2: return v < c;
            case 3: return v > c;
            case 4: return v <= c;
            case 5: return v >= c;
            case 6: return Math.abs(v) < c;
            case 7: return Math.abs(v) > c;
            case 8: return Double.isInfinite(v);
            case 9: return Double.isNaN(v);
            case 10: return v == c;
            case 11: return v != c;
            case 12: return Math.abs(v) >= c;
            case 13: return Math.abs(v) <= c;
            case 14: return Double.isFinite(v);
            case 15: return !Double.isFinite(v);
            case 16: return Math.abs(v) == c;
            default: throw new IllegalArgumentException("mode " + mode);
        }
    }

    private static boolean[] reference(DataType type, INDArray x, Case c) {
        boolean[] result = new boolean[(int) x.length()];
        if (type.isFPType()) {
            double[] v = x.castTo(DataType.DOUBLE).toDoubleVector();
            for (int i = 0; i < v.length; i++) result[i] = holds(c.mode, v[i], c.compare, Nd4j.EPS_THRESHOLD);
        } else {
            long[] v = x.castTo(DataType.LONG).toLongVector();
            BigInteger compare = BigInteger.valueOf((long) c.compare);
            for (int i = 0; i < v.length; i++) result[i] = holds(c.mode, BigInteger.valueOf(v[i]), compare);
        }
        return result;
    }

    /** Element-wise where(holds, a, b) in {@code type}, as doubles (NaN compares equal to NaN). */
    private static double[] select(boolean[] holds, double[] a, double[] b) {
        double[] result = new double[holds.length];
        for (int i = 0; i < holds.length; i++) result[i] = holds[i] ? a[i] : b[i];
        return result;
    }

    private static double[] read(INDArray array) {
        return array.castTo(DataType.DOUBLE).toDoubleVector();
    }

    private static void assertValues(DataType type, double[] expected, INDArray actual, String context) {
        assertEquals(type, actual.dataType(), context + " output type");
        if (type.isFPType()) {
            assertArrayEquals(expected, read(actual), 0.0, context);
        } else {
            long[] expectedLongs = new long[expected.length];
            for (int i = 0; i < expected.length; i++) expectedLongs[i] = (long) expected[i];
            assertArrayEquals(Nd4j.createFromArray(expectedLongs).castTo(type).castTo(DataType.LONG).toLongVector(),
                    actual.castTo(DataType.LONG).toLongVector(), context);
        }
    }

    /** Exact integer values as doubles lose the low bits of 64-bit extremes, so integer types compare as longs. */
    private static void assertSelected(DataType type, boolean[] holds, INDArray whenHeld, INDArray otherwise,
                                       INDArray actual, String context) {
        if (type.isFPType()) {
            assertValues(type, select(holds, read(whenHeld), read(otherwise)), actual, context);
            return;
        }
        long[] a = whenHeld.castTo(DataType.LONG).toLongVector();
        long[] b = otherwise.castTo(DataType.LONG).toLongVector();
        long[] expected = new long[holds.length];
        for (int i = 0; i < holds.length; i++) expected[i] = holds[i] ? a[i] : b[i];
        assertEquals(type, actual.dataType(), context + " output type");
        assertArrayEquals(expected, actual.castTo(DataType.LONG).toLongVector(), context);
    }

    @ParameterizedTest
    @MethodSource("types")
    public void everyModeOnEveryFunctor(Nd4jBackend backend, DataType type) {
        INDArray x = values(type);
        INDArray fill = Nd4j.valueArrayOf(x.shape(), FILL, type);
        for (Case c : cases(type)) {
            String context = type + " " + c.name + " (mode " + c.mode + ") over " + Arrays.toString(read(x));
            boolean[] holds = reference(type, x, c);

            INDArray matched = Nd4j.create(DataType.BOOL, x.length());
            Nd4j.getExecutioner().exec(new MatchConditionTransform(x, matched, Nd4j.EPS_THRESHOLD, c.condition));
            boolean[] actualMatch = new boolean[holds.length];
            for (int i = 0; i < holds.length; i++) actualMatch[i] = matched.getDouble(i) != 0.0;
            assertArrayEquals(holds, actualMatch, "MatchConditionTransform " + context);

            long count = 0;
            for (boolean h : holds) if (h) count++;
            assertEquals(count, Nd4j.getExecutioner().exec(new MatchCondition(x, c.condition)).getLong(0),
                    "MatchCondition " + context);

            INDArray replaced = x.dup();
            Nd4j.getExecutioner().exec(new CompareAndReplace(x.dup(), fill, replaced, c.condition));
            assertSelected(type, holds, fill, x, replaced, "CompareAndReplace " + context);

            INDArray setPairwise = fill.dup();
            Nd4j.getExecutioner().exec(new CompareAndSet(fill.dup(), x, setPairwise, c.condition));
            assertSelected(type, holds, x, fill, setPairwise, "CompareAndSet pairwise " + context);

            INDArray setTransform = x.dup();
            Nd4j.getExecutioner().exec(new CompareAndSet(x.dup(), setTransform, FILL, c.condition));
            assertSelected(type, holds, fill, x, setTransform, "CompareAndSet transform " + context);
        }
    }

    /** amax / amin pairwise keep the operand of larger / smaller magnitude; x on ties, y otherwise. */
    @ParameterizedTest
    @MethodSource("types")
    public void absolutePairwiseOrdersMagnitudes(Nd4jBackend backend, DataType type) {
        INDArray all = values(type);
        if (type.isFPType()) {
            all = Nd4j.createFromArray(Arrays.copyOf(read(all), 9)).castTo(type);  // drop NaN
        }
        INDArray x = all;
        INDArray y = reversed(all, type);
        INDArray maxZ = Nd4j.create(type, x.length());
        INDArray minZ = Nd4j.create(type, x.length());
        Nd4j.getExecutioner().exec(new AMax(x, y, maxZ));
        Nd4j.getExecutioner().exec(new AMin(x, y, minZ));
        boolean[] xLarger = new boolean[(int) x.length()];
        boolean[] yLarger = new boolean[(int) x.length()];
        if (type.isFPType()) {
            double[] a = read(x);
            double[] b = read(y);
            for (int i = 0; i < a.length; i++) {
                xLarger[i] = Math.abs(a[i]) > Math.abs(b[i]);
                yLarger[i] = Math.abs(b[i]) > Math.abs(a[i]);
            }
        } else {
            long[] a = x.castTo(DataType.LONG).toLongVector();
            long[] b = y.castTo(DataType.LONG).toLongVector();
            for (int i = 0; i < a.length; i++) {
                int order = BigInteger.valueOf(a[i]).abs().compareTo(BigInteger.valueOf(b[i]).abs());
                xLarger[i] = order > 0;
                yLarger[i] = order < 0;
            }
        }
        // AMax: |x| > |y| ? x : y.  AMin: |y| > |x| ? x : y.
        assertSelected(type, xLarger, x, y, maxZ, "amax_pairwise " + type);
        assertSelected(type, yLarger, x, y, minZ, "amin_pairwise " + type);
    }

    private static INDArray reversed(INDArray array, DataType type) {
        if (type.isFPType()) {
            double[] v = read(array);
            double[] r = new double[v.length];
            for (int i = 0; i < v.length; i++) r[i] = v[v.length - 1 - i];
            return Nd4j.createFromArray(r).castTo(type);
        }
        long[] v = array.castTo(DataType.LONG).toLongVector();
        long[] r = new long[v.length];
        for (int i = 0; i < v.length; i++) r[i] = v[v.length - 1 - i];
        return Nd4j.createFromArray(r).castTo(type);
    }
}
