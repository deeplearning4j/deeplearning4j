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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.ElementParity;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.specialValueParity;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The one consumer of the declared ULP bounds of vendor-evaluated transcendentals
 * ({@code libnd4j/include/graph/kernelspec/TranscendentalUlpBounds.h}, ADR-0179). Parity against native
 * is bit-exact; the declared exception is a transcendental (exp, expm1, log, log1p, sqrt, tanh, sin, cos,
 * tan, asin, acos, atan, atan2, sinh, cosh, asinh, acosh, atanh, erf, erfc, pow) that a lane maps to its
 * target's own library, which may differ from native by a small number of ULP of the OUTPUT dtype. That
 * number is declared once, natively, per (evaluator, op, output dtype), and reaches a test only through the
 * catalog inventory report ({@code NativeOps#kernelSpecCatalogInventoryReport}):
 *
 * <ul>
 *   <li>{@code ENGINE_TRANSCENDENTAL_EVALUATOR <engine> <evaluator>} -- the evaluator a lane registers
 *       ({@code EXACT}: bit-exact);</li>
 *   <li>{@code TRANSCENDENTAL_ULP <evaluator> <op> <dtype> <ulp> <ulpPerAbsInput> <source>} -- one declared
 *       bound; the bound at argument {@code x} is {@code ulp + floor(ulpPerAbsInput * |x|)};</li>
 *   <li>{@code TRANSCENDENTAL_ULP_ABS <evaluator> <op> <dtype> <ulpAbsAtUnit> <source>} -- the declared bound's
 *       ABSOLUTE component, in units of the dtype's ULP at magnitude 1 (oneDNN's jit log), read only by a
 *       comparison on an absolute scale;</li>
 *   <li>{@code CONTRACT_ROW_VENDOR_ULP <row> <engine> <dtype> <ulp> <LEAF|GLUE>} -- a catalog row's
 *       vendor share on a lane. {@code LEAF}: the row is the vendor primitive itself, compared on the output
 *       dtype's own ULP lattice by {@link #assertWithin}; {@code GLUE}: arithmetic or a composition
 *       surrounds it and the share joins the flat bound and leaf envelope of
 *       {@code KernelCatalogComparison}.</li>
 * </ul>
 *
 * No parity test states an epsilon of its own: a row without a {@code CONTRACT_ROW_VENDOR_ULP} line stays
 * bit-exact. A NaN, an infinity or a signed zero is never inside any bound -- it must match exactly.
 *
 * <p>The comparison measures distance on the output dtype's value lattice: the number of representable
 * values between the two results. A value is compared as the dtype holds it (every floating dtype: FLOAT8
 * (E4M3FN), FLOAT8_E5M2, HALF, BFLOAT16, FLOAT and DOUBLE, each lattice read from {@link DataType}'s own
 * exponent and mantissa widths), so a subnormal result is measured on the subnormal lattice and a flush to
 * zero is a signed-zero mismatch, not a small distance.
 */
public final class TranscendentalUlp {
    private TranscendentalUlp() {
    }

    private static final int REPORTED_MISMATCHES = 8;

    private static final Pattern ENGINE_EVALUATOR =
            Pattern.compile("^ENGINE_TRANSCENDENTAL_EVALUATOR (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern DECLARED =
            Pattern.compile("^TRANSCENDENTAL_ULP (\\S+) (\\S+) (\\S+) (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern DECLARED_ABSOLUTE =
            Pattern.compile("^TRANSCENDENTAL_ULP_ABS (\\S+) (\\S+) (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern ROW_BOUND = Pattern.compile(
            "^CONTRACT_ROW_VENDOR_ULP (\\S+) (\\S+) (\\S+) (\\S+) (LEAF|GLUE)$", Pattern.MULTILINE);

    /** One {@code TRANSCENDENTAL_ULP} line: the declared bound of an (evaluator, op, dtype). */
    public static final class Declared {
        public final String evaluator;
        public final String op;
        public final DataType dtype;
        public final double ulp;
        public final double ulpPerAbsInput;
        /** The absolute component, in units of the dtype's ULP at magnitude 1; 0.0 for a relative entry. */
        public final double ulpAbsAtUnit;
        public final String source;

        Declared(String evaluator, String op, DataType dtype, double ulp, double ulpPerAbsInput, String source) {
            this(evaluator, op, dtype, ulp, ulpPerAbsInput, 0.0, source);
        }

        Declared(String evaluator, String op, DataType dtype, double ulp, double ulpPerAbsInput, double ulpAbsAtUnit,
                 String source) {
            this.evaluator = evaluator;
            this.op = op;
            this.dtype = dtype;
            this.ulp = ulp;
            this.ulpPerAbsInput = ulpPerAbsInput;
            this.ulpAbsAtUnit = ulpAbsAtUnit;
            this.source = source;
        }

        /** True when the bound carries an absolute component ({@link #ulpAbsAtUnit}). */
        public boolean hasAbsoluteComponent() {
            return ulpAbsAtUnit > 0.0;
        }

        /** The bound, in ULP of the output dtype, at an argument of magnitude {@code absInput}. */
        public double at(double absInput) {
            return ulp + Math.floor(ulpPerAbsInput * absInput);
        }

        /** True when the bound grows with the argument, so no flat number states it. */
        public boolean inputDependent() {
            return ulpPerAbsInput > 0.0;
        }

        @Override
        public String toString() {
            return evaluator + "/" + op + "/" + dtype + " " + ulp + (inputDependent() ? " + floor(" + ulpPerAbsInput
                    + "*|x|)" : "") + " ULP" + (hasAbsoluteComponent() ? " + " + ulpAbsAtUnit + " ULP-at-1 absolute" : "")
                    + " (" + source + ")";
        }
    }

    /** One {@code CONTRACT_ROW_VENDOR_ULP} line: a row's vendor share on a lane at an output dtype. */
    public static final class RowBound {
        public final String row;
        public final String engine;
        public final DataType dtype;
        public final double ulp;
        public final boolean leafShaped;

        RowBound(String row, String engine, DataType dtype, double ulp, boolean leafShaped) {
            this.row = row;
            this.engine = engine;
            this.dtype = dtype;
            this.ulp = ulp;
            this.leafShaped = leafShaped;
        }
    }

    /** The outcome of one comparison: how many elements were checked, how many failed, the largest finite
     *  ULP distance observed, and the failure text ({@code null} when every element is inside its bound). */
    public static final class Result {
        public final int elements;
        public final int mismatches;
        public final long maxObservedUlp;
        public final String failure;

        Result(int elements, int mismatches, long maxObservedUlp, String failure) {
            this.elements = elements;
            this.mismatches = mismatches;
            this.maxObservedUlp = maxObservedUlp;
            this.failure = failure;
        }

        public boolean ok() {
            return mismatches == 0;
        }
    }

    // ---- the report ----------------------------------------------------------------------------------

    /** The live catalog inventory every declared fact is read from. */
    public static String inventoryReport() {
        String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        if (inventory.startsWith("CATALOG_INVENTORY_ERROR")) fail(inventory);
        return inventory;
    }

    /** {@code engine}'s registered transcendental evaluator; {@code EXACT} when {@code report} names none. */
    public static String evaluatorOf(String engine, String report) {
        Matcher m = ENGINE_EVALUATOR.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(engine)) return m.group(2);
        }
        return "EXACT";
    }

    private static final Pattern DELEGATION_EVALUATOR = Pattern.compile(
            "^COVERAGE_DELEGATION_TRANSCENDENTAL_EVALUATOR (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    /**
     * The transcendental evaluator an eager vendor's DELEGATE row names (ProgramApiMapping::transcendentalEvaluator,
     * the catalog's {@code COVERAGE_DELEGATION_TRANSCENDENTAL_EVALUATOR <device> <row> <evaluator>} line), the
     * delegation counterpart of {@link #evaluatorOf}; {@code EXACT} when {@code report} names none.
     */
    public static String delegationEvaluatorOf(String vendorEngine, String row, String report) {
        Matcher m = DELEGATION_EVALUATOR.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(vendorEngine) && m.group(2).equals(row)) return m.group(3);
        }
        return "EXACT";
    }

    /** The declared bound of ({@code evaluator}, {@code op}, {@code dtype}), or {@code null} when none is
     *  declared: the evaluator is {@code EXACT} or does not evaluate {@code op} with its own primitive. */
    public static Declared declared(String evaluator, String op, DataType dtype, String report) {
        Matcher m = DECLARED.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(evaluator) && m.group(2).equals(op) && m.group(3).equals(dtype.name())) {
                return new Declared(evaluator, op, dtype, Double.parseDouble(m.group(4)),
                        Double.parseDouble(m.group(5)), absoluteComponent(evaluator, op, dtype, report), m.group(6));
            }
        }
        return null;
    }

    /** The {@code TRANSCENDENTAL_ULP_ABS} figure of ({@code evaluator}, {@code op}, {@code dtype}); 0.0 when none. */
    private static double absoluteComponent(String evaluator, String op, DataType dtype, String report) {
        Matcher m = DECLARED_ABSOLUTE.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(evaluator) && m.group(2).equals(op) && m.group(3).equals(dtype.name())) {
                return Double.parseDouble(m.group(4));
            }
        }
        return 0.0;
    }

    /** The op tokens ({@code exp}, {@code atan2}, ...) the report's {@code TRANSCENDENTAL_ULP} lines declare a bound
     *  for, over every evaluator: the one class of ops a vendor-evaluated allowance can ever name. */
    public static Set<String> declaredOps(String report) {
        final Set<String> ops = new LinkedHashSet<>();
        final Matcher m = DECLARED.matcher(report);
        while (m.find()) ops.add(m.group(2));
        return ops;
    }

    /** {@code row}'s vendor share on {@code engine} at {@code dtype}, or {@code null} when it has none
     *  (the row depends on no declared transcendental the lane evaluates with its own library, so it stays
     *  bit-exact). */
    public static RowBound rowBound(String row, String engine, DataType dtype, String report) {
        Matcher m = ROW_BOUND.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(row) && m.group(2).equals(engine) && m.group(3).equals(dtype.name())) {
                return new RowBound(row, engine, dtype, Double.parseDouble(m.group(4)), "LEAF".equals(m.group(5)));
            }
        }
        return null;
    }

    // ---- the value lattice ---------------------------------------------------------------------------

    /** Whether {@code dtype} has a value lattice this comparison measures: every floating dtype ({@link
     *  DataType#isFPType}: FLOAT8, FLOAT8_E5M2, HALF, BFLOAT16, FLOAT, DOUBLE). */
    public static boolean isLatticeType(DataType dtype) {
        return dtype.isFPType();
    }

    private static void requireLattice(DataType dtype) {
        if (!isLatticeType(dtype)) {
            throw new IllegalArgumentException("no ULP lattice for " + dtype + ": the comparison covers the "
                    + "floating dtypes FLOAT8, FLOAT8_E5M2, HALF, BFLOAT16, FLOAT and DOUBLE");
        }
    }

    /** The exponent of {@code dtype}'s smallest normal, 1 - bias, the bias read from {@link DataType#exponentBits}. */
    private static int minExponent(DataType dtype) {
        return 2 - (1 << (dtype.exponentBits() - 1));
    }

    /**
     * The smallest normal magnitude of floating {@code dtype}: a nonzero value below it is subnormal (DOUBLE
     * 2^-1022, FLOAT and BFLOAT16 2^-126, HALF and FLOAT8_E5M2 2^-14, FLOAT8 2^-6).
     */
    public static double minNormal(DataType dtype) {
        requireLattice(dtype);
        return Math.scalb(1.0, minExponent(dtype));
    }

    /**
     * The unit roundoff of floating {@code dtype}: its ULP on {@code [0.5, 1)}, half its ULP at 1 (DOUBLE 2^-53,
     * FLOAT 2^-24, HALF 2^-11, BFLOAT16 2^-8, FLOAT8 2^-4, FLOAT8_E5M2 2^-3).
     */
    public static double unitRoundoff(DataType dtype) {
        requireLattice(dtype);
        return Math.scalb(1.0, -(dtype.mantissaBits() + 1));
    }

    /**
     * One lattice step of floating {@code dtype} at the finite {@code value}: the ULP of {@code value}'s binade, and
     * below the smallest normal the subnormal step (the smallest subnormal).
     */
    public static double spacing(double value, DataType dtype) {
        final double magnitude = Math.abs(value);
        final double minNormal = minNormal(dtype);
        return Math.scalb(2.0 * unitRoundoff(dtype), Math.getExponent(magnitude < minNormal ? minNormal : magnitude));
    }

    /**
     * The largest finite magnitude of a narrow floating {@code dtype}. An IEEE-style format (HALF, FLOAT8_E5M2) keeps
     * its all-ones exponent for infinity and NaN; float8.h's E4M3FN (FLOAT8) has no infinity and reserves only the
     * all-ones exponent with an all-ones mantissa for NaN, so that exponent holds normals too (448).
     */
    private static double maxFinite(DataType dtype) {
        final int mantissaBits = dtype.mantissaBits();
        final int bias = (1 << (dtype.exponentBits() - 1)) - 1;
        if (dtype == DataType.FLOAT8) {
            return (2.0 - Math.scalb(2.0, -mantissaBits)) * Math.scalb(1.0, (1 << dtype.exponentBits()) - 1 - bias);
        }
        return (2.0 - Math.scalb(1.0, -mantissaBits)) * Math.scalb(1.0, bias);
    }

    /**
     * The position of the finite, non-negative {@code magnitude} among {@code dtype}'s non-negative values:
     * 0 for zero, 1 for the smallest subnormal, and one more for each next representable value, so the
     * difference of two ordinals is the number of lattice steps between the values. {@code magnitude} must be
     * a value {@code dtype} holds exactly.
     */
    public static long ordinal(double magnitude, DataType dtype) {
        requireLattice(dtype);
        if (!(magnitude >= 0.0) || Double.isInfinite(magnitude)) {
            throw new IllegalArgumentException("ordinal needs a finite non-negative magnitude, got " + magnitude);
        }
        switch (dtype) {
            case DOUBLE:
                return Double.doubleToLongBits(magnitude);
            case FLOAT:
                requireExact((double) (float) magnitude == magnitude, magnitude, dtype);
                return Float.floatToIntBits((float) magnitude);
            case BFLOAT16: {
                final int bits = Float.floatToIntBits((float) magnitude);
                requireExact((double) (float) magnitude == magnitude && (bits & 0xFFFF) == 0, magnitude, dtype);
                return bits >>> 16;
            }
            default: {
                // HALF, FLOAT8_E5M2 and FLOAT8 (E4M3FN), counted from DataType's own field widths: the subnormals
                // are evenly spaced below the smallest normal, then each binade holds 2^mantissaBits values.
                final int mantissaBits = dtype.mantissaBits();
                final int minExponent = minExponent(dtype);
                if (magnitude < Math.scalb(1.0, minExponent)) {
                    final double steps = Math.scalb(magnitude, mantissaBits - minExponent);
                    requireExact(steps == Math.rint(steps), magnitude, dtype);
                    return (long) steps;
                }
                requireExact(magnitude <= maxFinite(dtype), magnitude, dtype);
                final int exponent = Math.getExponent(magnitude);
                final double significand = Math.scalb(magnitude, mantissaBits - exponent);
                requireExact(significand == Math.rint(significand), magnitude, dtype);
                final long mantissa = (long) significand - (1L << mantissaBits);
                return ((long) (exponent - minExponent + 1) << mantissaBits) | mantissa;
            }
        }
    }

    private static void requireExact(boolean exact, double value, DataType dtype) {
        if (!exact) throw new IllegalArgumentException(value + " is not a value " + dtype + " holds");
    }

    /** The inverse of {@link #ordinal}: the non-negative value at {@code ordinal} on {@code dtype}'s lattice. */
    public static double valueOfOrdinal(long ordinal, DataType dtype) {
        requireLattice(dtype);
        if (ordinal < 0) throw new IllegalArgumentException("ordinal must not be negative: " + ordinal);
        switch (dtype) {
            case DOUBLE:
                return Double.longBitsToDouble(ordinal);
            case FLOAT:
                return Float.intBitsToFloat((int) ordinal);
            case BFLOAT16:
                return Float.intBitsToFloat((int) (ordinal << 16));
            default: {
                final int mantissaBits = dtype.mantissaBits();
                final int minExponent = minExponent(dtype);
                final long perBinade = 1L << mantissaBits;
                if (ordinal < perBinade) return Math.scalb((double) ordinal, minExponent - mantissaBits);
                if (ordinal > ordinal(maxFinite(dtype), dtype)) {
                    throw new IllegalArgumentException("ordinal " + ordinal + " is beyond " + dtype + "'s range");
                }
                final int exponent = (int) (ordinal >> mantissaBits) - 1 + minExponent;
                final long mantissa = ordinal & (perBinade - 1);
                return Math.scalb(1.0 + mantissa / (double) perBinade, exponent);
            }
        }
    }

    /** The value {@code steps} lattice positions from {@code value} on {@code dtype}'s lattice, crossing zero
     *  where the sign changes (zero itself is returned as +0.0). */
    public static double neighbor(double value, long steps, DataType dtype) {
        final long signed = signedOrdinal(value, dtype) + steps;
        final double magnitude = valueOfOrdinal(Math.abs(signed), dtype);
        return signed < 0 ? -magnitude : magnitude;
    }

    private static long signedOrdinal(double value, DataType dtype) {
        final long magnitude = ordinal(Math.abs(value), dtype);
        return (value < 0.0 || (value == 0.0 && 1.0 / value < 0.0)) ? -magnitude : magnitude;
    }

    /**
     * The number of lattice steps between two finite values of {@code dtype}; zero of either sign is the
     * lattice's origin (this distance does not separate +0 from -0; {@link #compare} does). Saturates at
     * {@link Long#MAX_VALUE} for values on opposite sides of zero whose distance does not fit a long.
     */
    public static long ulpDistance(double a, double b, DataType dtype) {
        final long oa = signedOrdinal(a, dtype);
        final long ob = signedOrdinal(b, dtype);
        if ((oa < 0) == (ob < 0) || oa == 0 || ob == 0) return Math.abs(oa - ob);
        final long sum = Math.abs(oa) + Math.abs(ob);
        return sum < 0 ? Long.MAX_VALUE : sum;
    }

    // ---- the comparison ------------------------------------------------------------------------------

    /**
     * {@code actual} against {@code expected}, element by element, with the same flat {@code bound} (ULP of
     * the output dtype) at every element: NaN on both sides or neither, an infinity equal to the same
     * infinity, a signed zero equal to the same zero (so a flush of a result to zero fails), and every other
     * pair within {@code bound} lattice steps. {@code operands} names an element's inputs in a failure line.
     */
    public static Result compare(String context, INDArray expected, INDArray actual, double bound,
                                 IntFunction<String> operands) {
        final double[] bounds = new double[(int) expected.length()];
        Arrays.fill(bounds, bound);
        return compare(context, expected, actual, bounds, operands);
    }

    /** {@link #compare(String, INDArray, INDArray, double, IntFunction)} with a bound per element, for a
     *  declaration whose bound depends on the argument ({@link Declared#inputDependent}). */
    public static Result compare(String context, INDArray expected, INDArray actual, double[] bounds,
                                 IntFunction<String> operands) {
        final DataType dtype = expected.dataType();
        requireLattice(dtype);
        if (actual.dataType() != dtype) {
            return new Result(0, 1, 0L, context + ": dtype " + actual.dataType() + " differs from " + dtype);
        }
        final double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        if (e.length != a.length || e.length != bounds.length) {
            return new Result(e.length, 1, 0L, context + ": expected holds " + e.length + " element(s), actual "
                    + a.length + ", bounds " + bounds.length);
        }
        int mismatches = 0;
        long maxObserved = 0L;
        final StringBuilder report = new StringBuilder();
        for (int i = 0; i < e.length; i++) {
            boolean agrees;
            long distance = 0L;
            final ElementParity parity = specialValueParity(e[i], a[i]);
            if (parity != ElementParity.FINITE) {
                agrees = parity == ElementParity.AGREE;
            } else if (e[i] == 0.0 || a[i] == 0.0) {
                agrees = Double.doubleToLongBits(e[i]) == Double.doubleToLongBits(a[i]);
            } else {
                distance = ulpDistance(e[i], a[i], dtype);
                maxObserved = Math.max(maxObserved, distance);
                agrees = (double) distance <= bounds[i];
            }
            if (!agrees && mismatches++ < REPORTED_MISMATCHES) {
                report.append("\n  [").append(i).append("] expected=").append(e[i]).append(" actual=").append(a[i])
                        .append(" ulp=").append(distance).append(" bound=").append(bounds[i])
                        .append(operands.apply(i));
            }
        }
        if (mismatches == 0) return new Result(e.length, 0, maxObserved, null);
        return new Result(e.length, mismatches, maxObserved, context + ": " + mismatches + "/" + e.length
                + " element(s) outside the declared vendor-transcendental bound on " + dtype
                + "'s ULP lattice (NaN, infinity and signed zero match exactly), largest observed " + maxObserved
                + " ULP:" + report);
    }

    /** Fails with the comparison's message when any element is outside {@code bound}; returns the result
     *  otherwise so a caller can report the largest observed distance beside the declared one. */
    public static Result assertWithin(String context, INDArray expected, INDArray actual, double bound,
                                      IntFunction<String> operands) {
        final Result result = compare(context, expected, actual, bound, operands);
        if (!result.ok()) fail(result.failure);
        return result;
    }

    /** The per-element bound of an input-dependent declaration: {@code declared.at(|argument[i]|)} for every
     *  element of {@code argument}, which must be the array the operation was applied to. */
    public static double[] boundsAt(Declared declared, INDArray argument) {
        final double[] x = argument.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] bounds = new double[x.length];
        for (int i = 0; i < x.length; i++) bounds[i] = declared.at(Math.abs(x[i]));
        return bounds;
    }
}
