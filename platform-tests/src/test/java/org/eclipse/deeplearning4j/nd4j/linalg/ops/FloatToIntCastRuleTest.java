/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The float-&gt;integer CAST rule (types/saturating_cast.h): NaN -&gt; 0; otherwise truncate toward
 * zero and saturate to the destination range, so +-inf take the range ends and -0 becomes 0.
 * Float-&gt;BOOL is {@code x != 0} (NaN is true).
 *
 * <p>Every float source (FLOAT, DOUBLE, HALF, BFLOAT16) into every integer width, signed and
 * unsigned, plus BOOL, asserted against an independent Java reference. HALF and BFLOAT16 cover
 * all 65536 patterns; FLOAT and DOUBLE cover each destination bound's neighbours, special values
 * and a seeded log-uniform sweep across every range. Each pair also runs on a stride-2 view.
 * Unsigned results are read back by bit-casting to the same-width signed type, so no read-back
 * conversion sits between the kernel and the assertion. Runs on whatever backend is active.
 */
class FloatToIntCastRuleTest {

    private static final int MAX_REPORTED = 40;
    private static final long SEED = 0x5A7C_A57L;

    private static final DataType[] DESTS = {
            DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
            DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64
    };

    @Test
    void everyHalfPattern() {
        checkAllDestinations(DataType.HALF, sixteenBitValues(DataType.HALF));
    }

    @Test
    void everyBfloat16Pattern() {
        checkAllDestinations(DataType.BFLOAT16, sixteenBitValues(DataType.BFLOAT16));
    }

    @Test
    void floatBoundsSpecialsAndSweep() {
        List<Double> values = new ArrayList<>();
        for (double v : edgeValues()) {
            float f = (float) v;
            values.add((double) f);
            values.add((double) Math.nextUp(f));
            values.add((double) Math.nextDown(f));
        }
        values.add((double) Float.MAX_VALUE);
        values.add((double) -Float.MAX_VALUE);
        values.add((double) Float.MIN_VALUE);
        values.add((double) -Float.MIN_VALUE);
        values.add((double) Float.MIN_NORMAL);
        Random random = new Random(SEED);
        for (int i = 0; i < (1 << 18); i++) {
            values.add((double) (float) logUniform(random));
        }
        for (int i = 0; i < (1 << 16); i++) {
            values.add((double) Float.intBitsToFloat(random.nextInt()));
        }
        checkAllDestinations(DataType.FLOAT, toArray(values));
    }

    @Test
    void doubleBoundsSpecialsAndSweep() {
        List<Double> values = new ArrayList<>();
        for (double v : edgeValues()) {
            values.add(v);
            values.add(Math.nextUp(v));
            values.add(Math.nextDown(v));
        }
        values.add(Double.MAX_VALUE);
        values.add(-Double.MAX_VALUE);
        values.add(Double.MIN_VALUE);
        values.add(-Double.MIN_VALUE);
        values.add(Double.MIN_NORMAL);
        Random random = new Random(SEED + 1);
        for (int i = 0; i < (1 << 18); i++) {
            values.add(logUniform(random));
        }
        for (int i = 0; i < (1 << 16); i++) {
            values.add(Double.longBitsToDouble(random.nextLong()));
        }
        checkAllDestinations(DataType.DOUBLE, toArray(values));
    }

    /** Casts {@code values} (exactly representable in {@code source}) to every destination, dense and strided. */
    private static void checkAllDestinations(DataType source, double[] values) {
        List<String> failures = new ArrayList<>();
        try (INDArray wide = Nd4j.createFromArray(values);
             INDArray x = wide.castTo(source)) {
            assertStoredExactly(source, x, values, failures);

            // Every other element of a [2n] buffer: a genuine stride-2 view over the same values.
            int n = values.length;
            try (INDArray interleaved = Nd4j.create(source, 2L * n)) {
                INDArray view = interleaved.get(NDArrayIndex.interval(0, 2, 2L * n));
                view.assign(x);
                for (DataType dest : DESTS) {
                    try (INDArray dense = x.castTo(dest); INDArray strided = view.castTo(dest)) {
                        compare(source, dest, "dense", values, rawBits(dense), failures);
                        compare(source, dest, "stride-2", values, rawBits(strided), failures);
                    }
                }
                try (INDArray dense = x.castTo(DataType.BOOL); INDArray strided = view.castTo(DataType.BOOL)) {
                    compareBool(source, "dense", values, dense, failures);
                    compareBool(source, "stride-2", values, strided, failures);
                }
            }
        }
        report(failures);
    }

    /** The input values must survive the trip into {@code source}; otherwise the reference is wrong, not the cast. */
    private static void assertStoredExactly(DataType source, INDArray x, double[] values, List<String> failures) {
        double[] back;
        if (source == DataType.DOUBLE) {
            // castTo(DOUBLE) would return x itself; closing that would free the array under test.
            back = x.toDoubleVector();
        } else {
            try (INDArray widened = x.castTo(DataType.DOUBLE)) {
                back = widened.toDoubleVector();
            }
        }
        for (int i = 0; i < values.length; i++) {
            boolean same = Double.isNaN(values[i]) ? Double.isNaN(back[i])
                    : Double.doubleToRawLongBits(values[i]) == Double.doubleToRawLongBits(back[i]);
            if (!same) {
                failures.add("harness: " + source + " did not store " + values[i] + " exactly (read back " + back[i] + ")");
            }
        }
        report(failures);
    }

    private static void compare(DataType source, DataType dest, String layout, double[] values, long[] actual,
                                List<String> failures) {
        for (int i = 0; i < values.length; i++) {
            long expected = saturatingTruncateBits(values[i], dest);
            if (actual[i] != expected) {
                failures.add(source + " " + values[i] + " -> " + dest + " (" + layout + ") = "
                        + render(actual[i], dest) + ", expected " + render(expected, dest));
            }
        }
    }

    private static void compareBool(DataType source, String layout, double[] values, INDArray actual,
                                    List<String> failures) {
        long[] bits = rawBits(actual);
        for (int i = 0; i < values.length; i++) {
            long expected = values[i] != 0 || Double.isNaN(values[i]) ? 1 : 0;
            if (bits[i] != expected) {
                failures.add(source + " " + values[i] + " -> BOOL (" + layout + ") = " + bits[i] + ", expected " + expected);
            }
        }
    }

    /**
     * The rule's result for {@code value} as the destination's raw bits, zero-extended into a long
     * (a UINT64 above Long.MAX_VALUE keeps its bit pattern).
     */
    private static long saturatingTruncateBits(double value, DataType dest) {
        if (Double.isNaN(value)) return 0;
        int bits = widthBits(dest);
        double truncated = value < 0 ? Math.ceil(value) : Math.floor(value);
        if (isUnsigned(dest)) {
            if (truncated <= 0) return 0;
            if (truncated >= Math.scalb(1.0, bits)) return bits == 64 ? -1L : (1L << bits) - 1;
            if (truncated >= 0x1p63) return (long) (truncated - 0x1p63) ^ Long.MIN_VALUE;
            return (long) truncated;
        }
        double limit = Math.scalb(1.0, bits - 1);
        if (truncated >= limit) return bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
        if (truncated <= -limit) return bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
        return (long) truncated;
    }

    /** Each element's raw bits: signed types sign-extended, unsigned types zero-extended. */
    private static long[] rawBits(INDArray array) {
        DataType type = array.dataType();
        if (type == DataType.BOOL || !isUnsigned(type)) {
            return array.toLongVector();
        }
        DataType signed = type == DataType.UINT8 ? DataType.INT8 : type == DataType.UINT16 ? DataType.INT16
                : type == DataType.UINT32 ? DataType.INT32 : DataType.INT64;
        try (INDArray reinterpreted = Nd4j.create(signed, array.length())) {
            Nd4j.exec(new BitCast(array, signed, reinterpreted));
            long[] values = reinterpreted.toLongVector();
            int bits = widthBits(type);
            if (bits < 64) {
                long mask = (1L << bits) - 1;
                for (int i = 0; i < values.length; i++) values[i] &= mask;
            }
            return values;
        }
    }

    /** Every 16-bit pattern of HALF or BFLOAT16, decoded field by field (NaNs collapse to one NaN). */
    private static double[] sixteenBitValues(DataType type) {
        double[] values = new double[1 << 16];
        for (int bits = 0; bits < values.length; bits++) {
            values[bits] = type == DataType.BFLOAT16 ? Float.intBitsToFloat(bits << 16) : halfValue(bits);
        }
        return values;
    }

    private static float halfValue(int bits) {
        int exponent = (bits >>> 10) & 0x1F;
        int mantissa = bits & 0x3FF;
        float magnitude = exponent == 0 ? mantissa * 0x1p-24f
                : exponent == 0x1F ? (mantissa == 0 ? Float.POSITIVE_INFINITY : Float.NaN)
                : Math.scalb(1f + mantissa / 1024f, exponent - 15);
        return (bits & 0x8000) != 0 ? -magnitude : magnitude;
    }

    /** Each destination bound, its neighbours and the fractional/special values around zero. */
    private static double[] edgeValues() {
        List<Double> values = new ArrayList<>();
        for (int bits : new int[]{7, 8, 15, 16, 31, 32, 63, 64}) {
            double bound = Math.scalb(1.0, bits);
            for (double v : new double[]{bound, bound - 1, bound + 1, bound - 0.5, bound + 0.5}) {
                values.add(v);
                values.add(-v);
            }
        }
        for (double v : new double[]{0.0, -0.0, 0.5, -0.5, 0.999, -0.999, 1.0, -1.0, 1.5, -1.5, 2.5, -2.5,
                Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
            values.add(v);
        }
        return toArray(values);
    }

    /** A signed value whose magnitude is log-uniform over [2^-4, 2^68), reaching past every integer range. */
    private static double logUniform(Random random) {
        double magnitude = Math.pow(2.0, -4 + 72 * random.nextDouble());
        double fraction = random.nextInt(4) * 0.25;
        double value = Math.floor(magnitude) + (magnitude < 0x1p52 ? fraction : 0);
        return random.nextBoolean() ? value : -value;
    }

    private static int widthBits(DataType type) {
        return 8 * type.width();
    }

    private static boolean isUnsigned(DataType type) {
        return type == DataType.UINT8 || type == DataType.UINT16 || type == DataType.UINT32 || type == DataType.UINT64;
    }

    private static String render(long bits, DataType dest) {
        return isUnsigned(dest) ? Long.toUnsignedString(bits) : Long.toString(bits);
    }

    private static double[] toArray(List<Double> values) {
        double[] out = new double[values.size()];
        for (int i = 0; i < out.length; i++) out[i] = values.get(i);
        return out;
    }

    private static void report(List<String> failures) {
        assertTrue(failures.isEmpty(), () -> failures.size() + " failures; first "
                + Math.min(MAX_REPORTED, failures.size()) + ":\n"
                + String.join("\n", failures.subList(0, Math.min(MAX_REPORTED, failures.size()))));
    }
}
