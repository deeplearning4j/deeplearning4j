/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsFinite;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsInf;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN;
import org.nd4j.linalg.api.ops.impl.transforms.bool.MatchConditionTransform;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * HALF and BFLOAT16 classification and accumulation.
 *
 * <p>sd_isnan / sd_isinf decide every NaN and infinity test on the two 16-bit types: the IsNaN / IsInf / IsFinite
 * transforms and MatchCondition modes 8, 9, 14 and 15. Each pattern below is placed in the array by bit, so the
 * test covers NaNs of either sign with any payload, both infinities, and the largest finite values, which must not
 * be mistaken for infinity.
 *
 * <p>Casts convert values. A 16-bit integer cast to HALF or BFLOAT16 is rounded like any other integer, not
 * reinterpreted as the target's bits, and a HALF or BFLOAT16 cast to BOOL is false only for +0 and -0. Every one of
 * the 65536 HALF patterns widens to FLOAT exactly and narrows to an integer by the saturating rule: NaN to 0,
 * truncation toward zero, infinities and out-of-range values to the type's bound.
 *
 * <p>Pooling backprop with overlapping windows adds several gradients into each input element. On CUDA each add is
 * a 16-bit atomic on half of a 32-bit word whose other half a neighbouring thread updates at the same time. Every
 * input and gradient is a small integer (avg-pool gradients are multiples of the window size), so each sum is exact
 * in every type and compares exactly against a sum computed here.
 */
class HalfPrecisionSpecialValueTest {
    private static final int MAX_REPORTED = 40;

    private static final int[] HALF_BITS = {
            0x7C00, 0xFC00,                                         // +inf, -inf
            0x7E00, 0xFE00, 0x7C01, 0xFC01, 0x7D00, 0x7FFF, 0xFFFF, // NaNs: quiet, signalling, all ones
            0x7BFF, 0xFBFF,                                         // +-65504, the largest finite
            0x0000, 0x8000, 0x0001, 0x8001, 0x0400, 0x3C00, 0xBC00  // zeros, subnormals, smallest normal, +-1
    };

    private static final int[] BFLOAT16_BITS = {
            0x7F80, 0xFF80,                                         // +inf, -inf
            0x7FC0, 0xFFC0, 0x7F81, 0xFF81, 0x7FA0, 0x7FFF, 0xFFFF, // NaNs: quiet, signalling, all ones
            0x7F7F, 0xFF7F,                                         // +-3.39e38, the largest finite
            0x4780, 0xC780, 0x4700, 0x4800,                         // +-65536, 32768, 131072
            0x0000, 0x8000, 0x0001, 0x3F80, 0xBF80                  // zeros, subnormal, +-1
    };

    private enum Pooling { AVG, MAX }

    @Test
    void classifiesEveryHalfAndBfloat16Pattern() {
        List<String> failures = new ArrayList<>();
        classify(DataType.HALF, HALF_BITS, failures);
        classify(DataType.BFLOAT16, BFLOAT16_BITS, failures);
        report(failures);
    }

    /**
     * A cast reads a 16-bit integer as a value: a UINT16 or SHORT element becomes the nearest HALF or BFLOAT16 value,
     * ties to even, and is never reinterpreted as the target's bit pattern.
     */
    @Test
    void castsSixteenBitIntegersByValue() {
        long[] unsignedValues = {0, 1, 2, 3, 255, 256, 1000, 2047, 2048, 2049, 2051, 4097, 12345, 32767, 32768,
                40000, 65504};
        long[] signedValues = {0, 1, -1, 2, -3, 255, -256, 2049, -2051, 4097, 12345, -12345, 32767, -32767,
                -32768};
        List<String> failures = new ArrayList<>();
        for (DataType target : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            castByValue(DataType.UINT16, unsignedValues, target, failures);
            castByValue(DataType.SHORT, signedValues, target, failures);
        }
        report(failures);
    }

    /** A cast to BOOL is false for both zeros and true for every other pattern, NaNs included. */
    @Test
    void castsHalfAndBfloat16ToBoolByValue() {
        List<String> failures = new ArrayList<>();
        castToBool(DataType.HALF, HALF_BITS, failures);
        castToBool(DataType.BFLOAT16, BFLOAT16_BITS, failures);
        report(failures);
    }

    /** All 65536 HALF patterns: FLOAT gets the exact value (a NaN stays a NaN), each integer type the saturated one. */
    @Test
    void widensAndTruncatesEveryHalfPattern() {
        int[] bits = new int[1 << 16];
        for (int i = 0; i < bits.length; i++) bits[i] = i;
        List<String> failures = new ArrayList<>();
        INDArray x = fromBits(DataType.HALF, bits, failures);

        INDArray widenedBits = Nd4j.create(DataType.INT32, bits.length);
        Nd4j.exec(new BitCast(x.castTo(DataType.FLOAT), DataType.INT32, widenedBits));
        int[] widened = widenedBits.toIntVector();
        for (int i = 0; i < bits.length; i++) {
            float expected = halfValue(bits[i]);
            boolean exact = Float.isNaN(expected) ? Float.isNaN(Float.intBitsToFloat(widened[i]))
                    : widened[i] == Float.floatToRawIntBits(expected);
            if (!exact) {
                failures.add("HALF " + hex(bits[i]) + " widened to FLOAT bits "
                        + String.format("0x%08X", widened[i]) + ", expected " + expected);
            }
        }

        DataType[] targets = {DataType.INT8, DataType.UINT8, DataType.SHORT, DataType.INT, DataType.LONG};
        long[][] bounds = {{-128, 127}, {0, 255}, {-32768, 32767}, {Integer.MIN_VALUE, Integer.MAX_VALUE},
                {Long.MIN_VALUE, Long.MAX_VALUE}};
        for (int t = 0; t < targets.length; t++) {
            long[] narrowed = x.castTo(targets[t]).toLongVector();
            for (int i = 0; i < bits.length; i++) {
                long expected = saturatingTruncate(halfValue(bits[i]), bounds[t][0], bounds[t][1]);
                if (narrowed[i] != expected) {
                    failures.add("HALF " + hex(bits[i]) + " (" + halfValue(bits[i]) + ") cast to " + targets[t]
                            + " = " + narrowed[i] + ", expected " + expected);
                }
            }
        }
        report(failures);
    }

    /**
     * Every FLOAT NaN narrows to a HALF NaN, whichever path the build narrows through: the software rounding, F16C's
     * vcvtps2ph or a device's conversion. Its payload and sign are free: a float-to-float cast is VALUE_COMPUTE
     * (ADR-0154 Rule 1 and the 2026-11-28 cast ruling), so the canonical 0x7FFF native stores is held only to being a
     * NaN ({@link KernelCatalogComparison#storageWordsAgree}). Both signs, quiet and signalling, every single payload
     * bit, an all-ones payload, a payload held only in the 13 bits a narrowing drops (a truncation that turns it into
     * the infinity 0x7C00 still fails), and a seeded sample of payloads. The finite
     * rounding boundaries pin the rest of the narrowing to round to nearest even on every path: the overflow midpoint,
     * the underflow midpoint, a FLOAT subnormal, and ties at 1 and at the HALF subnormal/normal seam.
     */
    @Test
    void narrowsEveryFloatNanToTheCanonicalHalf() {
        List<int[]> cases = new ArrayList<>();
        for (int sign : new int[]{0, 0x80000000}) {
            for (int quiet : new int[]{0, 0x00400000}) {
                if (quiet != 0) cases.add(new int[]{sign | 0x7F800000 | quiet, 0x7FFF});
                for (int bit = 0; bit < 22; bit++) cases.add(new int[]{sign | 0x7F800000 | quiet | (1 << bit), 0x7FFF});
                cases.add(new int[]{sign | 0x7F800000 | quiet | 0x003FFFFF, 0x7FFF});
                cases.add(new int[]{sign | 0x7F800000 | quiet | 0x00001FFF, 0x7FFF});
            }
        }
        Random random = new Random(0x0154);
        for (int i = 0; i < 4096; i++) {
            // A payload of 1 .. 0x7FFFFF: never zero, so never an infinity.
            int payload = random.nextInt(0x007FFFFF) + 1;
            cases.add(new int[]{(random.nextBoolean() ? 0x80000000 : 0) | 0x7F800000 | payload, 0x7FFF});
        }
        int[][] finite = {
                {0x7F800000, 0x7C00},  // infinity
                {0x477FF000, 0x7C00},  // 65520, the overflow midpoint: ties to even, which is infinity
                {0x477FEFFF, 0x7BFF},  // just below it: 65504
                {0x477FE000, 0x7BFF},  // 65504, the largest finite
                {0x3F800000, 0x3C00},  // 1
                {0x3F801000, 0x3C00},  // 1 + 2^-11: a tie, to the even 1
                {0x3F803000, 0x3C02},  // 1 + 3 * 2^-11: a tie, to the even 1 + 2^-9
                {0x387FE000, 0x0400},  // 2^-14 - 2^-25: a tie at the seam, to the even smallest normal
                {0x33C00000, 0x0002},  // 1.5 * 2^-24: a tie, to the even subnormal 2 * 2^-24
                {0x33000001, 0x0001},  // just above 2^-25: the smallest subnormal
                {0x33000000, 0x0000},  // 2^-25, the underflow midpoint: ties to even, which is zero
                {0x00000001, 0x0000},  // a FLOAT subnormal
                {0x00000000, 0x0000}   // zero
        };
        for (int[] row : finite) {
            cases.add(row);
            cases.add(new int[]{row[0] | 0x80000000, row[1] | 0x8000});
        }
        int n = cases.size();
        int[] bits = new int[n];
        for (int i = 0; i < n; i++) bits[i] = cases.get(i)[0];
        List<String> failures = new ArrayList<>();
        INDArray x = floatFromBits(bits, failures);

        INDArray narrowedBits = Nd4j.create(DataType.UINT16, n);
        Nd4j.exec(new BitCast(x.castTo(DataType.HALF), DataType.UINT16, narrowedBits));
        for (int i = 0; i < n; i++) {
            long narrowed = narrowedBits.getLong(i);
            if (!KernelCatalogComparison.storageWordsAgree(DataType.HALF, cases.get(i)[1], narrowed)) {
                failures.add(String.format("FLOAT 0x%08X narrowed to HALF %s, expected %s", bits[i], hex(narrowed),
                        hex(cases.get(i)[1])));
            }
        }
        report(failures);
    }

    /** A FLOAT array holding each 32-bit pattern; a pattern that does not survive is a failure. */
    private static INDArray floatFromBits(int[] bits, List<String> failures) {
        INDArray x = Nd4j.create(DataType.FLOAT, bits.length);
        try (INDArray raw = Nd4j.createFromArray(bits)) {
            Nd4j.exec(new BitCast(raw, DataType.FLOAT, x));
        }
        try (INDArray back = Nd4j.create(DataType.INT32, bits.length)) {
            Nd4j.exec(new BitCast(x, DataType.INT32, back));
            int[] stored = back.toIntVector();
            for (int i = 0; i < bits.length; i++) {
                if (stored[i] != bits[i]) {
                    failures.add(String.format("FLOAT pattern 0x%08X stored as 0x%08X", bits[i], stored[i]));
                }
            }
        }
        return x;
    }

    /** The value of a HALF bit pattern, decoded field by field. */
    private static float halfValue(int bits) {
        int exponent = (bits >>> 10) & 0x1F;
        int mantissa = bits & 0x3FF;
        float magnitude = exponent == 0 ? mantissa * 0x1p-24f
                : exponent == 0x1F ? (mantissa == 0 ? Float.POSITIVE_INFINITY : Float.NaN)
                : Math.scalb(1f + mantissa / 1024f, exponent - 15);
        return (bits & 0x8000) != 0 ? -magnitude : magnitude;
    }

    /** NaN to 0, otherwise truncated toward zero and clamped to [min, max]. */
    private static long saturatingTruncate(float value, long min, long max) {
        if (Float.isNaN(value)) return 0;
        double truncated = value < 0 ? Math.ceil(value) : Math.floor(value);
        return truncated <= min ? min : truncated >= max ? max : (long) truncated;
    }

    @Test
    void overlappingPoolingGradientsAccumulateExactly() {
        DataType[] types = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        List<String> failures = new ArrayList<>();
        for (DataType type : types) {
            for (Pooling pooling : Pooling.values()) {
                for (int kernel = 2; kernel <= 3; kernel++) {
                    for (boolean nhwc : new boolean[]{false, true}) {
                        pool(type, pooling, kernel, nhwc, failures);
                    }
                }
            }
        }
        report(failures);
    }

    private static void castByValue(DataType source, long[] values, DataType target, List<String> failures) {
        INDArray x;
        try (INDArray wide = Nd4j.createFromArray(values)) {
            x = wide.castTo(source);
        }
        for (int i = 0; i < values.length; i++) {
            if (x.getLong(i) != values[i]) {
                failures.add(source + " " + values[i] + " stored as " + x.getLong(i));
                return;
            }
        }
        INDArray y = x.castTo(target);
        int precision = target == DataType.HALF ? 11 : 8;
        for (int i = 0; i < values.length; i++) {
            double expected = nearest(values[i], precision);
            double actual = y.getDouble(i);
            if (Double.compare(actual, expected) != 0) {
                failures.add(source + " " + values[i] + " cast to " + target + " = " + actual + ", expected "
                        + expected);
            }
        }
    }

    /** The integer {@code value} rounded to {@code precision} significant bits, ties to even. */
    private static double nearest(long value, int precision) {
        if (value == 0) return 0.0;
        int exponent = 63 - Long.numberOfLeadingZeros(Math.abs(value));
        long spacing = exponent >= precision - 1 ? 1L << (exponent - (precision - 1)) : 1;
        return Math.rint((double) value / spacing) * spacing;
    }

    private static void castToBool(DataType type, int[] bits, List<String> failures) {
        INDArray x = fromBits(type, bits, failures);
        INDArray y = x.castTo(DataType.BOOL);
        for (int i = 0; i < bits.length; i++) {
            check(failures, type + " " + hex(bits[i]) + " cast to BOOL", (bits[i] & 0x7FFF) != 0, y.getDouble(i));
        }
    }

    /** An array of {@code type} holding each 16-bit pattern; a pattern that does not survive is a failure. */
    private static INDArray fromBits(DataType type, int[] bits, List<String> failures) {
        int n = bits.length;
        long[] wide = new long[n];
        for (int i = 0; i < n; i++) wide[i] = bits[i];
        INDArray x = Nd4j.create(type, n);
        try (INDArray raw = Nd4j.createFromArray(wide).castTo(DataType.UINT16)) {
            Nd4j.exec(new BitCast(raw, type, x));
        }

        INDArray back = Nd4j.create(DataType.UINT16, n);
        Nd4j.exec(new BitCast(x, DataType.UINT16, back));
        for (int i = 0; i < n; i++) {
            if (back.getLong(i) != bits[i]) {
                failures.add(type + " pattern " + hex(bits[i]) + " stored as " + hex(back.getLong(i)));
            }
        }
        return x;
    }

    private static void classify(DataType type, int[] bits, List<String> failures) {
        int n = bits.length;
        INDArray x = fromBits(type, bits, failures);

        INDArray isNan = Nd4j.create(DataType.BOOL, n);
        INDArray isInf = Nd4j.create(DataType.BOOL, n);
        INDArray isFinite = Nd4j.create(DataType.BOOL, n);
        Nd4j.getExecutioner().exec(new IsNaN(x, isNan));
        Nd4j.getExecutioner().exec(new IsInf(x, isInf));
        Nd4j.getExecutioner().exec(new IsFinite(x, isFinite));

        Condition[] conditions = {Conditions.isInfinite(), Conditions.isNan(), Conditions.isFinite(),
                Conditions.notFinite()};
        INDArray[] matched = new INDArray[conditions.length];
        for (int c = 0; c < conditions.length; c++) {
            matched[c] = Nd4j.create(DataType.BOOL, n);
            Nd4j.getExecutioner().exec(new MatchConditionTransform(x, matched[c], conditions[c]));
        }

        for (int i = 0; i < n; i++) {
            boolean nan = isNaNBits(type, bits[i]);
            boolean inf = isInfBits(type, bits[i]);
            String pattern = type + " " + hex(bits[i]);
            double value = x.getDouble(i);
            if (Double.isNaN(value) != nan || Double.isInfinite(value) != inf) {
                failures.add(pattern + " reads back as " + value);
            }
            check(failures, pattern + " isnan", nan, isNan.getDouble(i));
            check(failures, pattern + " isinf", inf, isInf.getDouble(i));
            check(failures, pattern + " isfinite", !nan && !inf, isFinite.getDouble(i));
            check(failures, pattern + " match is_infinite", inf, matched[0].getDouble(i));
            check(failures, pattern + " match is_nan", nan, matched[1].getDouble(i));
            check(failures, pattern + " match is_finite", !nan && !inf, matched[2].getDouble(i));
            check(failures, pattern + " match not_finite", nan || inf, matched[3].getDouble(i));
        }
    }

    /**
     * Two images, three channels, 6x6, stride 1, no padding: a 2x2 window adds up to 4 gradients into an element and
     * a 3x3 window up to 9. Max-pool inputs are a permutation of 1..36 per plane, so each window has one maximum.
     */
    private static void pool(DataType type, Pooling pooling, int kernel, boolean nhwc, List<String> failures) {
        int batch = 2;
        int channels = 3;
        int size = 6;
        int out = size - kernel + 1;
        int windowSize = kernel * kernel;
        Random random = new Random(((type.ordinal() * 2L + pooling.ordinal()) * 4 + kernel) * 2 + (nhwc ? 1 : 0));

        double[][][][] input = new double[batch][channels][size][size];
        double[][][][] gradOut = new double[batch][channels][out][out];
        double[][][][] expected = new double[batch][channels][size][size];
        for (int b = 0; b < batch; b++) {
            for (int c = 0; c < channels; c++) {
                List<Integer> values = new ArrayList<>();
                for (int v = 1; v <= size * size; v++) values.add(v);
                Collections.shuffle(values, random);
                for (int h = 0; h < size; h++)
                    for (int w = 0; w < size; w++) input[b][c][h][w] = values.get(h * size + w);
                for (int oh = 0; oh < out; oh++) {
                    for (int ow = 0; ow < out; ow++) {
                        int g = 1 + random.nextInt(pooling == Pooling.AVG ? 4 : 8);
                        if (pooling == Pooling.AVG) {
                            gradOut[b][c][oh][ow] = (double) g * windowSize;
                            for (int kh = 0; kh < kernel; kh++)
                                for (int kw = 0; kw < kernel; kw++) expected[b][c][oh + kh][ow + kw] += g;
                        } else {
                            gradOut[b][c][oh][ow] = g;
                            int bestH = oh;
                            int bestW = ow;
                            for (int kh = 0; kh < kernel; kh++) {
                                for (int kw = 0; kw < kernel; kw++) {
                                    if (input[b][c][oh + kh][ow + kw] > input[b][c][bestH][bestW]) {
                                        bestH = oh + kh;
                                        bestW = ow + kw;
                                    }
                                }
                            }
                            expected[b][c][bestH][bestW] += g;
                        }
                    }
                }
            }
        }

        INDArray inputArray = array(input, type, nhwc);
        INDArray gradOutArray = array(gradOut, type, nhwc);
        long[] gradInShape = nhwc ? new long[]{batch, size, size, channels} : new long[]{batch, channels, size, size};
        INDArray gradIn = Nd4j.create(type, gradInShape, 'c');
        String context = type + " " + pooling + " " + kernel + "x" + kernel + (nhwc ? " NHWC" : " NCHW");
        try {
            Nd4j.exec(DynamicCustomOp.builder(pooling == Pooling.AVG ? "avgpool2d_bp" : "maxpool2d_bp")
                    .addInputs(inputArray, gradOutArray)
                    .addOutputs(gradIn)
                    // kH, kW, sH, sW, pH, pW, dH, dW, VALID, divisor = kernel area, layout
                    .addIntegerArguments(kernel, kernel, 1, 1, 0, 0, 1, 1, 0, 1, nhwc ? 1 : 0)
                    .build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + e);
            return;
        }

        for (int b = 0; b < batch; b++) {
            for (int c = 0; c < channels; c++) {
                for (int h = 0; h < size; h++) {
                    for (int w = 0; w < size; w++) {
                        double actual = nhwc ? gradIn.getDouble(b, h, w, c) : gradIn.getDouble(b, c, h, w);
                        if (Double.compare(actual, expected[b][c][h][w]) != 0) {
                            failures.add(context + ": gradI[" + b + "," + c + "," + h + "," + w + "] = " + actual
                                    + ", expected " + expected[b][c][h][w]);
                        }
                    }
                }
            }
        }
    }

    /** NCHW values to an array of the type, permuted to NHWC when asked. Every value is exact in the type. */
    private static INDArray array(double[][][][] values, DataType type, boolean nhwc) {
        int batch = values.length;
        int channels = values[0].length;
        int height = values[0][0].length;
        int width = values[0][0][0].length;
        double[] flat = new double[batch * channels * height * width];
        int i = 0;
        for (double[][][] image : values)
            for (double[][] plane : image)
                for (double[] row : plane)
                    for (double v : row) flat[i++] = v;
        try (INDArray wide = Nd4j.createFromArray(flat)) {
            INDArray nchw = wide.reshape('c', batch, channels, height, width);
            INDArray laidOut = nhwc ? nchw.permute(0, 2, 3, 1) : nchw;
            return type == DataType.DOUBLE ? laidOut.dup('c') : laidOut.castTo(type).dup('c');
        }
    }

    private static boolean isNaNBits(DataType type, int bits) {
        return type == DataType.HALF ? (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0
                : (bits & 0x7F80) == 0x7F80 && (bits & 0x007F) != 0;
    }

    private static boolean isInfBits(DataType type, int bits) {
        return type == DataType.HALF ? (bits & 0x7FFF) == 0x7C00 : (bits & 0x7FFF) == 0x7F80;
    }

    private static void check(List<String> failures, String what, boolean expected, double actual) {
        if ((actual != 0) != expected) failures.add(what + " = " + (actual != 0) + ", expected " + expected);
    }

    private static String hex(long bits) {
        return String.format("0x%04X", bits);
    }

    private static void report(List<String> failures) {
        assertTrue(failures.isEmpty(), () -> failures.size() + " failures; first "
                + Math.min(MAX_REPORTED, failures.size()) + ":\n"
                + String.join("\n", failures.subList(0, Math.min(MAX_REPORTED, failures.size()))));
    }
}
