/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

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
 * reinterpreted as the target's bits, and a HALF or BFLOAT16 cast to BOOL is false only for +0 and -0.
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
