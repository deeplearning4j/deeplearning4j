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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Dequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Quantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The INT8 tensors of {@code fp8_quantize} and of the FP8 formats of {@code kv_cache_quantize} hold REAL FP8 bytes
 * (E4M3 or E5M2), identically on the CPU and CUDA backends. For one row (or one group of a row) with absolute maximum A:
 * <pre>
 *   scale = A / FP8_MAX              (448 for E4M3, 57344 for E5M2), or 1 for an all-zero row or group
 *   code  = FP8 encoding of x / scale, rounded to nearest even and saturating to +-FP8_MAX; the raw byte
 *   x'    = decode(code) * scale     (fp8_dequantize, kv_cache_dequantize)
 * </pre>
 * Every step is one IEEE-754 binary32 operation or the saturating conversion, so the expected codes, scales and
 * dequantized values are reproduced here, bit for bit and without a tolerance, by an independent reference: the
 * encoder picks the nearest finite FP8 value out of the format's own decoded table (ties to the even code), and the
 * arithmetic is Java {@code float}. The rows cover per-token and per-group scales, all-zero rows, row maxima far
 * above the FP8 maximum, negative values and the subnormal range, exact ties and their neighbours (rows whose maximum
 * is the format maximum, so that their scale is exactly 1), through every floating input dtype.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class Fp8QuantizeContractTest extends BaseNd4jTestWithBackends {

    /** E4M3 (finite-only, 448 largest) and E5M2 (IEEE-style, 57344 largest). */
    private static final Fp8Ref E4M3 = new Fp8Ref("E4M3", 0, 1, false, 4, 3, 7, 448.0f, 0x7E);
    private static final Fp8Ref E5M2 = new Fp8Ref("E5M2", 1, 2, true, 5, 2, 15, 57344.0f, 0x7B);
    private static final Fp8Ref[] FORMATS = {E4M3, E5M2};

    private static final DataType[] FLOAT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    /**
     * Rows x hidden. A few tokens of at most 1024 elements run the CUDA warp-per-token kernel, longer rows and many
     * tokens the block-per-token kernel; the widths straddle a warp and the 128-thread block of short rows.
     */
    private static final long[][] TOKEN_SHAPES = {
            {1, 1}, {3, 17}, {4, 31}, {4, 32}, {4, 33}, {5, 130}, {2, 1030}, {3, 1500}, {4096, 16}};

    /** Rows x hidden x group size; the last group of a row is partial unless the size divides the width. */
    private static final long[][] GROUP_SHAPES = {
            {3, 70, 32}, {2, 128, 128}, {4, 200, 64}, {5, 33, 7}, {2, 1030, 128}, {1, 5, 8}};

    /**
     * Format arguments past the int range. The ops read their integer arguments as 64-bit values and none of these is a
     * format at that width, although the low 32 bits of most are: 2^32 and Long.MIN_VALUE narrow to 0 (E4M3, KV INT8),
     * 2^32 + 1 to 1 (E5M2, KV FP8_E4M3), 2^32 + 2 to 2 (KV FP8_E5M2) and 2^32 + 3 to 3 (KV INT4); Integer.MAX_VALUE + 1
     * narrows to Integer.MIN_VALUE and Long.MAX_VALUE to -1.
     */
    private static final long[] WIDE_FORMAT_ARGUMENTS = {
            1L << 32, (1L << 32) + 1, (1L << 32) + 2, (1L << 32) + 3, Integer.MAX_VALUE + 1L, Long.MIN_VALUE,
            Long.MAX_VALUE};

    public static Stream<Arguments> backendAndFormat() {
        return configs().flatMap(backend -> Arrays.stream(FORMATS)
                .map(format -> Arguments.of(backend.get()[0], format)));
    }

    public static Stream<Arguments> backendFormatAndType() {
        return configs().flatMap(backend -> Arrays.stream(FORMATS)
                .flatMap(format -> Arrays.stream(FLOAT_TYPES)
                        .map(type -> Arguments.of(backend.get()[0], format, type))));
    }

    // ------------------------------------------------------------------------------------------------------------
    // The reference itself
    // ------------------------------------------------------------------------------------------------------------

    /** The reference is checked against well-known codes before it judges the native ones. */
    @Test
    public void referenceDescribesTheFormats() {
        assertEquals(448.0, E4M3.value(0x7E), 0.0);
        assertEquals(57344.0, E5M2.value(0x7B), 0.0);
        assertEquals(Math.scalb(1.0, -9), E4M3.value(0x01), 0.0, "smallest E4M3 subnormal");
        assertEquals(Math.scalb(1.0, -16), E5M2.value(0x01), 0.0, "smallest E5M2 subnormal");
        assertTrue(Double.isNaN(E4M3.value(0x7F)) && Double.isNaN(E4M3.value(0xFF)), "E4M3 has the single NaN magnitude");
        assertEquals(Double.POSITIVE_INFINITY, E5M2.value(0x7C), 0.0);
        assertEquals(Double.NEGATIVE_INFINITY, E5M2.value(0xFC), 0.0);
        assertTrue(Double.isNaN(E5M2.value(0x7D)));

        assertEquals(0x38, E4M3.encode(1.0f), "1.0 is exponent 7, mantissa 0");
        assertEquals(0x3C, E5M2.encode(1.0f), "1.0 is exponent 15, mantissa 0");
        assertEquals(0xB8, E4M3.encode(-1.0f));
        assertEquals(0x80, E4M3.encode(-0.0f), "the sign of a zero is kept");
        assertEquals(0x7E, E4M3.encode(448.0f));
        assertEquals(0x7E, E4M3.encode(1.0e9f), "overflow saturates to the maximum");
        assertEquals(0xFB, E5M2.encode(-1.0e9f), "overflow saturates to the maximum");
        assertEquals(0x7B, E5M2.encode(61440.0f), "the tie above the maximum saturates rather than reaching infinity");
        // Ties go to the even code: 1.0625 sits between 1.0 (0x38) and 1.125 (0x39); 1.1875 between 0x39 and 1.25 (0x3A).
        assertEquals(0x38, E4M3.encode(1.0625f));
        assertEquals(0x3A, E4M3.encode(1.1875f));
        assertEquals(0x39, E4M3.encode(Math.nextUp(1.0625f)));
        assertEquals(0x00, E4M3.encode((float) Math.scalb(1.0, -10)), "half the smallest subnormal ties to zero");
        assertEquals(0x01, E4M3.encode(Math.nextUp((float) Math.scalb(1.0, -10))));
        assertEquals(0x02, E4M3.encode((float) (3.0 * Math.scalb(1.0, -10))), "the tie of 0x01 and 0x02 goes to 0x02");
    }

    // ------------------------------------------------------------------------------------------------------------
    // fp8_quantize: per-token (modes 0 and 1) and per-group (mode 2)
    // ------------------------------------------------------------------------------------------------------------

    /** Per-token scales and codes, through the per-tensor mode (which shares the per-token path) and the per-token one. */
    @ParameterizedTest
    @MethodSource("backendFormatAndType")
    public void perTokenCodesAndScalesMatchTheReference(Nd4jBackend backend, Fp8Ref format, DataType type) {
        for (int mode : new int[]{Fp8Quantize.MODE_PER_TENSOR, Fp8Quantize.MODE_PER_TOKEN}) {
            for (long[] shape : TOKEN_SHAPES) {
                int rows = (int) shape[0];
                int cols = (int) shape[1];
                INDArray input = matrix(generateRows(new Random(seed(format, type, rows, cols)), rows, cols, type), type);
                checkPerToken(describe(backend, format, type, "per-token mode " + mode, shape), format, mode, input);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("backendFormatAndType")
    public void perGroupCodesAndScalesMatchTheReference(Nd4jBackend backend, Fp8Ref format, DataType type) {
        for (long[] shape : GROUP_SHAPES) {
            int rows = (int) shape[0];
            int cols = (int) shape[1];
            int groupSize = (int) shape[2];
            INDArray input = matrix(generateRows(new Random(seed(format, type, rows, cols)), rows, cols, type), type);
            checkPerGroup(describe(backend, format, type, "per-group", shape), format, input, groupSize);
        }
    }

    /**
     * Rows whose maximum is the format maximum have the scale 1, so each element is its own FP8 level before rounding:
     * every representable value, every exact tie between two neighbours (round half to even), the next float either
     * side of it, the subnormal range and the negatives of all of them.
     */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void exactTiesAndSubnormalsAtUnitScale(Nd4jBackend backend, Fp8Ref format) {
        float[][] rows = unitScaleRows(format);
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            INDArray input = matrix(rows, type);
            long[] shape = {rows.length, rows[0].length};
            checkPerToken(describe(backend, format, type, "unit-scale per-token", shape), format,
                    Fp8Quantize.MODE_PER_TOKEN, input);
            for (int groupSize : new int[]{rows[0].length, 16}) {
                checkPerGroup(describe(backend, format, type, "unit-scale per-group of " + groupSize, shape), format,
                        input, groupSize);
            }

            INDArray scales = Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128, format.fp8Format))[1];
            for (float scale : floats(scales)) {
                assertEquals(1.0f, scale, 0.0f, "the format maximum is each row's maximum, so the scale is exactly 1");
            }
        }
    }

    /** An all-zero row or group has the scale 1 (not 0), and the codes of its zeros, whose sign bit is kept. */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void zeroRowsAndGroupsHaveUnitScale(Nd4jBackend backend, Fp8Ref format) {
        float[][] data = {
                {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                {-0.0f, 0.0f, -0.0f, 0.0f, 0.0f, -0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f, 3.0f, -5.0f}};
        INDArray input = Nd4j.createFromArray(data);
        long[] shape = {3, 6};
        String context = describe(backend, format, DataType.FLOAT, "zero rows", shape);

        checkPerToken(context + " per-token", format, Fp8Quantize.MODE_PER_TOKEN, input);
        INDArray[] perToken = Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128, format.fp8Format));
        float[] tokenScales = floats(perToken[1]);
        assertEquals(1.0f, tokenScales[0], 0.0f, context + ": all-zero row");
        assertEquals(1.0f, tokenScales[1], 0.0f, context + ": all-zero row of mixed-sign zeros");
        assertTrue(tokenScales[2] != 1.0f, context + ": a row with values has its own scale");
        int[] tokenCodes = bytes(perToken[0]);
        assertArrayEquals(new int[]{0, 0, 0, 0, 0, 0}, Arrays.copyOfRange(tokenCodes, 0, 6), context + ": +0 codes");
        assertArrayEquals(new int[]{0x80, 0, 0x80, 0, 0, 0x80}, Arrays.copyOfRange(tokenCodes, 6, 12),
                context + ": the sign of a zero is kept");

        checkPerGroup(context + " per-group", format, input, 2);
        INDArray[] perGroup = Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_GROUP, 2, format.fp8Format));
        float[] groupScales = floats(perGroup[1]);
        assertArrayEquals(new long[]{3, 3}, perGroup[1].shape(), context + ": scales are [rows, groups]");
        for (int g = 0; g < 3; g++) {
            assertEquals(1.0f, groupScales[g], 0.0f, context + ": row 0 group " + g);
            assertEquals(1.0f, groupScales[3 + g], 0.0f, context + ": row 1 group " + g);
        }
        assertEquals(1.0f, groupScales[6], 0.0f, context + ": row 2 group 0 is all zeros");
        assertEquals(1.0f, groupScales[7], 0.0f, context + ": row 2 group 1 is all zeros");
        assertEquals(format.scaleOf(new float[]{3.0f, -5.0f}, 0, 2), groupScales[8], 0.0f, context + ": row 2 group 2");
    }

    /**
     * A row's largest magnitude, of either sign and however large it is (it was clamped to +-127 of the INT8 range on
     * CUDA, and remapped to +-127 on the CPU), is the format's largest code; values below it scale in proportion.
     */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void rowMaximaMapToTheFormatMaximum(Nd4jBackend backend, Fp8Ref format) {
        // The first two elements of every row have its largest magnitude.
        float[][] data = {
                {1.0e6f, -1.0e6f, 5.0e5f, -2.5e5f, 1.0e3f, 0.0f},
                {-3.0e7f, 3.0e7f, 1.0e7f, -1.0f, 0.5f, 2.0f},
                {format.max, -format.max, format.max / 2.0f, 0.0f, 1.0f, -1.0f},
                {format.max * 4.0f, -format.max * 4.0f, format.max, -format.max, 1.0f, 0.25f}};
        INDArray input = Nd4j.createFromArray(data);
        String context = describe(backend, format, DataType.FLOAT, "row maxima", new long[]{4, 6});

        checkPerToken(context, format, Fp8Quantize.MODE_PER_TOKEN, input);
        int[] codes = bytes(Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128, format.fp8Format))[0]);
        for (int row = 0; row < 4; row++) {
            for (int column = 0; column < 2; column++) {
                int expected = format.maxCode | (data[row][column] < 0.0f ? 0x80 : 0);
                assertEquals(expected, codes[row * 6 + column],
                        context + ": row " + row + " column " + column + " is the row maximum");
            }
        }
        // The last row's scale is 4 (four times the format maximum over the format maximum, exact), so the format
        // maximum in it is a quarter of the way up the range, not its top.
        assertEquals(format.encode(format.max / 4.0f), codes[3 * 6 + 2], context + ": a quarter of the range");
        assertTrue(codes[3 * 6 + 2] != format.maxCode, context + ": the format maximum below a larger row maximum is not saturated");
    }

    /** Mode 0 (per-tensor) on a [1, n] input: the one row is the whole tensor, so one scale covers all of it. */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void perTensorByReshapingUsesOneScale(Nd4jBackend backend, Fp8Ref format) {
        float[][] data = generateRows(new Random(11), 6, 40, DataType.FLOAT);
        float[] flat = new float[6 * 40];
        for (int r = 0; r < 6; r++) {
            System.arraycopy(data[r], 0, flat, r * 40, 40);
        }
        INDArray oneRow = Nd4j.createFromArray(new float[][]{flat});
        String context = describe(backend, format, DataType.FLOAT, "per-tensor [1, n]", new long[]{1, flat.length});
        checkPerToken(context, format, Fp8Quantize.MODE_PER_TENSOR, oneRow);
        INDArray[] out = Nd4j.exec(new Fp8Quantize(oneRow, Fp8Quantize.MODE_PER_TENSOR, 128, format.fp8Format));
        assertEquals(1, out[1].length(), context + ": a single scale for the whole tensor");
        assertEquals(format.scaleOf(flat, 0, flat.length), floats(out[1])[0], 0.0f, context);
    }

    // ------------------------------------------------------------------------------------------------------------
    // fp8_dequantize
    // ------------------------------------------------------------------------------------------------------------

    /** Every one of the 256 codes decodes exactly (NaN stays NaN, the infinities of E5M2 stay infinite) and is scaled. */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void dequantizeDecodesEveryCode(Nd4jBackend backend, Fp8Ref format) {
        byte[][] codes = new byte[8][32];
        for (int code = 0; code < 256; code++) {
            codes[code / 32][code % 32] = (byte) code;
        }
        float[] scales = {1.0f, 0.5f, 2.0f, 0.1f, 3.0f, 0.0625f, 7.5f, 0.3f};
        INDArray quantized = Nd4j.createFromArray(codes);
        String context = describe(backend, format, DataType.FLOAT, "dequantize all codes", new long[]{8, 32});

        INDArray output = Nd4j.exec(dequantOp(quantized, Nd4j.createFromArray(scales), Fp8Dequantize.OUTPUT_FLOAT32,
                format))[0];
        assertEquals(DataType.FLOAT, output.dataType(), context);
        assertArrayEquals(new long[]{8, 32}, output.shape(), context);
        float[] expected = new float[256];
        for (int code = 0; code < 256; code++) {
            expected[code] = format.dequantize(code, scales[code / 32]);
        }
        assertFloatsIdentical(context, expected, floats(output));

        // One scale in a [1] array is every row's scale.
        float single = 0.3f;
        INDArray broadcast = Nd4j.exec(dequantOp(quantized, Nd4j.createFromArray(new float[]{single}),
                Fp8Dequantize.OUTPUT_FLOAT32, format))[0];
        for (int code = 0; code < 256; code++) {
            expected[code] = format.dequantize(code, single);
        }
        assertFloatsIdentical(context + " with a single scale", expected, floats(broadcast));
    }

    /** HALF output: with power-of-two scales every product is exact in HALF, so the result is the exact product. */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void dequantizeToHalfIsExactForPowerOfTwoScales(Nd4jBackend backend, Fp8Ref format) {
        byte[][] codes = new byte[8][32];
        for (int code = 0; code < 256; code++) {
            codes[code / 32][code % 32] = (byte) code;
        }
        float[] scales = {1.0f, 0.5f, 0.25f, 0.125f, 1.0f, 0.5f, 0.25f, 0.125f};
        String context = describe(backend, format, DataType.HALF, "dequantize to half", new long[]{8, 32});

        INDArray output = Nd4j.exec(dequantOp(Nd4j.createFromArray(codes), Nd4j.createFromArray(scales),
                Fp8Dequantize.OUTPUT_FLOAT16, format))[0];
        assertEquals(DataType.HALF, output.dataType(), context);
        float[] expected = new float[256];
        for (int code = 0; code < 256; code++) {
            expected[code] = format.dequantize(code, scales[code / 32]);
        }
        assertFloatsIdentical(context, expected, floats(output));
    }

    /** What fp8_quantize writes, fp8_dequantize reads: the per-token round trip equals the reference's, bit for bit. */
    @ParameterizedTest
    @MethodSource("backendFormatAndType")
    public void quantizeThenDequantizeIsExact(Nd4jBackend backend, Fp8Ref format, DataType type) {
        for (long[] shape : new long[][]{{4, 40}, {3, 1100}, {9, 7}}) {
            int rows = (int) shape[0];
            int cols = (int) shape[1];
            INDArray input = matrix(generateRows(new Random(seed(format, type, rows, cols) + 5), rows, cols, type), type);
            String context = describe(backend, format, type, "round trip", shape);
            float[] values = floats(input);

            INDArray[] quantized = Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128, format.fp8Format));
            INDArray output = Nd4j.exec(dequantOp(quantized[0], quantized[1], Fp8Dequantize.OUTPUT_FLOAT32, format))[0];

            float[] expected = new float[rows * cols];
            for (int r = 0; r < rows; r++) {
                float scale = format.scaleOf(values, r * cols, (r + 1) * cols);
                for (int c = 0; c < cols; c++) {
                    expected[r * cols + c] = format.dequantize(format.encode(values[r * cols + c] / scale), scale);
                }
            }
            assertFloatsIdentical(context, expected, floats(output));
        }
    }

    /**
     * The format of the codes is a typed argument of {@link Fp8Dequantize}, not a raw integer a caller has to know to
     * append: the constructors carry it as the second integer argument (after the output type), {@code getFp8Format}
     * and {@code configureFromArguments} read it back, a constructor that names no format decodes E4M3 (the behaviour
     * before the argument existed), and every one of the 256 codes decodes in the format that is named, bit for bit.
     */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void dequantizeFormatIsATypedArgument(Nd4jBackend backend, Fp8Ref format) {
        byte[][] codes = new byte[8][32];
        for (int code = 0; code < 256; code++) {
            codes[code / 32][code % 32] = (byte) code;
        }
        float[] scales = {1.0f, 0.5f, 2.0f, 0.1f, 3.0f, 0.0625f, 7.5f, 0.3f};
        INDArray quantized = Nd4j.createFromArray(codes);
        INDArray scaleArray = Nd4j.createFromArray(scales);
        String context = describe(backend, format, DataType.FLOAT, "typed format", new long[]{8, 32});

        Fp8Dequantize typed = new Fp8Dequantize(quantized, scaleArray, Fp8Dequantize.OUTPUT_FLOAT32, format.fp8Format);
        assertEquals(format.fp8Format, typed.getFp8Format(), context);
        assertArrayEquals(new long[]{Fp8Dequantize.OUTPUT_FLOAT32, format.fp8Format}, typed.iArgs(),
                context + ": the integer args are (outputType, fp8Format)");
        float[] expected = decodeAllCodes(format, scales);
        assertFloatsIdentical(context, expected, floats(Nd4j.exec(typed)[0]));

        // A constructor that names no format is E4M3, as it was before the argument existed.
        Fp8Dequantize unnamed = new Fp8Dequantize(quantized, scaleArray, Fp8Dequantize.OUTPUT_FLOAT32);
        assertEquals(Fp8Dequantize.FORMAT_E4M3, unnamed.getFp8Format(), context);
        assertArrayEquals(new long[]{Fp8Dequantize.OUTPUT_FLOAT32, Fp8Dequantize.FORMAT_E4M3}, unnamed.iArgs(), context);
        float[] asE4M3 = decodeAllCodes(E4M3, scales);
        assertFloatsIdentical(context + " (format not named)", asE4M3, floats(Nd4j.exec(unnamed)[0]));
        if (format == E5M2) {
            // The argument is observable: E5M2 codes decoded as E4M3 are other values, so a dropped format cannot pass.
            assertTrue(anyElementDiffers(expected, asE4M3), context + ": E5M2 and E4M3 decode these codes alike");
        }

        // The op rebuilt from its integer args (import, deserialization) reads the format back.
        Fp8Dequantize rebuilt = new Fp8Dequantize();
        rebuilt.addIArgument(Fp8Dequantize.OUTPUT_FLOAT16, format.fp8Format);
        rebuilt.configureFromArguments();
        assertEquals(Fp8Dequantize.OUTPUT_FLOAT16, rebuilt.getOutputType(), context);
        assertEquals(format.fp8Format, rebuilt.getFp8Format(), context);
    }

    /**
     * What a SameDiff graph quantizes in a format it dequantizes when it names the same format: the typed SameDiff
     * constructors of {@link Fp8Quantize} and {@link Fp8Dequantize} round trip per-token rows to the independent
     * reference, bit for bit, in E4M3 and in E5M2.
     */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void samediffRoundTripNamesTheFormat(Nd4jBackend backend, Fp8Ref format) {
        int rows = 10;
        int cols = 50;
        INDArray input = matrix(generateRows(new Random(seed(format, DataType.FLOAT, rows, cols) + 13), rows, cols,
                DataType.FLOAT), DataType.FLOAT);
        float[] values = floats(input);
        String context = describe(backend, format, DataType.FLOAT, "samediff round trip", new long[]{rows, cols});

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.constant("x", input);
            SDVariable[] quantized = new Fp8Quantize(sd, x, Fp8Quantize.MODE_PER_TOKEN, 128, format.fp8Format)
                    .outputVariables();
            SDVariable decoded = new Fp8Dequantize(sd, quantized[0], quantized[1], Fp8Dequantize.OUTPUT_FLOAT32,
                    format.fp8Format).outputVariable();
            decoded.rename("decoded");
            INDArray output = sd.outputSingle(Collections.emptyMap(), "decoded");

            float[] expected = new float[rows * cols];
            for (int r = 0; r < rows; r++) {
                float scale = format.scaleOf(values, r * cols, (r + 1) * cols);
                for (int c = 0; c < cols; c++) {
                    expected[r * cols + c] = format.dequantize(format.encode(values[r * cols + c] / scale), scale);
                }
            }
            assertArrayEquals(new long[]{rows, cols}, output.shape(), context);
            assertFloatsIdentical(context, expected, floats(output));
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // kv_cache_quantize / kv_cache_dequantize, formats 1 (FP8_E4M3) and 2 (FP8_E5M2)
    // ------------------------------------------------------------------------------------------------------------

    /**
     * Per-row (last dimension) scales and codes, the dequantized values, and the row-inline layout (each row's
     * codes followed by its FLOAT32 scale) all equal the reference, for every floating input dtype.
     */
    @ParameterizedTest
    @MethodSource("backendFormatAndType")
    public void kvCacheFp8MatchesTheReference(Nd4jBackend backend, Fp8Ref format, DataType type) {
        for (long[] shape : new long[][]{{4, 33}, {2, 3, 65}, {5, 1}, {3, 1030}}) {
            int cols = (int) shape[shape.length - 1];
            int rows = 1;
            for (int d = 0; d < shape.length - 1; d++) {
                rows *= (int) shape[d];
            }
            INDArray input = Nd4j.createFromArray(generateRows(new Random(seed(format, type, rows, cols) + 9), rows, cols,
                    type)).reshape(shape).castTo(type);
            checkKvCache(describe(backend, format, type, "kv cache", shape), format, input);
        }
    }

    /** The rows run along the last dimension of any layout: a permuted view quantizes like its logical values. */
    @ParameterizedTest
    @MethodSource("backendAndFormat")
    public void kvCacheFp8HandlesPermutedInputs(Nd4jBackend backend, Fp8Ref format) {
        INDArray reference = Nd4j.createFromArray(generateRows(new Random(3), 6, 8, DataType.FLOAT)).reshape(2, 3, 8);
        INDArray permuted = Nd4j.create(DataType.FLOAT, 8, 3, 2).permute(2, 1, 0).assign(reference);
        checkKvCache(describe(backend, format, DataType.FLOAT, "kv cache permuted input", new long[]{2, 3, 8}), format,
                permuted);
    }

    // ------------------------------------------------------------------------------------------------------------
    // NaN-first scales (ADR-0182, user ruling 2026-11-26)
    // ------------------------------------------------------------------------------------------------------------

    /** kv_cache_quantize's quantFormat argument for the integer formats. */
    private static final int KV_INT8 = 0;
    private static final int KV_INT4 = 3;

    /**
     * A row holding a NaN has a NaN scale wherever the NaN sits and however the row is split over threads (the CUDA
     * warp-per-token kernel for the rows of 5 and 33, the block-per-token kernel for 1030 and 1500, one thread per
     * group), so every code is the NaN code; an infinity alone keeps today's infinite scale. Per token, per group and
     * through kv_cache_quantize, against the NaN-first reference, with the NaN and infinite scales pinned on their own.
     */
    @ParameterizedTest
    @MethodSource("backendFormatAndType")
    public void nanFirstScalesAndCodes(Nd4jBackend backend, Fp8Ref format, DataType type) {
        for (int cols : new int[]{5, 33, 1030, 1500}) {
            float[][] rows = nanAndInfinityRows(cols);
            INDArray input = matrix(rows, type);
            long[] shape = {rows.length, cols};
            checkPerToken(describe(backend, format, type, "NaN-first per-token", shape), format,
                    Fp8Quantize.MODE_PER_TOKEN, input);
            for (int groupSize : new int[]{7, 32, cols}) {
                checkPerGroup(describe(backend, format, type, "NaN-first per-group of " + groupSize, shape), format,
                        input, groupSize);
            }
            checkKvCache(describe(backend, format, type, "NaN-first kv cache", shape), format, input);

            String context = describe(backend, format, type, "NaN-first scales", shape);
            float[] scales = floats(Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128,
                    format.fp8Format))[1]);
            assertNanFirstScales(context, scales);
        }
    }

    /**
     * The integer KV formats follow the same scale: a row holding a NaN has a NaN scale and every code is 0 (INT8) or
     * the nibble pair of code 0 (INT4, 0x88): the scaled NaN converts saturating to 0. A row whose only special value
     * is an infinity keeps its infinite scale, and its codes are 0 as well (x / inf, and inf * 0 is NaN).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void kvCacheIntegerFormatsAreNanFirst(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            for (int cols : new int[]{5, 33, 1030}) {
                float[][] rows = nanAndInfinityRows(cols);
                INDArray input = matrix(rows, type);
                for (int kvFormat : new int[]{KV_INT8, KV_INT4}) {
                    String context = backend.getClass().getSimpleName() + " " + type + " kv format " + kvFormat
                            + " [" + rows.length + ", " + cols + "]";
                    INDArray[] out = Nd4j.exec(new KVCacheQuantize(input, kvFormat));
                    float[] scales = floats(out[1]);
                    assertEquals(rows.length, scales.length, context + ": one scale per row");
                    assertNanFirstScales(context, scales);
                    int[] codes = bytes(out[0]);
                    int rowBytes = codes.length / rows.length;
                    int expected = kvFormat == KV_INT8 ? 0x00 : 0x88;
                    for (int r = 1; r < rows.length; r++) {
                        for (int b = 0; b < rowBytes; b++) {
                            assertEquals(expected, codes[r * rowBytes + b],
                                    context + ": row " + r + " code byte " + b);
                        }
                    }
                }
            }
        }
    }

    /** Row 0 of nanAndInfinityRows is finite, row 6 holds an infinity and no NaN, every other row a NaN. */
    private static void assertNanFirstScales(String context, float[] scales) {
        assertTrue(Float.isFinite(scales[0]) && scales[0] > 0.0f, context + ": the finite row has a finite scale");
        assertEquals(Float.POSITIVE_INFINITY, scales[6], 0.0f, context + ": an infinity without a NaN");
        for (int r = 1; r < scales.length; r++) {
            if (r != 6) {
                assertTrue(Float.isNaN(scales[r]), context + ": row " + r + " holds a NaN, so its scale is NaN, got "
                        + scales[r]);
            }
        }
    }

    /**
     * Nine rows of {@code cols >= 5}: 0 finite; 1 a NaN first; 2 a NaN last; 3 a NaN past the middle; 4 +inf first and a
     * NaN later; 5 a NaN early and -inf last; 6 -inf and no NaN; 7 only NaNs; 8 zeros and one NaN. Every NaN is
     * Float.NaN, every finite value a multiple of 0.25 exact in every floating dtype.
     */
    private static float[][] nanAndInfinityRows(int cols) {
        float[][] rows = new float[9][cols];
        for (int r = 0; r < rows.length; r++) {
            for (int c = 0; c < cols; c++) {
                rows[r][c] = r == 8 ? 0.0f : ((c % 7) - 3) * 0.25f;
            }
        }
        rows[1][0] = Float.NaN;
        rows[2][cols - 1] = Float.NaN;
        rows[3][cols / 2 + 1] = Float.NaN;
        rows[4][0] = Float.POSITIVE_INFINITY;
        rows[4][cols - 2] = Float.NaN;
        rows[5][1] = Float.NaN;
        rows[5][cols - 1] = Float.NEGATIVE_INFINITY;
        rows[6][cols / 2] = Float.NEGATIVE_INFINITY;
        Arrays.fill(rows[7], Float.NaN);
        rows[8][cols / 3] = Float.NaN;
        return rows;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Validation
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void invalidArgumentsAreRejected(Nd4jBackend backend) {
        INDArray input = Nd4j.createFromArray(new float[][]{{1.0f, 2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f, 8.0f}});
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128, 2)),
                "fp8Format 2 names no format");
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128, -1)),
                "a negative fp8Format names no format");
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_GROUP, 0, Fp8Quantize.FORMAT_E4M3)),
                "a group holds at least one element");

        INDArray[] quantized = Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128, Fp8Quantize.FORMAT_E4M3));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new Fp8Dequantize(quantized[0], quantized[1],
                Fp8Dequantize.OUTPUT_FLOAT32, 2)), "fp8Format 2 names no format");
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new Fp8Dequantize(quantized[0], quantized[1],
                Fp8Dequantize.OUTPUT_FLOAT32, -1)), "a negative fp8Format names no format");
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new Fp8Dequantize(quantized[0],
                Nd4j.createFromArray(new float[]{1.0f, 2.0f, 3.0f}), Fp8Dequantize.OUTPUT_FLOAT32)),
                "three scales for two rows are neither one per row nor a single one");

        // Per-group scales are [rows, groups]: they have no per-row meaning for a per-token dequantization.
        INDArray[] grouped = Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_GROUP, 2, Fp8Quantize.FORMAT_E4M3));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new Fp8Dequantize(grouped[0], grouped[1],
                Fp8Dequantize.OUTPUT_FLOAT32)), "per-group scales cannot be applied per row");

        // The integer arguments are 64-bit. A value past the int range names no format even when its low 32 bits do, so
        // each op rejects it at full width instead of narrowing it to a valid format first. The typed constructors only
        // carry ints, so the raw 64-bit value replaces the argument of an op built with a valid one.
        INDArray[] kvQuantized = Nd4j.exec(new KVCacheQuantize(input, KVCacheQuantize.FORMAT_FP8_E4M3));
        for (long wide : WIDE_FORMAT_ARGUMENTS) {
            String format = "the 64-bit format argument " + wide;
            assertThrows(RuntimeException.class, () -> Nd4j.exec(withIntegerArguments(
                    new Fp8Quantize(input, Fp8Quantize.MODE_PER_TOKEN, 128, Fp8Quantize.FORMAT_E4M3),
                    Fp8Quantize.MODE_PER_TOKEN, 128L, wide)), "fp8_quantize: " + format);
            assertThrows(RuntimeException.class, () -> Nd4j.exec(withIntegerArguments(
                    new Fp8Quantize(input, Fp8Quantize.MODE_PER_GROUP, 2, Fp8Quantize.FORMAT_E4M3),
                    Fp8Quantize.MODE_PER_GROUP, 2L, wide)), "per-group fp8_quantize: " + format);
            assertThrows(RuntimeException.class, () -> Nd4j.exec(withIntegerArguments(
                    new Fp8Dequantize(quantized[0], quantized[1], Fp8Dequantize.OUTPUT_FLOAT32, Fp8Dequantize.FORMAT_E4M3),
                    Fp8Dequantize.OUTPUT_FLOAT32, wide)), "fp8_dequantize: " + format);
            assertThrows(RuntimeException.class, () -> Nd4j.exec(withIntegerArguments(
                    new KVCacheQuantize(input, KVCacheQuantize.FORMAT_FP8_E4M3), wide)), "kv_cache_quantize: " + format);
            assertThrows(RuntimeException.class, () -> Nd4j.exec(withIntegerArguments(
                    new KVCacheDequantize(kvQuantized[0], kvQuantized[1], KVCacheQuantize.FORMAT_FP8_E4M3), wide)),
                    "kv_cache_dequantize: " + format);

            // The Java mirror of the arguments does not wrap either: an op rebuilt from them fails to configure.
            Fp8Quantize rebuiltQuantize = withIntegerArguments(new Fp8Quantize(), Fp8Quantize.MODE_PER_TOKEN, 128L, wide);
            assertThrows(ArithmeticException.class, rebuiltQuantize::configureFromArguments,
                    "rebuilt fp8_quantize: " + format);
            Fp8Dequantize rebuiltDequantize = withIntegerArguments(new Fp8Dequantize(), Fp8Dequantize.OUTPUT_FLOAT32, wide);
            assertThrows(ArithmeticException.class, rebuiltDequantize::configureFromArguments,
                    "rebuilt fp8_dequantize: " + format);
        }

        // The group size is a 64-bit argument as well: 2^32 + 2 is not the group size 2 it narrows to (the input has
        // 4 columns, so a group of 2 would be a valid per-group call), and one past Integer.MAX_VALUE fits no int.
        for (long wideGroupSize : new long[]{(1L << 32) + 2, Integer.MAX_VALUE + 1L, Long.MAX_VALUE}) {
            assertThrows(RuntimeException.class, () -> Nd4j.exec(withIntegerArguments(
                    new Fp8Quantize(input, Fp8Quantize.MODE_PER_GROUP, 2, Fp8Quantize.FORMAT_E4M3),
                    Fp8Quantize.MODE_PER_GROUP, wideGroupSize, Fp8Quantize.FORMAT_E4M3)),
                    "per-group fp8_quantize: the 64-bit group size " + wideGroupSize);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Checks
    // ------------------------------------------------------------------------------------------------------------

    /** fp8_quantize in mode 0 or 1 against the reference, then its dequantization. */
    private static void checkPerToken(String context, Fp8Ref format, int mode, INDArray input) {
        float[] values = floats(input);
        int rows = (int) input.size(0);
        int cols = (int) input.size(1);

        INDArray[] out = Nd4j.exec(new Fp8Quantize(input, mode, 128, format.fp8Format));
        assertEquals(DataType.INT8, out[0].dataType(), context + ": codes are INT8");
        assertEquals(DataType.FLOAT, out[1].dataType(), context + ": scales are FLOAT32");
        assertArrayEquals(new long[]{rows, cols}, out[0].shape(), context + ": codes shape");
        assertEquals(rows, out[1].length(), context + ": one scale per row");

        int[] expectedCodes = new int[rows * cols];
        float[] expectedScales = new float[rows];
        for (int r = 0; r < rows; r++) {
            expectedScales[r] = format.scaleOf(values, r * cols, (r + 1) * cols);
            for (int c = 0; c < cols; c++) {
                expectedCodes[r * cols + c] = format.encode(values[r * cols + c] / expectedScales[r]);
            }
        }
        assertFloatsIdentical(context + " scales", expectedScales, floats(out[1]));
        assertCodesEqual(context, expectedCodes, bytes(out[0]), values, cols);

        INDArray dequantized = Nd4j.exec(dequantOp(out[0], out[1], Fp8Dequantize.OUTPUT_FLOAT32, format))[0];
        float[] expectedValues = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                expectedValues[r * cols + c] = format.dequantize(expectedCodes[r * cols + c], expectedScales[r]);
            }
        }
        assertFloatsIdentical(context + " dequantized", expectedValues, floats(dequantized));
    }

    /** fp8_quantize in mode 2 against the reference. */
    private static void checkPerGroup(String context, Fp8Ref format, INDArray input, int groupSize) {
        float[] values = floats(input);
        int rows = (int) input.size(0);
        int cols = (int) input.size(1);
        int groups = (cols + groupSize - 1) / groupSize;

        INDArray[] out = Nd4j.exec(new Fp8Quantize(input, Fp8Quantize.MODE_PER_GROUP, groupSize, format.fp8Format));
        assertEquals(DataType.INT8, out[0].dataType(), context + ": codes are INT8");
        assertEquals(DataType.FLOAT, out[1].dataType(), context + ": scales are FLOAT32");
        assertArrayEquals(new long[]{rows, cols}, out[0].shape(), context + ": codes shape");
        assertArrayEquals(new long[]{rows, groups}, out[1].shape(), context + ": one scale per row and group");

        int[] expectedCodes = new int[rows * cols];
        float[] expectedScales = new float[rows * groups];
        for (int r = 0; r < rows; r++) {
            for (int g = 0; g < groups; g++) {
                int from = r * cols + g * groupSize;
                int to = r * cols + Math.min((g + 1) * groupSize, cols);
                float scale = format.scaleOf(values, from, to);
                expectedScales[r * groups + g] = scale;
                for (int i = from; i < to; i++) {
                    expectedCodes[i] = format.encode(values[i] / scale);
                }
            }
        }
        assertFloatsIdentical(context + " scales", expectedScales, floats(out[1]));
        assertCodesEqual(context, expectedCodes, bytes(out[0]), values, cols);
    }

    /** kv_cache_quantize (separate scales and row-inline) and kv_cache_dequantize against the reference. */
    private static void checkKvCache(String context, Fp8Ref format, INDArray input) {
        float[] values = floats(input);
        int cols = (int) input.size(input.rank() - 1);
        int rows = values.length / cols;

        int[] expectedCodes = new int[values.length];
        float[] expectedScales = new float[rows];
        float[] expectedValues = new float[values.length];
        for (int r = 0; r < rows; r++) {
            expectedScales[r] = format.scaleOf(values, r * cols, (r + 1) * cols);
            for (int c = 0; c < cols; c++) {
                int index = r * cols + c;
                expectedCodes[index] = format.encode(values[index] / expectedScales[r]);
                expectedValues[index] = format.dequantize(expectedCodes[index], expectedScales[r]);
            }
        }

        INDArray[] out = Nd4j.exec(new KVCacheQuantize(input, format.kvFormat));
        assertEquals(DataType.INT8, out[0].dataType(), context + ": codes are INT8");
        assertArrayEquals(input.shape(), out[0].shape(), context + ": codes have the input's shape");
        assertEquals(rows, out[1].length(), context + ": one scale per row");
        assertFloatsIdentical(context + " scales", expectedScales, floats(out[1]));
        assertCodesEqual(context, expectedCodes, bytes(out[0]), values, cols);

        INDArray dequantized = Nd4j.exec(new KVCacheDequantize(out[0], out[1], format.kvFormat))[0];
        assertEquals(DataType.FLOAT, dequantized.dataType(), context + ": dequantized values are FLOAT32");
        assertArrayEquals(input.shape(), dequantized.shape(), context + ": dequantized shape");
        assertFloatsIdentical(context + " dequantized", expectedValues, floats(dequantized));

        // Row-inline: [..., cols + 4] rows of cols codes followed by the row's FLOAT32 scale, little-endian.
        INDArray inline = Nd4j.exec(new KVCacheQuantize(input, format.kvFormat, true))[0];
        long[] inlineShape = input.shape().clone();
        inlineShape[inlineShape.length - 1] = cols + 4;
        assertArrayEquals(inlineShape, inline.shape(), context + ": row-inline shape");
        int[] inlineBytes = bytes(inline);
        for (int r = 0; r < rows; r++) {
            int base = r * (cols + 4);
            assertCodesEqual(context + " row-inline row " + r, Arrays.copyOfRange(expectedCodes, r * cols, (r + 1) * cols),
                    Arrays.copyOfRange(inlineBytes, base, base + cols), Arrays.copyOfRange(values, r * cols, (r + 1) * cols),
                    cols);
            int scaleBits = inlineBytes[base + cols] | inlineBytes[base + cols + 1] << 8
                    | inlineBytes[base + cols + 2] << 16 | inlineBytes[base + cols + 3] << 24;
            // As assertFloatsIdentical: every NaN equals every other (the CUDA division returns the canonical NaN).
            if (Float.isNaN(expectedScales[r])) {
                assertTrue(Float.isNaN(Float.intBitsToFloat(scaleBits)), context + ": row-inline scale of row " + r
                        + " is NaN, got 0x" + Integer.toHexString(scaleBits));
            } else {
                assertEquals(Float.floatToRawIntBits(expectedScales[r]), scaleBits,
                        context + ": row-inline scale of row " + r);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Data and helpers
    // ------------------------------------------------------------------------------------------------------------

    /** fp8_dequantize of codes in {@code format}, through the typed format argument of the op. */
    private static Fp8Dequantize dequantOp(INDArray quantized, INDArray scales, int outputType, Fp8Ref format) {
        return new Fp8Dequantize(quantized, scales, outputType, format.fp8Format);
    }

    /**
     * The op with its integer arguments replaced by raw 64-bit values: the typed constructors carry ints only, and the
     * native ops read every integer argument as a 64-bit value.
     */
    private static <T extends DynamicCustomOp> T withIntegerArguments(T op, long... arguments) {
        op.clearIArguments();
        op.addIArgument(arguments);
        return op;
    }

    /**
     * Rows of every magnitude (zero, small, around and far above the FP8 maxima). A row's values are Gaussian,
     * clipped to +-magnitude, and its first element is +magnitude or -magnitude: the row's absolute maximum is exactly
     * that magnitude, and clipped values equal it. Columns 1 and 2 hold a negative and a positive zero; columns 3 and 4
     * hold values that land in the subnormal range of E4M3 (x / scale near 4e-3) and of E5M2 (x / scale near 3e-5)
     * once the row is scaled. HALF rows stay inside HALF's range.
     */
    private static float[][] generateRows(Random random, int rows, int cols, DataType type) {
        float limit = type == DataType.HALF ? 60000.0f : 1.0e30f;
        float[] magnitudes = {0.0f, 1.0e-3f, 0.37f, 1.0f, 3.5f, 100.0f, 448.0f, 5000.0f, 57344.0f, 1.0e6f};
        float[][] data = new float[rows][cols];
        for (int r = 0; r < rows; r++) {
            float magnitude = Math.min(magnitudes[r % magnitudes.length], limit);
            for (int c = 0; c < cols; c++) {
                double gaussian = random.nextGaussian() * magnitude / 2.0;
                data[r][c] = (float) Math.max(-magnitude, Math.min(magnitude, gaussian));
            }
            if (magnitude > 0.0f) {
                data[r][0] = (r & 1) == 0 ? magnitude : -magnitude;
                if (cols > 4) {
                    data[r][3] = magnitude * 1.0e-5f;
                    data[r][4] = -magnitude * 6.0e-10f;
                }
            }
            if (cols > 2) {
                data[r][1] = -0.0f;
                data[r][2] = 0.0f;
            }
        }
        return data;
    }

    /**
     * Rows of 64: the format maximum (so the row's scale is exactly 1), then 63 of the values below, padded with zeros:
     * every representable value, the midpoint of every pair of neighbours, the floats next to each midpoint, and the
     * negative of each.
     */
    private static float[][] unitScaleRows(Fp8Ref format) {
        List<Float> payload = new ArrayList<>();
        for (int code = 0; code <= format.maxCode; code++) {
            payload.add((float) format.value(code));
            if (code < format.maxCode) {
                float midpoint = (float) ((format.value(code) + format.value(code + 1)) / 2.0);
                payload.add(midpoint);
                payload.add(Math.nextUp(midpoint));
                payload.add(Math.nextDown(midpoint));
            }
        }
        int positives = payload.size();
        for (int i = 0; i < positives; i++) {
            payload.add(-payload.get(i));
        }
        int rowCount = (payload.size() + 62) / 63;
        float[][] rows = new float[rowCount][64];
        for (int r = 0; r < rowCount; r++) {
            rows[r][0] = format.max;
            for (int c = 0; c < 63; c++) {
                int index = r * 63 + c;
                rows[r][c + 1] = index < payload.size() ? payload.get(index) : 0.0f;
            }
        }
        return rows;
    }

    /** A FLOAT matrix of the rows, cast to the dtype under test. */
    private static INDArray matrix(float[][] rows, DataType type) {
        INDArray array = Nd4j.createFromArray(rows);
        return type == DataType.FLOAT ? array : array.castTo(type);
    }

    private static long seed(Fp8Ref format, DataType type, int rows, int cols) {
        return 31L * rows + cols + 7919L * type.ordinal() + 104729L * format.fp8Format;
    }

    private static String describe(Nd4jBackend backend, Fp8Ref format, DataType type, String what, long[] shape) {
        return backend.getClass().getSimpleName() + " " + format + " " + type + " " + what + " " + Arrays.toString(shape);
    }

    /** Row-major logical FLOAT values, whatever the array's dtype, order, strides or offset. */
    private static float[] floats(INDArray array) {
        return array.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }

    /** Row-major logical bytes of an INT8 array, as unsigned values 0..255. */
    private static int[] bytes(INDArray array) {
        int[] values = array.castTo(DataType.INT).dup('c').data().asInt();
        for (int i = 0; i < values.length; i++) {
            values[i] &= 0xFF;
        }
        return values;
    }

    private static void assertCodesEqual(String context, int[] expected, int[] actual, float[] inputs, int cols) {
        assertEquals(expected.length, actual.length, context + ": number of codes");
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] != actual[i]) {
                fail(String.format("%s: row %d column %d (input %s): expected code 0x%02X, got 0x%02X", context,
                        i / cols, i % cols, inputs[i], expected[i], actual[i]));
            }
        }
    }

    /** Bit for bit, except that every NaN equals every other. */
    private static void assertFloatsIdentical(String context, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, context + ": number of values");
        for (int i = 0; i < expected.length; i++) {
            boolean same = Float.isNaN(expected[i]) ? Float.isNaN(actual[i])
                    : Float.floatToRawIntBits(expected[i]) == Float.floatToRawIntBits(actual[i]);
            if (!same) {
                fail(String.format("%s: element %d expected %s (0x%08X), got %s (0x%08X)", context, i, expected[i],
                        Float.floatToRawIntBits(expected[i]), actual[i], Float.floatToRawIntBits(actual[i])));
            }
        }
    }

    /** The 256 codes laid out 32 per row, each decoded in {@code format} and scaled by its row's scale. */
    private static float[] decodeAllCodes(Fp8Ref format, float[] scales) {
        float[] decoded = new float[256];
        for (int code = 0; code < 256; code++) {
            decoded[code] = format.dequantize(code, scales[code / 32]);
        }
        return decoded;
    }

    /** Whether two equally long arrays differ at any element (every NaN equals every other, as in assertFloatsIdentical). */
    private static boolean anyElementDiffers(float[] first, float[] second) {
        assertEquals(first.length, second.length, "number of values");
        for (int i = 0; i < first.length; i++) {
            boolean same = Float.isNaN(first[i]) ? Float.isNaN(second[i])
                    : Float.floatToRawIntBits(first[i]) == Float.floatToRawIntBits(second[i]);
            if (!same) {
                return true;
            }
        }
        return false;
    }

    /**
     * One FP8 format by its field widths: the independent reference of the native codes. Its encoder picks the
     * nearest finite value of the decoded table (ties to the even code) and saturates beyond the maximum.
     */
    static final class Fp8Ref {
        final String name;
        /** fp8_quantize's fp8Format argument (0 = E4M3, 1 = E5M2). */
        final int fp8Format;
        /** kv_cache_quantize's quantFormat argument (1 = FP8_E4M3, 2 = FP8_E5M2). */
        final int kvFormat;
        final boolean hasInfinity;
        final int exponentBits;
        final int mantissaBits;
        final int bias;
        final float max;
        /** The code of the largest finite value. */
        final int maxCode;
        private final double[] positive = new double[128];

        Fp8Ref(String name, int fp8Format, int kvFormat, boolean hasInfinity, int exponentBits, int mantissaBits,
               int bias, float max, int maxCode) {
            this.name = name;
            this.fp8Format = fp8Format;
            this.kvFormat = kvFormat;
            this.hasInfinity = hasInfinity;
            this.exponentBits = exponentBits;
            this.mantissaBits = mantissaBits;
            this.bias = bias;
            this.max = max;
            this.maxCode = maxCode;
            for (int code = 0; code < 128; code++) {
                positive[code] = decodePositive(code);
            }
        }

        private double decodePositive(int code) {
            int exponent = code >> mantissaBits;
            int mantissa = code & ((1 << mantissaBits) - 1);
            int topExponent = (1 << exponentBits) - 1;
            if (exponent == topExponent) {
                if (hasInfinity) {
                    return mantissa == 0 ? Double.POSITIVE_INFINITY : Double.NaN;
                }
                if (mantissa == (1 << mantissaBits) - 1) {
                    return Double.NaN;
                }
            }
            int significand = exponent == 0 ? mantissa : (1 << mantissaBits) | mantissa;
            return Math.scalb((double) significand, (exponent == 0 ? 1 : exponent) - bias - mantissaBits);
        }

        /** The exact value of a code (NaN for NaN codes, an infinity for E5M2's). */
        double value(int code) {
            double magnitude = positive[code & 0x7F];
            return (code & 0x80) != 0 ? -magnitude : magnitude;
        }

        /** The code of a float: round to nearest even, saturating to the largest finite value; NaN is 0x7F. */
        int encode(float value) {
            if (Float.isNaN(value)) {
                return 0x7F;
            }
            int sign = Float.floatToRawIntBits(value) >>> 31;
            double magnitude = Math.abs((double) value);
            int code = maxCode;
            if (magnitude <= max) {
                code = 0;
                double bestDistance = magnitude;
                for (int candidate = 1; candidate <= maxCode; candidate++) {
                    double distance = Math.abs(magnitude - positive[candidate]);
                    if (distance < bestDistance || (distance == bestDistance && (candidate & 1) == 0)) {
                        code = candidate;
                        bestDistance = distance;
                    }
                }
            }
            return (sign << 7) | code;
        }

        /**
         * absolute maximum / FP8 maximum in FLOAT32, or 1 for an all-zero range. The absolute maximum is NaN-first
         * (ADR-0182, user ruling 2026-11-26): the first NaN of the range wins, otherwise the strictly larger magnitude.
         */
        float scaleOf(float[] values, int from, int to) {
            float absoluteMaximum = 0.0f;
            for (int i = from; i < to; i++) {
                float magnitude = Math.abs(values[i]);
                if (Float.isNaN(magnitude)) {
                    absoluteMaximum = magnitude;
                    break;
                }
                if (magnitude > absoluteMaximum) {
                    absoluteMaximum = magnitude;
                }
            }
            float scale = absoluteMaximum / max;
            return scale == 0.0f ? 1.0f : scale;
        }

        /** decode(code) * scale in FLOAT32. */
        float dequantize(int code, float scale) {
            return (float) value(code) * scale;
        }

        @Override
        public String toString() {
            return name;
        }
    }
}
