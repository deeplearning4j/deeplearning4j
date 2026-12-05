/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.ggml.quantization;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.ggml.quantization.IQ3_SDequantizer;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.quantization.GGMLQuantType;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import java.util.Arrays;
import java.util.stream.IntStream;
import java.util.stream.Stream;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Exact packed-block known answers, independent of the native decode implementation. */
public class GgmlBlockDecodeTest extends BaseNd4jTestWithBackends {
    private static final int[] BYTES = {18, 20, 22, 24, 34, 36, 84, 110, 144, 176, 210, 292,
            66, 74, 98, 50, 18, 110, 82, 136, 56, 54, 66};
    private static final String[] FORMATS = {"q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1",
            "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "q8_K", "iq2_xxs", "iq2_xs", "iq3_xxs",
            "iq1_s", "iq4_nl", "iq3_s", "iq2_s", "iq4_xs", "iq1_m", "tq1_0", "tq2_0"};

    @Override public char ordering() { return 'c'; }

    static Stream<Arguments> formatCases() {
        return configs().flatMap(configuration -> IntStream.range(0, FORMATS.length).boxed().flatMap(format ->
                Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE)
                        .map(type -> Arguments.of(configuration.get()[0], format, FORMATS[format], type))));
    }

    private static int elements(int format) { return format <= 5 || format == 16 ? 32 : 256; }
    private static void halfOne(byte[] block, int offset) { block[offset] = 0; block[offset + 1] = 0x3c; }
    private static void fill(byte[] block, int from, int to, int value) {
        Arrays.fill(block, from, to, (byte) value);
    }

    // Layout and known answers are derived from ggml-org/ggml src/ggml-quants.c,
    // dequantize_row_<FORMATS[format]> and src/ggml-common.h block_<format>.
    // Q8_1's s field is a dot-product correction, not an additive decode bias.
    private static byte[] block(int format) {
        byte[] b = new byte[BYTES[format]];
        if (format <= 5 || (format >= 8 && format <= 9) || (format >= 12 && format <= 19)) halfOne(b, 0);
        switch (format) {
            case 0: fill(b, 2, 18, 0x99); break;
            case 1: fill(b, 4, 20, 0x11); break;
            case 2: fill(b, 2, 6, 0xff); fill(b, 6, 22, 0x11); break;
            case 3: fill(b, 8, 24, 0x11); break;
            case 4: fill(b, 2, 34, 1); break;
            case 5: halfOne(b, 2); fill(b, 4, 36, 1); break;
            case 6: fill(b, 0, 16, 1); fill(b, 16, 80, 0x55); halfOne(b, 80); break;
            case 7:
                fill(b, 0, 32, 0xff); fill(b, 32, 96, 0x55);
                fill(b, 96, 104, 0x11); fill(b, 104, 108, 0xaa); halfOne(b, 108); break;
            case 8: case 9:
                fill(b, 4, 8, 1); fill(b, 12, 16, 1);
                fill(b, format == 8 ? 16 : 48, b.length, 0x11); break;
            case 10:
                fill(b, 0, 128, 0x11); fill(b, 128, 192, 0xaa);
                fill(b, 192, 208, 1); halfOne(b, 208); break;
            case 11: b[2] = (byte) 0x80; b[3] = 0x3f; fill(b, 4, 260, 1); break;
            case 20: b[53] = (byte) 0xc0; b[55] = 0x30; break;
            case 21: halfOne(b, 52); break;
            case 22: halfOne(b, 64); break;
            default: break; // IQ fixtures use codebook entry zero, all signs positive.
        }
        return b;
    }

    private static float answer(int format) {
        switch (format) {
            case 15: case 20: return -0.875f; // iq1s_grid[0] = {-1,...}; delta = +1/8.
            case 16: return -127f;            // kvalues_iq4nl[0].
            case 19: return 4064f;            // scale -32 times kvalues_iq4nl[0].
            case 21: case 22: return -1f;
            default: return 1f;
        }
    }

    @ParameterizedTest(name = "{0}: {2} -> {3}")
    @MethodSource("formatCases")
    void packedBlockKnownAnswer(Nd4jBackend backend, int format, String name, DataType type) {
        try (INDArray raw = Nd4j.createFromArray(block(format));
             INDArray actual = Nd4j.exec(new GGMLDequantize(raw, format, type, new long[]{elements(format)}))[0]) {
            assertEquals(type, actual.dataType());
            for (float value : actual.toFloatVector())
                assertEquals(Float.floatToRawIntBits(answer(format)), Float.floatToRawIntBits(value), name);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void iq3sExactFinalBlockAndJavaParity(Nd4jBackend backend) {
        byte[] packed = block(17); // exactly 110 bytes: no following allocation bytes are meaningful.
        fill(packed, 2, 74, 0xff); // every index = 511; grid word = 0x0f0f0101.
        fill(packed, 74, 106, 0xa5);
        fill(packed, 106, 110, 0xf0);
        float[] javaValues = new IQ3_SDequantizer().dequantize(packed, 256);
        float[] grid = {1, 1, 15, 15};
        try (INDArray raw = Nd4j.createFromArray(packed);
             INDArray actual = Nd4j.exec(new GGMLDequantize(raw, 17, new long[]{256}))[0]) {
            float[] nativeValues = actual.toFloatVector();
            for (int e = 0; e < 256; ++e) {
                float expected = (e / 32 % 2 == 0 ? 1 : 31) * grid[e % 4]
                        * ((0xa5 & (1 << (e % 8))) != 0 ? -1 : 1);
                assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(javaValues[e]), "Java " + e);
                assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(nativeValues[e]), "native " + e);
            }
        }
        assertThrows(IllegalArgumentException.class,
                () -> new IQ3_SDequantizer().dequantize(Arrays.copyOf(packed, 109), 256));
        byte[] twoBlocks = new byte[220];
        System.arraycopy(packed, 0, twoBlocks, 0, 110);
        System.arraycopy(block(17), 0, twoBlocks, 110, 110);
        float[] both = new IQ3_SDequantizer().dequantize(twoBlocks, 512);
        for (int e = 0; e < 256; ++e) {
            assertEquals(Float.floatToRawIntBits(javaValues[e]), Float.floatToRawIntBits(both[e]));
            assertEquals(Float.floatToRawIntBits(1f), Float.floatToRawIntBits(both[256 + e]));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void formatGeometryAndAllIq3sCodebookEntries(Nd4jBackend backend) {
        int mapped = 0;
        for (GGMLDataType type : GGMLDataType.values()) {
            int format = type.toGgmlQuantType();
            if (format >= 0) {
                assertEquals(elements(format), type.getBlockSize(), type.name());
                assertEquals(BYTES[format], type.calculateStorageBytes(elements(format)), type.name());
                assertEquals(2L * BYTES[format], type.calculateStorageBytes(elements(format) + 1), type.name());
                ++mapped;
            }
        }
        assertEquals(23, mapped);
        for (GGMLQuantType type : GGMLQuantType.values()) {
            GGMLDataType storage = type.toGGMLDataType();
            assertEquals(storage.getBytesPerElement() * 8.0, type.getBitsPerWeight());
            assertEquals(storage.calculateStorageBytes(257), type.estimateBytes(257));
        }
        assertThrows(IllegalArgumentException.class, () -> GGMLDataType.GGML_TYPE_Q2_K.calculateStorageBytes(-1));
        assertThrows(ArithmeticException.class, () -> GGMLDataType.GGML_TYPE_Q8_K.calculateStorageBytes(Long.MAX_VALUE));
        assertEquals((1L << 31) * 110, new IQ3_SDequantizer().calculateStorageBytes((1L << 31) * 256));
        byte[] packed = new byte[512 * 110];
        for (int index = 0; index < 512; ++index) {
            int base = index * 110;
            halfOne(packed, base);
            fill(packed, base + 2, base + 66, index & 255);
            fill(packed, base + 66, base + 74, index < 256 ? 0 : 255);
            fill(packed, base + 74, base + 106, index & 255);
            fill(packed, base + 106, base + 110, 0x51);
        }
        float[] javaValues = new IQ3_SDequantizer().dequantize(packed, 512L * 256);
        try (INDArray raw = Nd4j.createFromArray(packed);
             INDArray actual = Nd4j.exec(new GGMLDequantize(raw, 17, new long[]{512, 256}))[0]) {
            float[] nativeValues = actual.toFloatVector();
            for (int e = 0; e < nativeValues.length; ++e)
                assertEquals(Float.floatToRawIntBits(javaValues[e]), Float.floatToRawIntBits(nativeValues[e]),
                        "IQ3_S index=" + e / 256 + " element=" + e % 256);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void invalidFormatAndTruncatedBufferFail(Nd4jBackend backend) {
        try (INDArray raw = Nd4j.createFromArray(new byte[109])) {
            assertThrows(Exception.class, () -> Nd4j.exec(new GGMLDequantize(raw, 17, new long[]{256})));
            assertThrows(Exception.class, () -> Nd4j.exec(new GGMLDequantize(raw, 12345, new long[]{256})));
        }
    }
}
