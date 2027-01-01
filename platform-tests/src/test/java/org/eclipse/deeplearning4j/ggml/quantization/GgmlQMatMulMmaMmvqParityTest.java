/*
 * ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.ggml.quantization;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Parity tests for the unified 16-column INT8 Tensor Core MMA MMVQ path (Basalt PR #5289 +
 * PR #5281 sm_89 5120-wide IQ1_S/IQ2_XXS low-register launch bounds + PR #3658 __fdiv_rn scale)
 * across all 23 GGML/IQ/TQ quantization formats and M in [2..16].
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
class GgmlQMatMulMmaMmvqParityTest {

    private static final int[] BYTES = {18, 20, 22, 24, 34, 36, 84, 110, 144, 176, 210, 292,
            66, 74, 98, 50, 18, 110, 82, 136, 56, 54, 66};
    private static final String[] FORMATS = {"q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1",
            "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "q8_K", "iq2_xxs", "iq2_xs", "iq3_xxs",
            "iq1_s", "iq4_nl", "iq3_s", "iq2_s", "iq4_xs", "iq1_m", "tq1_0", "tq2_0"};

    private static int elements(int format) {
        return format <= 5 || format == 16 ? 32 : 256;
    }

    static Stream<Arguments> all23FormatCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int format = 0; format < FORMATS.length; format++) {
            cases.add(Arguments.of(Named.of(FORMATS[format], format)));
        }
        return cases.stream();
    }

    @ParameterizedTest
    @MethodSource("all23FormatCases")
    void all23FormatsMatchDequantReferenceAcrossM2ToM16(int format) {
        // N=133 crosses the 128-row CTA boundary (MT=2, 4 warps x 32 rows) plus 5 tail rows;
        // M in {2, 7, 8, 9, 16} exercises both NT=1 (M<=8) and NT=2 (9<=M<=16) with partial tails.
        final int n = 133;
        final int k = 512;
        final int[] mValues = {2, 7, 8, 9, 16};
        Random rng = new Random(0x528900L + format);
        byte[] packed = randomBlocks(format, n * k / elements(format), rng);

        try (INDArray packedArr = Nd4j.createFromArray(packed);
             INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, format, DataType.FLOAT, new long[]{n, k}))[0];
             INDArray weightsT = weights.transpose().dup('c')) {
            for (int m : mValues) {
                float[] actData = new float[m * k];
                for (int i = 0; i < actData.length; i++) {
                    actData[i] = (float) (rng.nextGaussian() * 0.25);
                }
                try (INDArray act = Nd4j.create(actData, new long[]{m, k}, DataType.FLOAT);
                     INDArray ref = act.mmul(weightsT);
                     INDArray actual = GgmlQMatMul.exec(act, packedArr, format, n, k, GgmlQMatMul.OUTPUT_FLOAT32)) {
                    assertArrayEquals(new long[]{m, n}, actual.shape(),
                            FORMATS[format] + " M=" + m + " shape mismatch");
                    assertEquals(DataType.FLOAT, actual.dataType(),
                            FORMATS[format] + " M=" + m + " dtype mismatch");
                    float[] expected = ref.data().asFloat();
                    float[] got = actual.data().asFloat();
                    double maxAbs = 0.0;
                    for (int i = 0; i < expected.length; i++) {
                        assertTrue(Float.isFinite(got[i]),
                                FORMATS[format] + " M=" + m + " non-finite at " + i);
                        double diff = Math.abs(expected[i] - got[i]);
                        double tol = 1e-3 + 1e-3 * Math.abs(expected[i]);
                        assertTrue(diff <= tol,
                                FORMATS[format] + " M=" + m + " idx=" + i
                                        + " expected=" + expected[i] + " got=" + got[i]
                                        + " diff=" + diff + " tol=" + tol);
                        if (diff > maxAbs) maxAbs = diff;
                    }
                    assertTrue(maxAbs <= 1e-2, FORMATS[format] + " M=" + m + " maxAbs=" + maxAbs);
                }
            }
        }
    }

    @Test
    void halfAndBfloat16ActAndOutParityAtM16() {
        final int[] formats = {0, 4, 6, 7, 8, 10, 12, 15, 19, 20, 21};
        final int m = 16;
        final int n = 67;
        final int k = 256;
        Random rng = new Random(0x5289BF16L);

        for (int format : formats) {
            byte[] packed = randomBlocks(format, n * k / elements(format), rng);
            float[] actData = new float[m * k];
            for (int i = 0; i < actData.length; i++) {
                // Exact multiples of 0.125 so FLOAT, HALF, and BFLOAT16 represent identical inputs.
                actData[i] = (rng.nextInt(17) - 8) * 0.125f;
            }
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray actF32 = Nd4j.create(actData, new long[]{m, k}, DataType.FLOAT);
                 INDArray actF16 = actF32.castTo(DataType.HALF);
                 INDArray actBf16 = actF32.castTo(DataType.BFLOAT16);
                 INDArray refF32 = GgmlQMatMul.exec(actF32, packedArr, format, n, k, GgmlQMatMul.OUTPUT_FLOAT32);
                 INDArray outF16 = GgmlQMatMul.exec(actF16, packedArr, format, n, k, GgmlQMatMul.OUTPUT_FLOAT16);
                 INDArray outBf16 = GgmlQMatMul.exec(actBf16, packedArr, format, n, k, GgmlQMatMul.OUTPUT_BFLOAT16)) {
                assertEquals(DataType.HALF, outF16.dataType());
                assertEquals(DataType.BFLOAT16, outBf16.dataType());
                float[] refF16 = refF32.castTo(DataType.HALF).castTo(DataType.FLOAT).data().asFloat();
                float[] gotF16 = outF16.castTo(DataType.FLOAT).data().asFloat();
                float[] refBf16 = refF32.castTo(DataType.BFLOAT16).castTo(DataType.FLOAT).data().asFloat();
                float[] gotBf16 = outBf16.castTo(DataType.FLOAT).data().asFloat();
                for (int i = 0; i < refF16.length; i++) {
                    assertEquals(refF16[i], gotF16[i], 1e-4f, FORMATS[format] + " F16 mismatch at " + i);
                    assertEquals(refBf16[i], gotBf16[i], 1e-3f, FORMATS[format] + " BF16 mismatch at " + i);
                }
            }
        }
    }

    @Test
    void wideK5120Iq1sAndIq2xxsLowRegTileParity() {
        // Exercises Basalt PR #5281 sm_89 K>=5120 IQ1_S (15) and IQ2_XXS (12) MT=1 spill-free tile.
        final int[] formats = {12, 15};
        final int m = 12;
        final int n = 73;
        final int k = 5120;
        Random rng = new Random(0x52815120L);

        for (int format : formats) {
            byte[] packed = randomBlocks(format, n * k / elements(format), rng);
            float[] actData = new float[m * k];
            for (int i = 0; i < actData.length; i++) {
                actData[i] = (float) (rng.nextGaussian() * 0.125);
            }
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray act = Nd4j.create(actData, new long[]{m, k}, DataType.FLOAT);
                 INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, format, DataType.FLOAT, new long[]{n, k}))[0];
                 INDArray ref = act.mmul(weights.transpose());
                 INDArray actual = GgmlQMatMul.exec(act, packedArr, format, n, k, GgmlQMatMul.OUTPUT_FLOAT32)) {
                assertArrayEquals(new long[]{m, n}, actual.shape());
                float[] expected = ref.data().asFloat();
                float[] got = actual.data().asFloat();
                for (int i = 0; i < expected.length; i++) {
                    assertTrue(Float.isFinite(got[i]), FORMATS[format] + " K=5120 non-finite at " + i);
                    double diff = Math.abs(expected[i] - got[i]);
                    double tol = 2e-3 + 1e-3 * Math.abs(expected[i]);
                    assertTrue(diff <= tol,
                            FORMATS[format] + " K=5120 idx=" + i
                                    + " expected=" + expected[i] + " got=" + got[i]
                                    + " diff=" + diff + " tol=" + tol);
                }
            }
        }
    }

    private static byte[] randomBlocks(int format, int numBlocks, Random rng) {
        int size = BYTES[format];
        byte[] packed = new byte[size * numBlocks];
        rng.nextBytes(packed);
        for (int block = 0; block < numBlocks; block++) {
            finiteScales(packed, block * size, format, rng);
        }
        return packed;
    }

    private static void finiteScales(byte[] buf, int base, int format, Random rng) {
        switch (format) {
            case 1: case 3: case 5: case 8: case 9:
                putHalf(buf, base, scale(rng));
                putHalf(buf, base + 2, scale(rng));
                break;
            case 6:
                putHalf(buf, base + 80, scale(rng));
                putHalf(buf, base + 82, scale(rng));
                break;
            case 7:
                putHalf(buf, base + 108, scale(rng));
                break;
            case 10:
                putHalf(buf, base + 208, scale(rng));
                break;
            case 11:
                putFloat(buf, base, scale(rng));
                break;
            case 20: {
                int bits = halfBits(scale(rng));
                for (int part = 0; part < 4; part++) {
                    int at = base + 49 + 2 * part;
                    buf[at] = (byte) ((buf[at] & 0x0F) | (((bits >> (4 * part)) & 0x0F) << 4));
                }
                break;
            }
            case 21:
                putHalf(buf, base + 52, scale(rng));
                break;
            case 22:
                putHalf(buf, base + 64, scale(rng));
                break;
            default:
                putHalf(buf, base, scale(rng));
                break;
        }
    }

    private static float scale(Random rng) {
        return 0.005f + rng.nextFloat() * 0.01f;
    }

    private static int halfBits(float value) {
        int bits = Float.floatToIntBits(value);
        int exponent = ((bits >>> 23) & 0xFF) - 127 + 15;
        return ((bits >>> 16) & 0x8000) | (exponent << 10) | ((bits >>> 13) & 0x3FF);
    }

    private static void putHalf(byte[] buf, int at, float value) {
        int bits = halfBits(value);
        buf[at] = (byte) bits;
        buf[at + 1] = (byte) (bits >>> 8);
    }

    private static void putFloat(byte[] buf, int at, float value) {
        int bits = Float.floatToIntBits(value);
        buf[at] = (byte) bits;
        buf[at + 1] = (byte) (bits >>> 8);
        buf[at + 2] = (byte) (bits >>> 16);
        buf[at + 3] = (byte) (bits >>> 24);
    }
}
