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

package org.nd4j.ggml.quantization;

import org.nd4j.ggml.format.GGMLDataType;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Dequantizer for TQ1_0 (1.6875-bit ternary quantization).
 *
 * Block layout: qs[48], qh[4], fp16 d[2], 54 bytes for 256 values.
 * The first 32 qs bytes supply five 32-value planes, the next 16 supply
 * five 16-value planes, and qh supplies four four-value planes.
 * Trit extraction follows ggml-quants.c dequantize_row_tq1_0's uint8
 * multiplication by powers of three, followed by the high product byte.
 */
public class TQ1_0Dequantizer implements Dequantizer {

    private static final int QK_K = 256;
    private static final int BYTES_PER_BLOCK = 54;
    private static final int[] POW3 = {1, 3, 9, 27, 81};

    @Override
    public GGMLDataType getQuantType() {
        return GGMLDataType.GGML_TYPE_TQ1_0;
    }

    @Override
    public int getBlockSize() {
        return QK_K;
    }

    @Override
    public int getBytesPerBlock() {
        return BYTES_PER_BLOCK;
    }

    @Override
    public float[] dequantize(byte[] quantizedData, long numElements) {
        if (numElements < 0 || numElements > Integer.MAX_VALUE)
            throw new IllegalArgumentException("Invalid element count: " + numElements);
        int count = (int) numElements;
        int blocks = (int) ((numElements + QK_K - 1) / QK_K);
        if ((long) blocks * BYTES_PER_BLOCK > quantizedData.length)
            throw new IllegalArgumentException("Truncated TQ1_0 block buffer");
        float[] result = new float[count];
        ByteBuffer buffer = ByteBuffer.wrap(quantizedData).order(ByteOrder.LITTLE_ENDIAN);
        for (int block = 0; block < blocks; ++block) {
            int base = block * BYTES_PER_BLOCK;
            float d = fp16ToFloat(buffer.getShort(base + 52));
            for (int e = 0; e < QK_K && block * QK_K + e < count; ++e) {
                int plane = e < 160 ? e / 32 : (e < 240 ? (e - 160) / 16 : (e - 240) / 4);
                int at = e < 160 ? e % 32 : (e < 240 ? 32 + (e - 160) % 16 : 48 + (e - 240) % 4);
                int q = ((quantizedData[base + at] & 255) * POW3[plane]) & 255;
                result[block * QK_K + e] = (((q * 3) >>> 8) - 1) * d;
            }
        }
        return result;
    }

    @Override
    public QuantizationInfo extractQuantizationInfo(byte[] quantizedData, long[] shape) {
        long numElements = calculateNumElements(shape);
        int numBlocks = (int) ((numElements + QK_K - 1) / QK_K);
        return QuantizationInfo.builder()
                .quantType(GGMLDataType.GGML_TYPE_TQ1_0)
                .blockSize(QK_K)
                .numBlocks(numBlocks)
                .originalShape(shape)
                .build();
    }

    private static long calculateNumElements(long[] shape) {
        long total = 1;
        for (long dim : shape) total *= dim;
        return total;
    }

    private static float fp16ToFloat(short fp16) {
        int sign = (fp16 >> 15) & 0x1;
        int exponent = (fp16 >> 10) & 0x1F;
        int mantissa = fp16 & 0x3FF;
        if (exponent == 0) {
            if (mantissa == 0) return sign == 0 ? 0.0f : -0.0f;
            float value = mantissa / 1024.0f * (float) Math.pow(2, -14);
            return sign == 0 ? value : -value;
        } else if (exponent == 31) {
            return mantissa == 0 ? (sign == 0 ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY) : Float.NaN;
        }
        float value = (1.0f + mantissa / 1024.0f) * (float) Math.pow(2, exponent - 15);
        return sign == 0 ? value : -value;
    }
}
