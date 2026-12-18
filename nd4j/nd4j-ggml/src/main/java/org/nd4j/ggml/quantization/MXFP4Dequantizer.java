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

/**
 * Dequantizer for GGML MXFP4 (OCP Microscaling FP4 E2M1 with E8M0 shared block exponent).
 *
 * <p>Block layout ({@code QK_MXFP4 = 32}, 17 bytes/block, matching {@code ggml-quants.c:dequantize_row_mxfp4}):
 * <ul>
 *   <li>{@code uint8_t e} (1 byte): E8M0 shared exponent</li>
 *   <li>{@code uint8_t qs[16]} (16 bytes): low nibble = elements {@code 0..15}, high nibble = elements {@code 16..31}</li>
 * </ul>
 */
public class MXFP4Dequantizer implements Dequantizer {

    private static final int QK_MXFP4 = 32;
    private static final int BYTES_PER_BLOCK = 17;

    /** Doubled OCP E2M1 codebook matching {@code kvalues_mxfp4} in {@code ggml-common.h}. */
    private static final byte[] KVALUES_MXFP4 = {
            0, 1, 2, 3, 4, 6, 8, 12,
            0, -1, -2, -3, -4, -6, -8, -12
    };

    @Override
    public GGMLDataType getQuantType() {
        return GGMLDataType.GGML_TYPE_MXFP4;
    }

    @Override
    public int getBlockSize() {
        return QK_MXFP4;
    }

    @Override
    public int getBytesPerBlock() {
        return BYTES_PER_BLOCK;
    }

    /** Matches {@code ggml_e8m0_to_fp32_half}: returns {@code 0.5 * 2^(e - 127)} for doubled E2M1 LUT. */
    static float e8m0ToFp32Half(int e) {
        int x = e & 0xFF;
        int bits = (x < 2) ? (0x00200000 << x) : ((x - 1) << 23);
        return Float.intBitsToFloat(bits);
    }

    @Override
    public float[] dequantize(byte[] quantizedData, long numElements) {
        if (numElements < 0 || numElements > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Invalid element count: " + numElements);
        }
        int count = (int) numElements;
        int blocks = (int) ((numElements + QK_MXFP4 - 1) / QK_MXFP4);
        if ((long) blocks * BYTES_PER_BLOCK > quantizedData.length) {
            throw new IllegalArgumentException("Truncated MXFP4 block buffer");
        }
        float[] result = new float[count];
        for (int block = 0; block < blocks; block++) {
            int base = block * BYTES_PER_BLOCK;
            float d = e8m0ToFp32Half(quantizedData[base] & 0xFF);
            int outBase = block * QK_MXFP4;
            for (int j = 0; j < 16; j++) {
                int packed = quantizedData[base + 1 + j] & 0xFF;
                int lo = packed & 0x0F;
                int hi = (packed >>> 4) & 0x0F;
                int idxLo = outBase + j;
                if (idxLo < count) {
                    result[idxLo] = KVALUES_MXFP4[lo] * d;
                }
                int idxHi = outBase + j + 16;
                if (idxHi < count) {
                    result[idxHi] = KVALUES_MXFP4[hi] * d;
                }
            }
        }
        return result;
    }

    @Override
    public QuantizationInfo extractQuantizationInfo(byte[] quantizedData, long[] shape) {
        long numElements = 1L;
        if (shape != null) {
            for (long dim : shape) {
                numElements *= dim;
            }
        }
        int numBlocks = (int) ((numElements + QK_MXFP4 - 1) / QK_MXFP4);
        return QuantizationInfo.builder()
                .quantType(GGMLDataType.GGML_TYPE_MXFP4)
                .blockSize(QK_MXFP4)
                .numBlocks(numBlocks)
                .originalShape(shape)
                .build();
    }
}
