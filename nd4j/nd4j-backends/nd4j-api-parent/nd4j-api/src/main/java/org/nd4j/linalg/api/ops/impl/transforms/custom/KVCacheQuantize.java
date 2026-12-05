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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * KV Cache Quantize operation.
 *
 * <p>Quantizes floating-point KV cache data using per-row symmetric quantization.
 * Supports INT8, FP8_E4M3, FP8_E5M2, and INT4 formats.</p>
 *
 * <p>Quantization formats:
 * <ul>
 *   <li>0 = INT8: scale = max(abs(row)) / 127</li>
 *   <li>1 = FP8_E4M3: FP8 with 4-bit exponent, 3-bit mantissa</li>
 *   <li>2 = FP8_E5M2: FP8 with 5-bit exponent, 2-bit mantissa</li>
 *   <li>3 = INT4: scale = max(abs(row)) / 7, packed 2 per byte in the compact
 *       {@code ceil(rowLen / 2)}-byte row (see {@link #rowCodeBytes(int, long)})</li>
 * </ul>
 *
 * <p>Produces two outputs:
 * <ol>
 *   <li>quantized tensor (INT8 dtype), the input shape with the last dimension replaced by
 *       {@link #rowCodeBytes(int, long) rowCodeBytes(format, rowLen)}: {@code rowLen} for INT8 and FP8, the compact
 *       {@code ceil(rowLen / 2)} for INT4</li>
 *   <li>scales tensor (FLOAT32 dtype, one scale per row)</li>
 * </ol>
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class KVCacheQuantize extends DynamicCustomOp {

    /** INT8 symmetric quantization */
    public static final int FORMAT_INT8 = 0;
    /** FP8 E4M3 format */
    public static final int FORMAT_FP8_E4M3 = 1;
    /** FP8 E5M2 format */
    public static final int FORMAT_FP8_E5M2 = 2;
    /** INT4 packed quantization */
    public static final int FORMAT_INT4 = 3;

    /** The bytes of the FLOAT32 scale a row-inline row carries after its code bytes. */
    public static final int INLINE_SCALE_BYTES = 4;

    /**
     * The bytes of quantized codes that hold one row of {@code rowLen} elements: one byte per element for INT8 and
     * the two FP8 formats, and the compact {@code ceil(rowLen / 2)} bytes for INT4 (two 4-bit codes per byte,
     * element {@code 2j} in the low and element {@code 2j + 1} in the high nibble of byte {@code j}, each nibble
     * holding its code plus 8; an odd {@code rowLen} leaves the last byte's high nibble at the zero code). This is
     * the one layout of every quantized KV row: the native {@code helpers::kvRowCodeBytes}, which
     * {@code kv_cache_quantize} writes, {@code kv_cache_dequantize} reads, and the attention readers and the in-place
     * write of {@code dot_product_attention_v2} address.
     *
     * @param quantFormat {@link #FORMAT_INT8}, {@link #FORMAT_FP8_E4M3}, {@link #FORMAT_FP8_E5M2} or
     *                    {@link #FORMAT_INT4}
     * @param rowLen      the elements of one row (the head dimension of a KV row)
     * @return the code bytes of one row
     * @throws IllegalArgumentException for a format that is not one of the four or a negative {@code rowLen}
     */
    public static long rowCodeBytes(int quantFormat, long rowLen) {
        if (quantFormat < FORMAT_INT8 || quantFormat > FORMAT_INT4) {
            throw new IllegalArgumentException("Unknown KV quantization format " + quantFormat + ": expected "
                    + FORMAT_INT8 + " (INT8), " + FORMAT_FP8_E4M3 + " (FP8_E4M3), " + FORMAT_FP8_E5M2
                    + " (FP8_E5M2) or " + FORMAT_INT4 + " (INT4)");
        }
        if (rowLen < 0) {
            throw new IllegalArgumentException("A KV row cannot have a negative length, got " + rowLen);
        }
        return quantFormat == FORMAT_INT4 ? (rowLen + 1) / 2 : rowLen;
    }

    /**
     * The last dimension of a quantized KV tensor of rows of {@code rowLen} elements: the row's
     * {@link #rowCodeBytes(int, long) code bytes}, plus the {@link #INLINE_SCALE_BYTES} of its FLOAT32 scale when
     * the scale rides in the row (the row-inline layout) rather than in a separate scale tensor. The native
     * {@code helpers::kvQuantizedRowWidth}.
     *
     * @param quantFormat  the KV quantization format
     * @param rowLen       the elements of one row
     * @param inlineScale  whether each row ends with its FLOAT32 scale
     * @return the width of one quantized row in bytes
     */
    public static long quantizedRowWidth(int quantFormat, long rowLen, boolean inlineScale) {
        return rowCodeBytes(quantFormat, rowLen) + (inlineScale ? INLINE_SCALE_BYTES : 0);
    }

    /**
     * Create a KV cache quantize op for INDArray execution.
     *
     * @param input       float KV data to quantize
     * @param quantFormat quantization format (0=INT8, 1=FP8_E4M3, 2=FP8_E5M2, 3=INT4)
     */
    public KVCacheQuantize(INDArray input, int quantFormat) {
        super(new INDArray[]{input}, null);
        addIArgument(quantFormat);
    }

    /**
     * ADR 0107 V2 ROW-INLINE (INT8, FP8 and INT4). When {@code inline} is true,
     * output 0 is a row-inline INT8-typed tensor of the input shape with the last dimension replaced by
     * {@link #quantizedRowWidth(int, long, boolean) quantizedRowWidth(quantFormat, rowLen, true)}: each row holds
     * its {@link #rowCodeBytes(int, long) code bytes} followed by that row's float32 scale. The code bytes are the
     * {@code rowLen} one-byte codes of INT8 or FP8 E4M3 / E5M2; for INT4 they are the compact
     * {@code ceil(rowLen / 2)} packed nibbles (element {@code 2j} in the low and {@code 2j + 1} in the high nibble
     * of byte {@code j}) with no padding after them, so an INT4 row is about half as wide as an INT8 row. The
     * scales live INSIDE the logical tensor, so DSP ext-input staging, H2D re-staging and CUDA-graph capture
     * preserve them. Output 1 is an unused dummy scalar. Feed output 0 directly as the keyCache / valueCache of
     * {@code dot_product_attention_v2}, whose {@link DotProductAttentionV2#setKvQuantFormat(int)} must name the
     * same {@code quantFormat} (read by fusedGQADecodeQuantisedCuda / fusedGQADecodeQuantisedCpu).
     */
    public KVCacheQuantize(INDArray input, int quantFormat, boolean inline) {
        super(new INDArray[]{input}, null);
        addIArgument(quantFormat, inline ? 1 : 0);
    }

    /**
     * Create a KV cache quantize op for SameDiff graph execution.
     *
     * @param sd          SameDiff instance
     * @param input       input variable
     * @param quantFormat quantization format
     */
    public KVCacheQuantize(SameDiff sd, SDVariable input, int quantFormat) {
        super(null, sd, new SDVariable[]{input}, false);
        addIArgument(quantFormat);
    }

    /**
     * SameDiff form of {@link #KVCacheQuantize(INDArray, int, boolean)}. The native op reads INT_ARG(0) as the
     * format and INT_ARG(1) as the row-inline flag; quantization is per row, so there is no group size argument.
     */
    public KVCacheQuantize(SameDiff sd, SDVariable input, int quantFormat, boolean inline) {
        super(null, sd, new SDVariable[]{input}, false);
        addIArgument(quantFormat, inline ? 1 : 0);
    }

    @Override
    public String opName() {
        return "kv_cache_quantize";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(DataType.INT8, DataType.FLOAT);
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }
}
