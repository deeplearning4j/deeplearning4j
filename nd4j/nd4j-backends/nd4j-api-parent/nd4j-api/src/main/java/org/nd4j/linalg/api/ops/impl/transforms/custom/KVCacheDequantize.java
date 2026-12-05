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

import java.util.Collections;
import java.util.List;

/**
 * KV Cache Dequantize operation.
 *
 * <p>Reverses {@link KVCacheQuantize}'s separate-scales form: reconstructs floating-point KV data
 * from quantized representation and per-row scales.</p>
 *
 * <p>output = decode(quantized) * scale (per row)</p>
 *
 * <p>Quantization formats:
 * <ul>
 *   <li>0 = INT8</li>
 *   <li>1 = FP8_E4M3</li>
 *   <li>2 = FP8_E5M2</li>
 *   <li>3 = INT4</li>
 * </ul>
 *
 * <p>The quantized rows are {@link KVCacheQuantize#rowCodeBytes(int, long) rowCodeBytes(format, rowLen)} wide:
 * {@code rowLen} bytes for INT8 and FP8 and the compact {@code ceil(rowLen / 2)} bytes for INT4. The output is
 * {@code [..., rowLen]} FLOAT32, so an INT4 dequantize has to be told {@code rowLen} ({@code ceil(rowLen / 2)}
 * bytes hold both {@code 2k - 1} and {@code 2k} elements); INT8 and FP8 take it from the quantized rows when it is
 * not given.</p>
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class KVCacheDequantize extends DynamicCustomOp {

    /**
     * Create a KV cache dequantize op for INDArray execution of an INT8 or FP8 quantization, whose output row
     * length is the quantized row width. An INT4 quantization is not accepted here: its output row length is not
     * determined by the packed width, use {@link #KVCacheDequantize(INDArray, INDArray, int, long)}.
     *
     * @param quantized   quantized INT8 data, rows {@code rowLen} bytes wide
     * @param scales      per-row scales from quantization
     * @param quantFormat quantization format (0=INT8, 1=FP8_E4M3, 2=FP8_E5M2)
     * @throws IllegalArgumentException for INT4, which needs the row length
     */
    public KVCacheDequantize(INDArray quantized, INDArray scales, int quantFormat) {
        this(quantized, scales, quantFormat, 0L);
    }

    /**
     * Create a KV cache dequantize op for INDArray execution.
     *
     * @param quantized   quantized INT8-typed data, rows
     *                    {@link KVCacheQuantize#rowCodeBytes(int, long) rowCodeBytes(quantFormat, rowLen)} bytes wide
     * @param scales      per-row scales from quantization
     * @param quantFormat quantization format (0=INT8, 1=FP8_E4M3, 2=FP8_E5M2, 3=INT4)
     * @param rowLen      the elements of one output row: the head dimension the rows were quantized from.
     *                    Required (&gt; 0) for INT4; for INT8 and FP8, 0 means the quantized row width
     * @throws IllegalArgumentException for a negative {@code rowLen}, or for INT4 without a {@code rowLen}
     */
    public KVCacheDequantize(INDArray quantized, INDArray scales, int quantFormat, long rowLen) {
        super(new INDArray[]{quantized, scales}, null);
        addFormatArguments(quantFormat, rowLen);
    }

    /**
     * Create a KV cache dequantize op for SameDiff graph execution of an INT8 or FP8 quantization. An INT4
     * quantization needs {@link #KVCacheDequantize(SameDiff, SDVariable, SDVariable, int, long)}.
     *
     * @param sd          SameDiff instance
     * @param quantized   quantized variable
     * @param scales      scales variable
     * @param quantFormat quantization format (0=INT8, 1=FP8_E4M3, 2=FP8_E5M2)
     * @throws IllegalArgumentException for INT4, which needs the row length
     */
    public KVCacheDequantize(SameDiff sd, SDVariable quantized, SDVariable scales, int quantFormat) {
        this(sd, quantized, scales, quantFormat, 0L);
    }

    /**
     * Create a KV cache dequantize op for SameDiff graph execution.
     *
     * @param sd          SameDiff instance
     * @param quantized   quantized variable
     * @param scales      scales variable
     * @param quantFormat quantization format
     * @param rowLen      the elements of one output row; required (&gt; 0) for INT4, 0 means the quantized row
     *                    width for INT8 and FP8
     * @throws IllegalArgumentException for a negative {@code rowLen}, or for INT4 without a {@code rowLen}
     */
    public KVCacheDequantize(SameDiff sd, SDVariable quantized, SDVariable scales, int quantFormat, long rowLen) {
        super(null, sd, new SDVariable[]{quantized, scales}, false);
        addFormatArguments(quantFormat, rowLen);
    }

    /**
     * The native integer arguments: I_ARG(0) the format, and I_ARG(1) the row length when it is given. The native
     * shape function checks the pair against the quantized row width; here only what the native op cannot be told
     * apart from is rejected: an INT4 dequantize without the row length would size its output by guesswork.
     */
    private void addFormatArguments(int quantFormat, long rowLen) {
        if (rowLen < 0) {
            throw new IllegalArgumentException("kv_cache_dequantize rowLen must not be negative, got " + rowLen);
        }
        if (rowLen > 0) {
            addIArgument(quantFormat, rowLen);
            return;
        }
        if (quantFormat == KVCacheQuantize.FORMAT_INT4) {
            throw new IllegalArgumentException("kv_cache_dequantize of INT4 codes needs rowLen: ceil(rowLen / 2) packed bytes hold "
                    + "both 2k - 1 and 2k elements, so the quantized row width does not determine the output row length");
        }
        addIArgument(quantFormat);
    }

    @Override
    public String opName() {
        return "kv_cache_dequantize";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(DataType.FLOAT);
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
