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

import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * Dequantize an FP8 tensor (E4M3 or E5M2 codes) back to float representation.
 * <p>
 * Performs: output = decode(code) * scale, the inverse of the per-token codes ({@link Fp8Quantize#MODE_PER_TENSOR} and
 * {@link Fp8Quantize#MODE_PER_TOKEN}) that {@link Fp8Quantize} writes. The INT8 element holds the raw FP8 byte and it is
 * decoded in the format {@link #getFp8Format()} names, so a tensor has to be dequantized with the format it was quantized
 * with: E4M3 bytes decoded as E5M2 are different values, not an error.
 * <p>
 * Inputs:
 * <ul>
 *   <li>0: quantized [numTokens, hiddenDim] INT8 (the raw FP8 bytes)</li>
 *   <li>1: scales FLOAT32, [numTokens] (one per row) or [1] (one scale for every row). Per-group scales
 *       ({@link Fp8Quantize#MODE_PER_GROUP}, [numTokens, numGroups]) cannot be applied per row and are rejected.</li>
 * </ul>
 * <p>
 * Output:
 * <ul>
 *   <li>0: dequantized [numTokens, hiddenDim] float/half</li>
 * </ul>
 * <p>
 * Integer args:
 * <ul>
 *   <li>0: outputType (0=FLOAT32, 1=FLOAT16, default: 0)</li>
 *   <li>1: fp8Format of the codes ({@link #FORMAT_E4M3}=0, {@link #FORMAT_E5M2}=1, default: 0). Any other value is
 *       rejected by the native op.</li>
 * </ul>
 */
@NoArgsConstructor
public class Fp8Dequantize extends DynamicCustomOp {

    public static final int OUTPUT_FLOAT32 = 0;
    public static final int OUTPUT_FLOAT16 = 1;

    /** The FP8 code format ids {@link Fp8Quantize} writes and the native fp8_dequantize reads at iArg 1. */
    public static final int FORMAT_E4M3 = Fp8Quantize.FORMAT_E4M3;
    public static final int FORMAT_E5M2 = Fp8Quantize.FORMAT_E5M2;

    @Getter private int outputType = OUTPUT_FLOAT32;
    @Getter private int fp8Format = FORMAT_E4M3;

    /** Dequantize E4M3 codes to FLOAT32 (the behaviour before the format argument existed). */
    public Fp8Dequantize(INDArray quantized, INDArray scales) {
        this(quantized, scales, OUTPUT_FLOAT32, FORMAT_E4M3);
    }

    /** Dequantize E4M3 codes (the behaviour before the format argument existed). */
    public Fp8Dequantize(INDArray quantized, INDArray scales, int outputType) {
        this(quantized, scales, outputType, FORMAT_E4M3);
    }

    /**
     * @param fp8Format the format the codes were quantized with: {@link #FORMAT_E4M3} or {@link #FORMAT_E5M2}
     */
    public Fp8Dequantize(INDArray quantized, INDArray scales, int outputType, int fp8Format) {
        super(new INDArray[]{quantized, scales}, null);
        this.outputType = outputType;
        this.fp8Format = fp8Format;
        addIArgument((long) outputType, (long) fp8Format);
    }

    /** Dequantize E4M3 codes (the behaviour before the format argument existed). */
    public Fp8Dequantize(SameDiff sameDiff, SDVariable quantized, SDVariable scales, int outputType) {
        this(sameDiff, quantized, scales, outputType, FORMAT_E4M3);
    }

    /**
     * @param fp8Format the format the codes were quantized with: {@link #FORMAT_E4M3} or {@link #FORMAT_E5M2}
     */
    public Fp8Dequantize(SameDiff sameDiff, SDVariable quantized, SDVariable scales, int outputType, int fp8Format) {
        super(null, sameDiff, new SDVariable[]{quantized, scales}, false);
        this.outputType = outputType;
        this.fp8Format = fp8Format;
        addIArgument((long) outputType, (long) fp8Format);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        // The native op reads these as 64-bit integers. One past the int range names no output type and no format, so it
        // is rejected (ArithmeticException) instead of wrapping to one that does: 2^32 + 1 would otherwise read as E5M2.
        if (iArguments.size() > 0) this.outputType = Math.toIntExact(iArguments.get(0));
        if (iArguments.size() > 1) this.fp8Format = Math.toIntExact(iArguments.get(1));
    }

    @Override
    public String opName() {
        return "fp8_dequantize";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType outDtype = (outputType == OUTPUT_FLOAT16) ? DataType.HALF : DataType.FLOAT;
        return Collections.singletonList(outDtype);
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
