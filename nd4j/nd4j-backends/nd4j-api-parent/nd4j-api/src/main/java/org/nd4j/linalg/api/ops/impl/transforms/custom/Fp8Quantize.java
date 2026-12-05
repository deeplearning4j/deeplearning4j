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

import java.util.Arrays;
import java.util.List;

/**
 * Quantize a float tensor to real FP8 codes (E4M3 or E5M2) with scale factors.
 * <p>
 * Supports three quantization modes:
 * <ul>
 *   <li>Per-tensor (mode=0): the per-token path below; reshape the input to [1, totalElements] to get a single scale
 *       for the entire tensor</li>
 *   <li>Per-token (mode=1): one scale per row (default)</li>
 *   <li>Per-group (mode=2): one scale per group of {@code groupSize} elements</li>
 * </ul>
 * <p>
 * For every row (mode 0 and 1) or group (mode 2) with absolute maximum A, {@code scale = A / FP8_MAX} (E4M3: 448,
 * E5M2: 57344; 1 for an all-zero row or group) and the code is the FP8 encoding of {@code x / scale}, rounded to nearest
 * even and saturating to +-FP8_MAX. The code is stored as its raw byte in the INT8 output (it is not an integer
 * quantization); {@link Fp8Dequantize} reconstructs {@code decode(code) * scale} when it is given the same format.
 * <p>
 * Inputs:
 * <ul>
 *   <li>0: input [numTokens, hiddenDim] float/half/bf16</li>
 * </ul>
 * <p>
 * Outputs:
 * <ul>
 *   <li>0: quantized [numTokens, hiddenDim] INT8 (the raw FP8 bytes, in the format iArg 2 names)</li>
 *   <li>1: scales FLOAT32 - [numTokens] for per-tensor and per-token, [numTokens, numGroups] for per-group</li>
 * </ul>
 * <p>
 * Integer args:
 * <ul>
 *   <li>0: mode ({@link #MODE_PER_TENSOR}, {@link #MODE_PER_TOKEN}, {@link #MODE_PER_GROUP}, default: 1)</li>
 *   <li>1: groupSize (for mode=2, default: 128, must be positive)</li>
 *   <li>2: fp8Format ({@link #FORMAT_E4M3}=0, {@link #FORMAT_E5M2}=1, default: 0)</li>
 * </ul>
 */
@NoArgsConstructor
public class Fp8Quantize extends DynamicCustomOp {

    public static final int MODE_PER_TENSOR = 0;
    public static final int MODE_PER_TOKEN = 1;
    public static final int MODE_PER_GROUP = 2;

    public static final int FORMAT_E4M3 = 0;
    public static final int FORMAT_E5M2 = 1;

    @Getter private int mode = MODE_PER_TOKEN;
    @Getter private int groupSize = 128;
    @Getter private int fp8Format = FORMAT_E4M3;

    public Fp8Quantize(INDArray input) {
        this(input, MODE_PER_TOKEN, 128, FORMAT_E4M3);
    }

    public Fp8Quantize(INDArray input, int mode, int groupSize, int fp8Format) {
        super(new INDArray[]{input}, null);
        this.mode = mode;
        this.groupSize = groupSize;
        this.fp8Format = fp8Format;
        addIArgument((long) mode, (long) groupSize, (long) fp8Format);
    }

    public Fp8Quantize(SameDiff sameDiff, SDVariable input, int mode, int groupSize, int fp8Format) {
        super(null, sameDiff, new SDVariable[]{input}, false);
        this.mode = mode;
        this.groupSize = groupSize;
        this.fp8Format = fp8Format;
        addIArgument((long) mode, (long) groupSize, (long) fp8Format);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        // The native op reads these as 64-bit integers. One past the int range names no mode or format, so it is
        // rejected (ArithmeticException) instead of wrapping to one that does: 2^32 + 1 would otherwise read as
        // E5M2. groupSize is read only by mode 2's grouped path (fp8_quantize.cpp validates it there and treats
        // any other mode as per-token), so it is narrowed only for mode 2: a raw list holding a huge groupSize in
        // a per-token mode still runs natively, where a Java-side toIntExact would have failed it first.
        if (iArguments.size() > 0) this.mode = Math.toIntExact(iArguments.get(0));
        if (iArguments.size() > 2) this.fp8Format = Math.toIntExact(iArguments.get(2));
        if (this.mode == MODE_PER_GROUP && iArguments.size() > 1) this.groupSize = Math.toIntExact(iArguments.get(1));
    }

    @Override
    public String opName() {
        return "fp8_quantize";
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
