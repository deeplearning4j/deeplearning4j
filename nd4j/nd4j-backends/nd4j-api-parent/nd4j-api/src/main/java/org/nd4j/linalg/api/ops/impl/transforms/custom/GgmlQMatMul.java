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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * GgmlQMatMul — Runtime quantized matmul against GGML-packed weights.
 *
 * Performs:  out[m,n] = sum_k  A[m,k] * dequant(W[n,k])
 * with fp32 accumulation (fp64 when the activations or the output are FLOAT64), entirely within the
 * kernel — no import-time dequantization.
 *
 * This is the single biggest decode-bandwidth improvement for GGUF quantized models:
 * instead of dequantizing all weights at load time (paying the BW cost repeatedly),
 * we read the packed bytes once per forward pass and dequantize on-the-fly.
 *
 * <b>Supported quantization formats:</b> every GGML block format {@link GGMLDequantize} decodes, GgmlQuantType
 * 0..22 (Q4_0 .. Q8_K, the IQ formats, TQ1_0 and TQ2_0). The block geometry is {@link #bytesPerBlock} /
 * {@link #elemsPerBlock}, the table libnd4j's GgmlBlockDecodeTemplates.h states; for example Q8_0 (4) is
 * 34 bytes/32 elements, Q4_K (8) 144 bytes/256 elements and Q6_K (10) 210 bytes/256 elements.
 *
 * <b>Weight orientation:</b><br>
 * packedWeights encodes a logical weight matrix W of shape [N, K] in row-major order:
 * each of the N rows contains (K / blockSize) quantized blocks along the K dimension.
 * This matches GGUF storage after reverseShape() in GGMLToSameDiffConverter, and the
 * math out[m,n] = sum_k A[m,k] * W[n,k] is equivalent to A @ W^T (as used by
 * LLaMAArchitecture via weight.permute(1,0) before sd.mmul()).
 *
 * <b>Inputs:</b>
 * <ol>
 *   <li>activations — FLOAT32, FLOAT16, BFLOAT16 or FLOAT64, rank 2 [M,K] or rank 3 [B,S,K]</li>
 *   <li>packedWeights — INT8 (raw GGML byte buffer), rank 1, length = N*(K/blockSize)*bytesPerBlock</li>
 * </ol>
 *
 * <b>Integer args:</b>
 * <ol>
 *   <li>ggmlType    — GgmlQuantType enum value, any GGML block format 0..22</li>
 *   <li>N           — number of output columns (weight rows)</li>
 *   <li>K           — inner dimension</li>
 *   <li>outputDtype — a {@link GGMLDequantize} output code: 0 = FLOAT32, 1 = FLOAT16, 2 = BFLOAT16,
 *       3 = FLOAT64; independent of the activations' dtype</li>
 * </ol>
 *
 * <b>Output:</b>  [M,N] or [B,S,N]
 */
public class GgmlQMatMul extends DynamicCustomOp {

    /** GgmlQuantType enum values matching GgmlQuantType in ggml_dequantize.h */
    public static final int GGML_QUANT_Q8_0 = 4;
    public static final int GGML_QUANT_Q4_K = 8;
    public static final int GGML_QUANT_Q6_K = 10;

    /**
     * Bytes of one packed block of each GgmlQuantType 0..22: libnd4j's GgmlBlockDecodeTemplates.h blockBytes, the one
     * table the native op, ggml_dequantize and the central block-decode program read.
     */
    private static final int[] BLOCK_BYTES = {18, 20, 22, 24, 34, 36, 84, 110, 144, 176, 210, 292, 66, 74, 98, 50, 18,
            110, 82, 136, 56, 54, 66};

    /** Index of IQ4_NL, the one 32-element format past Q8_1 (GgmlBlockDecodeTemplates.h blockElements). */
    private static final int GGML_QUANT_IQ4_NL = 16;

    /** outputDtype constants: the {@link GGMLDequantize} output codes */
    public static final int OUTPUT_FLOAT32 = GGMLDequantize.OUTPUT_F32;
    public static final int OUTPUT_FLOAT16 = GGMLDequantize.OUTPUT_F16;
    public static final int OUTPUT_BFLOAT16 = GGMLDequantize.OUTPUT_BF16;
    public static final int OUTPUT_FLOAT64 = GGMLDequantize.OUTPUT_F64;

    public GgmlQMatMul() {
        // no-arg constructor for serialization
    }

    /**
     * SameDiff constructor.
     *
     * @param sd           SameDiff instance
     * @param activations  SDVariable [M,K] or [B,S,K], FLOAT32, FLOAT16, BFLOAT16 or FLOAT64
     * @param packedWeights SDVariable INT8 rank-1 buffer of raw GGML blocks
     * @param ggmlType     quantization type, any GGML block format 0..22 (see {@link #isSupportedType})
     * @param N            number of weight rows (output columns)
     * @param K            inner dimension
     * @param outputDtype  OUTPUT_FLOAT32, OUTPUT_FLOAT16, OUTPUT_BFLOAT16 or OUTPUT_FLOAT64
     */
    public GgmlQMatMul(SameDiff sd, SDVariable activations, SDVariable packedWeights,
                       int ggmlType, long N, long K, int outputDtype) {
        super(null, sd, new SDVariable[]{activations, packedWeights});
        addIArgument(ggmlType, N, K, outputDtype);
    }

    /**
     * Eager (INDArray) constructor for the generated fluent ND API.
     */
    public GgmlQMatMul(INDArray activations, INDArray packedWeights,
                       int ggmlType, long N, long K, int outputDtype) {
        super(null, new INDArray[]{activations, packedWeights}, null);
        addIArgument(ggmlType, N, K, outputDtype);
    }

    /**
     * Eager (INDArray) constructor.
     *
     * @param activations   FLOAT32, FLOAT16, BFLOAT16 or FLOAT64, rank 2 [M,K] or rank 3 [B,S,K]
     * @param packedWeights INT8 rank-1 raw GGML block bytes
     * @param ggmlType      quantization type constant
     * @param N             number of weight rows
     * @param K             inner dimension
     * @param outputDtype   OUTPUT_FLOAT32, OUTPUT_FLOAT16, OUTPUT_BFLOAT16 or OUTPUT_FLOAT64
     * @return              output INDArray [M,N] or [B,S,N]
     */
    public static INDArray exec(INDArray activations, INDArray packedWeights,
                                int ggmlType, long N, long K, int outputDtype) {
        Preconditions.checkArgument(isSupportedType(ggmlType),
            "GgmlQMatMul: unsupported ggmlType %s (supported: the GGML block formats 0..22)", ggmlType);
        // Throws IllegalArgumentException for any value that is not a GGMLDequantize output code.
        GGMLDequantize.outputDataType(outputDtype);

        GgmlQMatMul op = new GgmlQMatMul();
        op.addInputArgument(activations, packedWeights);
        op.addIArgument(ggmlType, N, K, outputDtype);
        return Nd4j.exec(op)[0];
    }

    /** True for every GGML block format the op decodes: GgmlQuantType 0..22. */
    public static boolean isSupportedType(int ggmlType) {
        return ggmlType >= 0 && ggmlType < BLOCK_BYTES.length;
    }

    /**
     * Returns the bytes-per-block for a given ggmlType.
     * Returns -1 for a value that names no GGML block format.
     */
    public static int bytesPerBlock(int ggmlType) {
        return isSupportedType(ggmlType) ? BLOCK_BYTES[ggmlType] : -1;
    }

    /**
     * Returns the elements-per-block for a given ggmlType: 32 for Q4_0 .. Q8_1 (0..5) and IQ4_NL (16), 256 for the
     * rest. Returns -1 for a value that names no GGML block format.
     */
    public static int elemsPerBlock(int ggmlType) {
        if (!isSupportedType(ggmlType)) return -1;
        return ggmlType <= 5 || ggmlType == GGML_QUANT_IQ4_NL ? 32 : 256;
    }

    /**
     * Computes the expected packed byte buffer length for a weight matrix [N, K].
     */
    public static long expectedPackedBytes(int ggmlType, long N, long K) {
        int bpb = bytesPerBlock(ggmlType);
        int epb = elemsPerBlock(ggmlType);
        if (bpb < 0 || epb < 0) return -1L;
        if (K % epb != 0) return -1L;
        return N * (K / epb) * bpb;
    }

    @Override
    public String opName() {
        return "ggml_qmatmul";
    }

    /**
     * Backprop through ggml_qmatmul.
     *
     * <p>Returns gradients for [activations, packedWeights].  The packed weight is a
     * frozen CONSTANT, so its gradient slot is filled with {@code zerosLike(packedWeights)}
     * and is never consumed by the optimiser.  The gradient for the activations is
     * computed via {@link GgmlQMatMulBp}.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable gradOut       = gradients.get(0);
        SDVariable activations   = arg(0);
        SDVariable packedWeights = arg(1);

        long[] iArgsArr = iArgs();
        int quantType = (iArgsArr != null && iArgsArr.length > 0) ? (int) iArgsArr[0] : 0;
        long N        = (iArgsArr != null && iArgsArr.length > 1) ? iArgsArr[1] : 0L;
        long K        = (iArgsArr != null && iArgsArr.length > 2) ? iArgsArr[2] : 0L;

        GgmlQMatMulBp bpOp = new GgmlQMatMulBp(sameDiff, activations, packedWeights, gradOut,
            quantType, N, K);
        SDVariable gradActivations = bpOp.outputVariables()[0];

        // Frozen weight — return zeros placeholder
        SDVariable gradPacked = sameDiff.zerosLike(packedWeights);

        return Arrays.asList(gradActivations, gradPacked);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // outputDtype: INT_ARG(3), a GGMLDequantize output code
        // If iargs available, use them; otherwise the op's default code, OUTPUT_F32
        int code = iArguments != null && iArguments.size() >= 4 ? iArguments.get(3).intValue()
                : GGMLDequantize.OUTPUT_F32;
        return Collections.singletonList(GGMLDequantize.outputDataType(code));
    }
}
