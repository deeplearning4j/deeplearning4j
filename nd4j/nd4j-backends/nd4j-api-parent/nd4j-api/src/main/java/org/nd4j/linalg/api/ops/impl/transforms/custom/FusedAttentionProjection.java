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
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Fused attention output projection.
 *
 * Fuses the attention output with its subsequent linear (O-projection) matmul:
 *   output = attention_output @ Wo + bias  (bias optional)
 *
 * The "fusion" value is at the graph level: the optimizer can eliminate the
 * intermediate variable between attention and projection, reducing memory peak.
 * On CUDA, MmulHelper routes to cuBLAS for the matmul, so no custom GEMM kernel
 * is needed. Mirrors the native {@code fused_attention_projection} op
 * (libnd4j/include/ops/declarable/generic/nn/fused_llm_ops.cpp) exactly: 2
 * required inputs (attentionOutput, Wo) plus an optional bias, 1 output, no
 * iArgs/tArgs/bArgs. The gradient is composed from 2D matmuls over the flattened rows.
 *
 * @see org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB
 */
@NoArgsConstructor
public class FusedAttentionProjection extends DynamicCustomOp {

    /**
     * Create a fused attention projection operation (eager), without bias.
     *
     * @param attentionOutput Attention output [batch, seqLen, numHeads, headDim] or [batch, seqLen, hidden]
     * @param wo Output projection weight [hidden, outDim] or [numHeads * headDim, outDim]
     */
    public FusedAttentionProjection(INDArray attentionOutput, INDArray wo) {
        this(attentionOutput, wo, null);
    }

    /**
     * Create a fused attention projection operation (eager), with optional bias.
     *
     * @param attentionOutput Attention output [batch, seqLen, numHeads, headDim] or [batch, seqLen, hidden]
     * @param wo Output projection weight [hidden, outDim] or [numHeads * headDim, outDim]
     * @param bias Optional bias [outDim], or null
     */
    public FusedAttentionProjection(INDArray attentionOutput, INDArray wo, INDArray bias) {
        super(null, wrapFilterNull(attentionOutput, wo, bias), null);
    }

    /**
     * Create a fused attention projection operation for SameDiff, without bias.
     */
    public FusedAttentionProjection(SameDiff sd, SDVariable attentionOutput, SDVariable wo) {
        this(sd, attentionOutput, wo, null);
    }

    /**
     * Create a fused attention projection operation for SameDiff, with optional bias.
     */
    public FusedAttentionProjection(SameDiff sd, SDVariable attentionOutput, SDVariable wo, SDVariable bias) {
        super(null, sd, bias != null ?
                new SDVariable[]{attentionOutput, wo, bias} :
                new SDVariable[]{attentionOutput, wo}, false);
    }

    @Override
    public String opName() {
        return "fused_attention_projection";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        // Forward: every [batch, seq] row of the attention output, its trailing dims flattened to hidden, times
        // Wo [hidden, out] (+ bias). Each gradient is one 2D GEMM over those rows, reshaped back to its operand.
        SDVariable attentionOutput = arg(0);
        SDVariable wo = arg(1);
        SDVariable anyRows = sameDiff.constant(Nd4j.createFromArray(-1L));
        SDVariable rows = sameDiff.reshape(attentionOutput,
                sameDiff.concat(0, anyRows, sameDiff.reshape(sameDiff.sizeAt(wo, 0), 1)));
        SDVariable gradRows = sameDiff.reshape(gradient.get(0),
                sameDiff.concat(0, anyRows, sameDiff.reshape(sameDiff.sizeAt(wo, 1), 1)));
        SDVariable dAttentionOutput = sameDiff.reshape(sameDiff.mmul(gradRows, wo, false, true, false),
                sameDiff.shape(attentionOutput));
        SDVariable dWo = sameDiff.mmul(rows, gradRows, true, false, false);
        if (args().length < 3) {
            return Arrays.asList(dAttentionOutput, dWo);
        }
        SDVariable dBias = sameDiff.reshape(gradRows.sum(0), sameDiff.shape(arg(2)));
        return Arrays.asList(dAttentionOutput, dWo, dBias);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() >= 2,
                "Expected at least 2 inputs (attentionOutput, Wo) to fused_attention_projection, got %s", dataTypes);
        DataType first = dataTypes.get(0);
        Preconditions.checkState(first.isFPType(),
                "fused_attention_projection input datatype must be a floating point type, got %s", first);
        return Collections.singletonList(first);
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
