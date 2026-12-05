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
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.List;

/**
 * Grouped Query Attention Backward Pass.
 *
 * Computes gradients for query, key, and value tensors.
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class GroupedQueryAttentionBp extends DynamicCustomOp {
    private int numHeads = 8;
    private int numKvHeads = 8;
    private boolean isCausal = true;
    private double scale = 0.0;

    /**
     * Create a grouped query attention backward pass operation.
     *
     * @param query Query tensor [batch, seq_len, num_heads, head_dim]
     * @param key Key tensor [batch, kv_len, num_kv_heads, head_dim]
     * @param value Value tensor [batch, kv_len, num_kv_heads, head_dim]
     * @param gradOutput Gradient of loss w.r.t. output [batch, seq_len, num_heads, head_dim]
     * @param numHeads Number of query heads
     * @param numKvHeads Number of key-value heads
     * @param isCausal Whether causal mask was applied
     * @param scale Scale factor used in forward pass
     */
    public GroupedQueryAttentionBp(INDArray query, INDArray key, INDArray value, INDArray gradOutput,
                                    int numHeads, int numKvHeads, boolean isCausal, double scale) {
        super(wrapFilterNull(query, key, value, gradOutput), null);
        this.numHeads = numHeads;
        this.numKvHeads = numKvHeads;
        this.isCausal = isCausal;
        this.scale = scale;
        addIArgument(numHeads, numKvHeads);
        addTArgument(scale);
        addBArgument(isCausal);
    }

    /**
     * Create a grouped query attention backward pass operation for SameDiff.
     */
    public GroupedQueryAttentionBp(SameDiff sd, SDVariable query, SDVariable key, SDVariable value,
                                    SDVariable gradOutput, int numHeads, int numKvHeads,
                                    boolean isCausal, double scale) {
        super(null, sd, new SDVariable[]{query, key, value, gradOutput}, false);
        this.numHeads = numHeads;
        this.numKvHeads = numKvHeads;
        this.isCausal = isCausal;
        this.scale = scale;
        addIArgument(numHeads, numKvHeads);
        addTArgument(scale);
        addBArgument(isCausal);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!iArguments.isEmpty()) {
            this.numHeads = iArguments.get(0).intValue();
        }
        if (iArguments.size() > 1) {
            this.numKvHeads = iArguments.get(1).intValue();
        }
        //the native op reads isCausal as B_ARG(0) (default true), not as an integer argument
        if (!bArguments.isEmpty()) {
            this.isCausal = bArguments.get(0);
        }
        if (!tArguments.isEmpty()) {
            this.scale = tArguments.get(0);
        }
    }

    @Override
    public String opName() {
        return "grouped_query_attention_bp";
    }

    /**
     * grouped_query_attention_bp and flash_attention_bp both delegate to the same native
     * FlashAttentionHelper::backward4D (generic/nn/llm_ops.cpp): permute Q/K/V/gradOutput BSHD
     * -&gt; BHSD (permOrder {0,2,1,3}, self-inverse), GQA-repeat K/V block-contiguously to numHeads,
     * then with rawScores=Q@K^T, scores=scale*rawScores+causalBias, P=softmax(scores): dP=
     * gradOutput@V^T, dS=P*(dP-rowsum(P*dP,axis=-1)), dQ=(dS*scale)@K, dK=(dS*scale)^T@Q, dV=
     * P^T@gradOutput, summed back over the GQA head-group axis for dK/dV, then permuted back to
     * BSHD. Differentiating this a second time needs two matmul-backward passes through
     * rawScores=Q@K^T: once treating dSScaled as independent (the direct term) and once through
     * its own dependency on Q/K via P/softmax (recomputed via SoftmaxBp's forward reuse, the
     * closed-form softmax double-backward, and SoftmaxBp's own plain backward) - there is no
     * separate cached logits input here to absorb that second path the way
     * DotProductAttentionV2Bp's does.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable query = arg(0);
        SDVariable key = arg(1);
        SDVariable value = arg(2);
        SDVariable gradOutput = arg(3);
        SDVariable uQuery = gradient.get(0);
        SDVariable uKey = gradient.get(1);
        SDVariable uValue = gradient.get(2);

        SDVariable batch = sameDiff.sizeAt(query, 0);
        SDVariable seqQ = sameDiff.sizeAt(query, 1);
        SDVariable headDim = sameDiff.sizeAt(query, 3);
        SDVariable valueDim = sameDiff.sizeAt(value, 3);
        SDVariable seqKV = sameDiff.sizeAt(key, 1);
        long numHeadsL = numHeads;
        long numKvHeadsL = numKvHeads;
        long headsPerKvHeadL = numHeadsL / numKvHeadsL;
        SDVariable numHeadsVar = sameDiff.constant(Nd4j.scalar(DataType.INT64, numHeadsL));
        SDVariable numKvHeadsVar = sameDiff.constant(Nd4j.scalar(DataType.INT64, numKvHeadsL));
        SDVariable headsPerKvHead = sameDiff.constant(Nd4j.scalar(DataType.INT64, headsPerKvHeadL));
        SDVariable scaleValVar = scale > 0.0
                ? sameDiff.constant(Nd4j.scalar(query.dataType(), scale))
                : sameDiff.math().sqrt(headDim.castTo(query.dataType())).rdiv(1.0);
        SDVariable rows = batch.mul(numHeadsVar).castTo(DataType.INT64);

        SDVariable batchVec = sameDiff.reshape(batch, 1);
        SDVariable seqQVec = sameDiff.reshape(seqQ, 1);
        SDVariable seqKVVec = sameDiff.reshape(seqKV, 1);
        SDVariable headDimVec = sameDiff.reshape(headDim, 1);
        SDVariable valueDimVec = sameDiff.reshape(valueDim, 1);
        SDVariable numHeadsVec = sameDiff.reshape(numHeadsVar, 1);
        SDVariable rowsVec = sameDiff.reshape(rows, 1);
        SDVariable shapeRowsSQD = sameDiff.concat(0, rowsVec, seqQVec, headDimVec);
        SDVariable shapeRowsSKD = sameDiff.concat(0, rowsVec, seqKVVec, headDimVec);
        SDVariable shapeRowsSQV = sameDiff.concat(0, rowsVec, seqQVec, valueDimVec);
        SDVariable shapeRowsSKV = sameDiff.concat(0, rowsVec, seqKVVec, valueDimVec);
        SDVariable shapeBNHSQD = sameDiff.concat(0, batchVec, numHeadsVec, seqQVec, headDimVec);
        SDVariable shapeBNHSKD = sameDiff.concat(0, batchVec, numHeadsVec, seqKVVec, headDimVec);
        SDVariable shapeBNHSQV = sameDiff.concat(0, batchVec, numHeadsVec, seqQVec, valueDimVec);
        SDVariable shapeBNHSKV = sameDiff.concat(0, batchVec, numHeadsVec, seqKVVec, valueDimVec);

        SDVariable qp = AttentionBpSupport.bshdToBhsd(query);
        SDVariable kp = AttentionBpSupport.bshdToBhsd(key);
        SDVariable vp = AttentionBpSupport.bshdToBhsd(value);
        SDVariable gop = AttentionBpSupport.bshdToBhsd(gradOutput);

        SDVariable kExp4 = AttentionBpSupport.gqaRepeat(sameDiff, kp, batch, numKvHeadsVar, headsPerKvHead, seqKV, headDim);
        SDVariable vExp4 = AttentionBpSupport.gqaRepeat(sameDiff, vp, batch, numKvHeadsVar, headsPerKvHead, seqKV, valueDim);

        SDVariable qp3 = qp.reshape(shapeRowsSQD);
        SDVariable kExp3 = kExp4.reshape(shapeRowsSKD);
        SDVariable vExp3 = vExp4.reshape(shapeRowsSKV);
        SDVariable gop3 = gop.reshape(shapeRowsSQV);

        SDVariable rawScores3 = qp3.mmul(null, kExp3, new MMulTranspose(false, true, false));
        SDVariable scores3 = rawScores3.mul(scaleValVar);
        if (isCausal) {
            SDVariable bias = AttentionBpSupport.causalBias(sameDiff, query.dataType(), seqQ, seqKV);
            scores3 = scores3.add(sameDiff.expandDims(bias, 0));
        }
        SDVariable p3 = sameDiff.nn().softmax(scores3, 2);
        SDVariable dP3 = gop3.mmul(null, vExp3, new MMulTranspose(false, true, false));
        SDVariable rowSum3 = p3.mul(dP3).sum(true, 2);
        SDVariable dS3 = p3.mul(dP3.sub(rowSum3));
        SDVariable dSScaled3 = dS3.mul(scaleValVar);

        SDVariable uQp4 = AttentionBpSupport.bshdToBhsd(uQuery);
        SDVariable uKp4Small = AttentionBpSupport.bshdToBhsd(uKey);
        SDVariable uVp4Small = AttentionBpSupport.bshdToBhsd(uValue);
        SDVariable uKExp4 = AttentionBpSupport.gqaRepeat(sameDiff, uKp4Small, batch, numKvHeadsVar, headsPerKvHead, seqKV, headDim);
        SDVariable uVExp4 = AttentionBpSupport.gqaRepeat(sameDiff, uVp4Small, batch, numKvHeadsVar, headsPerKvHead, seqKV, valueDim);
        SDVariable u1 = uQp4.reshape(shapeRowsSQD);
        SDVariable u2 = uKExp4.reshape(shapeRowsSKD);
        SDVariable u3 = uVExp4.reshape(shapeRowsSKV);

        // dQ_full3=dSScaled3@kExp3, dK_full3=dSScaled3^T@qp3: direct terms treating dSScaled3 as fixed.
        SDVariable gDSScaled3FromDQ = u1.mmul(null, kExp3, new MMulTranspose(false, true, false));
        SDVariable gKExp3Direct = dSScaled3.mmul(null, u1, new MMulTranspose(true, false, false));
        SDVariable gDSScaled3FromDK = qp3.mmul(null, u2, new MMulTranspose(false, true, false));
        SDVariable gQp3Direct = dSScaled3.mmul(null, u2, MMulTranspose.allFalse());
        // dV_full3=p3^T@gop3
        SDVariable gP3FromDV = gop3.mmul(null, u3, new MMulTranspose(false, true, false));
        SDVariable gGop3Direct = p3.mmul(null, u3, MMulTranspose.allFalse());

        SDVariable gDSScaled3Total = gDSScaled3FromDQ.add(gDSScaled3FromDK);
        SDVariable g3 = gDSScaled3Total.mul(scaleValVar);

        // dS3=p3*(dP3-rowSum3): softmax-double-backward closed form, reusing SoftmaxBp's own
        // forward formula for the "treat p3 as fixed" half of dP3's adjoint.
        SDVariable tAlongAxis3 = p3.mul(g3).sum(true, 2);
        SDVariable gP3FromG3 = g3.mul(dP3.sub(rowSum3)).sub(tAlongAxis3.mul(dP3));
        SDVariable gDP3Total = new SoftmaxBp(sameDiff, scores3, g3, p3, 2).outputVariable();

        // dP3=gop3@vExp3^T
        SDVariable gGop3FromDP = gDP3Total.mmul(null, vExp3, MMulTranspose.allFalse());
        SDVariable gVExp3 = gDP3Total.mmul(null, gop3, new MMulTranspose(true, false, false));

        SDVariable gP3Total = gP3FromDV.add(gP3FromG3);
        // p3=softmax(scores3): plain first-order softmax backward, reused as a black box.
        SDVariable gScores3 = new SoftmaxBp(sameDiff, scores3, gP3Total, p3, 2).outputVariable();
        SDVariable gRawScores3 = gScores3.mul(scaleValVar);

        // rawScores3=qp3@kExp3^T: the second (indirect, via softmax) matmul-backward pass.
        SDVariable gQp3FromScores = gRawScores3.mmul(null, kExp3, MMulTranspose.allFalse());
        SDVariable gKExp3FromScores = gRawScores3.mmul(null, qp3, new MMulTranspose(true, false, false));

        SDVariable gQp3Total = gQp3Direct.add(gQp3FromScores);
        SDVariable gKExp3Total = gKExp3Direct.add(gKExp3FromScores);
        SDVariable gGop3Total = gGop3Direct.add(gGop3FromDP);

        SDVariable gQp4 = gQp3Total.reshape(shapeBNHSQD);
        SDVariable gKExp4 = gKExp3Total.reshape(shapeBNHSKD);
        SDVariable gVExp4 = gVExp3.reshape(shapeBNHSKV);
        SDVariable gGop4 = gGop3Total.reshape(shapeBNHSQV);

        SDVariable gKp4Small = AttentionBpSupport.gqaUnRepeatSum(sameDiff, gKExp4, batch, numKvHeadsVar, headsPerKvHead, seqKV, headDim);
        SDVariable gVp4Small = AttentionBpSupport.gqaUnRepeatSum(sameDiff, gVExp4, batch, numKvHeadsVar, headsPerKvHead, seqKV, valueDim);

        SDVariable gradQuery = AttentionBpSupport.bhsdToBshd(gQp4);
        SDVariable gradKey = AttentionBpSupport.bhsdToBshd(gKp4Small);
        SDVariable gradValue = AttentionBpSupport.bhsdToBshd(gVp4Small);
        SDVariable gradGradOutput = AttentionBpSupport.bhsdToBshd(gGop4);

        return Arrays.asList(gradQuery, gradKey, gradValue, gradGradOutput);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        DataType first = dataTypes.get(0);
        Preconditions.checkState(first.isFPType(),
            "Input datatype must be a floating point type, got %s", first);
        // Returns gradients for query, key, value
        return Arrays.asList(first, first, first);
    }

    @Override
    public int getNumOutputs() {
        return 3;  // gradQuery, gradKey, gradValue
    }
}
