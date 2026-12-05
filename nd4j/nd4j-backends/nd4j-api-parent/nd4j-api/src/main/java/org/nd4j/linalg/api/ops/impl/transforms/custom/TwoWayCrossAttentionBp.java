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
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;

import java.util.Arrays;
import java.util.List;

/**
 * Backward pass for SAM-style Two-Way Cross Attention.
 *
 * Inputs:
 *   0-5: same as forward (tokenQ, tokenK, tokenV, imageQ, imageK, imageV)
 *   6: gradTokenOutput (upstream gradient for token output)
 *   7: gradImageOutput (upstream gradient for image output)
 *
 * Float args:
 *   0: scale factor (default: 1/sqrt(embedDim))
 *
 * Outputs:
 *   0: dL/dTokenQuery
 *   1: dL/dTokenKey
 *   2: dL/dTokenValue
 *   3: dL/dImageQuery
 *   4: dL/dImageKey
 *   5: dL/dImageValue
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class TwoWayCrossAttentionBp extends DynamicCustomOp {

    private double scale = 0.0;

    public TwoWayCrossAttentionBp(SameDiff sameDiff,
                                   SDVariable tokenQuery, SDVariable tokenKey, SDVariable tokenValue,
                                   SDVariable imageQuery, SDVariable imageKey, SDVariable imageValue,
                                   SDVariable gradTokenOut, SDVariable gradImageOut) {
        super(null, sameDiff, new SDVariable[]{tokenQuery, tokenKey, tokenValue,
                imageQuery, imageKey, imageValue, gradTokenOut, gradImageOut}, false);
    }

    public TwoWayCrossAttentionBp(SameDiff sameDiff,
                                   SDVariable tokenQuery, SDVariable tokenKey, SDVariable tokenValue,
                                   SDVariable imageQuery, SDVariable imageKey, SDVariable imageValue,
                                   SDVariable gradTokenOut, SDVariable gradImageOut,
                                   double scale) {
        super(null, sameDiff, new SDVariable[]{tokenQuery, tokenKey, tokenValue,
                imageQuery, imageKey, imageValue, gradTokenOut, gradImageOut}, false);
        this.scale = scale;
        if (scale > 0) addTArgument(scale);
    }

    @Override
    public String opName() {
        return "two_way_cross_attention_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable tokenQuery = arg(0);
        SDVariable tokenKey = arg(1);
        SDVariable tokenValue = arg(2);
        SDVariable imageQuery = arg(3);
        SDVariable imageKey = arg(4);
        SDVariable imageValue = arg(5);
        SDVariable gradTokenOut = arg(6);
        SDVariable gradImageOut = arg(7);

        // resolvedScale = 1/sqrt(dK): dK is tokenQuery's own last axis, read as a graph value via
        // sizeAt (negative-dim-normalized against the runtime rank) rather than a Java double
        // computed from a static shape read; `scale` itself (the op's explicit-override config)
        // stays a Java double since it is a genuine static hyperparameter, not an extent.
        SDVariable resolvedScale = scale > 0
                ? sameDiff.constant(scale)
                : sameDiff.constant(1.0).div(sameDiff.math().sqrt(sameDiff.sizeAt(tokenQuery, -1).castTo(DataType.DOUBLE)));

        // Direction 1 (token attends to image): tokenOut = softmax(scale * tokenQ @ imageK^T) @
        // imageV produces (dTokenQ, dImageK, dImageV); direction 2 (image attends to token) is
        // the same shape of computation with the token/image roles swapped, producing
        // (dImageQ, dTokenK, dTokenV) - see helpers::twoWayCrossAttentionBpSingle (CPU) for both.
        // Second order: differentiate each direction's own matmul/softmax/matmul_bp chain again,
        // exactly as DotProductAttentionBp.doDiff above (same formulas, no mask, Q@K^T layout).
        SDVariable[] dir1 = crossAttentionDirectionBackward(tokenQuery, imageKey, imageValue, gradTokenOut,
                grad.get(0), grad.get(4), grad.get(5), resolvedScale);
        SDVariable[] dir2 = crossAttentionDirectionBackward(imageQuery, tokenKey, tokenValue, gradImageOut,
                grad.get(3), grad.get(1), grad.get(2), resolvedScale);

        SDVariable dTokenQ = dir1[0];
        SDVariable dImageK = dir1[1];
        SDVariable dImageV = dir1[2];
        SDVariable dGradTokenOut = dir1[3];
        SDVariable dImageQ = dir2[0];
        SDVariable dTokenK = dir2[1];
        SDVariable dTokenV = dir2[2];
        SDVariable dGradImageOut = dir2[3];

        return Arrays.asList(dTokenQ, dTokenK, dTokenV, dImageQ, dImageK, dImageV, dGradTokenOut, dGradImageOut);
    }

    /**
     * Second-order backward of one direction's out = softmax(scale * Q @ K^T) @ V, given
     * upstream gradients (uQ, uK, uV) on this bp's own (dQ, dK, dV) outputs for that direction.
     * Returns {gradQ, gradK, gradV, gradEps}.
     */
    private SDVariable[] crossAttentionDirectionBackward(SDVariable q, SDVariable k, SDVariable v,
                                                           SDVariable eps, SDVariable uQ, SDVariable uK,
                                                           SDVariable uV, SDVariable scaleFactor) {
        // softmax over the last axis regardless of rank (confirmed against softmax.cpp's
        // negative-dim normalization), never a Java int from q's (possibly unresolved ARRAY)
        // static shape.
        int axis = -1;
        SDVariable logits = q.mmul(null, k, new MMulTranspose(false, true, false)).mul(scaleFactor);
        SDVariable p = sameDiff.nn().softmax(logits, axis);

        MmulBp pvBp = new MmulBp(sameDiff, p, v, eps);
        SDVariable dP = pvBp.outputVariables()[0];
        SDVariable rowSum = p.mul(dP).sum(true, axis);
        SDVariable g = p.mul(dP.sub(rowSum));
        SDVariable dS = g.mul(scaleFactor);

        MmulBp qkBp = new MmulBp(sameDiff, q, k, dS, new MMulTranspose(false, true, false));
        List<SDVariable> qkGrads = qkBp.doDiff(Arrays.asList(uQ, uK));
        SDVariable gradQFromQK = qkGrads.get(0);
        SDVariable gradKFromQK = qkGrads.get(1);
        SDVariable gradDSFromQK = qkGrads.get(2);

        SDVariable gradG = gradDSFromQK.mul(scaleFactor);
        SDVariable tAlongAxis = p.mul(gradG).sum(true, axis);
        SDVariable gradPFromG = gradG.mul(dP.sub(rowSum)).sub(tAlongAxis.mul(dP));
        SDVariable gradDPFromG = new SoftmaxBp(sameDiff, logits, gradG, p, axis).outputVariable();

        List<SDVariable> pvGrads = pvBp.doDiff(Arrays.asList(gradDPFromG, uV));
        SDVariable gradPFromPV = pvGrads.get(0);
        SDVariable gradV = pvGrads.get(1);
        SDVariable gradEps = pvGrads.get(2);

        SDVariable gradPTotal = gradPFromG.add(gradPFromPV);
        SDVariable gradLogits = new SoftmaxBp(sameDiff, logits, gradPTotal, p, axis).outputVariable();
        SDVariable gradLogitsRaw = gradLogits.mul(scaleFactor);
        SDVariable[] qkFromLogits = new MmulBp(sameDiff, q, k, gradLogitsRaw, new MMulTranspose(false, true, false))
                .outputVariables();

        SDVariable gradQ = gradQFromQK.add(qkFromLogits[0]);
        SDVariable gradK = gradKFromQK.add(qkFromLogits[1]);
        return new SDVariable[]{gradQ, gradK, gradV, gradEps};
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt, dt, dt, dt, dt);
    }

    @Override
    public int getNumOutputs() {
        return 6;
    }
}
