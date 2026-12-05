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
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.List;


@NoArgsConstructor
public class DotProductAttentionBp extends DynamicCustomOp {

    private boolean scaled;

    public DotProductAttentionBp(SameDiff sameDiff, SDVariable queries, SDVariable keys, SDVariable values, SDVariable eps, SDVariable mask, boolean scaled) {
        super(null, sameDiff, mask == null ? new SDVariable[] {queries, keys, values, eps} : new SDVariable[] {queries, keys, values, eps, mask}, false);
        this.scaled = scaled;
        addIArgument(scaled ? 1 : 0);
    }

    @Override
    public String opName() {
        return "dot_product_attention_bp";
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!iArguments.isEmpty()) {
            this.scaled = iArguments.get(0) != 0;
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable queries = arg(0);
        SDVariable keys = arg(1);
        SDVariable values = arg(2);
        SDVariable epsVar = arg(3);
        SDVariable mask = args().length == 5 ? arg(4) : null;
        SDVariable uQ = grad.get(0);
        SDVariable uK = grad.get(1);
        SDVariable uV = grad.get(2);

        // softmaxDim is always the second-to-last axis of zm (zm shares queries' rank): -2 lets
        // softmax/sum/SoftmaxBp resolve it against the actual runtime rank below (confirmed
        // against softmax.cpp's negative-dim normalization) instead of reading queries' (possibly
        // unresolved ARRAY) static shape.
        int softmaxDim = -2;
        // factor = sqrt(dK): dK is keys' own second-to-last axis (the head/feature dim), read as
        // a graph value via sizeAt (also negative-dim-normalized against the runtime rank), never
        // a Java double computed from a static shape read.
        SDVariable factor = scaled
                ? sameDiff.math().sqrt(sameDiff.sizeAt(keys, -2).castTo(DataType.DOUBLE))
                : sameDiff.constant(1.0);

        // dot_product_attention_bp recomputes the forward pass from scratch (queries/keys/values
        // only, no cached weights) rather than receiving it, so the second-order gradient has to
        // reconstruct the same chain as real graph nodes before it can be differentiated again.
        SDVariable z = keys.mmul(null, queries, new MMulTranspose(true, false, false)); // K^T @ Q
        SDVariable zs = scaled ? z.div(factor) : z;
        SDVariable zm = zs;
        if (mask != null) {
            // The mask reshape target is concat([B], ones(rank(queries)-3), [Tk], [1]), built from
            // graph values: rank-3 queries (no heads axis) give [B,Tk,1], rank-4 (per-head, from
            // MultiHeadDotProductAttentionBp) give [B,1,Tk,1], and any rank>=3 extends the same
            // way. A static rank read cannot resolve an ARRAY-typed queries. B and Tk are gathered
            // from sd.shape(mask) at its structural indices 0 and 1.
            SDVariable maskShapeVec = sameDiff.shape(mask);
            SDVariable bDim = sameDiff.gather(maskShapeVec, new int[]{0}, 0);
            SDVariable tkDim = sameDiff.gather(maskShapeVec, new int[]{1}, 0);
            SDVariable numOnes = sameDiff.rank(queries).sub(sameDiff.constant(3L));
            SDVariable onesBlock = sameDiff.fill(sameDiff.reshape(numOnes, 1L), DataType.INT64, 1.0);
            SDVariable trailingOne = sameDiff.constant(Nd4j.createFromArray(1L));
            SDVariable maskShape = sameDiff.concat(0, bDim, onesBlock, tkDim, trailingOne);
            SDVariable reshapedMask = mask.reshape(maskShape);
            SDVariable maskComplement = reshapedMask.rsub(1.0).mul(3.4028235e+38);
            zm = zs.sub(maskComplement);
        }
        SDVariable w = sameDiff.nn().softmax(zm, softmaxDim);
        MmulBp valuesWeightsBp = new MmulBp(sameDiff, values, w, epsVar);
        SDVariable dLdwFwd = valuesWeightsBp.outputVariables()[1];
        SDVariable d = new SoftmaxBp(sameDiff, zm, dLdwFwd, w, softmaxDim).outputVariable();
        SDVariable ds = scaled ? d.div(factor) : d;

        // Backward through dLdk = queries @ ds^T and dLdq = keys @ ds (matmul_bp's own "direct
        // matmul" backward rule, dL/dA=matmul(gZ,B,tR,!tB,tA), dL/dB=matmul(A,gZ,!tA,tR,tB)).
        SDVariable gradKFromDLdq = uQ.mmul(null, ds, new MMulTranspose(false, true, false));   // uQ @ ds^T
        SDVariable gradDsFromDLdq = keys.mmul(null, uQ, new MMulTranspose(true, false, false)); // K^T @ uQ
        SDVariable gradQFromDLdk = uK.mmul(null, ds, MMulTranspose.allFalse());                 // uK @ ds
        SDVariable gradDsFromDLdk = queries.mmul(null, uK, new MMulTranspose(true, false, true)); // uK^T @ Q

        SDVariable gradDs = gradDsFromDLdq.add(gradDsFromDLdk);
        SDVariable gradD = scaled ? gradDs.div(factor) : gradDs;

        // softmax_bp's own formula is D=W*(dLdw-U), U=sum(W*dLdw) over softmaxDim; its gradient
        // w.r.t. dLdw has that same form (so it is softmax_bp applied again, with gradD standing
        // in for dLdw), and its gradient w.r.t. W is dL/dW = gradD*(dLdw-U) - T*dLdw with
        // T=sum(W*gradD) (both derived directly from D's definition, index by index).
        SDVariable uAlongAxis = w.mul(dLdwFwd).sum(true, softmaxDim);
        SDVariable tAlongAxis = w.mul(gradD).sum(true, softmaxDim);
        SDVariable gradWFromD = gradD.mul(dLdwFwd.sub(uAlongAxis)).sub(tAlongAxis.mul(dLdwFwd));
        SDVariable gradDLdwFromD = new SoftmaxBp(sameDiff, zm, gradD, w, softmaxDim).outputVariable();

        // Backward through (dLdv,dLdw)=matmul_bp(values,w,eps): reuse matmul_bp's own
        // second-order formula (MmulBp.doDiff, implemented above) for its gradient w.r.t.
        // (values, w, eps) given upstream grads on its two outputs.
        List<SDVariable> vwEpsGrads = valuesWeightsBp.doDiff(Arrays.asList(uV, gradDLdwFromD));
        SDVariable gradV = vwEpsGrads.get(0);
        SDVariable gradWFromMatmulBp = vwEpsGrads.get(1);
        SDVariable gradEps = vwEpsGrads.get(2);

        SDVariable gradW = gradWFromD.add(gradWFromMatmulBp);

        // Backward through w = softmax(zm): a plain (first-order) softmax backward.
        SDVariable gradZm = new SoftmaxBp(sameDiff, zm, gradW, w, softmaxDim).outputVariable();
        // zm = zs - maskComplement, and maskComplement does not depend on zs, so the gradient
        // passes straight through to zs; mask itself keeps the established convention of the
        // forward/first-order ops here (dot_product_attention_bp never produces a mask gradient
        // either), so it is not accumulated into gradZm.
        SDVariable gradZs = gradZm;
        SDVariable gradZ = scaled ? gradZs.div(factor) : gradZs;

        // Backward through z = matmul(keys,queries,transX=true) (matmul backward rule again).
        SDVariable gradKFromZ = gradZ.mmul(null, queries, new MMulTranspose(false, true, true)); // Q @ gradZ^T
        SDVariable gradQFromZ = keys.mmul(null, gradZ, MMulTranspose.allFalse());                 // K @ gradZ

        SDVariable gradQ = gradQFromDLdk.add(gradQFromZ);
        SDVariable gradK = gradKFromDLdq.add(gradKFromZ);

        if (mask == null) {
            return Arrays.asList(gradQ, gradK, gradV, gradEps);
        }
        return Arrays.asList(gradQ, gradK, gradV, gradEps, sameDiff.zerosLike(mask));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 4 || dataTypes.size() == 5), "Expected 4 or 5 input datatypes, got %s", dataTypes);
        // Auto-promote to the join (ADR-0166, DataType.resultType) of every input's FP type.
        DataType outputType = dataTypes.get(0);
        for( int i = 0; i < dataTypes.size(); i++) {
            Preconditions.checkState(dataTypes.get(i).isFPType(), "Input %s datatype must be a floating point type, got dataypes %s", dataTypes);
            outputType = outputType.resultType(dataTypes.get(i));
        }

        return Arrays.asList(outputType, outputType, outputType);
    }
}
