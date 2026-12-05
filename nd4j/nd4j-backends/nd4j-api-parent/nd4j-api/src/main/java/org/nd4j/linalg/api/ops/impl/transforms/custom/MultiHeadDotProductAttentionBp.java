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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;


@NoArgsConstructor
public class MultiHeadDotProductAttentionBp extends DynamicCustomOp {

    private boolean scaled;

    public MultiHeadDotProductAttentionBp(SameDiff sameDiff, SDVariable queries, SDVariable keys, SDVariable values,
                                                             SDVariable Wq, SDVariable Wk, SDVariable Wv, SDVariable Wo,
                                                             SDVariable eps, SDVariable mask,
                                          boolean scaled) {
        super(null, sameDiff,
                mask == null ? new SDVariable[] {queries, keys, values, Wq, Wk, Wv, Wo, eps}
                : new SDVariable[] {queries, keys, values, Wq, Wk, Wv, Wo, eps, mask}
                , false);
        this.scaled = scaled;
        addIArgument(scaled ? 1 : 0);
    }

    @Override
    public String opName() {
        return "multi_head_dot_product_attention_bp";
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if(iArguments.size() > 0)
            this.scaled = iArguments.get(0) > 0;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable queries = arg(0);
        SDVariable keys = arg(1);
        SDVariable values = arg(2);
        SDVariable Wq = arg(3);
        SDVariable Wk = arg(4);
        SDVariable Wv = arg(5);
        SDVariable Wo = arg(6);
        SDVariable epsVar = arg(7);
        SDVariable mask = args().length > 8 ? arg(8) : null;
        SDVariable uQ = grad.get(0);
        SDVariable uK = grad.get(1);
        SDVariable uV = grad.get(2);
        SDVariable uWq = grad.get(3);
        SDVariable uWk = grad.get(4);
        SDVariable uWv = grad.get(5);
        SDVariable uWo = grad.get(6);

        // batch/t/numHeads/hS/outSize were static shape reads; queries/Wq/Wk/Wv/Wo are routinely
        // ARRAY-typed (unresolved) in a real model, so every extent here is now a graph value
        // from sizeAt, and every reshape target built from them below uses stack() (or sd.shape()
        // when reshaping back to a variable's own original shape) instead of a literal long[].
        SDVariable batch = sameDiff.sizeAt(queries, 0);
        SDVariable t = sameDiff.sizeAt(queries, 2);
        SDVariable numHeads = sameDiff.sizeAt(Wv, 0);
        SDVariable hS = sameDiff.sizeAt(Wv, 1);
        SDVariable outSize = sameDiff.sizeAt(Wo, 1);

        // multi_head_dot_product_attention_bp (native) composes, in order: AttentionHelper::
        // multiHeadProject (reshape+permute+matmul) on queries/keys/values, dot_product_attention
        // on the projections, a matmul_bp against Wo, dot_product_attention_bp on the
        // projections, and AttentionHelper::multiHeadProjectBp (matmul_bp again) back onto
        // queries/Wq, keys/Wk, values/Wv. The second-order gradient reconstructs that exact
        // chain as real graph nodes and differentiates each matmul_bp/dot_product_attention_bp
        // step a second time by reusing MmulBp.doDiff/DotProductAttentionBp.doDiff (implemented
        // above), the same building blocks those ops are themselves made of.
        SDVariable[] q = multiHeadProjectForward(queries, Wq, batch, t, numHeads, hS);
        SDVariable[] k = multiHeadProjectForward(keys, Wk, batch, t, numHeads, hS);
        SDVariable[] v = multiHeadProjectForward(values, Wv, batch, t, numHeads, hS);
        SDVariable pq = q[0];
        SDVariable pk = k[0];
        SDVariable pv = v[0];

        SDVariable attnOut = new DotProductAttention(sameDiff, pq, pk, pv, mask, scaled, false).outputVariable();
        SDVariable attnContig = attnOut.permute(0, 3, 1, 2).reshape(sameDiff.stack(0, batch.mul(t), numHeads.mul(hS)));
        SDVariable epsPostReshape = epsVar.permute(0, 2, 1).reshape(sameDiff.stack(0, batch.mul(t), outSize));

        MmulBp woBp = new MmulBp(sameDiff, attnContig, Wo, epsPostReshape);
        SDVariable dLdPreWoFlat = woBp.outputVariables()[0];
        SDVariable dLdPreWo = dLdPreWoFlat.reshape(sameDiff.stack(0, batch, t, numHeads, hS)).permute(0, 2, 3, 1);

        DotProductAttentionBp coreBp = new DotProductAttentionBp(sameDiff, pq, pk, pv, dLdPreWo, mask, scaled);
        SDVariable[] coreOutputs = coreBp.outputVariables(); // [dLdPQ, dLdPK, dLdPV]

        // Step I: for each of Q/K/V, backprop (upstream input grad, upstream weight grad) through
        // AttentionHelper::multiHeadProjectBp's own matmul_bp (reused via MmulBp.doDiff a second
        // time) to get the total gradient flowing back into dLdPQ/dLdPK/dLdPV, plus this path's
        // own partial contribution to grad(projPrep)/grad(inputPrep).
        SDVariable[] qPathB = multiHeadProjectBpBackward(queries, Wq, coreOutputs[0], uQ, uWq, batch, t, numHeads, hS);
        SDVariable[] kPathB = multiHeadProjectBpBackward(keys, Wk, coreOutputs[1], uK, uWk, batch, t, numHeads, hS);
        SDVariable[] vPathB = multiHeadProjectBpBackward(values, Wv, coreOutputs[2], uV, uWv, batch, t, numHeads, hS);
        // qPathB = {gradDLdProjectedTotal, gradProjPrepFromPathB, gradInputPrepFromPathB}

        // Step II: backprop those totals through dot_product_attention_bp's own second-order
        // formula (DotProductAttentionBp.doDiff, implemented above) to reach pq/pk/pv and
        // dLdPreWo.
        List<SDVariable> coreGrads = coreBp.doDiff(Arrays.asList(qPathB[0], kPathB[0], vPathB[0]));
        SDVariable gradDLdPreWoTotal = coreGrads.get(3);
        SDVariable gradDLdPreWoFlat = gradDLdPreWoTotal.permute(0, 3, 1, 2).reshape(sameDiff.stack(0, batch.mul(t), numHeads.mul(hS)));

        // Step III: backprop (that, uWo) through matmul_bp(attnContig, Wo, epsPostReshape),
        // reusing MmulBp.doDiff a second time again.
        List<SDVariable> woGrads = woBp.doDiff(Arrays.asList(gradDLdPreWoFlat, uWo));
        SDVariable gradWo = woGrads.get(1);
        SDVariable gradEps = woGrads.get(2).reshape(sameDiff.stack(0, batch, t, outSize)).permute(0, 2, 1);
        SDVariable gradAttnOut = woGrads.get(0).reshape(sameDiff.stack(0, batch, t, numHeads, hS)).permute(0, 2, 3, 1);

        // Step IV: attnOut = dot_product_attention(pq,pk,pv,mask) is itself only a forward value
        // reconstruction, so grad w.r.t. it (from the Wo path above) needs its own ordinary
        // (first-order) attention backward, added to Step II's contribution.
        SDVariable[] extraGrads = new DotProductAttentionBp(sameDiff, pq, pk, pv, gradAttnOut, mask, scaled).outputVariables();
        SDVariable gradPq = coreGrads.get(0).add(extraGrads[0]);
        SDVariable gradPk = coreGrads.get(1).add(extraGrads[1]);
        SDVariable gradPv = coreGrads.get(2).add(extraGrads[2]);

        // Step V: backprop those through each projection's own forward matmul (first-order,
        // fresh MmulBp construction) and combine with Step I's path-B contribution.
        SDVariable[] qPathA = multiHeadProjectForwardBackward(q[1], q[2], gradPq, numHeads, hS, batch, t);
        SDVariable[] kPathA = multiHeadProjectForwardBackward(k[1], k[2], gradPk, numHeads, hS, batch, t);
        SDVariable[] vPathA = multiHeadProjectForwardBackward(v[1], v[2], gradPv, numHeads, hS, batch, t);

        SDVariable gradQueries = (qPathA[1].add(qPathB[2])).reshape(sameDiff.stack(0, sameDiff.sizeAt(Wq, 2), batch, t)).permute(1, 0, 2);
        SDVariable gradKeys = (kPathA[1].add(kPathB[2])).reshape(sameDiff.stack(0, sameDiff.sizeAt(Wk, 2), batch, t)).permute(1, 0, 2);
        SDVariable gradValues = (vPathA[1].add(vPathB[2])).reshape(sameDiff.stack(0, sameDiff.sizeAt(Wv, 2), batch, t)).permute(1, 0, 2);
        // reshape to each weight's own current shape (a no-op on the actual values, just a
        // shape assertion) instead of a static Wq/Wk/Wv.getShape() read.
        SDVariable gradWq = (qPathA[0].add(qPathB[1])).reshape(sameDiff.shape(Wq));
        SDVariable gradWk = (kPathA[0].add(kPathB[1])).reshape(sameDiff.shape(Wk));
        SDVariable gradWv = (vPathA[0].add(vPathB[1])).reshape(sameDiff.shape(Wv));

        List<SDVariable> result = new ArrayList<>();
        result.add(gradQueries);
        result.add(gradKeys);
        result.add(gradValues);
        result.add(gradWq);
        result.add(gradWk);
        result.add(gradWv);
        result.add(gradWo);
        result.add(gradEps);
        if (mask != null) {
            result.add(sameDiff.zerosLike(mask));
        }
        return result;
    }

    /** {projected[batch,numHeads,hS,T], inputPrep[nIn,batch*T], projPrep[numHeads*hS,nIn]} */
    private SDVariable[] multiHeadProjectForward(SDVariable input, SDVariable projMatrix,
                                                   SDVariable batch, SDVariable t, SDVariable numHeads, SDVariable hS) {
        SDVariable nIn = sameDiff.sizeAt(projMatrix, 2);
        SDVariable inputPrep = input.permute(1, 0, 2).reshape(sameDiff.stack(0, nIn, batch.mul(t)));
        SDVariable projPrep = projMatrix.reshape(sameDiff.stack(0, numHeads.mul(hS), nIn));
        SDVariable projectedFlat = projPrep.mmul(null, inputPrep, MMulTranspose.allFalse());
        SDVariable projected = projectedFlat.reshape(sameDiff.stack(0, numHeads, hS, batch, t)).permute(2, 0, 1, 3);
        return new SDVariable[]{projected, inputPrep, projPrep};
    }

    /**
     * Backprop (upstreamGradInput, upstreamGradProjMatrix) through AttentionHelper::
     * multiHeadProjectBp's matmul_bp(projPrep,inputPrep,epsReshaped), reusing MmulBp.doDiff.
     * Returns {gradDLdProjectedTotal, gradProjPrepFromThisPath, gradInputPrepFromThisPath}.
     */
    private SDVariable[] multiHeadProjectBpBackward(SDVariable input, SDVariable projMatrix,
                                                      SDVariable dLdProjected, SDVariable upstreamGradInput,
                                                      SDVariable upstreamGradProjMatrix,
                                                      SDVariable batch, SDVariable t, SDVariable numHeads, SDVariable hS) {
        SDVariable nIn = sameDiff.sizeAt(projMatrix, 2);
        SDVariable inputPrepShape = sameDiff.stack(0, nIn, batch.mul(t));
        SDVariable projPrepShape = sameDiff.stack(0, numHeads.mul(hS), nIn);
        SDVariable inputPrep = input.permute(1, 0, 2).reshape(inputPrepShape);
        SDVariable projPrep = projMatrix.reshape(projPrepShape);
        SDVariable epsReshaped = dLdProjected.permute(1, 2, 0, 3).reshape(sameDiff.stack(0, numHeads.mul(hS), batch.mul(t)));

        MmulBp projInputBp = new MmulBp(sameDiff, projPrep, inputPrep, epsReshaped);
        SDVariable gradDLdProjPrep = upstreamGradProjMatrix.reshape(projPrepShape);
        SDVariable gradDLdInputPrep = upstreamGradInput.permute(1, 0, 2).reshape(inputPrepShape);
        List<SDVariable> projInputGrads = projInputBp.doDiff(Arrays.asList(gradDLdProjPrep, gradDLdInputPrep));
        SDVariable gradProjPrepFromPathB = projInputGrads.get(0);
        SDVariable gradInputPrepFromPathB = projInputGrads.get(1);
        SDVariable gradEpsReshaped = projInputGrads.get(2);
        SDVariable gradDLdProjectedTotal = gradEpsReshaped.reshape(sameDiff.stack(0, numHeads, hS, batch, t)).permute(2, 0, 1, 3);
        return new SDVariable[]{gradDLdProjectedTotal, gradProjPrepFromPathB, gradInputPrepFromPathB};
    }

    /**
     * Backprop gradProjectedTotal through the forward matmul(projPrep,inputPrep) itself
     * (first-order, plain MmulBp construction). Returns {gradProjPrep, gradInputPrep}.
     */
    private SDVariable[] multiHeadProjectForwardBackward(SDVariable inputPrep, SDVariable projPrep,
                                                           SDVariable gradProjectedTotal,
                                                           SDVariable numHeads, SDVariable hS, SDVariable batch, SDVariable t) {
        SDVariable gradProjectedFlat = gradProjectedTotal.permute(1, 2, 0, 3).reshape(sameDiff.stack(0, numHeads.mul(hS), batch.mul(t)));
        SDVariable[] out = new MmulBp(sameDiff, projPrep, inputPrep, gradProjectedFlat).outputVariables();
        return new SDVariable[]{out[0], out[1]};
    }



    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 8 || dataTypes.size() == 9), "Expected 8 or 9 input datatypes, got %s", dataTypes);
        // Auto-promote to the join (ADR-0166, DataType.resultType) of every input's FP type.
        DataType outputType = dataTypes.get(0);
        for( int i=0; i<dataTypes.size(); i++ ) {
            Preconditions.checkState(dataTypes.get(i).isFPType(), "Input %s datatype must be a floating point type, got datypes %s", dataTypes);
            outputType = outputType.resultType(dataTypes.get(i));
        }

        return Arrays.asList(outputType, outputType, outputType, outputType, outputType, outputType, outputType);
    }
}
