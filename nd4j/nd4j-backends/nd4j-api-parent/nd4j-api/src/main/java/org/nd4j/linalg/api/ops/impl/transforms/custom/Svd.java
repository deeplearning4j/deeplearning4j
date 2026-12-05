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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.common.util.ArrayUtil;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class Svd extends DynamicCustomOp {
    public static final int DEFAULT_SWITCHNUM = 128;

    private boolean fullUV;
    private boolean computeUv;
    private int switchNum;

    public Svd(){ }

    public Svd(INDArray input, boolean full_matrices, INDArray s, INDArray u, INDArray v) {
        inputArguments.add(input);
        fullUV = full_matrices;
        computeUv = true;
        switchNum = DEFAULT_SWITCHNUM;


        outputArguments.add(s);
        outputArguments.add(u);
        outputArguments.add(v);

        addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUv), switchNum);
    }

    public Svd(SameDiff sd, SDVariable input, boolean fullUV, boolean computeUv) {
        this(sd, input, fullUV, computeUv, DEFAULT_SWITCHNUM);
    }

    public Svd(SameDiff sd, SDVariable input, boolean fullUV, boolean computeUv, int switchNum){
        super(sd, new SDVariable[]{input}, false);
        this.fullUV = fullUV;
        this.computeUv = computeUv;
        this.switchNum = switchNum;
        addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUv), switchNum);
    }

    public Svd(INDArray input, boolean fullUV, boolean computeUV, int switchNum) {
        addInputArgument(input);
        this.computeUv = computeUV;
        this.fullUV = fullUV;
        this.switchNum = switchNum;
        addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUV), switchNum);
    }

    @Override
    public String opName(){
        return "svd";
    }

    @Override
    public String tensorflowName() {
        return "Svd";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        this.fullUV = attributesForNode.get("full_matrices").getB();
        this.computeUv = attributesForNode.get("compute_uv").getB();
        this.switchNum = 16;
        addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUv), switchNum);
    }

    /**
     * The native op reads its flags as INT_ARG(0) fullUV, INT_ARG(1) calcUV, INT_ARG(2) switchNum and no B_ARG.
     * An op built from its arguments alone (the framework importers add the i-args to a default-constructed op)
     * must take the flags from there: computeUv decides how many outputs the op has.
     */
    @Override
    public void configureFromArguments() {
        if(iArguments.size() > 0)
            fullUV = iArguments.get(0) != 0;
        if(iArguments.size() > 1)
            computeUv = iArguments.get(1) != 0;
        if(iArguments.size() > 2)
            switchNum = iArguments.get(2).intValue();
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        super.setPropertiesForFunction(properties);
        boolean changed = false;
        Boolean full = getBooleanFromProperty("fullUV", properties);
        if(full != null) {
            fullUV = full;
            changed = true;
        }
        Boolean compute = getBooleanFromProperty(properties.containsKey("calcUV") ? "calcUV" : "computeUv", properties);
        if(compute != null) {
            computeUv = compute;
            changed = true;
        }
        Integer switchValue = getIntValueFromProperty("switchNum", properties);
        if(switchValue != null) {
            switchNum = switchValue;
            changed = true;
        }
        if(changed) {
            iArguments.clear();
            addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUv), switchNum);
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        // Standard square/full-rank SVD adjoint (Giles 2008 "An extended collection of matrix
        // derivative results for forward and reverse mode AD" S4.3; Townsend 2016). Derived here from
        // scratch via the orthogonal change of basis M := U^T dA V (U^T dU, V^T dV are skew-symmetric
        // since U,V are orthogonal) and cross-checked numerically against a direct 2x2 first-order
        // perturbation of a diagonal A (both the diag(Sbar) term and the U/V skew terms matched the
        // true Jacobian exactly, with NO extra factor-of-2 despite that being the naive result of a
        // careless adjoint derivation). For square, full-rank A = U S V^T:
        //   F_ij = 1/(s_j^2 - s_i^2)  (i!=j, 0 on the diagonal)
        //   Mbar = diag(Sbar) + F o (U^T@Ubar - (U^T@Ubar)^T) @ diag(S) + diag(S) @ F o (V^T@Vbar - (V^T@Vbar)^T)
        //   Abar = U @ Mbar @ V^T
        // This needs U and V, so it requires computeUv=true; fullUV makes no difference for a square
        // input (full == reduced).
        if (!computeUv) {
            // Singular-value-only adjoint (Giles 2008 S4.3 special case Ubar=Vbar=0, since this op
            // variant has no U/V outputs to receive an upstream gradient on): Abar = U @ diag(Sbar) @ V^T.
            // U and V are not outputs of this op (getNumOutputs()==1 when computeUv=false), so recompute
            // them via a second, full Svd(computeUv=true) on the same input, respecting this op's own
            // fullUV/switchNum exactly as the forward configured them.
            SDVariable sBarOnly = i_v.get(0);
            Svd uvSvd = new Svd(sameDiff, arg(), fullUV, true, switchNum);
            SDVariable[] uvOuts = uvSvd.outputVariables();
            SDVariable uOnly = uvOuts[1];
            SDVariable vOnly = uvOuts[2];
            SDVariable diagSbarOnly = new MatrixDiag(sameDiff, sBarOnly, false).outputs().get(0);
            SDVariable aBarOnly = uOnly.mmul(diagSbarOnly).mmul(sameDiff.transpose(vOnly));
            return Collections.singletonList(aBarOnly);
        }
        SDVariable[] outs = outputVariables();
        SDVariable S = outs[0];
        SDVariable U = outs[1];
        SDVariable V = outs[2];
        SDVariable sBar = i_v.get(0);
        SDVariable uBar = i_v.get(1);
        SDVariable vBar = i_v.get(2);

        SDVariable s2Row = sameDiff.math().square(S).reshape(1, -1);
        SDVariable s2Col = sameDiff.math().square(S).reshape(-1, 1);
        SDVariable diffSq = s2Row.sub(s2Col); // (i,j) = s_j^2 - s_i^2

        SDVariable onesN = sameDiff.onesLike(S);
        SDVariable eyeN = new MatrixDiag(sameDiff, onesN, false).outputs().get(0);
        SDVariable fPlusEye = sameDiff.math().reciprocal(diffSq.add(eyeN));
        SDVariable F = fPlusEye.sub(eyeN);

        SDVariable gU = sameDiff.transpose(U).mmul(uBar);
        SDVariable gV = sameDiff.transpose(V).mmul(vBar);
        SDVariable skewU = gU.sub(sameDiff.transpose(gU));
        SDVariable skewV = gV.sub(sameDiff.transpose(gV));

        SDVariable diagS = new MatrixDiag(sameDiff, S, false).outputs().get(0);
        SDVariable diagSbar = new MatrixDiag(sameDiff, sBar, false).outputs().get(0);

        SDVariable term1 = F.mul(skewU).mmul(diagS);
        SDVariable term2 = diagS.mmul(F.mul(skewV));
        SDVariable mBar = diagSbar.add(term1).add(term2);

        SDVariable aBar = U.mmul(mBar).mmul(sameDiff.transpose(V));
        return Collections.singletonList(aBar);
    }

    @Override
    public int getNumOutputs(){
        return computeUv ? 3 : 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        if(computeUv){
            DataType d = dataTypes.get(0);
            return Arrays.asList(d, d, d);
        } else {
            return Collections.singletonList(dataTypes.get(0));
        }
    }
}
