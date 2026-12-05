/*
 *  ******************************************************************************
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
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Backward pass for fused RMSNorm + Linear projection.
 *
 * Input: 0: x [M,K], 1: gamma [K], 2: W [K,N], 3: gradOut [M,N]
 * TArgs: 0: epsilon
 * Output: 0: d_x [M,K], 1: d_gamma [K], 2: d_W [K,N]
 */
@NoArgsConstructor
public class RmsNormLinearBp extends DynamicCustomOp {

    public RmsNormLinearBp(SameDiff sd, SDVariable x, SDVariable gamma, SDVariable w,
                           SDVariable gradOut, double epsilon) {
        super(null, sd, new SDVariable[]{x, gamma, w, gradOut}, false);
        addTArgument(epsilon);
    }

    @Override
    public String opName() {
        return "rms_norm_linear_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1), inputDataTypes.get(2));
    }

    @Override
    public int getNumOutputs() {
        return 3;
    }

    /**
     * rms_norm_linear_bp(x,gamma,W,gradOut) recomputes r=rsqrt(mean(x^2)+eps),
     * normalized=x*r, scaled=normalized*gamma, then composes two matmul backward steps
     * (dScaled=gradOut@W^T, dW=scaled^T@gradOut) with an RMSNormCore backward
     * (dNormalized=dScaled*gamma, dGamma=batchsum(dScaled*normalized), dX=r*dNormalized-
     * r*normalized*mean(dNormalized*normalized)). Second order: this doDiff is a plain
     * reverse-mode pass over that same recomputed graph, seeded with dZx/dZgamma/dZw (the
     * upstream grads for dX/dGamma/dW) instead of 1, accumulating adjoints back through
     * every node to x, gamma, W, gradOut:
     * - dX's own node: adj(dNormalized)=K(dZx)=r*dZx-r*normalized*mean(dZx*normalized), which
     *   is exactly {@code rms_norm_bp(x,dZx,epsilon)}'s own no-gamma output (substitute
     *   normalized=x*r: r*dZx-x*r^3*mean(dZx*x) == RmsNormBp's a*r-x*r^3*sum(a*x)/N with
     *   a=dZx), so it is computed via {@link RmsNormBp} directly rather than re-derived;
     *   adj(normalized)+=
     *   -r*(mean(dNormalized*normalized)*dZx + mean(dZx*normalized)*dNormalized);
     *   adj(r)+=N*(mean(dZx*dNormalized)-mean(dNormalized*normalized)*mean(dZx*normalized)).
     * - dGamma's batchsum node seeds dScaled/normalized; dW's matmul node seeds scaled/
     *   gradOut (standard matmul-transpose backward rules) and that adjoint of scaled
     *   flows into normalized/gamma too.
     * - normalized=x*r and r=rsqrt(mean(x^2)+eps) close the loop back to x, with r's own
     *   adjoint contributing -r^3/N*x (the same rsqrt-of-mean-square derivative used
     *   throughout this family).
     * dGamma/dW never depend on bias-like terms here; every contribution above is additive
     * across the three seeded paths, matching how a real backward pass accumulates.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable gamma = arg(1);
        SDVariable w = arg(2);
        SDVariable gradOut = arg(3);
        double epsilon = tArguments.get(0);

        SDVariable dZx = f1.get(0);
        SDVariable dZgamma = f1.get(1);
        SDVariable dZw = f1.get(2);

        long[] lastDim = {-1};
        SDVariable lastDimSize = sameDiff.sizeAt(x, -1).castTo(x.dataType());

        SDVariable r = RmsNormSecondOrder.computeR(sameDiff, x, epsilon);
        SDVariable normalized = x.mul(r);
        SDVariable scaled = normalized.mul(gamma);
        SDVariable dScaled = sameDiff.mmul(gradOut, w, false, true, false);
        SDVariable dNormalized = dScaled.mul(gamma);

        SDVariable dSq = dNormalized.mul(normalized).mean(true, lastDim);
        SDVariable meanZNorm = dZx.mul(normalized).mean(true, lastDim);
        SDVariable meanZH = dZx.mul(dNormalized).mean(true, lastDim);

        SDVariable kDzx = new RmsNormBp(sameDiff, x, dZx, epsilon).outputVariable();

        SDVariable adjNormalized_n9 = r.mul(dSq.mul(dZx).add(meanZNorm.mul(dNormalized))).mul(-1.0);
        SDVariable adjR_n9 = meanZH.sub(dSq.mul(meanZNorm)).mul(lastDimSize);

        SDVariable adjDScaled_n7 = dZgamma.mul(normalized);
        SDVariable adjNormalized_n7 = dZgamma.mul(dScaled);

        SDVariable adjScaled_n5 = sameDiff.mmul(gradOut, dZw, false, true, false);
        SDVariable adjGradOut_n5 = sameDiff.mmul(scaled, dZw, false, false, false);

        SDVariable adjDScaled_n6 = kDzx.mul(gamma);
        SDVariable adjGamma_n6 = NormSecondOrder.sumAllButChannel(sameDiff, x, gamma, kDzx.mul(dScaled), false);

        SDVariable adjDScaled = adjDScaled_n7.add(adjDScaled_n6);

        SDVariable adjGradOut_n4 = sameDiff.mmul(adjDScaled, w, false, false, false);
        SDVariable dLdW = sameDiff.mmul(adjDScaled, gradOut, true, false, false);

        SDVariable adjNormalized_n3 = adjScaled_n5.mul(gamma);
        SDVariable adjGamma_n3 = NormSecondOrder.sumAllButChannel(sameDiff, x, gamma, adjScaled_n5.mul(normalized), false);

        SDVariable dLdGamma = adjGamma_n6.add(adjGamma_n3);
        SDVariable dLdGradOut = adjGradOut_n5.add(adjGradOut_n4);

        SDVariable adjNormalized = adjNormalized_n9.add(adjNormalized_n7).add(adjNormalized_n3);

        SDVariable adjX_n2 = adjNormalized.mul(r);
        SDVariable adjR_n2 = adjNormalized.mul(x).sum(true, lastDim);

        SDVariable adjR = adjR_n9.add(adjR_n2);
        SDVariable adjX_n1 = adjR.mul(r.mul(r).mul(r)).mul(x).mul(lastDimSize.rdiv(-1.0));

        SDVariable dLdX = adjX_n2.add(adjX_n1);

        return Arrays.asList(dLdX, dLdGamma, dLdW, dLdGradOut);
    }
}
