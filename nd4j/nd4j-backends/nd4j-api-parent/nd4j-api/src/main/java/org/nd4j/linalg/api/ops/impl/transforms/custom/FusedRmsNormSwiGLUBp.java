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

import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Backward pass for Fused RMS Norm + SwiGLU Operation
 *
 * Computes gradients for:
 * - input [..., hidden_dim], rank 2 or more
 * - gamma [hidden_dim]
 * - wGate [hidden_dim, intermediate_dim]
 * - wUp [hidden_dim, intermediate_dim]
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class FusedRmsNormSwiGLUBp extends DynamicCustomOp {

    private double epsilon = 1e-5;

    public FusedRmsNormSwiGLUBp(SameDiff sameDiff, SDVariable input, SDVariable gamma,
                                SDVariable wGate, SDVariable wUp, SDVariable gradOut, double epsilon) {
        super(null, sameDiff, new SDVariable[]{input, gamma, wGate, wUp, gradOut}, false);
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    /**
     * Pass all four gradient arrays, or none to let the op allocate them.
     */
    public FusedRmsNormSwiGLUBp(INDArray input, INDArray gamma, INDArray wGate, INDArray wUp, INDArray gradOut,
                                INDArray gradInput, INDArray gradGamma, INDArray gradWGate, INDArray gradWUp,
                                double epsilon) {
        super(new INDArray[]{input, gamma, wGate, wUp, gradOut},
              buildOutputs(gradInput, gradGamma, gradWGate, gradWUp));
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    private static INDArray[] buildOutputs(INDArray gradInput, INDArray gradGamma, INDArray gradWGate,
                                           INDArray gradWUp) {
        INDArray[] outputs = {gradInput, gradGamma, gradWGate, gradWUp};
        long provided = Arrays.stream(outputs).filter(Objects::nonNull).count();
        if (provided == 0) {
            return null;
        }
        Preconditions.checkArgument(provided == outputs.length,
                "fused_rms_norm_swiglu_bp takes all four gradient arrays or none; got %s of 4", provided);
        return outputs;
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (tArguments.size() > 0) {
            this.epsilon = tArguments.get(0);
        }
    }

    @Override
    public String opName() {
        return "fused_rms_norm_swiglu_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // Outputs: gradInput, gradGamma, gradWGate, gradWUp, each in its own operand's dtype
        // (gamma and the weights may be a different float type than the input) -- the native
        // shape function allocates and widens (e.g. to DOUBLE when an operand is DOUBLE) that way.
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1), inputDataTypes.get(2),
                inputDataTypes.get(3));
    }

    @Override
    public int getNumOutputs() {
        return 4;
    }

    /**
     * fused_rms_norm_swiglu_bp(x,gamma,wGate,wUp,gradOut) recomputes r=rsqrt(mean(x^2)+eps),
     * normalized=x*r, n=normalized*gamma, gate=n@wGate, up=n@wUp, s=sigmoid(gate), then the
     * silu-gate backward (native activation_mul.h): with h=s*(1+gate*(1-s))
     * (={@link SiLUBp}'s f), gradUp=gradOut*gate*s, gradGate=gradOut*up*h; dn=gradGate@wGate^T
     * +gradUp@wUp^T; (gradInput,gradGamma)=the exact {@link RmsNormBp} with-gamma formula on
     * (x,dn,gamma); gradWGate=n^T@gradGate, gradWUp=n^T@gradUp. Second order is a plain
     * reverse-mode pass over that recomputed graph seeded with dZx/dZgamma/dZwg/dZwu (upstream
     * grads for gradInput/gradGamma/gradWGate/gradWUp):
     * - the (x,dn,gamma)-&gt;(gradInput,gradGamma) node is exactly {@link RmsNormBp}'s own
     *   with-gamma second-order case (dn playing dy's role), computed via
     *   {@link RmsNormSecondOrder#withGamma} rather than re-derived, and produces
     *   dL/dx_viaDx, dL/dx_viaGamma, dL/ddn and the dL/dgamma contribution from this path.
     * - dn's two matmuls and gradWGate/gradWUp's two matmuls push adjoints onto gradGate/
     *   gradUp/wGate/wUp via the same matmul-transpose backward rules used throughout this
     *   family ({@link RmsNormLinearBp}).
     * - the silu-gate node's own second derivative needs h and h'=s*(1-s)*(2+gate*(1-2s))
     *   (={@link SiLUBp}'s f'): adj(gate)=adj(gradUp)*gradOut*h+adj(gradGate)*gradOut*up*h',
     *   adj(up)=adj(gradGate)*gradOut*h, dL/dgradOut=adj(gradUp)*gate*s+adj(gradGate)*up*h.
     * - gate=n@wGate and up=n@wUp close n's adjoint, n=normalized*gamma adds the remaining
     *   dL/dgamma contribution, and normalized=x*r / r=rsqrt(mean(x^2)+eps) close x's adjoint
     *   exactly as in {@link RmsNormLinearBp}.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable gamma = arg(1);
        SDVariable wGate = arg(2);
        SDVariable wUp = arg(3);
        SDVariable gradOut = arg(4);
        double epsilon = tArguments.get(0);

        SDVariable dZx = f1.get(0);
        SDVariable dZgamma = f1.get(1);
        SDVariable dZwg = f1.get(2);
        SDVariable dZwu = f1.get(3);

        long[] lastDim = {-1};
        SDVariable lastDimSize = sameDiff.sizeAt(x, -1).castTo(x.dataType());

        SDVariable r = RmsNormSecondOrder.computeR(sameDiff, x, epsilon);
        SDVariable r3 = r.mul(r).mul(r);
        SDVariable normalized = x.mul(r);
        SDVariable n = normalized.mul(gamma);
        SDVariable gate = sameDiff.mmul(n, wGate, false, false, false);
        SDVariable up = sameDiff.mmul(n, wUp, false, false, false);
        SDVariable s = sameDiff.nn.sigmoid(gate);
        SDVariable h = s.mul(gate.mul(s.rsub(1.0)).add(1.0));
        SDVariable sigDeriv = s.mul(s.rsub(1.0));
        SDVariable oneMinus2s = s.mul(-2.0).add(1.0);
        SDVariable hPrime = sigDeriv.mul(gate.mul(oneMinus2s).add(2.0));

        SDVariable gG = gradOut.mul(up).mul(h);
        SDVariable gU = gradOut.mul(gate).mul(s);

        SDVariable dn = sameDiff.mmul(gG, wGate, false, true, false)
                .add(sameDiff.mmul(gU, wUp, false, true, false));

        // (x,dn,gamma) -> (gradInput,gradGamma): RmsNormBp's with-gamma second-order case.
        RmsNormSecondOrder.WithGammaResult res =
                RmsNormSecondOrder.withGamma(sameDiff, x, dn, gamma, dZx, dZgamma, epsilon);
        SDVariable dLddn = res.dLddy;

        // dn = gG@wGate^T + gU@wUp^T
        SDVariable adjGG_n9 = sameDiff.mmul(dLddn, wGate, false, false, false);
        SDVariable adjWGate_n9 = sameDiff.mmul(dLddn, gG, true, false, false);
        SDVariable adjGU_n9 = sameDiff.mmul(dLddn, wUp, false, false, false);
        SDVariable adjWUp_n9 = sameDiff.mmul(dLddn, gU, true, false, false);

        // gradWGate = n^T@gG, gradWUp = n^T@gU
        SDVariable adjN_wg = sameDiff.mmul(gG, dZwg, false, true, false);
        SDVariable adjGG_wg = sameDiff.mmul(n, dZwg, false, false, false);
        SDVariable adjN_wu = sameDiff.mmul(gU, dZwu, false, true, false);
        SDVariable adjGU_wu = sameDiff.mmul(n, dZwu, false, false, false);

        SDVariable adjGG = adjGG_n9.add(adjGG_wg);
        SDVariable adjGU = adjGU_n9.add(adjGU_wu);

        // gU = gradOut*gate*s, gG = gradOut*up*h
        SDVariable adjGate = adjGU.mul(gradOut).mul(h).add(adjGG.mul(gradOut).mul(up).mul(hPrime));
        SDVariable adjUp = adjGG.mul(gradOut).mul(h);
        SDVariable dLdGradOut = adjGU.mul(gate).mul(s).add(adjGG.mul(up).mul(h));

        // gate = n@wGate, up = n@wUp
        SDVariable adjN_gate = sameDiff.mmul(adjGate, wGate, false, true, false);
        SDVariable dLdWGate = adjWGate_n9.add(sameDiff.mmul(n, adjGate, true, false, false));
        SDVariable adjN_up = sameDiff.mmul(adjUp, wUp, false, true, false);
        SDVariable dLdWUp = adjWUp_n9.add(sameDiff.mmul(n, adjUp, true, false, false));

        SDVariable adjN = adjN_wg.add(adjN_wu).add(adjN_gate).add(adjN_up);

        // n = normalized*gamma
        SDVariable adjNormalized = adjN.mul(gamma);
        SDVariable dLdGamma = res.dLdgammaViaDx.add(
                NormSecondOrder.sumAllButChannel(sameDiff, x, gamma, adjN.mul(normalized), false));

        // normalized = x*r, r = rsqrt(mean(x^2)+eps)
        SDVariable adjX_n2 = adjNormalized.mul(r);
        SDVariable adjR = adjNormalized.mul(x).sum(true, lastDim);
        SDVariable adjX_n1 = adjR.mul(r3).mul(x).mul(lastDimSize.rdiv(-1.0));

        SDVariable dLdX = res.dLdxViaDx.add(res.dLdxViaGamma).add(adjX_n2).add(adjX_n1);

        return Arrays.asList(dLdX, dLdGamma, dLdWGate, dLdWUp, dLdGradOut);
    }
}
