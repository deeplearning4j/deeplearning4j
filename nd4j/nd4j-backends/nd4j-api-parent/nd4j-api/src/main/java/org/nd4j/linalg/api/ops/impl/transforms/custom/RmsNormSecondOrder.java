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

/**
 * Shared second-order adjoint math for the RMS-norm family ({@link RmsNormBp},
 * {@link RmsNormLinearBp}, {@link FusedRmsNormSwiGLUBp}): the
 * {@code r=rsqrt(mean(x^2)+eps)} core and {@link RmsNormBp}'s own with-gamma
 * second-order case, reused verbatim wherever that exact node recurs. Every
 * extent comes from a {@code sizeAt}/-1 graph value rather than a Java-side
 * shape read (a bp op's inputs are ARRAY-typed SameDiff variables in a real
 * model, and {@code SDVariable.getShape()} returns null for those).
 */
final class RmsNormSecondOrder {

    private RmsNormSecondOrder() {
    }

    static final long[] LAST_DIM = {-1};

    /** {@code r = 1/sqrt(mean(x^2, lastAxis) + eps)}. */
    static SDVariable computeR(SameDiff sd, SDVariable x, double epsilon) {
        return sd.math.sqrt(x.mul(x).mean(true, LAST_DIM).add(epsilon)).rdiv(1.0);
    }

    /**
     * Disaggregated result of {@link RmsNormBp}'s own with-gamma second-order
     * case, split into its via-dx/via-gamma components so a caller that embeds
     * this exact node inside a larger graph ({@link FusedRmsNormSwiGLUBp}) can
     * add further contributions from its own surrounding nodes before
     * combining into a final dL/dx; {@link RmsNormBp} itself combines
     * immediately via {@link #dLdx()}.
     */
    static final class WithGammaResult {
        final SDVariable dLdxViaDx;
        final SDVariable dLdxViaGamma;
        final SDVariable dLddy;
        final SDVariable dLdgammaViaDx;

        WithGammaResult(SDVariable dLdxViaDx, SDVariable dLdxViaGamma, SDVariable dLddy, SDVariable dLdgammaViaDx) {
            this.dLdxViaDx = dLdxViaDx;
            this.dLdxViaGamma = dLdxViaGamma;
            this.dLddy = dLddy;
            this.dLdgammaViaDx = dLdgammaViaDx;
        }

        SDVariable dLdx() {
            return dLdxViaDx.add(dLdxViaGamma);
        }
    }

    /**
     * {@code rms_norm_bp(x,dy,gamma)}'s own with-gamma second-order case: given
     * {@code (x,dy,gamma)} and the upstream gradients {@code (dZdx,dZgamma)}
     * for its own {@code (dLdx,dLdgamma)} outputs, returns the disaggregated
     * contributions to {@code (dLdx,dLddy,dLdgamma)}. {@code dy} plays the role
     * of the op's own second (gradOut) input -- the caller supplies whatever
     * upstream quantity that is in its own graph (a direct input for
     * {@link RmsNormBp}, {@code dn} for {@link FusedRmsNormSwiGLUBp}).
     */
    static WithGammaResult withGamma(SameDiff sd, SDVariable x, SDVariable dy, SDVariable gamma,
                                      SDVariable dZdx, SDVariable dZgamma, double epsilon) {
        SDVariable lastDimSize = sd.sizeAt(x, -1).castTo(x.dataType());
        SDVariable threeOverN = lastDimSize.rdiv(3.0);
        SDVariable r = computeR(sd, x, epsilon);
        SDVariable r2 = r.mul(r);
        SDVariable r3 = r2.mul(r);

        SDVariable a = dy.mul(gamma);
        SDVariable dotA = a.mul(x).sum(true, LAST_DIM);
        SDVariable dotZdxA = dZdx.mul(a).sum(true, LAST_DIM);
        SDVariable dotZdxX = dZdx.mul(x).sum(true, LAST_DIM);

        SDVariable dLdaViaDx = new RmsNormBp(sd, x, dZdx, epsilon).outputVariable();

        SDVariable bracketDx = x.mul(r2.mul(dotA).mul(dotZdxX).mul(threeOverN).sub(dotZdxA))
                .sub(dotA.mul(dZdx))
                .sub(dotZdxX.mul(a));
        SDVariable dLdxViaDx = r3.mul(bracketDx).div(lastDimSize);

        SDVariable dLddyViaDx = dLdaViaDx.mul(gamma);
        SDVariable dLdgammaViaDx = NormSecondOrder.sumAllButChannel(sd, x, gamma, dLdaViaDx.mul(dy), false);

        SDVariable rowE = dZgamma.mul(dy).mul(x).sum(true, LAST_DIM);
        SDVariable dLddyViaGamma = dZgamma.mul(x).mul(r);
        SDVariable dLdxViaGamma = dZgamma.mul(dy).mul(r).sub(r3.mul(x).mul(rowE).div(lastDimSize));

        SDVariable dLddy = dLddyViaDx.add(dLddyViaGamma);

        return new WithGammaResult(dLdxViaDx, dLdxViaGamma, dLddy, dLdgammaViaDx);
    }
}
