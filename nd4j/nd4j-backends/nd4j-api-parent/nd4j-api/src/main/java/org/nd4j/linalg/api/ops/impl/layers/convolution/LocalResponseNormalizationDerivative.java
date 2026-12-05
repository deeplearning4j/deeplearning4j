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

package org.nd4j.linalg.api.ops.impl.layers.convolution;

import lombok.Builder;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.LocalResponseNormalizationConfig;

import java.util.Arrays;
import java.util.List;


@Slf4j
public class LocalResponseNormalizationDerivative extends LocalResponseNormalization {
    @Builder(builderMethodName = "derivativeBuilder")
    public LocalResponseNormalizationDerivative(SameDiff sameDiff, SDVariable[] inputFunctions, boolean inPlace, LocalResponseNormalizationConfig config) {
        super(sameDiff, inputFunctions, inPlace, config);
    }

    public LocalResponseNormalizationDerivative() {}

    @Override
    public String opName() {
        return "lrn_bp";
    }

    @Override
    public String onnxName(){
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName(){
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // lrn_bp (helpers/cpu/lrn.cpp:132-232): y_i=x_i*f_i^-beta, f_i=bias+alpha*S_i, S_i=SW(x^2;W) over
        // the forward window W(j)=[j-depthBefore,j+depthAfter]; gradI_j = g_j*f_j^-beta -
        // 2*alpha*beta*x_j*SW(g*x*f^(-beta-1);M)_j over the mirrored window M(j)=[j-depthAfter,j+depthBefore]
        // (k in M(j) iff j in W(k), per the native comment at line 136). gradI is linear in g for fixed x.
        // Manual reverse-mode through the native two-pass structure (steps: sq=x^2, S=SW(sq;W),
        // f=bias+alpha*S, q=f^(-beta-1), p=f^(-beta), v=g*x*q, window=SW(v;M), term2=2*alpha*beta*x*window,
        // scaledG=g*p, gradI=scaledG-term2), using the adjoint-swap identity (SW(.;M)'s adjoint is SW(.;W)
        // and vice versa, since k in M(j) iff j in W(k)), gives the formulas below. Sanity-checked at
        // alpha=0: gradI loses all x-dependence there (y becomes linear in x), and every alpha-bearing term
        // below correctly vanishes, leaving dX=0, dG=u*p.
        SDVariable x = arg(0);
        SDVariable g = arg(1);
        SDVariable u = f1.get(0);

        double alpha = config.getAlpha();
        double beta = config.getBeta();
        double bias = config.getBias();
        int before = config.getDepth();
        int after = config.effectiveDepthAfter();

        // LRN normalizes along the last axis regardless of rank; -1 is resolved against the
        // actual runtime rank by every op below (cumsum/concat/gather all normalize negative
        // axes the same way size_at.cpp does), so no static shape read of x is needed here.
        int lastAxis = -1;

        SDVariable sq = x.mul(x);
        SDVariable s = slidingWindowSum(sameDiff, sq, before, after, lastAxis);
        SDVariable f = s.mul(alpha).add(bias);
        SDVariable q = sameDiff.math().pow(f, -beta - 1.0);
        SDVariable p = sameDiff.math().pow(f, -beta);

        SDVariable ux = u.mul(x);
        SDVariable swUxW = slidingWindowSum(sameDiff, ux, before, after, lastAxis);

        SDVariable v = g.mul(x).mul(q);
        // mirrored window M: swap (before,after) relative to the forward window W used for S above.
        SDVariable window = slidingWindowSum(sameDiff, v, after, before, lastAxis);

        SDVariable gS = u.mul(g).mul(q).mul(-alpha * beta)
                .add(sameDiff.math().pow(f, -beta - 2.0).mul(g).mul(x).mul(swUxW)
                        .mul(2.0 * alpha * alpha * beta * (beta + 1.0)));
        SDVariable swGsM = slidingWindowSum(sameDiff, gS, after, before, lastAxis);

        SDVariable dX = u.mul(window).mul(-2.0 * alpha * beta)
                .add(swUxW.mul(g).mul(q).mul(-2.0 * alpha * beta))
                .add(x.mul(swGsM).mul(2.0));
        SDVariable dG = u.mul(p).sub(swUxW.mul(x).mul(q).mul(2.0 * alpha * beta));

        return Arrays.asList(dX, dG);
    }

    /**
     * Sliding window sum along {@code axis}: {@code result_j = sum_{i=max(0,j-before)}^{min(L-1,j+after)} v_i}.
     * Built from an inclusive cumsum, a zero-padded prefix, and two gathers, with every window bound
     * (L, j, lo, hiPlus1) a graph value derived from {@code v}'s own runtime shape via sizeAt/range -
     * none of it read off a static Java shape - since no sliding-window-sum primitive is exposed for
     * arbitrary asymmetric windows and this op's inputs are ARRAY-typed (unresolved) in a real model.
     */
    private static SDVariable slidingWindowSum(SameDiff sameDiff, SDVariable v, int before, int after, int axis) {
        SDVariable length = sameDiff.sizeAt(v, axis).castTo(DataType.DOUBLE);
        SDVariable j = sameDiff.range(sameDiff.constant(0.0), length, sameDiff.constant(1.0), DataType.DOUBLE);
        SDVariable lo = sameDiff.math().max(sameDiff.constant(0.0), j.sub((double) before));
        SDVariable hiPlus1 = sameDiff.math().min(length.sub(1.0), j.add((double) after)).add(1.0);

        SDVariable cs = sameDiff.cumsum(v, false, false, axis);
        SDVariable zeroPrefix = sameDiff.gather(cs, new int[]{0}, axis).mul(0.0);
        SDVariable csPad = sameDiff.concat(axis, zeroPrefix, cs);
        SDVariable hiGathered = sameDiff.gather(csPad, hiPlus1.castTo(DataType.INT64), axis);
        SDVariable loGathered = sameDiff.gather(csPad, lo.castTo(DataType.INT64), axis);
        return hiGathered.sub(loGathered);
    }

}
