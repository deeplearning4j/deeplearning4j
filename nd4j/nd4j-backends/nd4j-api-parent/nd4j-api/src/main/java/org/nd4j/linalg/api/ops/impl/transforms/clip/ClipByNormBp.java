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

package org.nd4j.linalg.api.ops.impl.transforms.clip;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class ClipByNormBp extends DynamicCustomOp {

    private double clipValue;

    public ClipByNormBp() {
        //
    }

    public ClipByNormBp(SameDiff sameDiff, SDVariable x, SDVariable eps, double clipValue, long... dimensions) {
        super(null, sameDiff, new SDVariable[]{x, eps});
        this.clipValue = clipValue;
        this.dimensions = dimensions == null ? new long[0] : dimensions;
        addIArgument(this.dimensions);
        addTArgument(clipValue);
    }

    /** The operand form: the clip value is input 2 (x, eps, clip), the axes the integer arguments (none: every axis). */
    public ClipByNormBp(SameDiff sameDiff, SDVariable x, SDVariable eps, SDVariable clipValue, long... dimensions) {
        super(null, sameDiff, new SDVariable[]{x, eps, clipValue});
        this.dimensions = dimensions == null ? new long[0] : dimensions;
        addIArgument(this.dimensions);
    }

    /** The operand form with an axes operand: (x, eps, clip, axes), the native op's inputs 0 to 3. */
    public ClipByNormBp(SameDiff sameDiff, SDVariable x, SDVariable eps, SDVariable clipValue, SDVariable dimensions) {
        super(null, sameDiff, new SDVariable[]{x, eps, clipValue, dimensions});
        this.dimensions = new long[0];
    }

    @Override
    public void configureFromArguments() {
        dimensions = iArguments.stream().mapToLong(Long::longValue).toArray();
        if (!tArguments.isEmpty()) {
            clipValue = tArguments.get(0);
        }
    }

    @Override
    public String opName() {
        return "clipbynorm_bp";
    }

    /**
     * gradO's type: the native clipbynorm_bp's shape function copies input 1's shape, type included (the gradient is
     * computed in the join of the three types and rounded into it). Widen only: a non-floating gradO gives the joined
     * floating type of x and gradO.
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 2 && inputDataTypes.size() <= 4,
                "Expected 2 to 4 input datatypes (x, gradO[, clip[, axes]]) for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(
                JoinedFloatingOutputType.gradientOf(inputDataTypes.get(1), inputDataTypes.subList(0, 2)));
    }

    private long[] axes() {
        return dimensions == null ? new long[0] : dimensions;
    }

    /** norm2 / sum with keepDims along the axes operand (input 3) when there is one, else along the axes arguments. */
    private SDVariable norm2KeepDims(SDVariable v) {
        return args().length > 3 ? sameDiff.math.norm2(v, arg(3), true) : v.norm2(true, axes());
    }

    private SDVariable sumKeepDims(SDVariable v) {
        return args().length > 3 ? sameDiff.math.sum(v, arg(3), true) : v.sum(true, axes());
    }

    /**
     * clipbynorm_bp (helpers::clipByNormBp, clip.cpp:123-217; useAverage is always false for this op)
     * is two regimes selected by {@code a > clipValue}, {@code a = norm2(x, dims, keepDims=true)}: identity ({@code z = gradO}) when
     * {@code a <= clipValue}, else {@code z = C*(gradO - x*S/a^2)}, {@code C = clipValue/a}, {@code S = reduce_sum(gradO*x, dims, keepDims=true)}.
     * The regime mask is a step function treated as locally constant a.e. (the usual convention for
     * this codebase's other kink masks). Backpropagating the regime-2 branch step by step
     * ({@code a -> aSq=a*a}, S, xS=x*S, xSoveraSq=xS/aSq, inner=gradO-xSoveraSq, C=clipValue/a, regime2=C*inner)
     * with upstream u, then routing the a-mediated terms back through Norm2Bp's own (already
     * implemented) second-order formula for d(norm2)/dx, gives:
     *   dL/d(gradO) = C*u - (C/a^2)*Sux*x,                 Sux=reduce_sum(u*x,dims,keepDims=true)
     *   dL/dx = -D*u - (C/a^2)*(Sux*g + Sug*x) + (3*D/a^2)*Sux*x,  D=C*S/a^2, Sug=reduce_sum(u*g,dims,keepDims=true)
     * blended with the identity branch (dL/dx=0, dL/d(gradO)=u) by the same mask.
     * In the operand forms the clip value is input 2 and has a gradient of its own: regime 2 is (clipValue/a)*inner,
     * inner=gradO-x*S/a^2, so dL/d(clipValue)=sum(mask*u*inner/a); an axes operand (input 3) has none.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable g = arg(1);
        SDVariable u = grad.get(0);
        boolean clipOperand = args().length > 2;
        SDVariable clip = clipOperand ? arg(2).castTo(x.dataType()) : null;

        SDVariable a = norm2KeepDims(x);
        SDVariable mask = (clipOperand ? a.gt(clip) : a.gt(clipValue)).castTo(x.dataType());
        SDVariable c = clipOperand ? clip.div(a) : a.rdiv(clipValue);
        SDVariable s = sumKeepDims(g.mul(x));
        SDVariable aSq = a.mul(a);
        SDVariable d = c.mul(s).div(aSq);

        SDVariable sux = sumKeepDims(u.mul(x));
        SDVariable sug = sumKeepDims(u.mul(g));

        SDVariable dLdGRegime2 = c.mul(u).sub(c.div(aSq).mul(sux).mul(x));
        SDVariable dLdXRegime2 = d.mul(u).mul(-1.0)
                .sub(c.div(aSq).mul(sux).mul(g))
                .sub(c.div(aSq).mul(sug).mul(x))
                .add(d.mul(3.0).div(aSq).mul(sux).mul(x));

        SDVariable dLdx = mask.mul(dLdXRegime2);
        SDVariable dLdG = mask.mul(dLdGRegime2).add(mask.rsub(1.0).mul(u));

        List<SDVariable> out = new ArrayList<>(Arrays.asList(dLdx, dLdG));
        if (clipOperand) {
            SDVariable inner = g.sub(x.mul(s).div(aSq));
            SDVariable dLdClip = mask.mul(u).mul(inner).div(a).sum()
                    .castTo(arg(2).dataType())
                    .reshape(sameDiff.shape(arg(2)));
            out.add(dLdClip);
        }
        if (args().length > 3) out.add(sameDiff.zerosLike(arg(3)));
        return out;
    }
}
