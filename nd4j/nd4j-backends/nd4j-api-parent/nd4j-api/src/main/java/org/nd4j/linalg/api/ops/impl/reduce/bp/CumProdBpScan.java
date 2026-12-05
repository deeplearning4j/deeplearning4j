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

package org.nd4j.linalg.api.ops.impl.reduce.bp;

import lombok.val;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;
import org.nd4j.shade.guava.primitives.Longs;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Raw S from cumprod_bp's own P*S factoring (that op's native doc comment), without the
 * final multiply by P: S[last in scan order]=g'[last], S[k]=g'[k]+x[next in scan order]*
 * S[next in scan order] -- exactly helpers/prefix.h's cumprodBpScan, with no other
 * computation. {@link CumProdBp#doDiff(List)} (second order) calls this op twice more,
 * with the same x but a different second input, to get the two adjoint recurrences its
 * dL/dx needs -- see that method's own doc comment for the exact derivation. This is the
 * same affine recurrence as cumprod_bp's forward factoring, not a new one: the calls
 * differ only in which array feeds the recurrence's "g'" term and which direction it
 * runs, never the recurrence itself. Its adjoint is another exclusive scan in the
 * opposite direction, so compositions of scans remain differentiable.
 */
public class CumProdBpScan extends DynamicCustomOp {
    protected boolean exclusive = false;
    protected boolean reverse = false;
    protected long[] jaxis = new long[0];

    public CumProdBpScan() {
    }

    public CumProdBpScan(SameDiff sameDiff, SDVariable x, SDVariable g, boolean exclusive, boolean reverse, long... axis) {
        super(null, sameDiff, new SDVariable[]{x, g});
        this.exclusive = exclusive;
        this.reverse = reverse;
        this.jaxis = axis;

        tArguments.clear();
        iArguments.clear();
        addArgs();
    }

    /**
     * Axis given as a second input (dynamic-shape form) rather than as integer arguments.
     */
    public CumProdBpScan(SameDiff sameDiff, SDVariable x, SDVariable axis, SDVariable g, boolean exclusive, boolean reverse) {
        super(null, sameDiff, new SDVariable[]{x, axis, g});
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    @Override
    public String opName() {
        return "cumprod_bp_scan";
    }

    protected void addArgs() {
        addIArgument(exclusive ? 1 : 0, reverse ? 1 : 0);
        if (jaxis != null)
            for (val a : jaxis)
                addIArgument(a);
    }

    /**
     * Restores the fields from the integer arguments, which are [exclusive, reverse, axis...]. An op
     * rebuilt from its serialized form (SameDiff clones every op that way when it builds the gradient
     * graph) gets its arguments back but not these fields.
     */
    @Override
    public void configureFromArguments() {
        if (iArguments != null && iArguments.size() >= 2) {
            this.exclusive = iArguments.get(0) > 0;
            this.reverse = iArguments.get(1) > 0;
            this.jaxis = Longs.toArray(iArguments.subList(2, iArguments.size()));
        }
    }

    /**
     * For S[i]=g'[i]+x[next]*S[next], the opposite exclusive scan H of upstream u
     * accumulates every earlier use of x[i]. Thus dx=S*H, while dg is H for an
     * exclusive scan and u+x*H for an inclusive scan. No division by x is needed.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable u = grad.get(0);
        boolean dynamic = args().length == 3;
        SDVariable h = dynamic
                ? new CumProdBpScan(sameDiff, x, arg(1), u, true, !reverse).outputVariable()
                : new CumProdBpScan(sameDiff, x, u, true, !reverse, jaxis).outputVariable();
        SDVariable dx = outputVariable().mul(h);
        SDVariable dg = exclusive ? h : u.add(x.mul(h));
        return dynamic
                ? Arrays.asList(dx, sameDiff.zerosLike(arg(1)), dg)
                : Arrays.asList(dx, dg);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        // As CumProdBp (native operand_gradient_type.h): a floating x's own type, otherwise the join with the gradient.
        return Collections.singletonList(
                JoinedFloatingOutputType.operandGradientOf(dataTypes.get(0), dataTypes.get(dataTypes.size() - 1)));
    }
}
