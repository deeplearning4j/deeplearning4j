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
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * Percentile {@code q} along the given {@code axes} (every axis when none are given): the sorted TAD's element at
 * the position the native op's interpolation mode picks - 0 "lower" (ceil), 1 "higher" (floor), 2 "nearest" (round,
 * the default when the native op's own TArg is omitted; this class always supplies it explicitly).
 */
public class Percentile extends DynamicCustomOp {

    public Percentile() {
    }

    /**
     * @param x             the input array, any rank &gt; 0
     * @param q             the percentile, in [0, 100]
     * @param interpolation 0 ("lower"), 1 ("higher") or 2 ("nearest")
     * @param axes          the axes to reduce over; empty (or omitted) reduces every axis
     */
    public Percentile(INDArray x, double q, double interpolation, int... axes) {
        super(wrapOrNull(x), null);
        addPercentileArgs(q, interpolation, axes);
    }

    public Percentile(SameDiff sameDiff, SDVariable x, double q, double interpolation, int... axes) {
        super(sameDiff, x);
        addPercentileArgs(q, interpolation, axes);
    }

    private void addPercentileArgs(double q, double interpolation, int[] axes) {
        addTArgument(q, interpolation);
        if (axes != null && axes.length > 0) {
            addIArgument(axes);
        }
    }

    @Override
    public String opName() {
        return "percentile";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 1,
                "Expected exactly 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }

    /**
     * Every interpolation mode (helpers/cpu/percentile.cpp) returns one element of the sorted TAD, so
     * the result is a selection: g flows to the input elements equal to it, split evenly when several
     * tie (any split of a tie is a valid subgradient; the even one is symmetric). The value is
     * recomputed with keepDims so it broadcasts against x at runtime shapes, and g is reshaped to it.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable x = arg();
        double[] t = tArgs();
        long[] axesArg = iArgs();
        int[] axes = new int[axesArg.length];
        for (int i = 0; i < axes.length; i++) axes[i] = (int) axesArg[i];
        Percentile kept = new Percentile(sameDiff, x, t[0], t.length > 1 ? t[1] : 2.0, axes);
        kept.addTArgument(1.0);
        SDVariable value = kept.outputVariable();
        SDVariable mask = x.eq(value).castTo(x.dataType());
        SDVariable ties = sameDiff.sum(mask, true, axesArg);
        SDVariable g = sameDiff.reshape(gradients.get(0), sameDiff.shape(value));
        return Collections.singletonList(mask.mul(g).div(ties));
    }
}
