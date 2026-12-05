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

package org.nd4j.linalg.api.ops.impl.shape.bp;

import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.StridedSlice;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

@Slf4j
public class StridedSliceBp extends DynamicCustomOp {
    private long[] begin;
    private long[] end;
    private long[] strides;
    private int beginMask;
    private int endMask;
    private int ellipsisMask;
    private int newAxisMask;
    private int shrinkAxisMask;

    public StridedSliceBp() {}

    public StridedSliceBp(SameDiff sameDiff, @NonNull SDVariable in, @NonNull SDVariable grad, @NonNull long[] begin, @NonNull long[] end, @NonNull long[] strides,
                          int beginMask, int endMask, int ellipsisMask, int newAxisMask, int shrinkAxisMask){
        super(null, sameDiff, new SDVariable[]{in, grad});
        this.begin = begin;
        this.end = end;
        this.strides = strides;
        this.beginMask = beginMask;
        this.endMask = endMask;
        this.ellipsisMask = ellipsisMask;
        this.newAxisMask = newAxisMask;
        this.shrinkAxisMask = shrinkAxisMask;

        //https://github.com/deeplearning4j/libnd4j/blob/master/include/ops/declarable/generic/parity_ops/strided_slice.cpp#L279
        addArguments();
    }

    public StridedSliceBp(SameDiff sameDiff, @NonNull SDVariable in, @NonNull SDVariable grad, @NonNull SDVariable begin, @NonNull SDVariable end,
                          @NonNull SDVariable strides, int beginMask, int endMask, int ellipsisMask, int newAxisMask, int shrinkAxisMask){
        super(null, sameDiff, new SDVariable[]{in, grad, begin, end, strides});
        this.beginMask = beginMask;
        this.endMask = endMask;
        this.ellipsisMask = ellipsisMask;
        this.newAxisMask = newAxisMask;
        this.shrinkAxisMask = shrinkAxisMask;
        addArguments();
    }

    private void addArguments() {
        addIArgument(beginMask);
        addIArgument(ellipsisMask);
        addIArgument(endMask);
        addIArgument(newAxisMask);
        addIArgument(shrinkAxisMask);
        if(begin != null) { //May be null for SDVariable inputs of these args
            addIArgument(begin);
            addIArgument(end);
            addIArgument(strides);
        }
    }


    @Override
    public String opName() {
        return "strided_slice_bp";
    }


    @Override
    public void configureFromArguments() {
        if (iArguments.size() >= 5) {
            beginMask = iArguments.get(0).intValue();
            ellipsisMask = iArguments.get(1).intValue();
            endMask = iArguments.get(2).intValue();
            newAxisMask = iArguments.get(3).intValue();
            shrinkAxisMask = iArguments.get(4).intValue();
            int rank = (iArguments.size() - 5) / 3;
            begin = new long[rank];
            end = new long[rank];
            strides = new long[rank];
            for (int i = 0; i < rank; i++) {
                begin[i] = iArguments.get(5 + i);
                end[i] = iArguments.get(5 + rank + i);
                strides[i] = iArguments.get(5 + 2 * rank + i);
            }
        }
    }

    @Override
    public void assertValidForExecution() {
        Preconditions.checkState(numInputArguments() == 2 || numInputArguments() == 5,
                "Num input arguments must be 2 or 5.");

        Preconditions.checkState(numIArguments() >= 5, "Number of integer arguments must >= 5");
    }

    /**
     * strided_slice_bp's output scatters {@code gradient} into a zero tensor shaped like {@code in}
     * at the strided window {@code [begin, end) step strides} (honoring begin/end/ellipsis/newAxis/
     * shrinkAxis masks exactly as the forward op does); {@code in} is read only for its shape. The
     * adjoint of that scatter is the forward strided_slice itself - same begin/end/strides/masks -
     * applied to the upstream gradient.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable u = i_v.get(0);
        if (args().length == 2) {
            SDVariable dGradient = new StridedSlice(sameDiff, u, begin, end, strides,
                    beginMask, endMask, ellipsisMask, newAxisMask, shrinkAxisMask).outputVariable();
            return Arrays.asList(sameDiff.zerosLike(arg(0)), dGradient);
        } else {
            SDVariable beginVar = arg(2);
            SDVariable endVar = arg(3);
            SDVariable stridesVar = arg(4);
            SDVariable dGradient = new StridedSlice(sameDiff, u, beginVar, endVar, stridesVar,
                    beginMask, endMask, ellipsisMask, newAxisMask, shrinkAxisMask).outputVariable();
            return Arrays.asList(sameDiff.zerosLike(arg(0)), dGradient,
                    sameDiff.zerosLike(beginVar), sameDiff.zerosLike(endVar), sameDiff.zerosLike(stridesVar));
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes.size() == 2 || dataTypes.size() == 5, "Expected list with exactly 2 or 5 datatypes for %s, got %s", getClass(), dataTypes);
        // Widen only (native strided_slice_bp's shape function): dL/dx holds dL/dz's values, input 1 in both forms.
        return Collections.singletonList(JoinedFloatingOutputType.operandGradientOf(dataTypes.get(0), dataTypes.get(1)));
    }
}
