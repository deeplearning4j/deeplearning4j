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
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Slice;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.*;

@Slf4j
public class SliceBp extends DynamicCustomOp {

    // long, as native slice_bp reads them (LongType iArgs): an int would truncate a begin/size beyond 2^31.
    private long[] begin;
    private long[] size;

    public SliceBp() {}

    public SliceBp(SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable gradient, @NonNull int[] begin, @NonNull int[] size){
        this(sameDiff, input, gradient, ArrayUtil.toLongArray(begin), ArrayUtil.toLongArray(size));
    }

    public SliceBp(SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable gradient, @NonNull long[] begin, @NonNull long[] size){
        super(null, sameDiff, new SDVariable[]{input, gradient});
        this.begin = begin;
        this.size = size;
        addIArgument(begin);
        addIArgument(size);
    }

    public SliceBp(SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable gradient, @NonNull SDVariable begin, @NonNull SDVariable size){
        super(null, sameDiff, new SDVariable[]{input, begin, size, gradient});
    }


    @Override
    public String opName() {
        return "slice_bp";
    }


    @Override
    public void configureFromArguments() {
        int rank = iArguments.size() / 2;
        begin = new long[rank];
        size = new long[rank];
        for (int i = 0; i < rank; i++) {
            begin[i] = iArguments.get(i);
            size[i] = iArguments.get(rank + i);
        }
    }

    @Override
    public void assertValidForExecution() {
        Preconditions.checkState(numInputArguments() == 2 || numInputArguments() == 4,
                "Num input arguments must be 2 or 4.");
    }

    /**
     * slice_bp's output is a scatter of {@code gradient} into a zero tensor shaped like {@code input}
     * at {@code [begin, begin+size)}; {@code input} is read only for its shape. The adjoint of that
     * scatter is the forward slice itself, applied to the upstream gradient.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable u = i_v.get(0);
        if (args().length == 2) {
            SDVariable dGradient = new Slice(sameDiff, u, begin, size).outputVariable();
            return Arrays.asList(sameDiff.zerosLike(arg(0)), dGradient);
        } else {
            SDVariable beginVar = arg(1);
            SDVariable sizeVar = arg(2);
            SDVariable dGradient = new Slice(sameDiff, u, beginVar, sizeVar).outputVariable();
            return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(beginVar), sameDiff.zerosLike(sizeVar), dGradient);
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes.size() == 2 || dataTypes.size() == 4, "Expected list with exactly 2 or 4 datatypes for %s, got %s", getClass(), dataTypes);
        // Widen only (native slice_bp's shape function): dL/dx holds dL/dz's values, input 3 in the tensor form
        // (x, begin, size, dL/dz), else input 1.
        DataType eps = dataTypes.get(dataTypes.size() == 4 ? 3 : 1);
        return Collections.singletonList(JoinedFloatingOutputType.operandGradientOf(dataTypes.get(0), eps));
    }
}
