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
package org.nd4j.linalg.api.ops.custom;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Raw copy of the source's whole backing buffer, from offset 0, into an output of the requested shape.
 * The native op takes two inputs: the source and a 1-D integer shape whose values define the output
 * shape. The copy covers min(source bytes, output bytes); it does not follow view strides.
 */
public class LinearCopy extends DynamicCustomOp {
    public LinearCopy() {
    }

    public LinearCopy(@NonNull INDArray x, @NonNull INDArray shape) {
        addInputArgument(x, shape);
    }

    public LinearCopy(@NonNull INDArray x, @NonNull INDArray shape, INDArray output) {
        this(x, shape);
        if (output != null) {
            addOutputArgument(output);
        }
    }

    public LinearCopy(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable shape) {
        super("", sameDiff, new SDVariable[]{x, shape});
    }

    @Override
    public String opName() {
        return "linear_copy";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }

    /**
     * linear_copy.cpp is DataBuffer::memcpy(z, x, 0, 0): element i of the output buffer is element i
     * of the source buffer for i &lt; min(len(x), len(z)). Over a dense C-order source (every SameDiff
     * array a framework allocates, ADR-0131) source element i receives g's buffer element i, or zero
     * where the output is shorter than the source. The integer shape input has no gradient.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable x = arg(0);
        SDVariable gFlat = sameDiff.reshape(gradients.get(0), -1);
        SDVariable padded = sameDiff.concat(0, gFlat, sameDiff.reshape(sameDiff.zerosLike(x), -1));
        SDVariable begin = sameDiff.constant(Nd4j.createFromArray(0L));
        SDVariable length = sameDiff.reshape(sameDiff.size(x).castTo(DataType.LONG), 1);
        SDVariable dx = sameDiff.reshape(sameDiff.slice(padded, begin, length), sameDiff.shape(x));
        return Arrays.asList(dx, sameDiff.zerosLike(arg(1)));
    }
}
