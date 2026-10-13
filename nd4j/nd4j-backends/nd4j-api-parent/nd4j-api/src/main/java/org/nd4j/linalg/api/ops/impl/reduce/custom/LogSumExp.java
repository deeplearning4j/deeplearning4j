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

package org.nd4j.linalg.api.ops.impl.reduce.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class LogSumExp extends DynamicCustomOp {

    protected boolean keepDims;

    public LogSumExp(SameDiff sameDiff, SDVariable i_v, boolean keepDims, long[] dimensions) {
        super(sameDiff, i_v);
        if(dimensions != null && dimensions.length > 0) {
            // -1 or Integer.MAX_VALUE means "full array" - don't pass dimension args for full array reduction
            if(dimensions.length != 1 || (dimensions[0] != -1 && dimensions[0] != Integer.MAX_VALUE)) {
                addIArgument(dimensions);
            }
            this.dimensions = dimensions;
        }
        addTArgument(keepDims ? 1.0 : 0.0);
        this.keepDims = keepDims;
    }

    public LogSumExp(SameDiff sameDiff, SDVariable i_v, long[] dimensions) {
        this(sameDiff, i_v, false, dimensions);
    }

    public LogSumExp() {}

    public LogSumExp(INDArray x, long... dimensions) {
        this(x, false, dimensions);
    }

    public LogSumExp(INDArray x, boolean keepDim, long... dimensions) {
        this(x, null, keepDim, dimensions);
    }

    public LogSumExp(INDArray x, INDArray z, boolean keepDim, long... dimensions) {
        super(null, x,z, Collections.singletonList(keepDim ? 1.0 : 0.0), dimensions);
    }

    @Override
    public String opName() {
        return "reduce_logsumexp";
    }


    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 1 || dataTypes.size() == 2),
                "Expected 1 or 2 input datatypes for %s, got %s", getClass(), dataTypes);
        return Collections.singletonList(dataTypes.get(0));
    }


    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        // Deserialization restores the reduction axes only as integer arguments.
        if (!iArguments.isEmpty()) {
            this.dimensions = iArgs();
        }
        if (!tArguments.isEmpty()) {
            this.keepDims = tArguments.get(0) != 0.0;
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // dL/dx = dL/dz * exp(x - z), z = logsumexp(x): a softmax over the reduced axes.
        // Without keepDims, dL/dz and z are expanded back to the input rank so they broadcast against x.
        SDVariable gradOut = f1.get(0);
        SDVariable out = outputVariable();
        SDVariable axes = reductionAxes();
        if (!keepDims && axes != null) {
            gradOut = SameDiffUtils.reductionBroadcastableWithOrigShape(arg(0), axes, gradOut);
            out = SameDiffUtils.reductionBroadcastableWithOrigShape(arg(0), axes, out);
        }

        SDVariable gradIn = gradOut.mul(sameDiff.math().exp(arg(0).sub(out)));
        if (args().length > 1) {
            return Arrays.asList(gradIn, sameDiff.zerosLike(arg(1)));
        }
        return Collections.singletonList(gradIn);
    }

    /**
     * The axes the forward op reduces: the axis input, the integer arguments, or null for a
     * full reduction (whose scalar output already broadcasts against the input).
     */
    private SDVariable reductionAxes() {
        if (args().length > 1) {
            return arg(1);
        }
        if (iArguments.isEmpty()) {
            return null;
        }
        return sameDiff.constant(Nd4j.createFromArray(iArgs()));
    }

    @Override
    public String onnxName() {
        return "ReduceLogSumExp";
    }
}
