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

package org.nd4j.linalg.api.ops.impl.broadcast;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * TensorFlow's BroadcastGradientArgs (native {@code broadcastgradientargs}). Inputs: the shapes s0 and s1 of two
 * operands of a broadcast op. Outputs: r0 and r1, the ascending axes of their broadcast shape each operand's gradient
 * is summed over -- the axes where that operand's extent is 1, the shapes aligned at their trailing axes.
 */
public class BroadcastGradientArgs extends DynamicCustomOp {

    public BroadcastGradientArgs(SameDiff sameDiff, SDVariable s0, SDVariable s1) {
        super(null, sameDiff, new SDVariable[]{s0, s1});
    }

    public BroadcastGradientArgs(INDArray s0, INDArray s1) {
        super(null, new INDArray[]{s0, s1}, null);
    }

    public BroadcastGradientArgs() {}

    @Override
    public String opName() {
        return "broadcastgradientargs";
    }

    /**
     * The native shape function's type: the join of two integer shape types, LONG when either is not an integer type.
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 2,
                "Expected 2 input datatypes for %s, got %s", getClass(), dataTypes);
        DataType s0 = dataTypes.get(0);
        DataType s1 = dataTypes.get(1);
        DataType axes = s0.isIntType() && s1.isIntType() ? s0.resultType(s1) : DataType.LONG;
        return Arrays.asList(axes, axes);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // The outputs are axis indices: constant in the shape values.
        return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(arg(1)));
    }
}
