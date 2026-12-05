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

package org.nd4j.linalg.api.ops.impl.transforms.gradient;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class Relu6Derivative extends DynamicCustomOp {

    private static final double DEFAULT_CUTOFF = 0.0;

    private double cutoff = DEFAULT_CUTOFF;

    public Relu6Derivative(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, double cutoff) {
        super("relu6_bp", sameDiff, new SDVariable[]{i_v1, i_v2});
        this.cutoff = cutoff;
        this.extraArgs = new Object[]{cutoff};
    }

    public Relu6Derivative(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        this(sameDiff, i_v1, i_v2, DEFAULT_CUTOFF);
    }

    public Relu6Derivative() {
        this.extraArgs = new Object[]{cutoff};
    }

    public Relu6Derivative(@NonNull INDArray input, @NonNull INDArray gradient, INDArray output){
        this(input, gradient, output, DEFAULT_CUTOFF);
    }

    public Relu6Derivative(@NonNull INDArray input, @NonNull INDArray gradient){
        this(input, gradient, null, DEFAULT_CUTOFF);
    }

    public Relu6Derivative(@NonNull INDArray input, @NonNull INDArray gradient, INDArray output, double cutoff){
        super(new INDArray[]{input, gradient}, wrapOrNull(output));
        this.cutoff = cutoff;
        this.extraArgs = new Object[]{cutoff};
    }

    @Override
    public int opNum() {
        return 0;
    }

    @Override
    public String opName() {
        return "relu6_bp";
    }

    @Override
    public String onnxName() { throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }


    /**
     * relu6_bp computes z = gradient * mask(x), mask(x) = (cutoff &lt; x &lt; 6) ? 1 : 0. The mask
     * is a step function (0 derivative a.e., kinks at the two boundaries treated as locally
     * constant), so dz/dx = 0 a.e. and dz/dgradient = mask(x).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg(0);
        SDVariable dZ = i_v.get(0);

        SDVariable mask = x.gt(cutoff).castTo(x.dataType()).mul(x.lt(6.0).castTo(x.dataType()));
        SDVariable dLdx = sameDiff.zerosLike(x);
        SDVariable dLdGrad = dZ.mul(mask);
        return Arrays.asList(dLdx, dLdGrad);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2, "Expected exactly 2 input datatypes for %s, got %s", getClass(), inputDataTypes);
        // x's own type when it is floating, otherwise the gradient's floating type: native converts both to it
        return Collections.singletonList(
                ValueInputDataTypes.keyedOrJoinOfFloating(inputDataTypes.get(0), inputDataTypes));
    }
}
