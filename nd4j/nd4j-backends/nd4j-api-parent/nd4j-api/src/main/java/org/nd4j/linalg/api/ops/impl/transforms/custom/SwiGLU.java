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

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.Split;

import java.util.Collections;
import java.util.List;

/**
 * SwiGLU gated activation: splits the last dimension of the input in half into {@code gate} and
 * {@code up}, and computes {@code SiLU(gate) * up}. Matches the native {@code swiglu}
 * CUSTOM_OP_IMPL (libnd4j/include/ops/declarable/generic/nn/llm_composed_ops.cpp, gluImpl with
 * GLU_SILU), which has no dedicated {@code swiglu_bp} native op.
 *
 * <p>The backward pass is composed from existing SameDiff-visible ops rather than a native
 * backward kernel: the forward split ({@link Split}) recovers {@code gate}/{@code up}, and
 * {@link SwishMulBp} (the existing backward of {@code swish_mul(x,y) = SiLU(x) * y}, fed
 * {@code gate} as x and {@code up} as y) yields {@code dL/dGate} and {@code dL/dUp} directly;
 * {@link Concat} re-assembles them into {@code dL/dx}.
 */
@NoArgsConstructor
public class SwiGLU extends DynamicCustomOp {

    public SwiGLU(SameDiff sameDiff, SDVariable x) {
        super(null, sameDiff, new SDVariable[]{x}, false);
    }

    public SwiGLU(INDArray x, INDArray output) {
        super(new INDArray[]{x}, output != null ? new INDArray[]{output} : null);
    }

    public SwiGLU(INDArray x) {
        this(x, null);
    }

    @Override
    public String opName() {
        return "swiglu";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable x = arg(0);
        SDVariable gradOut = gradients.get(0);
        SDVariable[] halves = new Split(sameDiff, x, 2, -1).outputVariables();
        SDVariable gate = halves[0];
        SDVariable up = halves[1];
        SDVariable[] halfGrads = new SwishMulBp(sameDiff, gate, up, gradOut).outputVariables();
        SDVariable dx = new Concat(sameDiff, -1, halfGrads[0], halfGrads[1]).outputVariable();
        return Collections.singletonList(dx);
    }
}
