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
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELUDerivative;

import java.util.Collections;
import java.util.List;

/**
 * GeGLU gated activation: splits the last dimension of the input in half into {@code gate} and
 * {@code up}, and computes {@code tanh-GELU(gate) * up} (matching {@code ggml_gelu}). Matches the
 * native {@code geglu} CUSTOM_OP_IMPL (libnd4j/include/ops/declarable/generic/nn/llm_composed_ops.cpp,
 * gluImpl with GLU_GELU -&gt; {@code transform::PreciseGELU}), which has no dedicated
 * {@code geglu_bp} native op. Note {@code fused_gelu}/{@code fused_gelu_bp} are the sigmoid
 * approximation of GELU, a different function, and are not used here.
 *
 * <p>The backward pass is composed from existing SameDiff-visible ops: the forward split
 * ({@link Split}) recovers {@code gate}/{@code up}; {@code dL/dUp = gradOut * PreciseGELU(gate)}
 * and {@code dL/dGate = gradOut * up * PreciseGELUDerivative(gate)} (the same local-derivative
 * composition {@link PreciseGELU#doDiff} itself uses); {@link Concat} re-assembles them.
 */
@NoArgsConstructor
public class GeGLU extends DynamicCustomOp {

    public GeGLU(SameDiff sameDiff, SDVariable x) {
        super(null, sameDiff, new SDVariable[]{x}, false);
    }

    public GeGLU(INDArray x, INDArray output) {
        super(new INDArray[]{x}, output != null ? new INDArray[]{output} : null);
    }

    public GeGLU(INDArray x) {
        this(x, null);
    }

    @Override
    public String opName() {
        return "geglu";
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
        SDVariable actGate = new PreciseGELU(sameDiff, gate).outputVariable();
        SDVariable gatePrime = new PreciseGELUDerivative(sameDiff, gate, false, true).outputVariable();
        SDVariable dUp = gradOut.mul(actGate);
        SDVariable dGate = gradOut.mul(up).mul(gatePrime);
        SDVariable dx = new Concat(sameDiff, -1, dGate, dUp).outputVariable();
        return Collections.singletonList(dx);
    }
}
