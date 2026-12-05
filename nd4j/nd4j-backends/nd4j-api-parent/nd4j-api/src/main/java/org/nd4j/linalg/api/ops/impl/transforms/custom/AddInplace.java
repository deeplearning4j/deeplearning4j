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

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Same-shape accumulate: {@code out = accumulator + input}. Matches the native
 * {@code add_inplace} CUSTOM_OP_IMPL (libnd4j/include/ops/declarable/generic/nn/llm_compat_ops.cpp):
 * 2 inputs of identical shape (enforced natively via {@code REQUIRE_TRUE(accumulator->isSameShape(input))}),
 * 1 output, inplace-admissible, no args.
 *
 * <p>No native {@code add_inplace_bp} op is registered; since the two inputs have identical
 * shape (no broadcasting possible, unlike {@link AddOp}/{@link AddBpOp}), the gradient of a plain
 * elementwise add is the incoming gradient passed through unchanged to both inputs.
 */
@NoArgsConstructor
public class AddInplace extends DynamicCustomOp {

    public AddInplace(SameDiff sameDiff, SDVariable accumulator, SDVariable input) {
        super(null, sameDiff, new SDVariable[]{accumulator, input}, true);
    }

    public AddInplace(INDArray accumulator, INDArray input, INDArray output) {
        super(new INDArray[]{accumulator, input}, output != null ? new INDArray[]{output} : null);
    }

    public AddInplace(INDArray accumulator, INDArray input) {
        this(accumulator, input, null);
    }

    @Override
    public String opName() {
        return "add_inplace";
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
        SDVariable gradOut = gradients.get(0);
        return Arrays.asList(gradOut, gradOut);
    }
}
