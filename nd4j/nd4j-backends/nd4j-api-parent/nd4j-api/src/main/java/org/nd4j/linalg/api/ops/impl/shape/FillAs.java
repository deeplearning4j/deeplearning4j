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

package org.nd4j.linalg.api.ops.impl.shape;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * Fills an output shaped like the input with a constant scalar value. Matches the native
 * {@code fill_as} CONFIGURABLE_OP_IMPL (libnd4j/include/ops/declarable/generic/tensor/fill_as.cpp):
 * 1 input (donor, for its shape only), 1 output, {@code setSameMode(true)} (output dtype equals
 * input dtype exactly -- unlike {@code zeros_as}/{@code ones_as}, which support an explicit
 * dArg override via {@link OnesAs}/{@link ZerosLike}). This class wires only the tArg-value form
 * ({@code output->assign(T_ARG(0))}), matching every current use of {@code fill_as} in this
 * codebase; the donor-tensor ({@code block.width() &gt; 1}) and iArg forms are native-only paths
 * with no current Java call site.
 *
 * <p>The output value depends only on the fill constant and the input's shape, never on the
 * input's values, so {@code doDiff} returns a zero gradient -- the same convention {@link
 * OnesAs#doDiff} and {@link ZerosLike#doDiff} already use.
 */
@NoArgsConstructor
public class FillAs extends DynamicCustomOp {

    public FillAs(SameDiff sameDiff, SDVariable x, double value) {
        super(null, sameDiff, new SDVariable[]{x}, false);
        addTArgument(value);
    }

    public FillAs(INDArray x, INDArray output, double value) {
        super(new INDArray[]{x}, output != null ? new INDArray[]{output} : null);
        addTArgument(value);
    }

    public FillAs(INDArray x, double value) {
        this(x, null, value);
    }

    @Override
    public String opName() {
        return "fill_as";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        return Collections.singletonList(dataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable ret = sameDiff.zerosLike(outputVariables()[0]);
        return Collections.singletonList(ret);
    }
}
