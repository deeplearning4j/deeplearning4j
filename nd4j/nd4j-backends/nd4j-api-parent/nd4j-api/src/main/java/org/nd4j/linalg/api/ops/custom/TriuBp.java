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

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class TriuBp extends DynamicCustomOp {

    // native's INT_ARG(0), read as LongType (triu.cpp triu_bp)
    private long diag;

    public TriuBp(SameDiff sameDiff, SDVariable in, SDVariable grad, long diag) {
        super(sameDiff, new SDVariable[]{in, grad});
        this.diag = diag;
        addIArgument(diag);
    }

    public TriuBp(SameDiff sameDiff, SDVariable in, SDVariable grad) {
        super(sameDiff, new SDVariable[]{in, grad});
    }

    public TriuBp(INDArray input, INDArray gradient) {
        super(new INDArray[]{input, gradient}, null);
    }

    @Override
    public String opName() {
        return "triu_bp";
    }

    /**
     * triu_bp's output is z = mask(diag)*gradAtOutput (helpers::triuBP; triu.cpp:82-100), the same
     * position mask the forward triu op applies to its own input - a diagonal (elementwise 0/1) operator,
     * so it never reads x's value and is its own adjoint. Hence dL/dx=0 and dL/d(gradAtOutput) is the
     * same masking op applied again, this time to u.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable u = grad.get(0);
        SDVariable dLdGradOutput = new TriuBp(sameDiff, x, u, diag).outputVariable();
        return Arrays.asList(sameDiff.zerosLike(x), dLdGradOutput);
    }


    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(arg(0).dataType());
    }


}
