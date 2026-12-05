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
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Reshapes {@code input} to the shape and order of {@code shapeTemplate}. Only the template's shape and
 * order are read, never its values. The output is a view of {@code input} when its layout allows one,
 * otherwise a dense copy (native {@code ops/declarable/generic/shape/reshape_as.cpp}).
 */
@NoArgsConstructor
public class ReshapeAs extends DynamicCustomOp {

    public ReshapeAs(SameDiff sameDiff, SDVariable input, SDVariable shapeTemplate) {
        super(null, sameDiff, new SDVariable[]{input, shapeTemplate});
    }

    public ReshapeAs(INDArray input, INDArray shapeTemplate) {
        super(new INDArray[]{input, shapeTemplate}, null);
    }

    @Override
    public String opName() {
        return "reshapeas";
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No op name found for tensorflow!");
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        // The template contributes only its shape, so its gradient is zero.
        SDVariable inputGrad = sameDiff.reshape(gradients.get(0), sameDiff.shape(arg(0)));
        return Arrays.asList(inputGrad, sameDiff.zerosLike(arg(1)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        return Collections.singletonList(dataTypes.get(0));
    }
}
