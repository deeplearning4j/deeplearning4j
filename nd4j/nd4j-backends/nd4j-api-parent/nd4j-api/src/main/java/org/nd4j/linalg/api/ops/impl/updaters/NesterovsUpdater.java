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

package org.nd4j.linalg.api.ops.impl.updaters;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

public class NesterovsUpdater extends DynamicCustomOp {

    public NesterovsUpdater() {
        //
    }

    public NesterovsUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable state, double lr, double momentum) {
        super(sameDiff, new SDVariable[]{gradients, state});
        addTArgument(lr, momentum);
    }

    public NesterovsUpdater(@NonNull INDArray gradients, @NonNull INDArray state, double lr, double momentum) {
        this(gradients, state, gradients, state, lr, momentum);
    }

    public NesterovsUpdater(@NonNull INDArray gradients, @NonNull INDArray state, @NonNull INDArray updates, @NonNull INDArray updatedState, double lr, double momentum) {
        addInputArgument(gradients, state);
        addOutputArgument(updates, updatedState);
        addTArgument(lr, momentum);
    }

    /**
     * Tensor-hyperparameter convention: lr/momentum are supplied as scalar tensor inputs
     * (matching native nesterovsUpdater.cpp's {@code block.width() > 2} branch, INPUT_VARIABLE(2,3))
     * rather than baked as TArgs, so each replay of a compiled plan re-reads the live values.
     */
    public NesterovsUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable state, @NonNull SDVariable lr, @NonNull SDVariable momentum) {
        super(sameDiff, new SDVariable[]{gradients, state, lr, momentum});
    }

    public NesterovsUpdater(@NonNull INDArray gradients, @NonNull INDArray state, @NonNull INDArray lr, @NonNull INDArray momentum) {
        this(gradients, state, gradients, state, lr, momentum);
    }

    public NesterovsUpdater(@NonNull INDArray gradients, @NonNull INDArray state, @NonNull INDArray updates, @NonNull INDArray updatedState, @NonNull INDArray lr, @NonNull INDArray momentum) {
        addInputArgument(gradients, state, lr, momentum);
        addOutputArgument(updates, updatedState);
    }

    @Override
    public String opName() {
        return "nesterovs_updater";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt);
    }
}
