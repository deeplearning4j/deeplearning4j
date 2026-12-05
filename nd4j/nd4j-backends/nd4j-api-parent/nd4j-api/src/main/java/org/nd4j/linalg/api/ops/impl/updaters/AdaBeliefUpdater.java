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

//https://arxiv.org/pdf/2010.07468.pdf

public class AdaBeliefUpdater extends DynamicCustomOp {

    public AdaBeliefUpdater() {
    }

    public AdaBeliefUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable stateU, @NonNull SDVariable stateM, double lr, double beta1, double beta2, double epsilon, int iteration) {
        super(sameDiff, new SDVariable[]{gradients, stateU, stateM});
        addTArgument(lr, beta1, beta2, epsilon);
        addIArgument(iteration);
    }

    public AdaBeliefUpdater(@NonNull INDArray gradients, @NonNull INDArray stateU, @NonNull INDArray stateM, double lr, double beta1, double beta2, double epsilon, int iteration) {
        this(gradients, stateU, stateM, gradients, stateU, stateM, lr, beta1, beta2, epsilon, iteration);
    }

    public AdaBeliefUpdater(@NonNull INDArray gradients, @NonNull INDArray stateU, @NonNull INDArray stateM, @NonNull INDArray updates, @NonNull INDArray updatedStateU, @NonNull INDArray updatedStateM, double lr, double beta1, double beta2, double epsilon, int iteration) {
        addInputArgument(gradients, stateU, stateM);
        addOutputArgument(updates, updatedStateU, updatedStateM);
        addTArgument(lr, beta1, beta2, epsilon);
        addIArgument(iteration);
    }

    /**
     * Tensor-hyperparameter convention: lr/beta1/beta2/epsilon are supplied as scalar tensor
     * inputs (matching native adaBeliefUpdater.cpp's {@code block.width() > 3} branch,
     * INPUT_VARIABLE(3,4,5,6)) rather than baked as TArgs, so each replay of a compiled plan
     * re-reads the live values. {@code iteration} stays an IArg in both conventions -- it is a
     * structural argument (bias-correction exponent), not a tensor value.
     */
    public AdaBeliefUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable stateU, @NonNull SDVariable stateM, @NonNull SDVariable lr, @NonNull SDVariable beta1, @NonNull SDVariable beta2, @NonNull SDVariable epsilon, int iteration) {
        super(sameDiff, new SDVariable[]{gradients, stateU, stateM, lr, beta1, beta2, epsilon});
        addIArgument(iteration);
    }

    public AdaBeliefUpdater(@NonNull INDArray gradients, @NonNull INDArray stateU, @NonNull INDArray stateM, @NonNull INDArray lr, @NonNull INDArray beta1, @NonNull INDArray beta2, @NonNull INDArray epsilon, int iteration) {
        this(gradients, stateU, stateM, gradients, stateU, stateM, lr, beta1, beta2, epsilon, iteration);
    }

    public AdaBeliefUpdater(@NonNull INDArray gradients, @NonNull INDArray stateU, @NonNull INDArray stateM, @NonNull INDArray updates, @NonNull INDArray updatedStateU, @NonNull INDArray updatedStateM, @NonNull INDArray lr, @NonNull INDArray beta1, @NonNull INDArray beta2, @NonNull INDArray epsilon, int iteration) {
        addInputArgument(gradients, stateU, stateM, lr, beta1, beta2, epsilon);
        addOutputArgument(updates, updatedStateU, updatedStateM);
        addIArgument(iteration);
    }

    @Override
    public String opName() {
        return "adabelief_updater";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt, dt);
    }
}
