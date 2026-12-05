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

public class AdaDeltaUpdater extends DynamicCustomOp {

    public AdaDeltaUpdater() {
        //
    }

    public AdaDeltaUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable stateMsg, @NonNull SDVariable stateMsdx, double rho, double epsilon) {
        super(sameDiff, new SDVariable[]{gradients, stateMsg, stateMsdx});
        addTArgument(rho, epsilon);
    }

    public AdaDeltaUpdater(@NonNull INDArray gradients, @NonNull INDArray stateMsg, @NonNull INDArray stateMsdx, double rho, double epsilon) {
        this(gradients, stateMsg, stateMsdx, gradients, stateMsg, stateMsdx, rho, epsilon);
    }

    public AdaDeltaUpdater(@NonNull INDArray gradients, @NonNull INDArray stateMsg, @NonNull INDArray stateMsdx, @NonNull INDArray updates, @NonNull INDArray updatedStateMsg, @NonNull INDArray updatedStateMsdx, double rho, double epsilon) {
        addInputArgument(gradients, stateMsg, stateMsdx);
        addOutputArgument(updates, updatedStateMsg, updatedStateMsdx);
        addTArgument(rho, epsilon);
    }

    /**
     * Tensor-hyperparameter convention: rho/epsilon are supplied as scalar tensor inputs
     * (matching native adaDeltaUpdater.cpp's {@code block.width() > 3} branch, INPUT_VARIABLE(3,4))
     * rather than baked as TArgs, so each replay of a compiled plan re-reads the live values.
     * Note ada_delta_updater has no learning-rate operand in either convention.
     */
    public AdaDeltaUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable stateMsg, @NonNull SDVariable stateMsdx, @NonNull SDVariable rho, @NonNull SDVariable epsilon) {
        super(sameDiff, new SDVariable[]{gradients, stateMsg, stateMsdx, rho, epsilon});
    }

    public AdaDeltaUpdater(@NonNull INDArray gradients, @NonNull INDArray stateMsg, @NonNull INDArray stateMsdx, @NonNull INDArray rho, @NonNull INDArray epsilon) {
        this(gradients, stateMsg, stateMsdx, gradients, stateMsg, stateMsdx, rho, epsilon);
    }

    public AdaDeltaUpdater(@NonNull INDArray gradients, @NonNull INDArray stateMsg, @NonNull INDArray stateMsdx, @NonNull INDArray updates, @NonNull INDArray updatedStateMsg, @NonNull INDArray updatedStateMsdx, @NonNull INDArray rho, @NonNull INDArray epsilon) {
        addInputArgument(gradients, stateMsg, stateMsdx, rho, epsilon);
        addOutputArgument(updates, updatedStateMsg, updatedStateMsdx);
    }

    @Override
    public String opName() {
        return "ada_delta_updater";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt, dt);
    }
}
