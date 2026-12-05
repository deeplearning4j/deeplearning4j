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

public class RmsPropUpdater extends DynamicCustomOp {

    public RmsPropUpdater() {
        //
    }

    public RmsPropUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable state, double lr, double decay, double epsilon) {
        super(sameDiff, new SDVariable[]{gradients, state});
        addTArgument(lr, decay, epsilon);
    }

    public RmsPropUpdater(@NonNull INDArray gradients, @NonNull INDArray state, double lr, double decay, double epsilon) {
        this(gradients, state, gradients, state, lr, decay, epsilon);
    }

    public RmsPropUpdater(@NonNull INDArray gradients, @NonNull INDArray state, @NonNull INDArray updates, @NonNull INDArray updatedState, double lr, double decay, double epsilon) {
        addInputArgument(gradients, state);
        addOutputArgument(updates, updatedState);
        addTArgument(lr, decay, epsilon);
    }

    /**
     * Tensor-hyperparameter convention: lr/decay/epsilon are supplied as scalar tensor inputs
     * (matching native rmsPropUpdater.cpp's {@code block.width() > 2} branch, INPUT_VARIABLE(2,3,4))
     * rather than baked as TArgs, so each replay of a compiled plan re-reads the live values.
     */
    public RmsPropUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable state, @NonNull SDVariable lr, @NonNull SDVariable decay, @NonNull SDVariable epsilon) {
        super(sameDiff, new SDVariable[]{gradients, state, lr, decay, epsilon});
    }

    public RmsPropUpdater(@NonNull INDArray gradients, @NonNull INDArray state, @NonNull INDArray lr, @NonNull INDArray decay, @NonNull INDArray epsilon) {
        this(gradients, state, gradients, state, lr, decay, epsilon);
    }

    public RmsPropUpdater(@NonNull INDArray gradients, @NonNull INDArray state, @NonNull INDArray updates, @NonNull INDArray updatedState, @NonNull INDArray lr, @NonNull INDArray decay, @NonNull INDArray epsilon) {
        addInputArgument(gradients, state, lr, decay, epsilon);
        addOutputArgument(updates, updatedState);
    }

    @Override
    public String opName() {
        return "rms_prop_updater";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt);
    }
}
