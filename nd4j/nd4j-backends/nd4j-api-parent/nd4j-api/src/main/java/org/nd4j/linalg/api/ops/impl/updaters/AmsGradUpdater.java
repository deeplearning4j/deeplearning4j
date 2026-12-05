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

public class AmsGradUpdater extends DynamicCustomOp {

    public AmsGradUpdater() {
        //
    }

    public AmsGradUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable stateV, @NonNull SDVariable stateM, @NonNull SDVariable stateH, double lr, double beta1, double beta2, double epsilon, int iteration) {
        super(sameDiff, new SDVariable[]{gradients, stateV, stateM, stateH});
        addTArgument(lr, beta1, beta2, epsilon);
        addIArgument(iteration);
    }

    public AmsGradUpdater(@NonNull INDArray gradients, @NonNull INDArray stateV, @NonNull INDArray stateM, @NonNull INDArray stateH,
                          double lr, double beta1, double beta2, double epsilon, int iteration) {
        this(gradients, stateV, stateM, stateH, gradients, stateV, stateM, stateH, lr, beta1, beta2, epsilon, iteration);
    }

    public AmsGradUpdater(@NonNull INDArray gradients, @NonNull INDArray stateV, @NonNull INDArray stateM, @NonNull INDArray stateH,
                          @NonNull INDArray updates, @NonNull INDArray updatedStateV, @NonNull INDArray updatedStateM,
                          @NonNull INDArray updatedStateH, double lr, double beta1, double beta2, double epsilon, int iteration) {
        addInputArgument(gradients, stateV, stateM, stateH);
        addOutputArgument(updates, updatedStateV, updatedStateM, updatedStateH);
        addTArgument(lr, beta1, beta2, epsilon);
        addIArgument(iteration);
    }

    /**
     * Tensor-hyperparameter convention: lr/beta1/beta2/epsilon are supplied as scalar tensor
     * inputs (matching native amsGradUpdater.cpp's {@code block.width() > 4} branch,
     * INPUT_VARIABLE(4,5,6,7)) rather than baked as TArgs, so each replay of a compiled plan
     * re-reads the live values. {@code iteration} stays an IArg in both conventions -- it is a
     * structural argument (bias-correction exponent), not a tensor value.
     */
    public AmsGradUpdater(@NonNull SameDiff sameDiff, @NonNull SDVariable gradients, @NonNull SDVariable stateV, @NonNull SDVariable stateM, @NonNull SDVariable stateH, @NonNull SDVariable lr, @NonNull SDVariable beta1, @NonNull SDVariable beta2, @NonNull SDVariable epsilon, int iteration) {
        super(sameDiff, new SDVariable[]{gradients, stateV, stateM, stateH, lr, beta1, beta2, epsilon});
        addIArgument(iteration);
    }

    public AmsGradUpdater(@NonNull INDArray gradients, @NonNull INDArray stateV, @NonNull INDArray stateM, @NonNull INDArray stateH,
                          @NonNull INDArray lr, @NonNull INDArray beta1, @NonNull INDArray beta2, @NonNull INDArray epsilon, int iteration) {
        this(gradients, stateV, stateM, stateH, gradients, stateV, stateM, stateH, lr, beta1, beta2, epsilon, iteration);
    }

    public AmsGradUpdater(@NonNull INDArray gradients, @NonNull INDArray stateV, @NonNull INDArray stateM, @NonNull INDArray stateH,
                          @NonNull INDArray updates, @NonNull INDArray updatedStateV, @NonNull INDArray updatedStateM,
                          @NonNull INDArray updatedStateH, @NonNull INDArray lr, @NonNull INDArray beta1, @NonNull INDArray beta2,
                          @NonNull INDArray epsilon, int iteration) {
        addInputArgument(gradients, stateV, stateM, stateH, lr, beta1, beta2, epsilon);
        addOutputArgument(updates, updatedStateV, updatedStateM, updatedStateH);
        addIArgument(iteration);
    }

    @Override
    public String opName() {
        return "ams_grad_updater";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt, dt, dt);
    }
}
