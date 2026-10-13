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

package org.nd4j.linalg.api.ops.impl.layers.convolution;

import lombok.Builder;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;


@Slf4j
public class BatchNormDerivative extends BatchNorm {

    @Builder(builderMethodName = "derivativeBuilder")
    public BatchNormDerivative(SameDiff sameDiff, SDVariable[] inputFunctions, INDArray[] inputArrays,
                               INDArray[] outputArrays, boolean inPlace, boolean applyGamma,
                               boolean applyBeta, double epsilon, int[] axis) {
        super(sameDiff, inputFunctions, inputArrays, outputArrays, inPlace, applyGamma, applyBeta, epsilon, axis);
    }

    public BatchNormDerivative() {}


    @Override
    public String opName() {
        return "batchnorm_bp";
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op name found for " + opName());
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op name found for " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        throw new UnsupportedOperationException("Unable to take derivative of derivative.");
    }

    /**
     * batchnorm_bp returns dL/dInput, dL/dMean and dL/dVariance, plus dL/dGamma and dL/dBeta when they are applied:
     * one gradient per forward input.
     */
    @Override
    public int getNumOutputs() {
        return 3 + (isApplyGamma() ? 1 : 0) + (isApplyBeta() ? 1 : 0);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // Inputs are [input, mean, variance, gamma?, beta?, dL/dOut]
        int numOutputs = getNumOutputs();
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == numOutputs + 1,
                "Expected %s input datatypes for %s with applyGamma=%s and applyBeta=%s, got %s",
                numOutputs + 1, getClass(), isApplyGamma(), isApplyBeta(), inputDataTypes);
        DataType outputType = inputDataTypes.get(0).isFPType() ? inputDataTypes.get(0) : Nd4j.defaultFloatingPointType();
        return new ArrayList<>(Collections.nCopies(numOutputs, outputType));
    }

}
