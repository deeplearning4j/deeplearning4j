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

package org.nd4j.linalg.api.ops.random.impl;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class Choice extends BaseRandomOp {

    public Choice() {
        // no-op
    }

    public Choice(@NonNull INDArray source, @NonNull INDArray probabilities, @NonNull INDArray z) {
        super(source, probabilities, z);
        // source may be any dtype (each output element is a copy of a source element, no
        // arithmetic); probabilities are weights and must be floating point; the output is a
        // verbatim copy of source, so it must share source's dtype.
        Preconditions.checkArgument(probabilities.dataType().isFPType(),
                "Probabilities must be a floating point type, got %s", probabilities.dataType());
        Preconditions.checkArgument(z.dataType() == source.dataType(),
                "Output data type must match source data type: %s vs. %s", z.dataType(), source.dataType());
        Preconditions.checkState(source.length() == probabilities.length(), "From & probabilities length mismatch: %s vs. %s",
                source.length(), probabilities.length());
        this.extraArgs = new Object[] {0.0};
    }

    /**
     * Graph constructor: builds {@code choice} inside a SameDiff graph (legacy opNum 5,
     * RandomGenerationContract.h's ConstantGenRngKind::CHOICE), mirroring every other
     * legacy random row's own impl-package SameDiff constructor (e.g.
     * GaussianDistribution(SameDiff, ...)) but with two tensor operands, via
     * BaseRandomOp's two-variable constructor.
     */
    public Choice(SameDiff sameDiff, @NonNull SDVariable source, @NonNull SDVariable probabilities) {
        super(sameDiff, source, probabilities);
        this.extraArgs = new Object[] {0.0};
    }

    @Override
    public int opNum() {
        return 5;
    }

    @Override
    public String opName() {
        return "choice";
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        INDArray source = oc == null ? x() : oc.getInputArray(0);
        INDArray output = oc == null ? z() : oc.getOutputArray(0);
        INDArray shapeSource = output == null ? source : output;
        if (shapeSource == null) {
            return Collections.emptyList();
        }
        LongShapeDescriptor descriptor = LongShapeDescriptor.fromShape(shapeSource.shape(), shapeSource.dataType());
        return Collections.singletonList(Nd4j.createBuffer(descriptor.toShapeInfo()));
    }

    @Override
    public List<DataBuffer> calculateOutputShape() {
        return calculateOutputShape(null);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // Categorical sampling has no reparameterized gradient contract. Match the discrete
        // sampler convention with a zero contribution for each distribution input.
        return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(arg(1)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2,
                "Expected exactly 2 input datatypes (source, probabilities) for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
