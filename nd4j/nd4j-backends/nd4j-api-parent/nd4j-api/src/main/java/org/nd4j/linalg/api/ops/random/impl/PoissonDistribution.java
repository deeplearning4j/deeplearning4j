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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

/**
 * Legacy random op 15 ({@code distribution_poisson}, libnd4j {@code randomOps::PoissonDistribution}): fills Z with
 * Poisson(lambda) samples, as whole numbers in Z's data type. lambda is either one value for every element (extra
 * argument 0) or one value per element (the input array, like {@link BernoulliDistribution}'s per-element
 * probabilities). lambda &lt;= 0 or NaN yields 0. Sampling is counter-based (Knuth below lambda = 10, Hoermann's PTRS
 * above), so CPU, CUDA and Vulkan draw the same values for the same seed; see {@code CounterSampling} in
 * {@code ops/random_ops.h}.
 *
 * <p>Not to be confused with {@link org.nd4j.linalg.api.ops.random.custom.RandomPoisson} ({@code random_poisson}),
 * the TensorFlow-compatible declarable op that takes the output shape as an input array.
 */
public class PoissonDistribution extends BaseRandomOp {
    private double lambda;

    public PoissonDistribution(SameDiff sd, double lambda, DataType dataType, long[] shape) {
        super(sd, shape);
        this.lambda = lambda;
        this.extraArgs = new Object[] {this.lambda};
        super.dataType = dataType;
    }

    /**
     * SameDiff form with one lambda per element: the output has the shape and data type of {@code lambdas}.
     */
    public PoissonDistribution(SameDiff sd, @NonNull SDVariable lambdas) {
        super(sd, lambdas);
        this.lambda = 0.0;
        this.extraArgs = new Object[] {this.lambda};
        super.dataType = lambdas.dataType();
    }

    public PoissonDistribution() {
        super();
    }

    public PoissonDistribution(double lambda, DataType dataType, long... shape) {
        this(Nd4j.createUninitialized(dataType, shape), lambda);
    }

    /**
     * Fills z with Poisson samples sharing one lambda.
     */
    public PoissonDistribution(@NonNull INDArray z, double lambda) {
        super(null, null, z);
        this.lambda = lambda;
        this.extraArgs = new Object[] {this.lambda};
        this.shape = z.shape();
        this.dataType = z.dataType();
    }

    /**
     * Fills z with Poisson samples, element i drawn with lambda {@code lambdas[i]}.
     */
    public PoissonDistribution(@NonNull INDArray z, @NonNull INDArray lambdas) {
        super(lambdas, null, z);
        if (lambdas.length() != z.length())
            throw new ND4JIllegalStateException("Length of lambda array [" + lambdas.length()
                    + "] doesn't match length of output array [" + z.length() + "]");
        this.lambda = 0.0;
        this.extraArgs = new Object[] {this.lambda};
        this.shape = z.shape();
        this.dataType = z.dataType();
    }

    @Override
    public int opNum() {
        return 15;
    }

    @Override
    public String opName() {
        return "distribution_poisson";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " + opName());
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        return calculateOutputShape();
    }

    @Override
    public List<DataBuffer> calculateOutputShape() {
        LongShapeDescriptor longShapeDescriptor = LongShapeDescriptor.fromShape(shape, dataType);
        return Collections.singletonList(Nd4j.createBuffer(longShapeDescriptor.toShapeInfo()));
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Collections.emptyList(); // sampling is not differentiable
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // Scalar form: no inputs, the configured data type. Per-element form: the lambdas' data type.
        return Collections.singletonList(dataType);
    }
}
