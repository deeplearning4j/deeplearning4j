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
 * Legacy random op 16 ({@code distribution_gamma}, libnd4j {@code randomOps::GammaDistribution}): fills Z with
 * Gamma(alpha, rate beta) samples (mean alpha / beta, variance alpha / beta^2). alpha is either one value for every
 * element (extra argument 0) or one value per element (the input array, like {@link BernoulliDistribution}'s
 * per-element probabilities); beta is always extra argument 1. alpha &lt;= 0 or NaN yields 0, beta &lt;= 0 or NaN
 * yields NaN. Sampling is counter-based Marsaglia-Tsang, so CPU, CUDA and Vulkan draw the same values for the same
 * seed; see {@code CounterSampling} in {@code ops/random_ops.h}.
 *
 * <p>Not to be confused with {@link org.nd4j.linalg.api.ops.random.custom.RandomGamma} ({@code random_gamma}), the
 * TensorFlow-compatible declarable op that takes the output shape as an input array.
 */
public class GammaDistribution extends BaseRandomOp {
    private double alpha;
    private double beta;

    public GammaDistribution(SameDiff sd, double alpha, double beta, DataType dataType, long[] shape) {
        super(sd, shape);
        this.alpha = alpha;
        this.beta = beta;
        this.extraArgs = new Object[] {this.alpha, this.beta};
        super.dataType = dataType;
    }

    /**
     * SameDiff form with one alpha per element: the output has the shape and data type of {@code alphas}.
     */
    public GammaDistribution(SameDiff sd, @NonNull SDVariable alphas, double beta) {
        super(sd, alphas);
        this.alpha = 0.0;
        this.beta = beta;
        this.extraArgs = new Object[] {this.alpha, this.beta};
        super.dataType = alphas.dataType();
    }

    public GammaDistribution() {
        super();
    }

    public GammaDistribution(double alpha, double beta, DataType dataType, long... shape) {
        this(Nd4j.createUninitialized(dataType, shape), alpha, beta);
    }

    /**
     * Fills z with Gamma(alpha, rate beta) samples sharing one alpha.
     */
    public GammaDistribution(@NonNull INDArray z, double alpha, double beta) {
        super(null, null, z);
        this.alpha = alpha;
        this.beta = beta;
        this.extraArgs = new Object[] {this.alpha, this.beta};
        this.shape = z.shape();
        this.dataType = z.dataType();
    }

    /**
     * Fills z with Gamma samples, element i drawn with shape {@code alphas[i]} and the common rate beta.
     */
    public GammaDistribution(@NonNull INDArray z, @NonNull INDArray alphas, double beta) {
        super(alphas, null, z);
        if (alphas.length() != z.length())
            throw new ND4JIllegalStateException("Length of alpha array [" + alphas.length()
                    + "] doesn't match length of output array [" + z.length() + "]");
        this.alpha = 0.0;
        this.beta = beta;
        this.extraArgs = new Object[] {this.alpha, this.beta};
        this.shape = z.shape();
        this.dataType = z.dataType();
    }

    @Override
    public int opNum() {
        return 16;
    }

    @Override
    public String opName() {
        return "distribution_gamma";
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
        // Scalar form: no inputs, the configured data type. Per-element form: the alphas' data type.
        return Collections.singletonList(dataType);
    }
}
