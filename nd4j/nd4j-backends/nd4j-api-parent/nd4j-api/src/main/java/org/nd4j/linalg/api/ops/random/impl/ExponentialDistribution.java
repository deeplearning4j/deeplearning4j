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
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

/**
 * Legacy random op 13 ({@code distribution_exponential}, libnd4j {@code randomOps::ExponentialDistribution}):
 * fills Z with Exponential(lambda) samples, {@code xVal = -log(uniform(0,1))}, {@code xVal <= 0 ? 0 : xVal / lambda}
 * (random_ops.h's {@code ExponentialDistribution::op(idx, length, helper, extraParams)}, {@code extraParams[0]}
 * the shared lambda). Only the no-operand (shared scalar lambda) form is exposed here: the native op's one-operand
 * (x) overload does not treat x as a per-element lambda like {@link BernoulliDistribution}/{@link PoissonDistribution}/
 * {@link GammaDistribution} do -- it substitutes x directly for the already-log-transformed draw
 * ({@code valueX <= 0 ? 0 : valueX / lambda}), a materially different per-element contract that is out of scope here.
 *
 * <p>Not to be confused with {@link org.nd4j.linalg.api.ops.random.custom.RandomExponential}
 * ({@code random_exponential}), the TensorFlow-compatible declarable op that takes the output shape as an
 * input array.
 */
public class ExponentialDistribution extends BaseRandomOp {
    private double lambda;

    public ExponentialDistribution() {
        super();
    }

    public ExponentialDistribution(SameDiff sd, double lambda, DataType dataType, long[] shape) {
        super(sd, shape);
        this.lambda = lambda;
        this.extraArgs = new Object[] {this.lambda};
        super.dataType = dataType;
    }

    public ExponentialDistribution(double lambda, DataType dataType, long... shape) {
        this(Nd4j.createUninitialized(dataType, shape), lambda);
    }

    /**
     * Fills z with Exponential samples sharing one lambda.
     */
    public ExponentialDistribution(@NonNull INDArray z, double lambda) {
        super(null, null, z);
        this.lambda = lambda;
        this.extraArgs = new Object[] {this.lambda};
        this.shape = z.shape();
        this.dataType = z.dataType();
    }

    @Override
    public int opNum() {
        return 13;
    }

    @Override
    public String opName() {
        return "distribution_exponential";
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

    // calculateOutputDataTypes: no override needed -- BaseRandomOp.calculateOutputDataTypes()
    // already returns this.dataType, which every constructor above sets explicitly.
}
