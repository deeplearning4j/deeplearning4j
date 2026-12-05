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

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class ProbablisticMerge extends BaseRandomOp {

    private double probability;

    public ProbablisticMerge() {
        super();
    }

    public ProbablisticMerge(@NonNull INDArray x, @NonNull INDArray y, @NonNull INDArray z, double probability) {
        super(x,y,z);
        this.probability = probability;
        this.extraArgs = new Object[] {probability};
    }

    public ProbablisticMerge(@NonNull INDArray x, @NonNull INDArray y, double probability) {
        this(x, y, x, probability);
    }

    /**
     * Graph constructor: builds {@code probablistic_merge} inside a SameDiff graph (legacy opNum 3,
     * random_ops.h's {@code ProbablisticMerge::op(valueX, valueY, idx, length, helper, extraParams)},
     * {@code extraParams[0]} the threshold) via {@code BaseRandomOp}'s two-variable constructor, the same
     * shape {@link Choice#Choice(SameDiff, SDVariable, SDVariable)} uses for its own two required tensor
     * operands -- this op's native kernel reads BOTH x and y unconditionally (never an optional operand),
     * confirmed by reading {@code ProbablisticMerge::op} directly.
     */
    public ProbablisticMerge(SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable y, double probability) {
        super(sameDiff, x, y);
        this.probability = probability;
        this.extraArgs = new Object[] {probability};
    }

    @Override
    public int opNum() {
        return 3;
    }

    @Override
    public String opName() {
        return "probablistic_merge";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    /**
     * Unlike the single/no-operand distributions above, {@code BaseRandomOp}'s two-variable
     * constructor (used by the graph constructor above, mirroring {@link Choice}) never
     * populates the inherited {@code shape} field -- output extents are resolved from the
     * execution context instead. Reading {@code shape}/{@code dataType} directly here (as the
     * class previously did) is only reachable from the INDArray constructors above, where
     * {@code calculateOutputShape} is never actually invoked (the caller-provided {@code z} is
     * already allocated); it would NPE on {@code shape} for the graph constructor's path. Derive
     * from the live x()/z() operands instead, exactly as {@link Choice#calculateOutputShape(OpContext)}
     * does for the same two-variable constructor shape.
     */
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

    /**
     * Output dtype is x's dtype: {@code ProbablisticMerge::op} is templated on one {@code T} shared by
     * both x and y, so the merged output shares that same type (mirrors {@link Choice#calculateOutputDataTypes}).
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes != null && !inputDataTypes.isEmpty() ? inputDataTypes.get(0) : dataType);
    }

    /**
     * Categorical merge-by-threshold has no reparameterized gradient contract, same convention
     * as {@link Choice#doDiff} and {@link BinomialDistributionEx#doDiff}: zero contribution for
     * each distribution input, not {@code null} (the graph constructor above makes this a real,
     * reachable graph node, so a {@code null} return is a live NPE risk for any gradient-checking
     * caller, not dead code).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(arg(1)));
    }
}
