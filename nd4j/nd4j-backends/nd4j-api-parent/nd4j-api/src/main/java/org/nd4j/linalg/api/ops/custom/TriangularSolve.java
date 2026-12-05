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

package org.nd4j.linalg.api.ops.custom;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class TriangularSolve extends DynamicCustomOp {

    public TriangularSolve(INDArray matrix, INDArray rhs, boolean lower, boolean adjoint) {
        addInputArgument(matrix, rhs);
        addBArgument(lower, adjoint);
    }

    /**
     * triangular_solve takes the matrix and the right hand side as inputs; lower and adjoint are B_ARG(0) and
     * B_ARG(1).
     */
    public TriangularSolve(SameDiff sameDiff, SDVariable matrix, SDVariable rhs,
                           boolean lower, boolean adjoint) {
        super(sameDiff, new SDVariable[] {matrix, rhs});
        addBArgument(lower, adjoint);
    }

    /**
     * @deprecated lower and adjoint are boolean arguments of triangular_solve, not inputs: the op never reads
     * inputs 2 and 3, so passing the flags as variables silently fell back to the defaults. The flags must be
     * constant scalars here and are passed on as B_ARG(0)/B_ARG(1). Use
     * {@link #TriangularSolve(SameDiff, SDVariable, SDVariable, boolean, boolean)}.
     */
    @Deprecated
    public TriangularSolve(SameDiff sameDiff, SDVariable matrix, SDVariable rhs,
                           SDVariable lower, SDVariable adjoint) {
        this(sameDiff, matrix, rhs, constantFlag(lower, "lower"), constantFlag(adjoint, "adjoint"));
    }

    private static boolean constantFlag(SDVariable flag, String name) {
        Preconditions.checkArgument(flag != null, "triangular_solve: %s must not be null", name);
        INDArray value = flag.getArr();
        Preconditions.checkArgument(value != null && value.length() == 1,
                "triangular_solve: %s is a boolean argument of the op and must be a constant scalar, got variable %s",
                name, flag.name());
        return value.getDouble(0) != 0.0;
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        if(attributesForNode.containsKey("lower")){
            addBArgument(attributesForNode.get("lower").getB());
        }

        if(attributesForNode.containsKey("adjoint")){
            addBArgument(attributesForNode.get("adjoint").getB());
        }
    }

    @Override
    public String opName() {
        return "triangular_solve";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        boolean lower = numBArguments() == 0 || getBArgument(0);
        boolean adjoint = numBArguments() > 1 && getBArgument(1);
        SDVariable rhsGradient = sameDiff.linalg().triangularSolve(arg(0), gradients.get(0), lower, !adjoint);
        SDVariable matrixGradient = sameDiff.linalg().matmul(rhsGradient,
                GradientMatrixSupport.transpose(sameDiff, outputVariable())).neg();
        if (adjoint) matrixGradient = GradientMatrixSupport.transpose(sameDiff, matrixGradient);
        matrixGradient = GradientMatrixSupport.band(sameDiff, matrixGradient,
                sameDiff.constant(lower ? -1L : 0L), sameDiff.constant(lower ? 0L : -1L));
        return Arrays.asList(matrixGradient, rhsGradient);
    }

    @Override
    public String tensorflowName() {
        return "MatrixTriangularSolve";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        int n = args().length;
        Preconditions.checkState(dataTypes != null && dataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), dataTypes);
        return Collections.singletonList(dataTypes.get(0));
    }
}
