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
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class Logdet extends DynamicCustomOp {

    public Logdet(INDArray input) {
        addInputArgument(input);
    }

    public Logdet(SameDiff sameDiff, SDVariable input) {
        super(sameDiff, new SDVariable[]{input});
    }

    @Override
    public String opName() {
        return "logdet";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        // Native logdet uses Cholesky: only the lower triangle defines the symmetric matrix.
        SDVariable lower = GradientMatrixSupport.band(sameDiff, arg(), sameDiff.constant(-1L), sameDiff.constant(0L));
        SDVariable diagonal = GradientMatrixSupport.band(sameDiff, arg(), sameDiff.constant(0L), sameDiff.constant(0L));
        SDVariable symmetric = lower.add(GradientMatrixSupport.transpose(sameDiff, lower)).sub(diagonal);
        SDVariable inverse = sameDiff.linalg().solve(symmetric, GradientMatrixSupport.identity(sameDiff, arg()));
        SDVariable projected = GradientMatrixSupport.band(sameDiff, inverse,
                sameDiff.constant(-1L), sameDiff.constant(0L)).mul(2)
                .sub(GradientMatrixSupport.band(sameDiff, inverse, sameDiff.constant(0L), sameDiff.constant(0L)));
        SDVariable eps = sameDiff.expandDims(sameDiff.expandDims(gradients.get(0), -1), -1);
        return Collections.singletonList(projected.mul(eps));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        // Native computes in one floating type (matrix_determinant.cpp): a floating input keeps its type,
        // any other input is converted to the default floating point type.
        DataType inputType = inputDataTypes.get(0);
        return Collections.singletonList(inputType.isFPType() ? inputType : Nd4j.defaultFloatingPointType());
    }
}
