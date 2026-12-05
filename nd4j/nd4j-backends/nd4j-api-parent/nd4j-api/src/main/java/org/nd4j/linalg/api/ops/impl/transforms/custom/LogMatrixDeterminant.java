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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

public class LogMatrixDeterminant extends DynamicCustomOp {

    public LogMatrixDeterminant() {
        //
    }

    public LogMatrixDeterminant(SameDiff sameDiff, SDVariable in, boolean inPlace) {
        super(null, sameDiff, new SDVariable[]{in}, inPlace);
    }


    @Override
    public String opName() {
        return "log_matrix_determinant";
    }

    @Override
    public String tensorflowName() {
        return "LogMatrixDeterminant";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        // y = log|det(A)|; d(log|det A|) = d(det A)/det(A) = trace(A^-1 dA) regardless of det's sign
        // (native: helpers::logAbsDeterminant, libnd4j/include/ops/declarable/generic/linalg/matrix_determinant.cpp),
        // so dA = grad * A^-T. Same pattern as the existing MatrixDeterminant#doDiff in this package,
        // minus its "* det(A)" factor (which cancels here because we differentiate the log).
        SDVariable input = arg();
        SDVariable grad = i_v.get(0);
        SDVariable inv = sameDiff.math().matrixInverse(input);
        return Collections.singletonList(grad.mul(sameDiff.transpose(inv)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 1, "Expected exactly 1 input datatype for %s, got %s", getClass(), dataTypes);
        // Native computes in one floating type (matrix_determinant.cpp): a floating input keeps its type,
        // any other input is converted to the default floating point type.
        DataType inputType = dataTypes.get(0);
        return Collections.singletonList(inputType.isFPType() ? inputType : Nd4j.defaultFloatingPointType());
    }
}
