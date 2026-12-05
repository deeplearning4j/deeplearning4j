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

package org.nd4j.linalg.api.ops.impl.reduce;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SumBp;

import java.util.*;

@NoArgsConstructor
public class SufficientStatistics extends DynamicCustomOp {

    public SufficientStatistics(SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable axis, SDVariable shift) {
        super(null, sameDiff, argsNoNull(x, axis, shift), false);
    }

    private static SDVariable[] argsNoNull(SDVariable x, SDVariable axis, SDVariable shift){
        if(shift == null){
            return new SDVariable[]{x, axis};
        } else {
            return new SDVariable[]{x, axis, shift};
        }
    }

    public SufficientStatistics(@NonNull INDArray x, @NonNull INDArray axes, INDArray shift) {
        if (shift != null)
            addInputArgument(x, axes, shift);
        else
            addInputArgument(x, axes);
    }

    public SufficientStatistics(@NonNull INDArray x, @NonNull INDArray axes) {
        this(x,axes,null);
    }

    @Override
    public String opName() {
        return "sufficient_statistics";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // sufficient_statistics (libnd4j/include/ops/declarable/generic/linalg/sufficient_statistics.cpp)
        // outputs count=N (a shape-derived constant, not a function of x's values), sum=sum(x,axis),
        // squares=sum(x^2,axis) (reduce::SquaredNorm). dX is the sum of each reduction's adjoint:
        // d(sum)/dx broadcasts its upstream gradient back over the reduced axes; d(squares)/dx is
        // 2*x times its upstream gradient, likewise broadcast. count contributes no gradient. The
        // optional 3rd "shift" input is never read by the op body (confirmed: only INPUT_VARIABLE(0/1)
        // are used; the optional 4th "shift" OUTPUT instead echoes a T_ARG constant), so it is a dead
        // passthrough with no gradient either.
        SDVariable x = arg(0);
        SDVariable axisVar = arg(1);
        SDVariable dSum = new SumBp(sameDiff, x, grad.get(1), false, axisVar).outputVariable();
        SDVariable dSquares = new SumBp(sameDiff, x, grad.get(2), false, axisVar).outputVariable();
        SDVariable dX = dSum.add(dSquares.mul(x).mul(2.0));

        List<SDVariable> result = new ArrayList<>();
        result.add(dX);
        result.add(sameDiff.zerosLike(axisVar));
        if (args().length > 2) {
            result.add(sameDiff.zerosLike(arg(2)));
        }
        return result;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && (inputDataTypes.size() == 2 || inputDataTypes.size() == 3),
                "Expected 2 or 3 input data types for %s, got %s", getClass(), inputDataTypes);
        List<DataType> result = new ArrayList<>(Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(0), inputDataTypes.get(0)));
        if (!tArguments.isEmpty()) {
            result.add(inputDataTypes.get(0));
        }
        return result;
    }
}
