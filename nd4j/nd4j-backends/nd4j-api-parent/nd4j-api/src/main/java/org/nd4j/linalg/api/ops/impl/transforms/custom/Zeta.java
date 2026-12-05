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
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.BaseDynamicTransformOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class Zeta extends BaseDynamicTransformOp {

    public Zeta(SameDiff sameDiff, SDVariable x, SDVariable q) {
        super(sameDiff, new SDVariable[] {x, q} ,false);
    }

    public Zeta(INDArray x, INDArray q) {
        super(new INDArray[]{x, q}, null);
    }

    public Zeta() {}

    @Override
    public String opName() {
        return "zeta";
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        return "Zeta";
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        // zeta(x,q) = sum_{n=0}^inf (q+n)^-x (Hurwitz zeta; libnd4j/include/ops/declarable/helpers/zeta.h
        // zetaScalar: s = pow(q,-x) + sum pow(q+n,-x) + Euler-Maclaurin tail). Differentiating the series
        // termwise w.r.t. q: d/dq zeta(x,q) = -x * sum (q+n)^-(x+1) = -x * zeta(x+1,q), a closed form
        // composable from the op itself. d/dx zeta(x,q) = -sum log(q+n)*(q+n)^-x has NO closed form
        // reducible to zeta itself -- TensorFlow's own Zeta gradient (_ZetaGrad) makes the identical choice
        // and returns no gradient for x, only for q; matching that precedent (and this task's own
        // convention for structurally non-differentiable argument slots, e.g. BroadcastTo's shape),
        // x gets zero gradient here.
        SDVariable x = arg(0);
        SDVariable q = arg(1);
        SDVariable grad = i_v.get(0);
        SDVariable zetaXPlus1 = new Zeta(sameDiff, x.add(1.0), q).outputVariable();
        SDVariable dq = zetaXPlus1.mul(x).mul(-1.0).mul(grad);
        return Arrays.asList(sameDiff.zerosLike(x), dq);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes for %s, got %s", getClass(), dataTypes);
        Preconditions.checkState(dataTypes.get(0).isFPType(), "Input 0 datatype must be a floating point type, got %s", dataTypes.get(0));
        Preconditions.checkState(dataTypes.get(1).isFPType(), "Input 1 datatype must be a floating point type, got %s", dataTypes.get(1));
        Preconditions.checkState(dataTypes.get(0) == dataTypes.get(1), "Input datatypes must be equal, type, got %s", dataTypes);
        return Collections.singletonList(dataTypes.get(0));
    }
}
