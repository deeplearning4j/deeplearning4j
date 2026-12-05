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

import lombok.EqualsAndHashCode;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.common.util.ArrayUtil;

import java.util.Arrays;
import java.util.List;

@EqualsAndHashCode
public class MmulBp extends DynamicCustomOp {

    protected MMulTranspose mt;


    public MmulBp(SameDiff sameDiff,
                  SDVariable x,
                  SDVariable y,
                  SDVariable eps,
                  MMulTranspose mt) {
        super(null,sameDiff,new SDVariable[]{x,y,eps});
        this.mt = mt;
        addIArgument(ArrayUtil.fromBoolean(mt.isTransposeA()), ArrayUtil.fromBoolean(mt.isTransposeB()), ArrayUtil.fromBoolean(mt.isTransposeResult()));
    }


    /**
     * Gradients of {@code alpha * op(x) * op(y)}: both are scaled by the forward alpha.
     */
    public MmulBp(SameDiff sameDiff,
                  SDVariable x,
                  SDVariable y,
                  SDVariable eps,
                  MMulTranspose mt,
                  double alpha) {
        this(sameDiff, x, y, eps, mt);
        addTArgument(alpha);
    }


    public MmulBp(SameDiff sameDiff,
                  SDVariable x,
                  SDVariable y,
                  SDVariable eps) {
        this(sameDiff,x,y, eps, MMulTranspose.allFalse());
    }


    public MmulBp(INDArray x,
                  INDArray y,
                  INDArray eps,
                  INDArray dldx,
                  INDArray dldy,
                  MMulTranspose mt) {
        super(null, new INDArray[]{x, y, eps}, new INDArray[]{dldx, dldy});
        if (mt != null) {
          this.mt = mt;
          addIArgument(ArrayUtil.fromBoolean(mt.isTransposeA()),
                       ArrayUtil.fromBoolean(mt.isTransposeB()),
                       ArrayUtil.fromBoolean(mt.isTransposeResult()));
        }
    }


    public MmulBp() {}


    @Override
    public void configureFromArguments() {
        mt = MMulTranspose.builder()
                .transposeA(numIArguments() > 0 && getIArgument(0) != 0)
                .transposeB(numIArguments() > 1 && getIArgument(1) != 0)
                .transposeResult(numIArguments() > 2 && getIArgument(2) != 0)
                .build();
    }

    @Override
    public String opName() {
        return "matmul_bp";
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v1) {
        SDVariable x = arg(0);
        SDVariable y = arg(1);
        SDVariable eps = arg(2);
        SDVariable gradDldx = i_v1.get(0);
        SDVariable gradDldy = i_v1.get(1);
        double alpha = numTArguments() > 0 ? getTArgument(0) : 1.0;

        // epsIsScalar picks between two structurally different formulas - the "general" branch's
        // matmul(eps, y, ...) call is invalid (not just suboptimal) when eps is actually rank-0,
        // since a scalar cannot be a matmul operand. Which formula applies is a property of the
        // real runtime ranks of x/y/eps (matmul_bp's own eps->isScalar() && x/y->isVector() check
        // in generic/blas/matmul.cpp), not something resolvable from a Java-side static shape
        // read - eps is the upstream gradient on the forward matmul's output, so it is routinely
        // an ARRAY-typed (unresolved) computed value. The native matmul_bp_bp op makes exactly
        // this same two-way decision, but against the real NDArrays at execution time.
        SDVariable[] outs = new MmulBpBp(sameDiff, x, y, eps, gradDldx, gradDldy, mt, alpha).outputVariables();
        return Arrays.asList(outs[0], outs[1], outs[2]);
    }


    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 3, "Expected exactly 3 inputs to matmul_bp op, got %s", dataTypes);
        Preconditions.checkState(dataTypes.get(0).isFPType() && dataTypes.get(1).isFPType() && dataTypes.get(0).isFPType(), "Inputs to matmul_bp op must both be a floating" +
                "point type: got %s", dataTypes);
        return dataTypes.subList(0, 2);
    }
}

