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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.common.util.ArrayUtil;

import java.util.Arrays;
import java.util.List;

/**
 * Second-order gradient of {@link MmulBp} w.r.t. its own (x,y,eps) inputs, given upstream
 * gradients on MmulBp's own (dldx,dldy) outputs. Mirrors MmulBp.doDiff()'s dot-product-vs-general
 * formula split exactly, but resolved natively against the real NDArrays' actual ranks instead of
 * a Java-side static shape read on eps - eps can legitimately be a true rank-0 scalar for the
 * dot-product case, which is not a valid matmul operand, so that decision cannot be made before
 * the real data is available.
 */
public class MmulBpBp extends DynamicCustomOp {

    protected MMulTranspose mt;

    public MmulBpBp(SameDiff sameDiff,
                     SDVariable x,
                     SDVariable y,
                     SDVariable eps,
                     SDVariable gradDldx,
                     SDVariable gradDldy,
                     MMulTranspose mt,
                     double alpha) {
        super(null, sameDiff, new SDVariable[]{x, y, eps, gradDldx, gradDldy});
        this.mt = mt;
        addIArgument(ArrayUtil.fromBoolean(mt.isTransposeA()), ArrayUtil.fromBoolean(mt.isTransposeB()),
                ArrayUtil.fromBoolean(mt.isTransposeResult()));
        addTArgument(alpha);
    }

    public MmulBpBp() {}

    @Override
    public String opName() {
        return "matmul_bp_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 5,
                "Expected exactly 5 inputs to matmul_bp_bp op, got %s", dataTypes);
        return Arrays.asList(dataTypes.get(0), dataTypes.get(1), dataTypes.get(2));
    }
}
