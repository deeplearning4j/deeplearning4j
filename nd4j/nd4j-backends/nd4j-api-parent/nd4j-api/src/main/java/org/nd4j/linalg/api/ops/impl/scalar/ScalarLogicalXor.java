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

package org.nd4j.linalg.api.ops.impl.scalar;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseScalarOp;

import java.util.Collections;
import java.util.List;

/**
 * The legacy scalar LogicalXor kernel (native SCALAR_OPS 28, libnd4j/include/loops/legacy_ops.h):
 * {@code z = bitwiseOperand(x) ^ bitwiseOperand(scalar)} in x's type (ops.h LogicalXor).
 */
public class ScalarLogicalXor extends BaseScalarOp {
    public ScalarLogicalXor() {}

    public ScalarLogicalXor(INDArray x, INDArray y, INDArray z, Number num) {
        super(x, y, z, num);
    }

    public ScalarLogicalXor(INDArray x, Number num) {
        super(x, num);
    }

    public ScalarLogicalXor(SameDiff sd, SDVariable in, Number number) {
        super(sd, in, number);
    }

    @Override
    public int opNum() {
        return 28;
    }

    @Override
    public String opName() {
        return "logicalxor_scalar";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v1) {
        return Collections.singletonList(sameDiff.zerosLike(arg()));
    }
}
