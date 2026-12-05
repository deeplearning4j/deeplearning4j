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

package org.nd4j.linalg.api.ops.impl.broadcast;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseBroadcastOp;

import java.util.Arrays;
import java.util.List;

/**
 * The legacy broadcast LogicalAnd kernel (native BROADCAST_OPS 30, libnd4j/include/loops/legacy_ops.h):
 * {@code z = bitwiseOperand(x) & bitwiseOperand(y)} in x's type (ops.h LogicalAnd).
 */
public class BroadcastLogicalAnd extends BaseBroadcastOp {

    public BroadcastLogicalAnd() {}

    public BroadcastLogicalAnd(INDArray x, INDArray y, INDArray z, long... dimension) {
        super(x, y, z, dimension);
    }

    public BroadcastLogicalAnd(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, long[] dimension) {
        super(sameDiff, i_v1, i_v2, dimension);
    }

    public BroadcastLogicalAnd(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace, long[] dimension) {
        super(sameDiff, i_v1, i_v2, inPlace, dimension);
    }

    public BroadcastLogicalAnd(SameDiff sameDiff) {
        super(sameDiff);
    }

    @Override
    public int opNum() {
        return 30;
    }

    @Override
    public String opName() {
        return "broadcast_logicaland";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No ONNX op name found for: " + getClass().getName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Arrays.asList(sameDiff.zerosLike(larg()), sameDiff.zerosLike(rarg()));
    }
}
