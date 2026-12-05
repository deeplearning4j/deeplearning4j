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

package org.nd4j.linalg.api.ops.impl.broadcast.bool;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseBroadcastBoolOp;

import java.util.List;

/**
 * Broadcast form of the native BROADCAST_BOOL MatchCondition op (opNum 5): the compare value is
 * {@code d2} (the broadcast y operand); with no extraArgs it degenerates to {@code d1 == d2}
 * (mode 0, eps 0); with extraArgs supplied, {@code eps = extraArgs[0]} and
 * {@code mode = extraArgs[1]} select one of the native {@code op_logic} comparison modes (the
 * native broadcast ABI and the KernelSpec row's T params).
 */
public class BroadcastMatchCondition extends BaseBroadcastBoolOp {

    public BroadcastMatchCondition() {}

    public BroadcastMatchCondition(INDArray x, INDArray y, INDArray z, long... dimension) {
        super(x, y, z, dimension);
    }

    public BroadcastMatchCondition(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, long[] dimension) {
        super(sameDiff, i_v1, i_v2, dimension);
    }

    public BroadcastMatchCondition(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace, long[] dimension) {
        super(sameDiff, i_v1, i_v2, inPlace, dimension);
    }

    public BroadcastMatchCondition(SameDiff sameDiff) {
        super(sameDiff);
    }

    public BroadcastMatchCondition(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, long[] dimension, Object[] extraArgs) {
        super(sameDiff, i_v1, i_v2, dimension, extraArgs);
    }

    public BroadcastMatchCondition(SameDiff sameDiff, SDVariable i_v, long[] dimension, boolean inPlace) {
        super(sameDiff, i_v, dimension, inPlace);
    }

    public BroadcastMatchCondition(SameDiff sameDiff, SDVariable i_v, long[] shape, boolean inPlace, long[] dimension, Object[] extraArgs) {
        super(sameDiff, i_v, shape, inPlace, dimension, extraArgs);
    }

    public BroadcastMatchCondition(SameDiff sameDiff, SDVariable i_v, long[] dimension, Object[] extraArgs) {
        super(sameDiff, i_v, dimension, extraArgs);
    }

    @Override
    public int opNum() {
        return 5;
    }

    @Override
    public boolean extraArgsAreConditionParams() {
        return true;
    }

    @Override
    public String opName() {
        return "broadcast_match_condition";
    }

    @Override
    public String onnxName(){
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName(){
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return null;
    }
}
