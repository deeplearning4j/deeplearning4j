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

package org.nd4j.linalg.api.ops.impl.shape.bp;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Tile;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.*;

public class TileBp extends DynamicCustomOp {

    private long[] repeat;

    public TileBp(SameDiff sameDiff, SDVariable in, SDVariable grad, long[] repeat) {
        super(null,sameDiff, new SDVariable[]{in, grad}, false);
        this.repeat = repeat;
        addArguments();
    }

    public TileBp(SameDiff sameDiff, SDVariable in, SDVariable repeat, SDVariable grad) {
        super(null,sameDiff, new SDVariable[]{in, repeat, grad}, false);
        this.repeat = null;
    }

    public TileBp() {}

    private void addArguments() {
        addIArgument(repeat);
    }


    @Override
    public String opName() {
        return "tile_bp";
    }


    /**
     * tile_bp folds each tiled copy of {@code grad} back onto {@code in}'s shape by summation (a
     * pure linear fold, independent of {@code in}'s values). The adjoint of that fold is the forward
     * tile - broadcasting the upstream gradient back out over the same repeat factors.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable u = i_v.get(0);
        if (repeat != null) {
            SDVariable dGradient = new Tile(sameDiff, u, repeat).outputVariable();
            return Arrays.asList(sameDiff.zerosLike(arg(0)), dGradient);
        } else {
            SDVariable repeatVar = arg(1);
            SDVariable dGradient = new Tile(sameDiff, u, repeatVar).outputVariable();
            return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(repeatVar), dGradient);
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes.size() == 2 || (repeat == null && dataTypes.size() == 3) , "Expected list with exactly 2 datatypes for %s, got %s", getClass(), dataTypes);
        // Native tile_bp: x's type when floating; a non-floating x's gradient takes gradO's joined floating type.
        // gradO is the last input (input 1, or input 2 when the repeats are input 1).
        DataType gradO = dataTypes.get(dataTypes.size() - 1);
        return Collections.singletonList(
                JoinedFloatingOutputType.gradientOf(dataTypes.get(0), Collections.singletonList(gradO)));
    }
}
