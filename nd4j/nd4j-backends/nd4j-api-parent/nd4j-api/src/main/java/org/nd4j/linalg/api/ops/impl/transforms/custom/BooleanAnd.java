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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.BaseDynamicTransformOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * @deprecated Use {@link LogicalAnd}. Both execute {@code boolean_and}; only {@link LogicalAnd} is registered
 * for op-name resolution, so a graph built with this class deserializes as {@link LogicalAnd}.
 */
@Deprecated
public class BooleanAnd extends BaseDynamicTransformOp {
    public BooleanAnd() {}

    public BooleanAnd(SameDiff sameDiff, SDVariable x, SDVariable y) {
        this(sameDiff, new SDVariable[]{x, y}, false);
    }

    public BooleanAnd(SameDiff sameDiff, SDVariable[] args, boolean inPlace) {
        super(sameDiff, args, inPlace);
    }

    public BooleanAnd(INDArray[] inputs, INDArray[] outputs) {
        super(inputs, outputs);
    }

    public BooleanAnd(INDArray x, INDArray y) {
        this(new INDArray[]{x, y}, null);
    }

    @Override
    public String opName() {
        return "boolean_and";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Arrays.asList(sameDiff.zerosLike(args()[0]), sameDiff.zerosLike(args()[1]));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        return Collections.singletonList(DataType.BOOL);
    }
}
