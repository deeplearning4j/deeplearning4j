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

package org.nd4j.linalg.api.ops.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

public class SpTreeCell extends DynamicCustomOp {

    public SpTreeCell(){ }

    public SpTreeCell(INDArray corner, INDArray width, INDArray point, long N,
                      boolean contains) {
        inputArguments.add(corner);
        inputArguments.add(width);
        inputArguments.add(point);

        iArguments.add(N);

        outputArguments.add(Nd4j.scalar(contains));
    }

    public SpTreeCell(SameDiff sd, SDVariable corner, SDVariable width, SDVariable point, long dimensions) {
        super(sd, new SDVariable[]{corner, width, point});
        addIArgument(dimensions);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        // Cell containment is a boolean predicate, constant between cell faces.
        return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(arg(1)), sameDiff.zerosLike(arg(2)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> types) {
        return Collections.singletonList(DataType.BOOL);
    }

    @Override
    public String opName() {
        return "cell_contains";
    }
}
