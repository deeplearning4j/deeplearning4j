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

public class KnnMinDistance extends DynamicCustomOp {

    public KnnMinDistance() {
    }

    public KnnMinDistance(INDArray point, INDArray lowest, INDArray highest, INDArray distance) {
        inputArguments.add(point);
        inputArguments.add(lowest);
        inputArguments.add(highest);

        outputArguments.add(distance);
    }

    public KnnMinDistance(SameDiff sd, SDVariable point, SDVariable lowest, SDVariable highest) {
        super(sd, new SDVariable[]{point, lowest, highest});
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable point = arg(0).reshape(-1);
        SDVariable low = arg(1).reshape(-1);
        SDVariable high = arg(2).reshape(-1);
        SDVariable below = point.lt(low).castTo(point.dataType());
        SDVariable above = point.gt(high).castTo(point.dataType());
        SDVariable delta = point.sub(low).mul(below).add(point.sub(high).mul(above));
        SDVariable norm = outputVariable();
        SDVariable safeNorm = norm.add(norm.eq(0).castTo(norm.dataType()));
        SDVariable d = delta.div(safeNorm).mul(gradients.get(0));
        return Arrays.asList(sameDiff.reshape(d, sameDiff.shape(arg(0))),
                sameDiff.reshape(d.mul(below).neg(), sameDiff.shape(arg(1))),
                sameDiff.reshape(d.mul(above).neg(), sameDiff.shape(arg(2))));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> types) {
        return Collections.singletonList(types.get(0));
    }

    @Override
    public String opName() {
        return "knn_mindistance";
    }
}
