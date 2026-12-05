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

public class BarnesHutGains extends DynamicCustomOp {

    public BarnesHutGains(){ }

    public BarnesHutGains(INDArray output, INDArray input, INDArray gradx, INDArray epsilon) {

        inputArguments.add(input);
        inputArguments.add(gradx);
        inputArguments.add(epsilon);

        outputArguments.add(output);
    }

    public BarnesHutGains(SameDiff sd, SDVariable input, SDVariable grad, SDVariable epsilon) {
        super(sd, new SDVariable[]{input, grad, epsilon});
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable different = sameDiff.math().sign(arg(1)).neq(sameDiff.math().sign(arg(2)))
                .castTo(arg(0).dataType());
        SDVariable slope = different.mul(0.2).add(0.8);
        SDVariable unclipped = arg(0).mul(slope).add(different.mul(0.2));
        SDVariable dx = gradients.get(0).mul(slope).mul(unclipped.gte(0.01).castTo(arg(0).dataType()));
        return Arrays.asList(dx, sameDiff.zerosLike(arg(1)), sameDiff.zerosLike(arg(2)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> types) {
        return Collections.singletonList(types.get(0));
    }

    @Override
    public String opName() {
        return "barnes_gains";
    }
}
