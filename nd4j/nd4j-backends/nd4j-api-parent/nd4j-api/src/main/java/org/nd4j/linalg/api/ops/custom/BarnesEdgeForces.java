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

public class BarnesEdgeForces extends DynamicCustomOp {

    public BarnesEdgeForces(){ }

    public BarnesEdgeForces(INDArray rowP, INDArray colP, INDArray valP, INDArray dataP, long N,
                            INDArray output) {

        inputArguments.add(rowP);
        inputArguments.add(colP);
        inputArguments.add(valP);
        inputArguments.add(dataP);

        iArguments.add(N);

        outputArguments.add(output);
    }

    public BarnesEdgeForces(SameDiff sd, SDVariable rows, SDVariable columns, SDVariable values,
                            SDVariable data, long count) {
        super(sd, new SDVariable[]{rows, columns, values, data});
        addIArgument(count);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        long count = getIArgument(0);
        SDVariable source = CsrGradientSupport.sources(sameDiff, arg(0), arg(1), count);
        SDVariable destination = arg(1).reshape(-1);
        SDVariable delta = sameDiff.gather(arg(3), source, 0).sub(sameDiff.gather(arg(3), destination, 0));
        SDVariable denom = delta.mul(delta).sum(true, 1).add(1);
        SDVariable eps = sameDiff.gather(gradients.get(0), source, 0);
        SDVariable dot = delta.mul(eps).sum(true, 1);
        SDVariable values = arg(2).reshape(-1, 1);
        SDVariable dd = eps.sub(delta.mul(dot).mul(2).div(denom)).mul(values).div(denom);
        SDVariable dataGradient = sameDiff.unsortedSegmentSum(dd, source, (int) count)
                .sub(sameDiff.unsortedSegmentSum(dd, destination, (int) count));
        return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(arg(1)),
                sameDiff.reshape(dot.div(denom), sameDiff.shape(arg(2))), dataGradient);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> types) {
        return Collections.singletonList(types.get(3));
    }

    @Override
    public String opName() {
        return "barnes_edge_forces";
    }
}
