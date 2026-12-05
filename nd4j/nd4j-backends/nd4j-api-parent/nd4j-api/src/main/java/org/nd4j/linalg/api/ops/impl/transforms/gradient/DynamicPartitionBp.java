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

package org.nd4j.linalg.api.ops.impl.transforms.gradient;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.*;


public class DynamicPartitionBp extends DynamicCustomOp {

    private int numPartitions;

    public DynamicPartitionBp() {
    }

    public DynamicPartitionBp(SameDiff sameDiff, SDVariable input, SDVariable partitions, SDVariable[] gradsAtOutput, int numPartitions) {
        super(null, sameDiff,  argsArray(input, partitions, gradsAtOutput), false);
        this.numPartitions = numPartitions;
        addArgs();
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable input = arg(0);
        SDVariable partitions = arg(1);
        SDVariable u = i_v.get(0);

        // dynamic_partition_bp gathers each grads[k] back to the positions that the forward
        // dynamic_partition scattered there; input's VALUE is never read (only partitions decides
        // the scatter), so the second-order gradient w.r.t. each grads[k] is the same forward
        // scatter (dynamic_partition) applied to the upstream gradient instead of input.
        // partitions is a fixed integer index, not a differentiable value -> zerosLike.
        SDVariable[] dGrads = sameDiff.dynamicPartition(u, partitions, numPartitions);

        List<SDVariable> out = new ArrayList<>();
        out.add(sameDiff.zerosLike(input));
        out.add(sameDiff.zerosLike(partitions));
        out.addAll(Arrays.asList(dGrads));
        return out;
    }

    @Override
    public void configureFromArguments() {
        numPartitions = getIArgument(0).intValue();
    }

    protected void addArgs() {
        addIArgument(numPartitions);
    }


    @Override
    public String opName() {
        return "dynamic_partition_bp";
    }

    @Override
    public int getNumOutputs(){
        return 1;
    }

    private static SDVariable[] argsArray(SDVariable input, SDVariable partitions, SDVariable[] grads){
        SDVariable[] out = new SDVariable[grads.length + 2];
        out[0] = input;
        out[1] = partitions;
        System.arraycopy(grads, 0, out, 2, grads.length);
        return out;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        return Collections.singletonList(dataTypes.get(0));
    }

}
