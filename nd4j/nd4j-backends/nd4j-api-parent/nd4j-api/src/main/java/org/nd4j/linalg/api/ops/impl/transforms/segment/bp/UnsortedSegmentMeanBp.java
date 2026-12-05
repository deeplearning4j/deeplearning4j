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

package org.nd4j.linalg.api.ops.impl.transforms.segment.bp;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMean;

import java.util.Arrays;
import java.util.List;

public class UnsortedSegmentMeanBp extends DynamicCustomOp {

    private int numSegments;

    public UnsortedSegmentMeanBp(SameDiff sameDiff, SDVariable data, SDVariable segmentIds, SDVariable gradient, int numSegments) {
        super(null, sameDiff,  new SDVariable[] {data, segmentIds, gradient}, false);
        this.numSegments = numSegments;
        addIArgument(numSegments);
    }

    public UnsortedSegmentMeanBp(){ }

    @Override
    public String opName(){
        return "unsorted_segment_mean_bp";
    }

    /**
     * Same closed form as the sorted SegmentMeanBp (GradMean is shared): gradData[i] =
     * gradient[segmentIds[i]]/count[segmentIds[i]], independent of {@code data}'s values. The
     * adjoint w.r.t. {@code gradient} is the forward unsorted_segment_mean of the upstream gradient.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable data = arg(0);
        SDVariable segmentIds = arg(1);
        SDVariable u0 = i_v.get(0);
        SDVariable dGradient = new UnsortedSegmentMean(sameDiff, u0, segmentIds, numSegments).outputVariable();
        return Arrays.asList(sameDiff.zerosLike(data), sameDiff.zerosLike(segmentIds), dGradient);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 3, "Expected exactly 3 input data types for %s, got %s", getClass(), inputDataTypes);
        // ADR 0132: the input's gradient has the incoming gradient's (floating) type, also for integer data
        return Arrays.asList(inputDataTypes.get(2), inputDataTypes.get(1));
    }

}
