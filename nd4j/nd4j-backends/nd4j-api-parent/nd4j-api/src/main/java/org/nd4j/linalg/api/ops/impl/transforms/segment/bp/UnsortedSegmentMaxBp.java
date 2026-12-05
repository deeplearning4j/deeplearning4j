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
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentSum;

import java.util.Arrays;
import java.util.List;

public class UnsortedSegmentMaxBp extends DynamicCustomOp {

    private int numSegments;

    public UnsortedSegmentMaxBp(SameDiff sameDiff, SDVariable data, SDVariable segmentIds, SDVariable gradient, int numSegments) {
        super(null, sameDiff,  new SDVariable[] {data, segmentIds, gradient}, false);
        this.numSegments = numSegments;
        addIArgument(numSegments);
    }

    public UnsortedSegmentMaxBp(){ }

    @Override
    public String opName(){
        return "unsorted_segment_max_bp";
    }

    /**
     * Same closed form as the sorted SegmentMaxBp (GradCompare is shared): gradData[i] =
     * (data[i]==segmentMax[segmentIds[i]]) ? gradient[segmentIds[i]] : 0. Re-running this op with a
     * ones-shaped gradient recovers the per-row 0/1 tie mask directly from native; the adjoint w.r.t.
     * {@code gradient} is an unsorted_segment_sum of the upstream gradient weighted by that mask,
     * and the mask carries no further gradient back to {@code data} (kink convention).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable data = arg(0);
        SDVariable segmentIds = arg(1);
        SDVariable gradient = arg(2);
        SDVariable u0 = i_v.get(0);
        SDVariable unitMask = new UnsortedSegmentMaxBp(sameDiff, data, segmentIds, sameDiff.onesLike(gradient), numSegments).outputVariables()[0];
        SDVariable dGradient = new UnsortedSegmentSum(sameDiff, u0.mul(unitMask), segmentIds, numSegments).outputVariable();
        return Arrays.asList(sameDiff.zerosLike(data), sameDiff.zerosLike(segmentIds), dGradient);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 3, "Expected exactly 3 input data types for %s, got %s", getClass(), inputDataTypes);
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1));
    }

}
