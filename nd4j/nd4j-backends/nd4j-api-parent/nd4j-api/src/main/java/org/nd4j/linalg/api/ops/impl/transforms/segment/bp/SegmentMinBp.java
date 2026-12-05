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
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSum;

import java.util.Arrays;
import java.util.List;

public class SegmentMinBp extends DynamicCustomOp {

    public SegmentMinBp(SameDiff sameDiff, SDVariable data, SDVariable segmentIds, SDVariable gradient) {
        super(null, sameDiff,  new SDVariable[] {data, segmentIds, gradient}, false);
    }

    public SegmentMinBp(){ }

    @Override
    public String opName(){
        return "segment_min_bp";
    }

    /**
     * gradData[i] = (data[i] == segmentMin[segmentIds[i]]) ? gradient[segmentIds[i]] : 0
     * (segment_semantics.h's GradCompare, same shape as SegmentMaxBp's but against the segment's
     * minimum). Re-running this op with a ones-shaped gradient recovers that per-row 0/1 tie mask
     * directly from native; the adjoint w.r.t. {@code gradient} is a segment_sum of the upstream
     * gradient weighted by that mask, and the mask carries no further gradient back to {@code data}
     * (kink convention, as in SegmentMaxBp).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable data = arg(0);
        SDVariable segmentIds = arg(1);
        SDVariable gradient = arg(2);
        SDVariable u0 = i_v.get(0);
        SDVariable unitMask = new SegmentMinBp(sameDiff, data, segmentIds, sameDiff.onesLike(gradient)).outputVariables()[0];
        SDVariable dGradient = new SegmentSum(sameDiff, u0.mul(unitMask), segmentIds).outputVariable();
        return Arrays.asList(sameDiff.zerosLike(data), sameDiff.zerosLike(segmentIds), dGradient);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 3, "Expected exactly 3 input data types for %s, got %s", getClass(), inputDataTypes);
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1));
    }

}
