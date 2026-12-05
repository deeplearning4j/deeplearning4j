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

public class SegmentProdBp extends DynamicCustomOp {

    public SegmentProdBp(SameDiff sameDiff, SDVariable data, SDVariable segmentIds, SDVariable gradient) {
        super(null, sameDiff,  new SDVariable[] {data, segmentIds, gradient}, false);
    }

    public SegmentProdBp(){ }

    @Override
    public String opName(){
        return "segment_prod_bp";
    }

    /**
     * segment_semantics.h's GradProd: without a zero in the segment, gradData[i] =
     * gradient[seg]*prodNonZero[seg]/data[i]; with exactly one zero, only that row gets
     * gradient[seg]*prodNonZero[seg]; with two or more, the row is 0. gradData is linear in
     * {@code gradient} with a per-row coefficient (unitResponse) that depends only on {@code data};
     * re-running this op with a ones-shaped gradient recovers that coefficient directly from native
     * (exact zero handling included, no re-derivation of prodNonZero/zeroCount needed). The adjoint
     * w.r.t. {@code gradient} is a segment_sum of the upstream gradient weighted by that coefficient.
     * {@code data} additionally couples every row of a segment together through prodNonZero: away
     * from a row's own zero-kink, d(gradData[i])/d(data[j]) for a different nonzero row j in the same
     * segment is gradData[i]/data[j] (product rule on the shared segment product), and is 0 for
     * j==i (the two product-rule terms cancel exactly) or when data[j]==0 (treated as a fixed kink,
     * matching GradProd's own zero case-split). Division by data[j] is guarded by (data[j]!=0) so an
     * actual zero row contributes (and divides) nothing.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable data = arg(0);
        SDVariable segmentIds = arg(1);
        SDVariable gradient = arg(2);
        SDVariable u0 = i_v.get(0);
        SDVariable gradData = outputVariables()[0];

        SDVariable unitResponse = new SegmentProdBp(sameDiff, data, segmentIds, sameDiff.onesLike(gradient)).outputVariables()[0];
        SDVariable dGradient = new SegmentSum(sameDiff, u0.mul(unitResponse), segmentIds).outputVariable();

        SDVariable segSumUG = new SegmentSum(sameDiff, u0.mul(gradData), segmentIds).outputVariable();
        SDVariable segSumUGBroadcast = new SegmentSumBp(sameDiff, data, segmentIds, segSumUG).outputVariables()[0];
        SDVariable isNonZero = data.neq(0.0).castTo(data.dataType());
        SDVariable dataSafe = data.add(data.eq(0.0).castTo(data.dataType()));
        SDVariable dData = isNonZero.mul(segSumUGBroadcast.sub(u0.mul(gradData))).div(dataSafe);

        return Arrays.asList(dData, sameDiff.zerosLike(segmentIds), dGradient);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 3, "Expected exactly 3 input data types for %s, got %s", getClass(), inputDataTypes);
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1));
    }

}
