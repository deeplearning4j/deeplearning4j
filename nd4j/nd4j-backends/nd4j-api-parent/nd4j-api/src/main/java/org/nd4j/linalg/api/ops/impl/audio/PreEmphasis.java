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

package org.nd4j.linalg.api.ops.impl.audio;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class PreEmphasis extends DynamicCustomOp {
    private double coefficient = 0.97;

    public PreEmphasis(@NonNull SameDiff sameDiff, @NonNull SDVariable input, double coefficient) {
        super(sameDiff, new SDVariable[]{input});
        this.coefficient = coefficient;
        addArgs();
    }

    public PreEmphasis(@NonNull INDArray input, double coefficient) {
        super(new INDArray[]{input}, null);
        this.coefficient = coefficient;
        addArgs();
    }

    @Override
    public String opName() {
        return "pre_emphasis";
    }

    protected void addArgs() {
        addTArgument(coefficient);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // pre_emphasis (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, preEmphasis_) is the FIR
        // filter y[0]=x[0], y[i]=x[i]-coefficient*x[i-1] (i>=1), linear in x. Each x[j] feeds y[j] with
        // coefficient 1 and y[j+1] with coefficient -coefficient (when j+1 is in range), so
        // dx[j] = dy[j] - coefficient*dy[j+1], with dy[N] treated as 0 (dx[N-1]=dy[N-1]).
        SDVariable dy = grad.get(0);
        // Rank-agnostic: pre_emphasis.cpp requires rank>=1 and treats the LAST axis as time
        // (rank 1 = flat signal, rank 2 = [batch,time]). Fold every leading axis into one dynamic
        // batch row via a [-1, n] reshape (n resolved at runtime by size_at, -1 inferred by reshape
        // itself) so this needs no static rank or extent read -- correct for both PLACEHOLDER and
        // ARRAY-typed inputs.
        SDVariable n = sameDiff.sizeAt(dy, -1).castTo(DataType.INT64);
        SDVariable negOne = sameDiff.constant(Nd4j.scalar(-1L));
        SDVariable dy2d = dy.reshape(sameDiff.concat(0, negOne.reshape(1), n.reshape(1)));
        SDVariable zero = sameDiff.constant(Nd4j.scalar(0L));
        SDVariable one = sameDiff.constant(Nd4j.scalar(1L));
        SDVariable tail = dy2d.get(SDIndex.all(), SDIndex.interval(one, n));
        SDVariable zeroCol = sameDiff.zerosLike(dy2d.get(SDIndex.all(), SDIndex.interval(zero, one)));
        SDVariable dx2d = dy2d.sub(sameDiff.concat(1, tail, zeroCol).mul(coefficient));
        SDVariable dx = dx2d.reshape(sameDiff.shape(dy));
        return Collections.singletonList(dx);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
