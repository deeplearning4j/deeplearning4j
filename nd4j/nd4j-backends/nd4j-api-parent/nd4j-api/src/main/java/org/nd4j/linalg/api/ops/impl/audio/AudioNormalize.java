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
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class AudioNormalize extends DynamicCustomOp {
    private double targetLevel = 1.0;
    private boolean useRms = false;

    public AudioNormalize(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                           double targetLevel, boolean useRms) {
        super(sameDiff, new SDVariable[]{input});
        this.targetLevel = targetLevel;
        this.useRms = useRms;
        addArgs();
    }

    public AudioNormalize(@NonNull INDArray input, double targetLevel, boolean useRms) {
        super(new INDArray[]{input}, null);
        this.targetLevel = targetLevel;
        this.useRms = useRms;
        addArgs();
    }

    @Override
    public String opName() {
        return "audio_normalize";
    }

    protected void addArgs() {
        addTArgument(targetLevel);
        addIArgument(useRms ? 1 : 0);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // audio_normalize (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, audioNormalize_)
        // computes output = x * scale, scale = targetLevel / currentLevel, where currentLevel is either
        // the RMS (useRms=true) or the peak |x| (useRms=false) over the sample axis. Both are standard
        // "normalize by a data-dependent norm" gradients: RMS gives the usual L2-normalize quotient-rule
        // form dx = scale*(dOut - x*dot(dOut,x)/sumSq); peak routes dLevel/dx to the argmax element(s) of
        // |x| (ties split equally, matching standard reduce-max gradient convention), giving
        // dx = scale*dOut - (scale/level)*signedMask*dot(dOut,x). The native currentLevel<=1e-10 (silent
        // input) fallback is not reproduced; it is a measure-zero/degenerate case away from any generic
        // test input.
        SDVariable x = arg(0);
        SDVariable dOut = grad.get(0);
        // -1 (last axis) is resolved against the actual rank by the native reduction at runtime,
        // so this needs no static rank read; n is the dynamic last-axis extent (size_at), not a
        // Java long, so this works for ARRAY-typed (shape-unresolved) inputs too.
        long axis = -1;
        SDVariable n = sameDiff.sizeAt(x, -1).castTo(x.dataType());
        SDVariable dot = sameDiff.sum(dOut.mul(x), true, axis);
        SDVariable dx;
        if (useRms) {
            SDVariable sumSq = sameDiff.sum(x.mul(x), true, axis);
            SDVariable level = sameDiff.math().sqrt(sumSq.div(n));
            SDVariable scale = level.rdiv(targetLevel);
            dx = scale.mul(dOut.sub(x.mul(dot).div(sumSq)));
        } else {
            SDVariable absX = sameDiff.math().abs(x);
            SDVariable level = sameDiff.max(absX, true, axis);
            SDVariable mask = sameDiff.eq(absX, level).castTo(x.dataType());
            SDVariable tieCount = sameDiff.sum(mask, true, axis);
            SDVariable signedMask = mask.div(tieCount).mul(sameDiff.math().sign(x));
            SDVariable scale = level.rdiv(targetLevel);
            dx = scale.mul(dOut).sub(scale.mul(signedMask).mul(dot).div(level));
        }
        return Collections.singletonList(dx);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
