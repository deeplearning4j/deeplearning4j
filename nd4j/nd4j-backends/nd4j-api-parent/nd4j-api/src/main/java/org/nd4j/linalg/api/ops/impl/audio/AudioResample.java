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
public class AudioResample extends DynamicCustomOp {
    private int origSampleRate;
    private int targetSampleRate;

    public AudioResample(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                          int origSampleRate, int targetSampleRate) {
        super(sameDiff, new SDVariable[]{input});
        this.origSampleRate = origSampleRate;
        this.targetSampleRate = targetSampleRate;
        addArgs();
    }

    public AudioResample(@NonNull INDArray input, int origSampleRate, int targetSampleRate) {
        super(new INDArray[]{input}, null);
        this.origSampleRate = origSampleRate;
        this.targetSampleRate = targetSampleRate;
        addArgs();
    }

    @Override
    public String opName() {
        return "audio_resample";
    }

    protected void addArgs() {
        addIArgument(origSampleRate);
        addIArgument(targetSampleRate);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // audio_resample (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, audioResample_)
        // computes output[i] = sum_j input[j]*w(i,j) / sum_j w(i,j) per leading batch row, where the
        // Lanczos-windowed-sinc weight w(i,j) depends only on
        // origSamples/targetSamples/origSampleRate/targetSampleRate -- never on the data. This is a
        // fixed linear map, same as the separable Resize family, but unlike
        // ResizeBilinear/ResizeNearestNeighbor this op has no explicit output-size config field (only
        // sample *rates*), so BOTH origSamples and targetSamples are activation-size-derived, not
        // free-standing op config -- the whole [targetSamples x origSamples] weight matrix is therefore
        // built as one fully-vectorized expression (range/sub/abs/sin/max/min, broadcasting the two
        // dynamic axes against each other) instead of a Java-side double[] loop, with origSamples read
        // from x and targetSamples read from dOut, both via sizeAt(-1) rather than getShape(), which is
        // null for an activation (ARRAY-typed) input. The resampled axis is the LAST axis at every
        // input rank (audio.cpp:766-770: rank 2 resamples sizeAt(1), rank 1 sizeAt(0)) and every
        // leading dimension is a batch row flattened into inputPtr[b * origSamples + j], so x2d/dOut2d
        // collapse all leading dimensions with a dynamic [-1, lastSize] reshape, one shared
        // weight-matrix product yields the 2D input gradient, and sameDiff.shape(x) reshapes it back --
        // a single graph serving rank 1, rank 2 and any higher rank, with no statically-read rank
        // anywhere in this method.
        SDVariable x = arg(0);
        SDVariable dOut = grad.get(0);
        SDVariable x2d = sameDiff.reshape(x, sameDiff.stack(0, sameDiff.constant(-1L),
                sameDiff.sizeAt(x, -1))); // [rows, origSamples]
        SDVariable dOut2d = sameDiff.reshape(dOut, sameDiff.stack(0, sameDiff.constant(-1L),
                sameDiff.sizeAt(dOut, -1))); // [rows, targetSamples]

        final int sincRadius = 8;
        double ratio = (double) origSampleRate / (double) targetSampleRate;
        SDVariable origSamplesF = sameDiff.sizeAt(x2d, -1).castTo(DataType.DOUBLE);
        SDVariable targetSamplesF = sameDiff.sizeAt(dOut2d, -1).castTo(DataType.DOUBLE);

        SDVariable iIdx = sameDiff.range(sameDiff.constant(0.0), targetSamplesF, sameDiff.constant(1.0),
                DataType.DOUBLE).reshape(-1, 1); // [targetSamples, 1]
        SDVariable srcPos = iIdx.mul(ratio);
        SDVariable jIdx = sameDiff.range(sameDiff.constant(0.0), origSamplesF, sameDiff.constant(1.0),
                DataType.DOUBLE).reshape(1, -1); // [1, origSamples]
        SDVariable xDist = srcPos.sub(jIdx); // [targetSamples, origSamples]

        SDVariable term1 = safeSinc(xDist);
        SDVariable term2 = safeSinc(xDist.div((double) sincRadius));
        SDVariable inWindowMask = sameDiff.lt(sameDiff.math().abs(xDist), (double) sincRadius).castTo(DataType.DOUBLE);
        SDVariable rawWeight = term1.mul(term2).mul(inWindowMask);
        SDVariable rowSum = sameDiff.sum(rawWeight, true, 1);
        SDVariable safeRowSum = sameDiff.math().max(rowSum, sameDiff.constant(1e-10).castTo(DataType.DOUBLE));
        SDVariable wNorm = rawWeight.div(safeRowSum).castTo(dOut2d.dataType()); // [targetSamples, origSamples]

        SDVariable dx2d = sameDiff.sum(sameDiff.expandDims(dOut2d, 2)
                .mul(sameDiff.expandDims(wNorm, 0)), false, 1); // [rows, origSamples]
        SDVariable dx = sameDiff.reshape(dx2d, sameDiff.shape(x));
        return Collections.singletonList(dx);
    }

    /**
     * sinc(x) = sin(pi*x)/(pi*x), with the removable singularity at x == 0 filled in with its limit
     * value 1.0 via an eq-mask arithmetic blend (the position of x == 0 is data-dependent, not
     * compile-time-known, so this cannot be a Java-side branch).
     */
    private SDVariable safeSinc(SDVariable x) {
        SDVariable isZero = sameDiff.eq(x, 0.0).castTo(DataType.DOUBLE);
        SDVariable piX = x.mul(Math.PI);
        SDVariable safePiX = piX.add(isZero);
        SDVariable rawSinc = sameDiff.math().sin(piX).div(safePiX);
        return rawSinc.mul(isZero.rsub(1.0)).add(isZero);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
