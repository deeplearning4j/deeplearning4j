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
public class SpectralCentroid extends DynamicCustomOp {
    private int sampleRate = 22050;
    private int fftSize = 2048;

    public SpectralCentroid(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                             int sampleRate, int fftSize) {
        super(sameDiff, new SDVariable[]{input});
        this.sampleRate = sampleRate;
        this.fftSize = fftSize;
        addArgs();
    }

    public SpectralCentroid(@NonNull INDArray input, int sampleRate, int fftSize) {
        super(new INDArray[]{input}, null);
        this.sampleRate = sampleRate;
        this.fftSize = fftSize;
        addArgs();
    }

    @Override
    public String opName() {
        return "spectral_centroid";
    }

    protected void addArgs() {
        addIArgument(sampleRate);
        addIArgument(fftSize);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // spectral_centroid (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, spectralCentroid_)
        // takes an already-computed magnitude/power spectrogram [batch, numFreqBins, numFrames] (NOT
        // raw audio) and computes centroid[b,f] = sum_k(freq[k]*mag[k,b,f]) / sum_k(mag[k,b,f]), a
        // weighted-average ratio. By the quotient rule, d(centroid[b,f])/d(mag[k,b,f]) =
        // (freq[k]-centroid[b,f]) / magSum[b,f].
        SDVariable input = arg(0);
        SDVariable dOut = grad.get(0);
        // numFreqBins is a genuine array extent (native reads input->sizeAt(1), not derived from
        // fftSize), so the per-bin frequency vector is built as a dynamic range(0, numFreqBins)
        // graph computation instead of a Java-side array sized from a static getShape() read.
        double freqScale = (double) sampleRate / (double) fftSize;
        SDVariable numFreqBinsF = sameDiff.sizeAt(input, 1).castTo(input.dataType());
        SDVariable freqIdx = sameDiff.range(sameDiff.constant(0.0), numFreqBinsF, sameDiff.constant(1.0), input.dataType());
        SDVariable freqConst = freqIdx.mul(freqScale).reshape(1, -1, 1);
        SDVariable magSum = sameDiff.sum(input, true, 1);
        SDVariable weightedSum = sameDiff.sum(input.mul(freqConst), true, 1);
        SDVariable centroid = weightedSum.div(magSum);
        SDVariable dOut3 = dOut.reshape(sameDiff.shape(magSum));
        SDVariable dMag = dOut3.mul(freqConst.sub(centroid)).div(magSum);
        return Collections.singletonList(dMag);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
