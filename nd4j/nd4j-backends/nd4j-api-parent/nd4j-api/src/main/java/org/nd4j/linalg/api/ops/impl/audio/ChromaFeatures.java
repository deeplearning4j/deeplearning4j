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
public class ChromaFeatures extends DynamicCustomOp {
    private int sampleRate = 22050;
    private int fftSize = 2048;
    private int numChroma = 12;

    public ChromaFeatures(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                           int sampleRate, int fftSize, int numChroma) {
        super(sameDiff, new SDVariable[]{input});
        this.sampleRate = sampleRate;
        this.fftSize = fftSize;
        this.numChroma = numChroma;
        addArgs();
    }

    public ChromaFeatures(@NonNull INDArray input, int sampleRate, int fftSize, int numChroma) {
        super(new INDArray[]{input}, null);
        this.sampleRate = sampleRate;
        this.fftSize = fftSize;
        this.numChroma = numChroma;
        addArgs();
    }

    @Override
    public String opName() {
        return "chroma_features";
    }

    protected void addArgs() {
        addIArgument(sampleRate);
        addIArgument(fftSize);
        addIArgument(numChroma);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // chroma_features (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, chromaFeatures_) takes
        // an already-computed magnitude spectrogram [batch, numFreqBins, numFrames] (NOT raw audio) and
        // accumulates output[b,c,f] = sum_{k>=1: chromaMap[k]==c} mag[b,k,f], where chromaMap[k] is a
        // FIXED (data-independent) one-hot assignment computed purely from static config (sampleRate,
        // fftSize, numChroma); k=0 contributes nowhere. This is a fixed linear selection matrix, so the
        // adjoint is the broadcast-multiply-then-sum contraction against that same matrix.
        SDVariable input = arg(0);
        SDVariable dOut = grad.get(0);
        // chromaBin(k) is a FIXED function of k alone (sampleRate/fftSize/numChroma are all static
        // op config), but numFreqBins is a genuine array extent (native reads input->sizeAt(1)), so
        // the selection matrix is built as a dynamic graph computation (range + log/mod/floor +
        // oneHot, depth=numChroma which IS static) instead of a Java array sized from getShape().
        DataType ft = input.dataType();
        SDVariable numFreqBinsF = sameDiff.sizeAt(input, 1).castTo(ft);
        SDVariable k = sameDiff.range(sameDiff.constant(0.0), numFreqBinsF, sameDiff.constant(1.0), ft);
        SDVariable freqHz = k.mul((double) sampleRate / (double) fftSize);
        SDVariable freqHzSafe = sameDiff.math().max(freqHz, sameDiff.constant(1e-10).castTo(ft));
        SDVariable semitone = sameDiff.math().log(freqHzSafe.div(261.63)).div(Math.log(2.0)).mul(12.0);
        SDVariable chromaBinCont = sameDiff.math().mod(semitone.add(1200.0), sameDiff.constant(12.0).castTo(ft));
        SDVariable chromaBinFloor = sameDiff.math().mod(sameDiff.math().floor(chromaBinCont),
                sameDiff.constant((double) numChroma).castTo(ft));
        SDVariable chromaBinIdx = chromaBinFloor.castTo(DataType.INT32);
        // k==0 (DC bin) contributes nowhere, matching the native loop starting at k=1.
        SDVariable kPositiveMask = sameDiff.gt(k, sameDiff.constant(0.0).castTo(ft)).castTo(ft);
        SDVariable chromaOneHot = sameDiff.oneHot(chromaBinIdx, numChroma, 0, 1.0, 0.0, ft)
                .mul(kPositiveMask); // [numChroma, numFreqBins] broadcast-masked over the trailing axis
        SDVariable chromaConst = chromaOneHot.reshape(1, numChroma, -1, 1);
        // dOut is [batch, numChroma, numFrames]; insert the size-1 freqBins axis dynamically.
        SDVariable dOut4 = sameDiff.expandDims(dOut, 2);
        SDVariable dMag = sameDiff.sum(dOut4.mul(chromaConst), false, 1);
        return Collections.singletonList(dMag);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
