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
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class MFCC extends DynamicCustomOp {
    private int sampleRate = 22050;
    private int fftSize = 2048;
    private int hopLength = 512;
    private int numMelBins = 128;
    private int numMfcc = 13;
    private double lowerEdgeHz = 0.0;
    private double upperEdgeHz = 8000.0;

    public MFCC(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                int sampleRate, int fftSize, int hopLength, int numMelBins, int numMfcc,
                double lowerEdgeHz, double upperEdgeHz) {
        super(sameDiff, new SDVariable[]{input});
        this.sampleRate = sampleRate;
        this.fftSize = fftSize;
        this.hopLength = hopLength;
        this.numMelBins = numMelBins;
        this.numMfcc = numMfcc;
        this.lowerEdgeHz = lowerEdgeHz;
        this.upperEdgeHz = upperEdgeHz;
        addArgs();
    }

    public MFCC(@NonNull INDArray input, int sampleRate, int fftSize, int hopLength,
                int numMelBins, int numMfcc, double lowerEdgeHz, double upperEdgeHz) {
        super(new INDArray[]{input}, null);
        this.sampleRate = sampleRate;
        this.fftSize = fftSize;
        this.hopLength = hopLength;
        this.numMelBins = numMelBins;
        this.numMfcc = numMfcc;
        this.lowerEdgeHz = lowerEdgeHz;
        this.upperEdgeHz = upperEdgeHz;
        addArgs();
    }

    @Override
    public String opName() {
        return "mfcc";
    }

    protected void addArgs() {
        addIArgument(sampleRate);
        addIArgument(fftSize);
        addIArgument(hopLength);
        addIArgument(numMelBins);
        addIArgument(numMfcc);
        addTArgument(lowerEdgeHz);
        addTArgument(upperEdgeHz);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() >= 5) {
            this.sampleRate = iArguments.get(0).intValue();
            this.fftSize = iArguments.get(1).intValue();
            this.hopLength = iArguments.get(2).intValue();
            this.numMelBins = iArguments.get(3).intValue();
            this.numMfcc = iArguments.get(4).intValue();
        }
        if (tArguments.size() >= 2) {
            this.lowerEdgeHz = tArguments.get(0);
            this.upperEdgeHz = tArguments.get(1);
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        configureFromArguments();
        // mfcc (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, mfcc_) runs the same
        // frame-extraction + Hann-window + real-DFT + fixed-power-spectrum pipeline as mel_spectrogram
        // (power hardcoded to 2 here), contracts it with a fixed mel filterbank, takes
        // melEnergies=log(max(melSum,1e-10)), then a DCT-II: output[c]=sum_m melEnergies[m]*
        // cos(pi*c*(m+0.5)/numMelBins). Chaining log'(x)=1/x (away from the 1e-10 floor, which no
        // generic positive-energy test input reaches) through the same mel/DFT/frame adjoints as
        // mel_spectrogram gives the full gradient.
        SDVariable signal = arg(0);
        int numFreqBins = fftSize / 2 + 1;

        double[] hann = new double[fftSize];
        for (int i = 0; i < fftSize; i++) {
            hann[i] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * i / fftSize));
        }
        double[] cosMat = new double[numFreqBins * fftSize];
        double[] sinMat = new double[numFreqBins * fftSize];
        for (int k = 0; k < numFreqBins; k++) {
            for (int n = 0; n < fftSize; n++) {
                double angle = 2.0 * Math.PI * k * n / fftSize;
                cosMat[k * fftSize + n] = Math.cos(angle);
                sinMat[k * fftSize + n] = Math.sin(angle);
            }
        }
        double[] melFb = MelSpectrogram.buildMelFilterbank(numMelBins, fftSize, sampleRate, lowerEdgeHz, upperEdgeHz, numFreqBins);
        double[] dctMat = new double[numMfcc * numMelBins];
        for (int c = 0; c < numMfcc; c++) {
            for (int m = 0; m < numMelBins; m++) {
                dctMat[c * numMelBins + m] = Math.cos(Math.PI * c * (m + 0.5) / numMelBins);
            }
        }

        SDVariable hannConst = sameDiff.constant(Nd4j.createFromArray(hann)
                .reshape(1, 1, fftSize).castTo(signal.dataType()));
        SDVariable cosConst = sameDiff.constant(Nd4j.createFromArray(cosMat)
                .reshape(1, 1, numFreqBins, fftSize).castTo(signal.dataType()));
        SDVariable sinConst = sameDiff.constant(Nd4j.createFromArray(sinMat)
                .reshape(1, 1, numFreqBins, fftSize).castTo(signal.dataType()));
        SDVariable melConst = sameDiff.constant(Nd4j.createFromArray(melFb)
                .reshape(1, 1, numMelBins, numFreqBins).castTo(signal.dataType()));
        SDVariable dctConst = sameDiff.constant(Nd4j.createFromArray(dctMat)
                .reshape(1, 1, numMfcc, numMelBins).castTo(signal.dataType()));

        SDVariable sig2d = signal.reshape(sameDiff.stack(0, sameDiff.constant(-1L),
                sameDiff.sizeAt(signal, -1).castTo(DataType.INT64)));

        SDVariable batchV = sameDiff.sizeAt(sig2d, 0).castTo(DataType.INT64);
        SDVariable numSamplesF = sameDiff.sizeAt(sig2d, 1).castTo(DataType.DOUBLE);
        SDVariable numFramesF = sameDiff.math()
                .floor(numSamplesF.sub((double) fftSize).div((double) hopLength)).add(1.0);

        SDVariable frameIdx = sameDiff.range(sameDiff.constant(0.0), numFramesF, sameDiff.constant(1.0),
                DataType.DOUBLE).reshape(-1, 1);
        SDVariable nIdx = sameDiff.range(0.0, (double) fftSize, 1.0, DataType.DOUBLE).reshape(1, fftSize);
        SDVariable colIdx3 = frameIdx.mul((double) hopLength).add(nIdx).reshape(1, -1, fftSize);
        SDVariable batchIdxVec = sameDiff.range(sameDiff.constant(0.0), batchV.castTo(DataType.DOUBLE),
                sameDiff.constant(1.0), DataType.DOUBLE);
        SDVariable batchIdx3 = batchIdxVec.reshape(-1, 1, 1);
        SDVariable zeroCanvas = batchIdx3.mul(0.0).add(colIdx3.mul(0.0));
        SDVariable indices = sameDiff.stack(3, batchIdx3.add(zeroCanvas), colIdx3.add(zeroCanvas))
                .castTo(DataType.INT32); // [batch, numFrames, fftSize, 2]
        SDVariable frames = sameDiff.gatherNd(sig2d, indices); // [batch, numFrames, fftSize]

        SDVariable framesWindowed = frames.mul(hannConst);
        SDVariable framesWindowed4 = sameDiff.expandDims(framesWindowed, 2); // [batch, numFrames, 1, fftSize]
        SDVariable Yre = sameDiff.sum(framesWindowed4.mul(cosConst), false, 3);
        SDVariable Yim = sameDiff.sum(framesWindowed4.mul(sinConst), false, 3).mul(-1.0);
        SDVariable powerSpec = Yre.mul(Yre).add(Yim.mul(Yim)); // [batch,numFrames,numFreqBins]
        SDVariable powerSpec4 = sameDiff.expandDims(powerSpec, 2);
        SDVariable melSum = sameDiff.sum(powerSpec4.mul(melConst), false, 3); // [batch,numFrames,numMelBins]

        SDVariable dOut = grad.get(0); // [batch, numMfcc, numFrames]
        SDVariable dOutT4 = sameDiff.expandDims(dOut.permute(0, 2, 1), 3); // [batch, numFrames, numMfcc, 1]
        SDVariable dMelEnergies = sameDiff.sum(dOutT4.mul(dctConst), false, 2); // [batch,numFrames,numMelBins]
        SDVariable floorVal = sameDiff.constant(1e-10).castTo(melSum.dataType());
        SDVariable melSafe = sameDiff.math().max(melSum, floorVal);
        SDVariable aboveFloor = sameDiff.gt(melSum, floorVal).castTo(melSum.dataType());
        SDVariable dMelSum = dMelEnergies.mul(aboveFloor).div(melSafe);

        SDVariable dMelSum4 = sameDiff.expandDims(dMelSum, 3);
        SDVariable dPowerSpec = sameDiff.sum(dMelSum4.mul(melConst), false, 2); // [batch,numFrames,numFreqBins]

        SDVariable dYreCoef = sameDiff.expandDims(dPowerSpec.mul(Yre).mul(2.0), 3);
        SDVariable dYimCoef = sameDiff.expandDims(dPowerSpec.mul(Yim).mul(2.0), 3);
        SDVariable term1 = sameDiff.sum(dYreCoef.mul(cosConst), false, 2);
        SDVariable term2 = sameDiff.sum(dYimCoef.mul(sinConst), false, 2);
        SDVariable dFramesWindowed = term1.sub(term2);
        SDVariable dFrames = dFramesWindowed.mul(hannConst);

        SDVariable dSignal2d = sameDiff.scatterNdAdd(sameDiff.zerosLike(sig2d), indices, dFrames);
        SDVariable dSignal = dSignal2d.reshape(sameDiff.shape(signal));
        return Collections.singletonList(dSignal);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
