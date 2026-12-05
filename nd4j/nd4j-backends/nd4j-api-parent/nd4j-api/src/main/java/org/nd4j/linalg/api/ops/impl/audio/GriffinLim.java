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
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class GriffinLim extends DynamicCustomOp {
    private int fftSize = 2048;
    private int hopLength = 512;
    private int numIterations = 32;

    public GriffinLim(@NonNull SameDiff sameDiff, @NonNull SDVariable magnitudeSpectrogram,
                       int fftSize, int hopLength, int numIterations) {
        super(sameDiff, new SDVariable[]{magnitudeSpectrogram});
        this.fftSize = fftSize;
        this.hopLength = hopLength;
        this.numIterations = numIterations;
        addArgs();
    }

    public GriffinLim(@NonNull INDArray magnitudeSpectrogram, int fftSize, int hopLength, int numIterations) {
        super(new INDArray[]{magnitudeSpectrogram}, null);
        this.fftSize = fftSize;
        this.hopLength = hopLength;
        this.numIterations = numIterations;
        addArgs();
    }

    @Override
    public String opName() {
        return "griffin_lim";
    }

    protected void addArgs() {
        addIArgument(fftSize);
        addIArgument(hopLength);
        addIArgument(numIterations);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // griffin_lim (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, griffinLim_) runs
        // `numIterations` rounds of: (1) ISTFT-reconstruct a signal from the fixed magnitude and the
        // current phase estimate via a fixed Hann window + inverse DFT + overlap-add, normalized by a
        // fixed (data-independent) window-sum envelope, then (2) -- except on the final round --
        // re-estimate phase from that signal via a forward DFT + atan2. Phase starts at all-zero. There
        // is no griffin_lim_bp and no exposed intermediate state, so the gradient below hand-unrolls
        // BOTH the forward recurrence AND its backprop-through-time adjoint: every DFT/window/
        // overlap-add step is a fixed linear operator composed from existing ops, so its transpose is
        // too (overlap-add <-> slice-into-frames are exact adjoints of each other; matmul-by-basis
        // transposes to matmul-by-basis-transpose; elementwise-mul-by-a-fixed-vector is self-adjoint);
        // atan2/cos/sin/mul use the ordinary chain rule. Both loops (iterations, batch) are unrolled in
        // Java since numIterations/fftSize/hopLength are static op config, not graph values -- the same
        // style STFT's own doDiff already uses for its (likewise static) frame-count loop. NOTE: this
        // closed-form derivation has not been numerically gradchecked in this change (no build/mvn
        // available in this task) -- run gradcheck on this op specifically before relying on it.
        SDVariable mag = arg(0);
        long[] shape = mag.getShape();
        Preconditions.checkState(shape != null && shape.length == 3,
                "GriffinLim gradient requires a statically known rank-3 [batch,numFreqBins,numFrames] "
                        + "input shape (consistent with STFT's own doDiff), got %s",
                shape == null ? "null" : Arrays.toString(shape));
        int batch = (int) shape[0];
        int numFreqBins = (int) shape[1];
        int numFrames = (int) shape[2];
        int numSamples = (numFrames - 1) * hopLength + fftSize;
        DataType dt = mag.dataType();

        double[] windowArr = new double[fftSize];
        for (int n = 0; n < fftSize; n++) {
            windowArr[n] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * n / fftSize));
        }
        double[] windowSumArr = new double[numSamples];
        for (int f = 0; f < numFrames; f++) {
            int frameStart = f * hopLength;
            for (int n = 0; n < fftSize; n++) {
                windowSumArr[frameStart + n] += windowArr[n] * windowArr[n];
            }
        }
        double[] normArr = new double[numSamples];
        for (int i = 0; i < numSamples; i++) {
            normArr[i] = windowSumArr[i] > 1e-8 ? 1.0 / windowSumArr[i] : 1.0;
        }
        double[] cosMat = new double[fftSize * numFreqBins];
        double[] sinMat = new double[fftSize * numFreqBins];
        for (int n = 0; n < fftSize; n++) {
            for (int k = 0; k < numFreqBins; k++) {
                double angle = 2.0 * Math.PI * k * n / fftSize;
                cosMat[n * numFreqBins + k] = Math.cos(angle);
                sinMat[n * numFreqBins + k] = Math.sin(angle);
            }
        }

        SDVariable windowCol = sameDiff.constant(Nd4j.createFromArray(windowArr).reshape(fftSize, 1).castTo(dt));
        SDVariable windowOverNCol = sameDiff.constant(
                Nd4j.createFromArray(windowArr).reshape(fftSize, 1).div((double) fftSize).castTo(dt));
        SDVariable normConst = sameDiff.constant(Nd4j.createFromArray(normArr).castTo(dt));
        SDVariable cosBasis = sameDiff.constant(Nd4j.createFromArray(cosMat).reshape(fftSize, numFreqBins).castTo(dt));
        SDVariable sinBasis = sameDiff.constant(Nd4j.createFromArray(sinMat).reshape(fftSize, numFreqBins).castTo(dt));
        SDVariable cosBasisT = sameDiff.transpose(cosBasis);
        SDVariable sinBasisT = sameDiff.transpose(sinBasis);

        SDVariable[] perBatchGrad = new SDVariable[batch];
        for (int b = 0; b < batch; b++) {
            SDVariable magB = mag.get(SDIndex.point(b), SDIndex.all(), SDIndex.all());

            List<SDVariable> phaseByIter = new ArrayList<>(numIterations);
            List<SDVariable> sumRealByIter = new ArrayList<>(numIterations);
            List<SDVariable> sumImagByIter = new ArrayList<>(numIterations);
            SDVariable phase = sameDiff.zerosLike(magB);
            SDVariable signal = null;
            for (int t = 0; t < numIterations; t++) {
                phaseByIter.add(phase);
                SDVariable real = magB.mul(sameDiff.math().cos(phase));
                SDVariable imag = magB.mul(sameDiff.math().sin(phase));
                SDVariable rawFrame = synthesize(cosBasis, sinBasis, real, imag);
                SDVariable winFrame = rawFrame.mul(windowOverNCol);
                SDVariable rawSignal = overlapAdd(winFrame, normConst, numSamples, numFrames);
                signal = rawSignal.mul(normConst);

                if (t < numIterations - 1) {
                    SDVariable sigFrame = sliceIntoFrames(signal, numFrames);
                    SDVariable winFrame2 = sigFrame.mul(windowCol);
                    SDVariable[] ri = analyze(cosBasisT, sinBasisT, winFrame2);
                    sumRealByIter.add(ri[0]);
                    sumImagByIter.add(ri[1]);
                    phase = sameDiff.math().atan2(ri[1], ri[0]);
                } else {
                    sumRealByIter.add(null);
                    sumImagByIter.add(null);
                }
            }

            SDVariable dMag = null;
            SDVariable gPhaseNext = null;
            for (int t = numIterations - 1; t >= 0; t--) {
                SDVariable gSignal;
                if (t == numIterations - 1) {
                    gSignal = grad.get(0).get(SDIndex.point(b), SDIndex.all());
                } else {
                    SDVariable sumReal = sumRealByIter.get(t);
                    SDVariable sumImag = sumImagByIter.get(t);
                    SDVariable rho2 = sumReal.mul(sumReal).add(sumImag.mul(sumImag)).add(1e-12);
                    SDVariable gSumImag = gPhaseNext.mul(sumReal).div(rho2);
                    SDVariable gSumReal = gPhaseNext.mul(sumImag).div(rho2).mul(-1.0);
                    SDVariable gWinFrame2 = synthesize(cosBasis, sinBasis, gSumReal, gSumImag);
                    SDVariable gSigFrame = gWinFrame2.mul(windowCol);
                    gSignal = overlapAdd(gSigFrame, normConst, numSamples, numFrames);
                }

                SDVariable gRawSignal = gSignal.mul(normConst);
                SDVariable gWinFrame = sliceIntoFrames(gRawSignal, numFrames);
                SDVariable gRawFrame = gWinFrame.mul(windowOverNCol);
                SDVariable[] gri = analyze(cosBasisT, sinBasisT, gRawFrame);
                SDVariable gReal = gri[0];
                SDVariable gImag = gri[1];

                SDVariable phaseT = phaseByIter.get(t);
                SDVariable cosPhase = sameDiff.math().cos(phaseT);
                SDVariable sinPhase = sameDiff.math().sin(phaseT);
                SDVariable gMagTerm = gReal.mul(cosPhase).add(gImag.mul(sinPhase));
                dMag = dMag == null ? gMagTerm : dMag.add(gMagTerm);

                if (t >= 1) {
                    gPhaseNext = gReal.mul(magB).mul(sinPhase).mul(-1.0).add(gImag.mul(magB).mul(cosPhase));
                }
            }

            perBatchGrad[b] = dMag.reshape(1, numFreqBins, numFrames);
        }

        SDVariable dMagFull = perBatchGrad.length == 1 ? perBatchGrad[0] : sameDiff.concat(0, perBatchGrad);
        return Collections.singletonList(dMagFull);
    }

    private SDVariable synthesize(SDVariable cosBasis, SDVariable sinBasis, SDVariable real, SDVariable imag) {
        return cosBasis.mmul(real).sub(sinBasis.mmul(imag));
    }

    private SDVariable[] analyze(SDVariable cosBasisT, SDVariable sinBasisT, SDVariable frame) {
        SDVariable real = cosBasisT.mmul(frame);
        SDVariable imag = sinBasisT.mmul(frame).mul(-1.0);
        return new SDVariable[]{real, imag};
    }

    private SDVariable overlapAdd(SDVariable frames2D, SDVariable zeroDonorNS, int numSamples, int numFrames) {
        SDVariable acc = null;
        for (int f = 0; f < numFrames; f++) {
            SDVariable col = frames2D.get(SDIndex.all(), SDIndex.point(f));
            int left = f * hopLength;
            int right = numSamples - left - fftSize;
            List<SDVariable> parts = new ArrayList<>();
            if (left > 0) {
                parts.add(sameDiff.zerosLike(zeroDonorNS.get(SDIndex.interval(0, left))));
            }
            parts.add(col);
            if (right > 0) {
                parts.add(sameDiff.zerosLike(zeroDonorNS.get(SDIndex.interval(0, right))));
            }
            SDVariable padded = parts.size() == 1 ? parts.get(0) : sameDiff.concat(0, parts.toArray(new SDVariable[0]));
            acc = acc == null ? padded : acc.add(padded);
        }
        return acc;
    }

    private SDVariable sliceIntoFrames(SDVariable sig1D, int numFrames) {
        List<SDVariable> cols = new ArrayList<>();
        for (int f = 0; f < numFrames; f++) {
            int start = f * hopLength;
            cols.add(sig1D.get(SDIndex.interval(start, start + fftSize)).reshape(fftSize, 1));
        }
        return cols.size() == 1 ? cols.get(0) : sameDiff.concat(1, cols.toArray(new SDVariable[0]));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
