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

package org.nd4j.linalg.api.ops.impl.signal;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Short-Time Fourier Transform operation.
 * Computes STFT by applying DFT to windowed overlapping segments.
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class STFT extends DynamicCustomOp {
    private boolean onesided = true;

    public STFT(@NonNull SameDiff sameDiff, @NonNull SDVariable signal, @NonNull SDVariable frameStep,
                SDVariable window, SDVariable frameLength, boolean onesided) {
        super(sameDiff, buildInputs(signal, frameStep, window, frameLength));
        this.onesided = onesided;
        addArgs();
    }

    public STFT(@NonNull SameDiff sameDiff, @NonNull SDVariable signal, @NonNull SDVariable frameStep) {
        this(sameDiff, signal, frameStep, null, null, true);
    }

    public STFT(@NonNull SameDiff sameDiff, @NonNull SDVariable signal, @NonNull SDVariable frameStep, boolean onesided) {
        this(sameDiff, signal, frameStep, null, null, onesided);
    }

    public STFT(@NonNull INDArray signal, @NonNull INDArray frameStep, INDArray window, INDArray frameLength,
                boolean onesided, INDArray output) {
        super(buildInputs(signal, frameStep, window, frameLength), wrapOrNull(output));
        this.onesided = onesided;
        addArgs();
    }

    public STFT(@NonNull INDArray signal, @NonNull INDArray frameStep, INDArray window, INDArray frameLength,
                boolean onesided) {
        this(signal, frameStep, window, frameLength, onesided, null);
    }

    /**
     * Simplified STFT constructor without window/frameLength for codegen.
     */
    public STFT(@NonNull INDArray signal, @NonNull INDArray frameStep, boolean onesided) {
        this(signal, frameStep, null, null, onesided, null);
    }

    private static SDVariable[] buildInputs(SDVariable signal, SDVariable frameStep, SDVariable window, SDVariable frameLength) {
        if (window != null && frameLength != null) {
            return new SDVariable[]{signal, frameStep, window, frameLength};
        } else if (window != null) {
            return new SDVariable[]{signal, frameStep, window};
        } else {
            return new SDVariable[]{signal, frameStep};
        }
    }

    private static INDArray[] buildInputs(INDArray signal, INDArray frameStep, INDArray window, INDArray frameLength) {
        if (window != null && frameLength != null) {
            return new INDArray[]{signal, frameStep, window, frameLength};
        } else if (window != null) {
            return new INDArray[]{signal, frameStep, window};
        } else {
            return new INDArray[]{signal, frameStep};
        }
    }

    @Override
    public String opName() {
        return "stft";
    }

    protected void addArgs() {
        addIArgument(onesided ? 1 : 0);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!iArguments.isEmpty()) {
            this.onesided = iArguments.get(0) != 0;
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        configureFromArguments();
        // stft (libnd4j/include/ops/declarable/generic/signal/stft.cpp) extracts overlapping frames
        // (stride frameStep, length frameLength), optionally multiplies by a window, then computes a
        // real DFT: Yre[b,f,k]=sum_n frame[n]*cos(2*pi*k*n/L), Yim[b,f,k]=-sum_n frame[n]*sin(2*pi*k*n/L)
        // (onesided truncates k to [0,numBins)). Every step is linear in the signal (windowing is a
        // fixed diagonal multiply, the DFT is a fixed matrix, frame extraction/overlap-add are adjoint
        // "unfold"/"fold" operations), so the whole op is differentiable; frameStep/frameLength are
        // integer shape parameters with zero gradient.
        SDVariable signal = arg(0);
        SDVariable frameStepVar = arg(1);
        boolean hasWindow = args().length > 2;
        boolean hasFrameLenArg = args().length > 3;
        SDVariable windowVar = hasWindow ? arg(2) : null;
        SDVariable frameLenVar = hasFrameLenArg ? arg(3) : null;

        SDVariable frameLength = hasFrameLenArg ? frameLenVar.castTo(DataType.INT64).reshape()
                : hasWindow ? sameDiff.sizeAt(windowVar, -1) : sameDiff.constant(256L);
        SDVariable frameLengthF = frameLength.castTo(DataType.DOUBLE);
        SDVariable step = frameStepVar.castTo(DataType.DOUBLE).reshape();
        SDVariable numBins = onesided ? frameLength.div(2).add(1) : frameLength;
        SDVariable zero = sameDiff.constant(0.0);
        SDVariable one = sameDiff.constant(1.0);
        SDVariable nIdx = sameDiff.range(zero, frameLengthF, one, DataType.DOUBLE).reshape(1, -1);
        SDVariable kIdx = sameDiff.range(zero, numBins.castTo(DataType.DOUBLE), one, DataType.DOUBLE).reshape(-1, 1);
        SDVariable angles = kIdx.mul(nIdx).mul(2.0 * Math.PI).div(frameLengthF);
        SDVariable transformShape = sameDiff.stack(0, sameDiff.constant(1L), sameDiff.constant(1L), numBins, frameLength);
        SDVariable cosConst = sameDiff.math().cos(angles).castTo(signal.dataType()).reshape(transformShape);
        SDVariable sinConst = sameDiff.math().sin(angles).castTo(signal.dataType()).reshape(transformShape);
        SDVariable sig2d = signal.reshape(sameDiff.stack(0, sameDiff.constant(-1L), sameDiff.sizeAt(signal, -1)));

        SDVariable batchV = sameDiff.sizeAt(sig2d, 0).castTo(DataType.INT64);
        SDVariable numSamplesF = sameDiff.sizeAt(sig2d, 1).castTo(DataType.DOUBLE);
        SDVariable numFramesF = sameDiff.math()
                .floor(numSamplesF.sub(frameLengthF).div(step)).add(1.0);

        SDVariable frameIdx = sameDiff.range(sameDiff.constant(0.0), numFramesF, sameDiff.constant(1.0),
                DataType.DOUBLE).reshape(-1, 1); // [numFrames, 1]
        SDVariable colIdx3 = frameIdx.mul(step).add(nIdx).reshape(
                sameDiff.stack(0, sameDiff.constant(1L), sameDiff.constant(-1L), frameLength));
        SDVariable batchIdxVec = sameDiff.range(sameDiff.constant(0.0), batchV.castTo(DataType.DOUBLE),
                sameDiff.constant(1.0), DataType.DOUBLE);
        SDVariable batchIdx3 = batchIdxVec.reshape(-1, 1, 1);
        SDVariable zeroCanvas = batchIdx3.mul(0.0).add(colIdx3.mul(0.0)); // [batch, numFrames, frameLength]
        SDVariable indices = sameDiff.stack(3, batchIdx3.add(zeroCanvas), colIdx3.add(zeroCanvas))
                .castTo(DataType.INT32); // [batch, numFrames, frameLength, 2]
        SDVariable frames = sameDiff.gatherNd(sig2d, indices); // [batch, numFrames, frameLength]

        SDVariable windowBroadcast = hasWindow ? windowVar.reshape(1, 1, -1) : null;

        SDVariable dOut = grad.get(0);
        SDVariable dYre = sameDiff.expandDims(
                dOut.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(0)), 3);
        SDVariable dYim = sameDiff.expandDims(
                dOut.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(1)), 3);

        SDVariable term1 = sameDiff.sum(dYre.mul(cosConst), false, 2);
        SDVariable term2 = sameDiff.sum(dYim.mul(sinConst), false, 2);
        SDVariable dFramesWindowed = term1.sub(term2);
        SDVariable dFrames = hasWindow ? dFramesWindowed.mul(windowBroadcast) : dFramesWindowed;

        SDVariable dSignal2d = sameDiff.scatterNdAdd(sameDiff.zerosLike(sig2d), indices, dFrames);
        SDVariable dSignal = dSignal2d.reshape(sameDiff.shape(signal));

        List<SDVariable> result = new ArrayList<>();
        result.add(dSignal);
        result.add(sameDiff.zerosLike(frameStepVar));
        if (hasWindow) {
            result.add(sameDiff.sum(dFramesWindowed.mul(frames), false, 0, 1));
        }
        if (hasFrameLenArg) {
            result.add(sameDiff.zerosLike(frameLenVar));
        }
        return result;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 2,
                "Expected at least 2 input datatypes for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(DataType.FLOAT);
    }
}
