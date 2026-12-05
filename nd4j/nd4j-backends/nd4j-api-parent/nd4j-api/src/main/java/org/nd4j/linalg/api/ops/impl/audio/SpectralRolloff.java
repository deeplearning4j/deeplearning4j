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
public class SpectralRolloff extends DynamicCustomOp {
    private int sampleRate = 22050;
    private int fftSize = 2048;
    private double rolloffPercent = 0.85;

    public SpectralRolloff(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                            int sampleRate, int fftSize, double rolloffPercent) {
        super(sameDiff, new SDVariable[]{input});
        this.sampleRate = sampleRate;
        this.fftSize = fftSize;
        this.rolloffPercent = rolloffPercent;
        addArgs();
    }

    public SpectralRolloff(@NonNull INDArray input, int sampleRate, int fftSize, double rolloffPercent) {
        super(new INDArray[]{input}, null);
        this.sampleRate = sampleRate;
        this.fftSize = fftSize;
        this.rolloffPercent = rolloffPercent;
        addArgs();
    }

    @Override
    public String opName() {
        return "spectral_rolloff";
    }

    protected void addArgs() {
        addIArgument(sampleRate);
        addIArgument(fftSize);
        addTArgument(rolloffPercent);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // spectral_rolloff (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, spectralRolloff_)
        // outputs the frequency of the FIRST bin k where the cumulative energy crosses
        // rolloffPercent*totalEnergy: "if (cumulativeEnergy >= threshold*totalEnergy) { rolloffFreq =
        // k*freqScale; break; }". The selected bin index is piecewise-constant in the input magnitudes
        // (locally unchanged under any perturbation that does not cross the measure-zero threshold
        // boundary itself), so the gradient is 0 a.e.
        return Collections.singletonList(sameDiff.zerosLike(arg()));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
