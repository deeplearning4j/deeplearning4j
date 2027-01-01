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

package org.eclipse.deeplearning4j.audio.training;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.config.PeftConfig;
import org.nd4j.linalg.api.buffer.DataType;

import java.io.Serializable;

/**
 * Configuration for Audio-to-Text (ASR) supervised fine-tuning.
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class AsrTrainingConfig implements Serializable {

    private static final long serialVersionUID = 1L;

    public enum Objective {
        /** Encoder-decoder autoregressive cross-entropy (Whisper, Moonshine). */
        SEQ2SEQ,
        /** Frame-level Connectionist Temporal Classification (Conformer-CTC, Wav2Vec2). */
        CTC
    }

    @Builder.Default
    private Objective objective = Objective.SEQ2SEQ;

    @Builder.Default
    private int sampleRate = 16000;

    @Builder.Default
    private int numMelBins = 80;

    @Builder.Default
    private int fftSize = 400;

    @Builder.Default
    private int hopLength = 160;

    @Builder.Default
    private double maxAudioSec = 30.0;

    @Builder.Default
    private int maxLabelLength = 448;

    @Builder.Default
    private boolean freezeAudioEncoder = false;

    @Builder.Default
    private double learningRate = 1e-4;

    @Builder.Default
    private double minLearningRate = 1e-6;

    @Builder.Default
    private int warmupSteps = 50;

    @Builder.Default
    private double weightDecay = 0.01;

    @Builder.Default
    private int numEpochs = 3;

    @Builder.Default
    private int batchSize = 4;

    @Builder.Default
    private int gradientAccumulationSteps = 1;

    @Builder.Default
    private DataType computeDataType = DataType.FLOAT;

    private PeftConfig peftConfig;

    public void validate() {
        if (sampleRate <= 0) {
            throw new IllegalStateException("sampleRate must be positive, got: " + sampleRate);
        }
        if (numMelBins <= 0) {
            throw new IllegalStateException("numMelBins must be positive, got: " + numMelBins);
        }
        if (maxLabelLength < 2) {
            throw new IllegalStateException("maxLabelLength must be >= 2, got: " + maxLabelLength);
        }
        if (learningRate <= 0) {
            throw new IllegalStateException("learningRate must be positive, got: " + learningRate);
        }
        if (numEpochs < 1) {
            throw new IllegalStateException("numEpochs must be >= 1, got: " + numEpochs);
        }
        if (batchSize < 1) {
            throw new IllegalStateException("batchSize must be >= 1, got: " + batchSize);
        }
        if (peftConfig != null) {
            peftConfig.validate();
        }
    }
}
