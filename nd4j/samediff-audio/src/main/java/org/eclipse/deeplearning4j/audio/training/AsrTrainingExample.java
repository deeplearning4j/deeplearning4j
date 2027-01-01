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

import lombok.Builder;
import lombok.Data;
import lombok.NonNull;
import org.nd4j.linalg.api.ndarray.INDArray;

/**
 * A single (audio waveform, transcript) training example for Audio-to-Text (ASR) fine-tuning
 * (Whisper, Conformer-CTC, Zipformer, Parakeet, Moonshine).
 */
@Data
@Builder
public class AsrTrainingExample {

    /** Mono float32 audio waveform of shape {@code [samples]} or {@code [1, samples]}. */
    @NonNull
    private final INDArray audioWaveform;

    /** Ground-truth transcription text. */
    @NonNull
    private final String transcript;

    /** Audio sample rate in Hz (default 16000 for Whisper/NeMo/Conformer). */
    @Builder.Default
    private final int sampleRate = 16000;

    /** Optional ISO language code (e.g. "en", "es", "ja"). */
    private final String language;

    /** Optional task ("transcribe" or "translate"). */
    @Builder.Default
    private final String task = "transcribe";

    /** Optional duration in seconds (computed from waveform if <= 0). */
    @Builder.Default
    private final double durationSec = -1.0;
}
