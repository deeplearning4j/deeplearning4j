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

package org.nd4j.autodiff.samediff;

import java.io.IOException;
import java.nio.file.Path;

/**
 * SPI for attaching an external sidecar MTP / EAGLE-1/2/3 speculative predictor head
 * onto any existing {@link SameDiff} decoder graph (including already-staged {@code .sdz}
 * or {@code .gguf} checkpoints trained without bundled MTP weights).
 *
 * <p>Implementations are discovered via {@link java.util.ServiceLoader} by
 * {@code GenerationPipeline} when {@code mtpHeadPath} is configured, keeping
 * {@code samediff-llm} decoupled from format-specific readers ({@code nd4j-ggml},
 * {@code samediff-pipeline-safetensors}).</p>
 */
public interface ExternalMtpHeadProvider {

    /** Returns {@code true} if this provider can read and inject the head artifact at {@code headPath}. */
    boolean supports(Path headPath);

    /**
     * Injects the sidecar predictor head into {@code targetDecoder}, lazily tapping
     * {@code target_hidden_states} if the base graph does not already export it and emitting
     * the standard {@code mtp_*} predictor ABI consumed by native {@code AutoregressiveDecode}.
     */
    InjectionResult inject(SameDiff targetDecoder, Path headPath) throws IOException;

    /** Summary returned by a successful external MTP / EAGLE head injection. */
    final class InjectionResult {
        private final String format;
        private final int predictorLayers;
        private final String detail;

        public InjectionResult(String format, int predictorLayers, String detail) {
            this.format = format != null ? format : "UNKNOWN";
            this.predictorLayers = Math.max(1, predictorLayers);
            this.detail = detail != null ? detail : "";
        }

        /** Normalized head format: {@code NEXTN}, {@code EAGLE}, or {@code EAGLE3}. */
        public String getFormat() {
            return format;
        }

        public int getPredictorLayers() {
            return predictorLayers;
        }

        public String getDetail() {
            return detail;
        }

        @Override
        public String toString() {
            return "InjectionResult{format='" + format + "', predictorLayers=" + predictorLayers
                    + (detail.isEmpty() ? "" : ", detail='" + detail + "'") + "}";
        }
    }
}
