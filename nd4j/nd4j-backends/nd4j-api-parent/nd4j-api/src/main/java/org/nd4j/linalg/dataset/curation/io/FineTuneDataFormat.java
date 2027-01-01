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

package org.nd4j.linalg.dataset.curation.io;

/**
 * Supported fine-tuning, alignment, multimodal, and container dataset formats.
 */
public enum FineTuneDataFormat {
    AUTO,
    OPENAI_MESSAGES,
    SHAREGPT,
    ALPACA,
    PROMPT_RESPONSE,
    FIM,
    COMPLETION,
    PREFERENCE_PAIR,
    KTO_BINARY,
    VERIFIABLE_PROMPT,
    CONTRASTIVE_PROMPTS,
    LLAVA_JSON,
    OPENAI_VISION,
    ASR_MANIFEST,
    LIBRISPEECH,
    COMMON_VOICE_TSV,
    LJSPEECH,
    MEMMAP_TOKENS,
    WEBDATASET_TAR,
    PARQUET,
    CSV,
    TSV
}
