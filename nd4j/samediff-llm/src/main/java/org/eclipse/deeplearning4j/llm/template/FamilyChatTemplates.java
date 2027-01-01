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
 *  *  distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  *  WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  *  License for the specific language governing permissions and limitations
 *  *  under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.llm.template;

/**
 * Entry point for the architecture-family chat template library.
 *
 * <p>Each family mirrors the official upstream template for that model line; goldens in
 * platform-tests pin the rendering byte-for-byte. All templates are pure string
 * transforms, so they can be unit tested and swapped without touching
 * {@code GenerationPipeline}.</p>
 *
 * <pre>{@code
 * FamilyChatTemplate template = FamilyChatTemplates.forFamily(Family.QWEN);
 * String prompt = template.applyForGeneration(
 *     List.of(FamilyMessage.system("You are helpful."), FamilyMessage.user("Hi")),
 *     FamilyChatOptions.defaults());
 * }</pre>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
public final class FamilyChatTemplates {

    private FamilyChatTemplates() {
    }

    /** Template for the given family. */
    public static FamilyChatTemplate forFamily(Family family) {
        switch (family) {
            case QWEN:
                return QwenFamilyChatTemplate.flashNext();
            case GLM:
                return GlmFamilyChatTemplate.instance();
            case DEEPSEEK:
                return DeepSeekFamilyChatTemplate.instance();
            case MUSE_GLIMMER:
                return MuseGlimmerFamilyChatTemplate.instance();
            case NEMOCHONK:
                return NemoChonkFamilyChatTemplate.instance();
            case HY4_FLASH:
                return Hy4FlashFamilyChatTemplate.instance();
            case EXAONE:
                return ExaoneFamilyChatTemplate.instance();
            default:
                throw new IllegalArgumentException("Unsupported chat template family: " + family);
        }
    }

    /** Qwen4 (Qwen/Qwen4-35B-A3B) official chat template (encoding_qwen4.py protocol). */
    public static QwenFamilyChatTemplate qwen4() {
        return QwenFamilyChatTemplate.qwen4();
    }

    /** Qwen3.8-Flash-Next style template (reasoning_effort + preserve_thinking). */
    public static QwenFamilyChatTemplate qwen38FlashNext() {
        return QwenFamilyChatTemplate.flashNext();
    }

    /** Qwen3.5-27B style template (inline think extraction, drop history thinking). */
    public static QwenFamilyChatTemplate qwen35() {
        return QwenFamilyChatTemplate.qwen35();
    }

    /** GLM-5.x (zai-org/GLM-5.3-Flash) template. */
    public static GlmFamilyChatTemplate glm() {
        return GlmFamilyChatTemplate.instance();
    }

    /** DeepSeek-V4.1-Flash prompt encoder. */
    public static DeepSeekFamilyChatTemplate deepseek() {
        return DeepSeekFamilyChatTemplate.instance();
    }

    /** Meta Muse Glimmer 1.0 / 1.5 ({@code meta-models/Muse-Glimmer-1.5-30B}) template. */
    public static MuseGlimmerFamilyChatTemplate museGlimmer() {
        return MuseGlimmerFamilyChatTemplate.instance();
    }

    /** Mistral 5 / NemoChonk ({@code mistralai/NemoChonk-Nano-95B-A7B-Preview}) template. */
    public static NemoChonkFamilyChatTemplate nemochonk() {
        return NemoChonkFamilyChatTemplate.instance();
    }

    /** LG AI Research EXAONE 4.0 chat template (toggled {@code <thought>} reasoning). */
    public static ExaoneFamilyChatTemplate exaone4() {
        return ExaoneFamilyChatTemplate.exaone4();
    }

    /** LG AI Research EXAONE Deep chat template (always-on {@code <thought>} reasoning). */
    public static ExaoneFamilyChatTemplate exaoneDeep() {
        return ExaoneFamilyChatTemplate.exaoneDeep();
    }
}
