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

package org.eclipse.deeplearning4j.llm.template;

import java.util.List;
import java.util.Locale;

/**
 * Tencent Hy4.1-Flash ({@code tencent/Hy4.1-flash}, {@code ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF},
 * {@code AngelSlim/Hy4.1-flash-GGUF}, {@code Xylolabs/Hy4.1-flash-GGUF}) chat template.
 *
 * <p>Supports both the official 2-level reasoning effort protocol ({@code no_think}, {@code high})
 * used by ISTA-DASLab GSQ-RCO &amp; Xylolabs checkpoints and the 4-level protocol
 * ({@code no_think}, {@code low}, {@code high}, {@code max}) used by AngelSlim checkpoints.</p>
 */
public final class Hy4FlashFamilyChatTemplate implements FamilyChatTemplate {

    public static final String START_HEAD = "<|startoftext|>";
    public static final String EXTRA_0 = "<|extra_0|>";
    public static final String EXTRA_4 = "<|extra_4|>";
    public static final String EXTRA_5 = "<|extra_5|>";
    public static final String EOS = "<|eos|>";
    public static final String THINK_START = "<think>";
    public static final String THINK_END = "</think>";

    private static final Hy4FlashFamilyChatTemplate OFFICIAL = new Hy4FlashFamilyChatTemplate(false);
    private static final Hy4FlashFamilyChatTemplate FOUR_LEVEL = new Hy4FlashFamilyChatTemplate(true);

    private final boolean fourLevelEffort;

    private Hy4FlashFamilyChatTemplate(boolean fourLevelEffort) {
        this.fourLevelEffort = fourLevelEffort;
    }

    /** Official 2-level ({@code no_think}, {@code high}) Hy4.1-Flash template. */
    public static Hy4FlashFamilyChatTemplate instance() {
        return OFFICIAL;
    }

    /** AngelSlim 4-level ({@code no_think}, {@code low}, {@code high}, {@code max}) variant. */
    public static Hy4FlashFamilyChatTemplate fourLevel() {
        return FOUR_LEVEL;
    }

    @Override
    public Family family() {
        return Family.HY4_FLASH;
    }

    /** Normalize requested reasoning effort to the template's supported set. */
    public String normalizeEffort(String rawEffort, boolean enableThinking) {
        if (!enableThinking) {
            return "no_think";
        }
        if (rawEffort == null || rawEffort.trim().isEmpty()) {
            return "high";
        }
        String norm = rawEffort.trim().toLowerCase(Locale.ROOT);
        if ("no_think".equals(norm) || "none".equals(norm) || "off".equals(norm)) {
            return "no_think";
        }
        if (fourLevelEffort) {
            if ("low".equals(norm) || "high".equals(norm) || "max".equals(norm)) {
                return norm;
            }
            return "high";
        }
        return "high";
    }

    @Override
    public String apply(List<FamilyMessage> messages, FamilyChatOptions options) {
        FamilyChatOptions opts = options != null ? options : FamilyChatOptions.defaults();
        String rawEffort = opts.getGlmReasoningEffort() != null ? opts.getGlmReasoningEffort().name() : null;
        String effort = normalizeEffort(rawEffort, opts.isEnableThinking());

        StringBuilder sb = new StringBuilder();
        sb.append(START_HEAD);

        StringBuilder systemBuf = new StringBuilder();
        if (messages != null) {
            for (FamilyMessage msg : messages) {
                if (msg != null && FamilyMessage.ROLE_SYSTEM.equals(msg.getRole()) && msg.getContent() != null) {
                    if (systemBuf.length() > 0) {
                        systemBuf.append("\n\n");
                    }
                    systemBuf.append(msg.getContent());
                }
            }
        }
        if (systemBuf.length() > 0) {
            sb.append(systemBuf).append(EXTRA_4);
        }

        if (messages != null) {
            for (FamilyMessage msg : messages) {
                if (msg == null || FamilyMessage.ROLE_SYSTEM.equals(msg.getRole())) {
                    continue;
                }
                String content = msg.getContent() != null ? msg.getContent() : "";
                String role = msg.getRole();
                if (FamilyMessage.ROLE_USER.equals(role)) {
                    sb.append(EXTRA_0).append(content).append(EXTRA_4);
                } else if (FamilyMessage.ROLE_ASSISTANT.equals(role)) {
                    if (msg.getReasoningContent() != null && !msg.getReasoningContent().isEmpty()) {
                        sb.append(THINK_START).append("\n")
                                .append(msg.getReasoningContent())
                                .append("\n").append(THINK_END).append("\n");
                    }
                    sb.append(content).append(EOS);
                } else if (FamilyMessage.ROLE_TOOL.equals(role)) {
                    sb.append(EXTRA_5).append(content).append(EXTRA_4);
                }
            }
        }

        if (opts.isAddGenerationPrompt()) {
            if ("no_think".equals(effort)) {
                sb.append(THINK_START).append("\n\n").append(THINK_END).append("\n");
            } else {
                sb.append(THINK_START).append("\n");
            }
        }
        return sb.toString();
    }
}
