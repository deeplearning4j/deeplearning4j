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

/**
 * LG AI Research EXAONE 4.0 and EXAONE Deep chat template with {@code <thought>...</thought>}
 * reasoning detection (llama.cpp PR #35104).
 *
 * <p>EXAONE 4.0 supports toggled reasoning via {@code enableThinking}: when enabled, the
 * generation prompt opens {@code [|assistant|]<thought>\n}; when disabled, it closes an empty
 * thought block {@code [|assistant|]<thought>\n\n</thought>\n} so the model responds directly.
 * EXAONE Deep always opens {@code [|assistant|]<thought>\n}.</p>
 */
public final class ExaoneFamilyChatTemplate implements FamilyChatTemplate {

    public static final String SYSTEM_HEADER = "[|system|]";
    public static final String USER_HEADER = "[|user|]";
    public static final String ASSISTANT_HEADER = "[|assistant|]";
    public static final String TOOL_HEADER = "[|tool|]";
    public static final String END_OF_TURN = "[|endofturn|]";
    public static final String THOUGHT_START = "<thought>";
    public static final String THOUGHT_END = "</thought>";

    private static final ExaoneFamilyChatTemplate EXAONE_4_0 = new ExaoneFamilyChatTemplate(false);
    private static final ExaoneFamilyChatTemplate EXAONE_DEEP = new ExaoneFamilyChatTemplate(true);

    private final boolean alwaysThink;

    private ExaoneFamilyChatTemplate(boolean alwaysThink) {
        this.alwaysThink = alwaysThink;
    }

    /** EXAONE 4.0 template (supports {@code enableThinking} toggle). */
    public static ExaoneFamilyChatTemplate exaone4() {
        return EXAONE_4_0;
    }

    /** EXAONE Deep template (always opens {@code <thought>} reasoning block). */
    public static ExaoneFamilyChatTemplate exaoneDeep() {
        return EXAONE_DEEP;
    }

    /** Default EXAONE family template (EXAONE 4.0). */
    public static ExaoneFamilyChatTemplate instance() {
        return EXAONE_4_0;
    }

    @Override
    public Family family() {
        return Family.EXAONE;
    }

    @Override
    public String apply(List<FamilyMessage> messages, FamilyChatOptions options) {
        FamilyChatOptions opts = options != null ? options : FamilyChatOptions.defaults();
        StringBuilder sb = new StringBuilder();

        if (messages != null) {
            for (int i = 0; i < messages.size(); i++) {
                FamilyMessage msg = messages.get(i);
                if (msg == null) {
                    continue;
                }
                String role = msg.getRole();
                String content = msg.getContent() != null ? msg.getContent() : "";
                if (FamilyMessage.ROLE_SYSTEM.equals(role)) {
                    sb.append(SYSTEM_HEADER).append(content).append(END_OF_TURN).append("\n");
                } else if (FamilyMessage.ROLE_USER.equals(role)) {
                    sb.append(USER_HEADER).append(content).append(END_OF_TURN).append("\n");
                } else if (FamilyMessage.ROLE_TOOL.equals(role)) {
                    sb.append(TOOL_HEADER).append(content).append(END_OF_TURN).append("\n");
                } else if (FamilyMessage.ROLE_ASSISTANT.equals(role)) {
                    sb.append(ASSISTANT_HEADER);
                    String reasoning = msg.getReasoningContent();
                    if (reasoning != null && !reasoning.isEmpty()) {
                        sb.append(THOUGHT_START).append("\n")
                                .append(reasoning)
                                .append("\n").append(THOUGHT_END).append("\n");
                    }
                    sb.append(content).append(END_OF_TURN).append("\n");
                }
            }
        }

        if (opts.isAddGenerationPrompt()) {
            sb.append(ASSISTANT_HEADER);
            if (alwaysThink || opts.isEnableThinking()) {
                sb.append(THOUGHT_START).append("\n");
            } else {
                sb.append(THOUGHT_START).append("\n\n").append(THOUGHT_END).append("\n");
            }
        }

        return sb.toString();
    }

    /**
     * Detects whether a template string or assistant output uses EXAONE {@code <thought>} reasoning tags
     * (llama.cpp PR #35104).
     */
    public static boolean detectsReasoningTemplate(String templateOrOutput) {
        if (templateOrOutput == null || templateOrOutput.isEmpty()) {
            return false;
        }
        return templateOrOutput.contains(THOUGHT_START) || templateOrOutput.contains(THOUGHT_END);
    }

    /**
     * Splits an EXAONE 4.0 / EXAONE Deep assistant output into reasoning content and visible answer.
     * Supports both completed {@code <thought>...</thought>} blocks, prompt-prefixed reasoning where
     * {@code <thought>\n} was already emitted by the generation prompt (only {@code </thought>} appears
     * in the completion), and in-progress unclosed {@code <thought>...} streams.
     */
    public static ParsedReasoning parseReasoning(String output, boolean promptOpenedThought) {
        if (output == null || output.isEmpty()) {
            return new ParsedReasoning("", "");
        }
        String text = output;
        int endTurnIdx = text.indexOf(END_OF_TURN);
        if (endTurnIdx >= 0) {
            text = text.substring(0, endTurnIdx);
        }

        int startIdx = text.indexOf(THOUGHT_START);
        int endIdx = text.indexOf(THOUGHT_END);

        if (startIdx >= 0) {
            int rStart = startIdx + THOUGHT_START.length();
            if (endIdx >= rStart) {
                String reasoning = text.substring(rStart, endIdx).trim();
                String answer = text.substring(endIdx + THOUGHT_END.length()).trim();
                return new ParsedReasoning(reasoning, answer);
            }
            // In-progress streaming inside <thought>
            return new ParsedReasoning(text.substring(rStart).trim(), "");
        }

        if (promptOpenedThought) {
            if (endIdx >= 0) {
                String reasoning = text.substring(0, endIdx).trim();
                String answer = text.substring(endIdx + THOUGHT_END.length()).trim();
                return new ParsedReasoning(reasoning, answer);
            }
            return new ParsedReasoning(text.trim(), "");
        }

        return new ParsedReasoning("", text.trim());
    }

    /** Structured reasoning/content split for EXAONE assistant outputs. */
    public static final class ParsedReasoning {
        private final String reasoning;
        private final String content;

        public ParsedReasoning(String reasoning, String content) {
            this.reasoning = reasoning != null ? reasoning : "";
            this.content = content != null ? content : "";
        }

        public String getReasoning() {
            return reasoning;
        }

        public String getContent() {
            return content;
        }

        public boolean hasReasoning() {
            return !reasoning.isEmpty();
        }
    }
}
